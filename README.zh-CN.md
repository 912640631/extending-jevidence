# Extending Jevidence：从单元级决策归因到原文片段证据提取

[English README](README.md)

**核心问题**：冻结 `GS1-9B` 之后，怎样仅用模型自身的行为训练轻量线性探针，在**单次完整输入前向**中既能给预定义上下文单元排序，又能从原文中提取连续或分散的决策归因片段？同时明确区分**免训 / 纯自动监督路线**（泛化潜力强）与**人工标注适配路线**（同域引文收益强、域外泛化相对受限）。

本项目基于并扩展了上游 [Jevidence](https://github.com/andrewncheng/jevidence)（`MIT`，commit `3f06928`）与 [GS1](https://github.com/bigai-nlco/GS1)（`Apache-2.0`，commit `5fd6036`）。上游致谢、改动说明及与官方 Jeff 权重的区别见 [`THIRD_PARTY.md`](THIRD_PARTY.md)。

---

## 1. 同一样例的三种输出粒度（GS1-9B 实机核验）

以自写条款样例 [`examples/sample_requests.jsonl`](examples/sample_requests.jsonl)（问题：*"Can a Standard tier account retain terminated archives for 90 days under a legal hold?"* → GS1-9B 预测 **`No, Standard accounts are limited to 30 days and ineligible for legal hold.`**, `p = 1.0000`）为例，单次前向可输出：

- **单元排序 —— 免训 `equal_weight_ca`（Step 0 零标注）或 `rich_attention`（`C_A768`）**：
  - **Rank 1（`unit #4`）**：`Section 4. Enterprise accounts may purchase an optional 90-day legal hold add-on; however, standard tier accounts are ineligible for legal hold extensions.`
  - **Rank 2（`unit #3`）**：`Section 3. Upon account termination, customer archives remain downloadable for 30 calendar days before permanent erasure.`
- **连续原文片段 —— `joint_single`（`JL-B + Single64`，预算 ≤ 64 token，零人工标注）**：
  - `[document 292:613, tok 82..145]`，连续覆盖 Section 3 与 Section 4（`used_token_length = 64`）。
- **分散多段归因 —— `joint_multi`（`JL-B + Multi3`，至多 3 段，总预算 ≤ 64 token）**：
  - 按原文独立返回至多 3 个关键片段（不拼接、不跨允许来源边界）；在多来源样例 `ex_multisource_allowed` 中，`Multi3` 自动同时引用 `lab_report_a` 与 `followup_note_b`，严格排除不可引用的上下文标题头。

全部实机核验输出（含多来源 `allowed` 限制及未提及选项的 `empty_policy="flag"`）见 [`examples/expected_outputs.json`](examples/expected_outputs.json)。

---

## 2. 安装与快速开始

```bash
pip install -e ".[dev]"
# 如需在 GPU 上运行 GS1-9B 实机推理或生成自动监督，安装上游 GS1 与实测依赖版本：
pip install -e ".[gs1]"
pip install git+https://github.com/bigai-nlco/GS1.git@5fd6036
```

通过环境变量配置本地 `GS1-9B` 模型目录（代码不含任何服务器硬编码路径）：

```bash
export ATTR_MODEL_DIR=/path/to/GS1-9B

# 查看全部公开方法及监督类型（training-free / auto / human-adapted）
gs1-attr --list-methods

# 默认连续原文归因（JL-B + Single64，无需人工证据标注）
gs1-attr examples/sample_requests.jsonl --method joint_single

# 推荐分散多段决策归因（JL-B + Multi3，无需人工证据标注）
gs1-attr examples/sample_requests.jsonl --method joint_multi

# 单元级排序：Rich Attention (C_A768) 或免训等权基线 (Step 0)
gs1-attr examples/sample_requests.jsonl --method rich_attention --decoder unit
gs1-attr examples/sample_requests.jsonl --method equal_weight_ca --decoder unit

# 显式启用人工引文适配（JL+HUM@1.0）
gs1-attr examples/sample_requests.jsonl --method human_adaptation
```

Python API（完整示例见 [`examples/quickstart.py`](examples/quickstart.py)）：

```python
from attribution import AttributionEngine

engine = AttributionEngine(model_dir="/path/to/GS1-9B", device="cuda:0")
res = engine.extract(record, method="joint_multi", budget=64)
print(res.predicted_option, res.status, [(s.source, s.span, s.text) for s in res.segments])
```

---

## 3. 核心扩展与监督/泛化谱系

### 三项核心技术扩展
1. **注意力特征富集（`two_block` → `C512` → `C_A768`）**：在 Jevidence 末尾位置 `two_block`（256 维）基础上，引入四组决策相关注意力 `[question, target, candidate_diff, decision]`（`C512`，512 维）及两者拼接 `C_A768`（768 维）。**即使完全免训（Step 0 等权相加），`C_A768` 在单元级所有指标上就已全面超过训练后的 `J3`**。
2. **自动联合监督（`LOO` → `JL`）**：将单一单元 LOO 删除响应扩展为 `LOO + 区间删除/保留 + 边界偏移` 的全自动联合教师监督；训练期离线生成干预响应，推理期始终只需**一次完整输入前向**。
3. **输出粒度扩展（`Unit` → `Single64` / `Multi3`）**：将 token 打分与固定预算选段解码完全解耦，支持连续单窗（`Single64`）、精确 DP 多段（`Multi3`，≤ 3 段）、`allowed` 合法区域约束及多来源隔离。

### 监督方式与潜在泛化性分层

| 公开方法 | 内部代号 | 训练与选型来源 | 含人工证据？ | 适用场景 | 泛化潜力说明 |
|---|---|---|---|---|---|
| `equal_weight_ca` | `C_A_K8` Step 0 | **免训等权（零标注）** | 否 | 最低成本单元排序基线 | 零训练开销、跨任务迁移门槛最低（当前已验证单元级） |
| `jevidence` | `J3` | 自动 LOO（`dp`，开发 `Q`） | 否 | 上游同骨干基线（广域 AUROC 强） | 可在新任务自动重训 |
| `rich_attention` | `C_A_K8`（120 步） | 自动 LOO（`dp`，开发 `Q`） | 否 | 低教师成本的单元与窗口归因 | 仅需 LOO 教师，在单元与窗口粒度均表现强劲 |
| `joint_single` | `JL-B` + Single64 | 自动联合教师（开发 `S`） | 否 | **默认连续原文归因** | 统一 512 维探针，已在 640 篇留出新文档核验 |
| `joint_multi` | `JL-B` + Multi3 | 自动联合教师（开发 `S`） | 否 | **推荐分散多段决策归因** | `fresh 320` 与 `replica 320` 综合行为 `J` 均居首 |
| `both_g_ref` | `Both_G` + Multi3 | 自动联合教师（R2B/R3） | 否 | 历史 R3/R4 报告复现参照 | 保留作冻结参照（新文档上 `JL-B` 已优于它） |
| `human_adaptation` | `JL+HUM@1.0` | 自动 JL + 人工证据 | **是（显式开启）** | 产品级完整引文覆盖 | 同域字符 F1 与完整覆盖提升明显，域外需谨慎 |

> **自动路径隔离保证**：删除 `weights/optional_human/` 后，全部 6 条自动/免训路径均可正常运行（已纳入自动化测试）。详述见 [`docs/supervision_and_generalization.md`](docs/supervision_and_generalization.md)。

---

## 4. 核心实验结果与受控对照

### 表一　同骨干单元级归因（`GS1-9B`）

`Unit Pearson` 在 `loo_test` 349 道共同有效题评估；人工定位在 `jevidence_eval` 3,279 题评估（人工证据**仅作评测，不参与训练和选型**）。

| 方法 | 监督方式 | Unit Pearson ↑ | loo Q ↑ | Hit@1 ↑ | Recall@5 ↑ | AUROC ↑ |
|---|---|---:|---:|---:|---:|---:|
| **免训等权 C_A（Step 0）** | **零训练（等权）** | **0.5502** | **0.7701** | **87.28%** | **84.50%** | **92.41%** |
| Jevidence（`J3`） | 自动 LOO（2k 题） | 0.5028 | 0.7151 | 82.92% | 83.13% | 90.40% |
| 仅决策注意力（`C512`） | 自动 LOO（2k 题） | 0.5610 | 0.7665 | 86.52% | 77.41% | 83.29% |
| Rich Attention（`C_A768`, K=8） | 自动 LOO（2k 题，120 步） | 0.5883 | 0.7974 | 88.35% | 81.28% | 86.61% |
| Joint Attribution（`JL-B raw`） | 自动联合教师（2k 题） | **0.6321** | **0.8441** | **89.08%** | 81.03% | 85.89% |

*受控对照一（`feat_sup`，固定同一 996 道训练题 / 100 道开发题 / 同预测候选 / 同教师响应）*：在全部三种特征上，将监督由 `LOO` 换为 `JL` 后，**四项指标全部显著提升**（95% 区间均不含 0：`Pearson +0.0185～+0.0755`、`Hit@1 +1.08～+3.43pp`、`Recall@5 +1.94～+5.57pp`、`AUROC +1.31～+4.79pp`）。`JL + C_A768` 的 Pearson（`0.5953`）与 Hit@1（`88.33%`）最高，而 `JL + two_block` 的广域 Recall@5（`85.69%`）与 AUROC（`92.93%`）最高。详见 [`docs/analysis/controlled_ablation.md`](docs/analysis/controlled_ablation.md)。

### 表二　打分 × 解码受控对照（预算 ≤ 64，留出新文档）

4 套冻结打分器在 **fresh 320**（8 任务）与独立复测 **replica 320**（8 任务）上的任务等权宏平均：

| 方法 | Fresh 320 J ↑ | Fresh N ↑ | Fresh D ↓ | Replica 320 J ↑ | Replica N ↑ | Replica D ↓ |
|---|---:|---:|---:|---:|---:|---:|
| `J3` + Single64 | 1.446 | 1.358 | 0.969 | 2.941 | 1.471 | 0.910 |
| `J3` + Multi3 | 4.561 | 1.589 | 0.811 | 6.186 | 1.829 | 0.890 |
| `C_A768` + Single64 | **5.785** | 1.634 | 0.567 | 6.622 | 1.674 | 0.539 |
| `C_A768` + Multi3 | 10.042 | 1.953 | 0.362 | 13.042 | 2.239 | 0.239 |
| `JL-B` + Single64（`joint_single`） | 5.205 | 1.575 | 0.549 | **6.754** | 1.657 | 0.542 |
| **`JL-B` + Multi3（`joint_multi`）** | **11.975** | **2.050** | **0.139** | **13.157** | **2.205** | **0.191** |
| `Both_G` + Single64（参照） | 4.606 | 1.579 | 0.642 | 5.751 | 1.614 | 0.636 |
| `Both_G` + Multi3（参照） | 10.433 | 1.910 | 0.228 | 12.693 | 2.168 | 0.222 |
| 同预算对照：Random | -11.457 | 0.563 | 1.868 | -12.289 | 0.581 | 1.966 |
| 同预算对照：Head / Tail | -8.758 / -7.979 | 0.692 / 0.786 | 1.657 / 1.630 | -12.468 / -6.888 | 0.535 / 0.968 | 1.949 / 1.698 |

- **解码收益独立且稳健**：固定任意打分器，`Multi3 − Single64` 在 fresh（`+3.115～+6.770`）和 replica（`+3.245～+6.942`）上全部显著为正（95% 区间不含 0）。
- **行为归因 vs 完整引文的张力**：在历史 R4 的 2,116 道决策正确且含人工证据题上，多段解码大幅提高行为 `J`（`+6.624`），但连续字符 F1 从 `55.85%` 降至 `53.54%`，完整组覆盖从 `33.23%` 降至 `21.38%`。

### 表三　可选人工适配（`human_adaptation`，显式启用）

在合同（ContractNLI）与医学（Evidence Inference）原版测试正例共 `2,341` 题上评测（`HUM` 使用合同、医学与 MultiRC 人工证据训练，与纯模型行为归因分表呈现）：

| 方法 | 字符 F1 ↑ | 完整组覆盖 ↑ |
|---|---:|---:|
| `JL-B` raw（`joint_single`，纯自动） | 52.9% | 28.6% |
| **`JL+HUM@1.0`（`human_adaptation`，人工适配）** | **56.6%** | **33.4%** |

---

## 5. 自行生成自动监督与训练探针

```bash
# 1. 校验并对自定义 JSONL 做文档级去重
python scripts/prepare_data.py --input train.jsonl --dedup-against test.jsonl --output train_clean.jsonl

# 2. 仅用冻结 GS1-9B 生成自动 LOO 或联合教师标签（自动记录前向与 token 成本）
python scripts/generate_supervision.py --input train_clean.jsonl --mode loo \
  --output outputs/train_loo.jsonl --cost-out outputs/cost.json --cache-db cache/forwards.sqlite

# 3. 训练并导出自包含的轻量探针权重清单
python scripts/train_probe.py --mode loo --train cache/train.npz --dev cache/dev.npz \
  --feature-mode rich_ca768 --two-block-k 8 --output outputs/custom_probe.json

# 4. 校验权重摘要并运行测试
python scripts/export_weights.py
pytest -q
```

---

## 6. 文档索引、适用边界与许可

- [`docs/methods.md`](docs/methods.md) — 注意力富集、联合监督与 DP 解码技术细节
- [`docs/supervision_and_generalization.md`](docs/supervision_and_generalization.md) — 免训 / 自动监督 / 人工适配分层与跨骨干泛化边界
- [`docs/reproduction.md`](docs/reproduction.md) — 完整复现与自定义训练指引
- [`docs/data_and_licensing.md`](docs/data_and_licensing.md) — 外部数据来源、许可说明与去重规则（本仓库不分发受限原始正文）
- [`docs/analysis/controlled_ablation.md`](docs/analysis/controlled_ablation.md) — 两组发布前受控对照详表（`feat_sup` 与 `score_decode` + `replica`）
- [`docs/analysis/equal_weight_and_steps.md`](docs/analysis/equal_weight_and_steps.md) — 免训 Step-0 等权 `C_A` 与训练步数轨迹（目标错位机制分析）
- [`docs/analysis/negative_results_and_limits.md`](docs/analysis/negative_results_and_limits.md) — DecisionPivot 位置偏差、跨批反转与 `jrank` / `active_j` 经验教训

本仓库自有代码与轻量线性探针清单按 [Apache-2.0 许可](LICENSE) 发布；上游软件与外部数据条款见 [`THIRD_PARTY.md`](THIRD_PARTY.md)。
