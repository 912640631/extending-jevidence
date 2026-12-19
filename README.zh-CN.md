# Extending Jevidence：从单元级决策归因到原文片段证据提取

[English README](README.md)

**本项目解决什么问题？**
[GS1-9B](https://github.com/bigai-nlco/GS1) 是一种单次前向的结构化决策模型：给定上下文正文（`state`）、问题（`question`）和候选项（`options`），它在**一次前向推理**中直接输出校准后的选项概率（无需生成思维链）。上游 [Jevidence](https://github.com/andrewncheng/jevidence) 展示了如何利用该次前向中的末尾注意力训练线性探针，给**预先切分好的上下文单元**（如句子）排序。

本仓库在冻结 `GS1-9B` 的前提下，沿着两个方向扩展 Jevidence，并清晰区分**免训 / 纯自动监督路线**（泛化潜力强）与**可选人工标注适配路线**（同域引文收益强）：

1. **更强的决策归因**：用问题、预测候选与候选差异注意力富集末尾注意力（**即使完全免训、等权相加，在单元级就已超过训练后的上游基线**），并将单元删除（LOO）监督扩展为自动区间删除/保留与边界联合监督。
2. **扩展到原文片段提取定位**：不再局限于预切分单元，直接输出 token 级归因分数与固定预算的原文选段——支持连续单窗（`Single64`）或至多 3 段的分散多窗（`Multi3`），精确映射回原始 `state` 的字符区间。

```text
输入 (state, question, options)
   │
   ▼  [冻结 GS1-9B 单次完整输入前向]
预测选项 + 校准概率 + 全注意力特征
   │
   ▼  [轻量线性打分：免训等权 / 纯自动探针 / 可选人工适配探针]
Token / 单元归因分数
   │
   ├──► unit          → 预定义单元排序（句子 / 条款）
   ├──► single        → 连续最优原文片段（预算 ≤ 64 token）
   └──► multi3        → 至多 3 段分散关键片段（精确 DP，预算 ≤ 64 token）
```

本项目基于 [Jevidence](https://github.com/andrewncheng/jevidence)（`MIT`，`3f06928`）与 [GS1](https://github.com/bigai-nlco/GS1)（`Apache-2.0`，`5fd6036`）。上游致谢及与官方 Jeff 权重的区别见 [`THIRD_PARTY.md`](THIRD_PARTY.md)。

### 为什么构造富注意力？（源于 GS1 原生架构的启发）

本项目的富注意力特征（`C512` → `C_A768`）并非凭空拼接，而是直接由 **GS1-9B** 的三项原生结构特征驱动：

- **显式角色切分与分段双向注意力**：GS1 的 `xml_decision` 模板天然将输入划分为 `<state>`、`<question>`、`<option>` 与末尾 `<|decide|>` 四个明确区间；在全注意力层中，`<question>` 读取 `<state>`，同题各 `<option>` 同时读取 `<state>` 并互相比较，`<|decide|>` 汇总全部前置角色。上游 Jevidence 的 `two_block` 只读取末尾 `K+1` 个位置，未能显式利用 `<question>` 与各 `<option>` 查询段。
- **8 层稀疏全注意力全局通道**：GS1-9B 采用 3 层因果 Gated DeltaNet + 1 层全注意力的混合架构，32 层中仅 8 层为全注意力（`3, 7, 11, 15, 19, 23, 27, 31`）。这 8 层是各决策角色全局回读 `<state>` 的唯一显式通道，采集开销很低（每组 `8 × 16 = 128` 维）。
- **在主干全注意力中镜像 GS1 决策头**：GS1 顶部的 `CrossAttentionDecisionHead` 本身即通过问题与候选表示查询原文并做候选对比。我们在 8 层主干全注意力中直接抽取 `[question_row, candidate_i_row, candidate_diff_i, decision_row]`（`C512`，512 维），跨深度镜像这一对比检索机制并保留细粒度 token 对齐；再拼接 `two_block(K=8)` 得到 `C_A768`（768 维），兼顾决策支点锐度与广域排序。

这一角色对齐设计天然契合 GS1，但思路本身并不局限于 GS1——任何暴露全注意力层和显式问题/候选区间的多选决策模型或 LLM 都可按同一配方构造特征（换骨干时需按其注意力层数与掩码重新拟合探针）。

---

## 1. 输入格式与 GS1-9B 实机输出（同一样例，三种粒度）

### 最小输入 JSONL 格式
每行包含 `state`、`question`、`options`（`units`、`allowed`、`option_keys` 均为可选——普通原文片段提取**无需预先分句**）：

```json
{
  "sample_id": "ex_policy_distributed",
  "state": "OrbitCloud Standard Storage Agreement...\nSection 3. Upon account termination, customer archives remain downloadable for 30 calendar days before permanent erasure.\nSection 4. Enterprise accounts may purchase an optional 90-day legal hold add-on; however, standard tier accounts are ineligible for legal hold extensions.\n...",
  "question": "Can a Standard tier account retain terminated archives for 90 days under a legal hold?",
  "options": [
    "Yes, Standard accounts can purchase a 90-day legal hold.",
    "No, Standard accounts are limited to 30 days and ineligible for legal hold."
  ]
}
```

### 同一样例的实机 GS1-9B 输出（[`examples/sample_requests.jsonl`](examples/sample_requests.jsonl)）
GS1-9B 预测选项 `1`（**`No, Standard accounts are limited to 30 days and ineligible for legal hold.`**, `p = 1.0000`）。同一前向可按需解码为三种粒度：

- **单元排序** —— `equal_weight_ca` *（免训零标注）* 或 `rich_attention` *（自动 LOO）*：
  1. `unit #4`：`"Section 4. Enterprise accounts may purchase an optional 90-day legal hold add-on; however, standard tier accounts are ineligible for legal hold extensions."`
  2. `unit #3`：`"Section 3. Upon account termination, customer archives remain downloadable for 30 calendar days before permanent erasure."`
- **连续单窗片段（`joint_single`，Single64，64 token，零人工标注）**：
  - `[document 292:613]`：`". Upon account termination, customer archives remain downloadable for 30 calendar days before permanent erasure.\nSection 4. Enterprise accounts may purchase an optional 90-day legal hold add-on; however, standard tier accounts are ineligible for legal hold extensions.\nSection 5. All billing disputes must be submitted in"`
- **分散多段归因（`joint_multi`，Multi3，3 段合计 64 token，零人工标注）**：
  - 片段 1 `[70:166]`：`"1. Standard accounts receive 500 GB of encrypted regional storage across two availability zones."`
  - 片段 2 `[292:415]`：`". Upon account termination, customer archives remain downloadable for 30 calendar days before permanent erasure.\nSection 4."`
  - 片段 3 `[482:571]`：`"-on; however, standard tier accounts are ineligible for legal hold extensions.\nSection 5."`

[`examples/expected_outputs.json`](examples/expected_outputs.json) 还包含**多来源 `allowed` 区域样例**（同时引用 `lab_report_a` 和 `followup_note_b` 且严格排除不可引用标题头）以及**未提及问题样例**（自动标记 `status: "insufficient_evidence"`）。

---

## 2. 安装与快速开始

### CPU / 离线环境（单元测试、权重校验、离线评测）
运行测试套件和离线评测脚本**无需 GPU 或 `GS1-9B` 权重**。安装后提供 `attribution` Python 包（`import attribution`）与 `gs1-attr` 命令行工具：

```bash
pip install -e ".[dev]"
python scripts/export_weights.py   # 校验随仓导出的探针清单（SHA256）
pytest -q                          # 运行 15 项离线单测与集成测试
```

### GPU / GS1-9B 实机推理与自动监督生成
如需在 GPU 上运行 `GS1-9B` 实机推理或生成自动监督，安装实测依赖版本与上游 `GS1`，并按 [上游 GS1 说明](https://github.com/bigai-nlco/GS1) 准备本地 `GS1-9B` 权重：

```bash
pip install -e ".[gs1]"
pip install git+https://github.com/bigai-nlco/GS1.git@5fd6036
export ATTR_MODEL_DIR=/path/to/GS1-9B
```

### 命令行与 Python API

```bash
# 查看全部公开方法及监督类型（training-free / auto / human-adapted）
gs1-attr --list-methods

# 默认连续原文归因（自动联合探针 + Single64，零人工标注）
gs1-attr examples/sample_requests.jsonl --method joint_single

# 分散多段决策归因（同一自动联合探针 + Multi3，零人工标注）
gs1-attr examples/sample_requests.jsonl --method joint_multi

# 单元排序：Rich Attention（自动 LOO）或免训等权基线（零标注）
gs1-attr examples/sample_requests.jsonl --method rich_attention --decoder unit
gs1-attr examples/sample_requests.jsonl --method equal_weight_ca --decoder unit

# 显式启用人工引文适配（面向产品级完整引文）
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

## 3. 如何选择方法？（监督来源与泛化潜力）

> **关于预设名与解码器**：`joint_single` 与 `joint_multi` 共用**同一套 512 维自动探针权重（`JL-B`）**，区别仅在默认解码器（`single` vs `multi3`）。任意方法都可通过 `--decoder {unit,single,single_scope,multi3,dual_free,source_split}` 显式切换解码粒度。

| 使用需求 | 推荐公开方法 | 监督方式 | 含人工证据？ | 泛化潜力与适用边界 |
|---|---|---|---|---|
| **零训练快速基线**（单元排序） | `equal_weight_ca` | **免训**（768 维富注意力等权相加） | 否 | 接入成本最低、零训练前向（当前已验证单元排序） |
| **上游同骨干基线**（广域排序强） | `jevidence` | 自动单元 LOO（`two_block`，256 维） | 否 | 可在任意全注意力模型上自动重训 |
| **低教师成本**的单元/窗口归因 | `rich_attention` | 自动单元 LOO（`C_A768`，768 维） | 否 | 仅需 LOO 前向，单元 Top-1 与窗口提取均强劲 |
| **默认连续可读片段** | `joint_single` | 自动联合教师（`JL-B`，512 维）+ Single64 | 否 | 统一探针，已在 640 篇留出新文档（8 任务）核验 |
| **最强因果决策归因**（分散多段） | `joint_multi` | 自动联合教师（`JL-B`，512 维）+ Multi3 | 否 | 两批独立留出文档上的综合行为 `J` 均居首 |
| **产品级完整人工引文覆盖** | `human_adaptation` | 自动 `JL-B` + 人工证据辅助权重 | **是（显式开启）** | 同域字符 F1 与完整覆盖提升明显，域外泛化相对受限 |

- **纯自动路径物理隔离**：人工适配权重仅存于 `weights/optional_human/hum_512.json`；删除该目录后，全部自动与免训路线均 100% 可运行（已有自动化测试保障）。
- 历史参考配置 `both_g_ref` 仍随仓保留以便复现早期 Multi3 报告，但在新文档上已被 `joint_multi`（`JL-B + Multi3`）全面超越。
- 完整的监督分层与跨骨干泛化说明见 [`docs/supervision_and_generalization.md`](docs/supervision_and_generalization.md)。

---

## 4. 指标速查与核心实验结果

### 指标含义速查
- **Unit Pearson ↑**：每题探针单元分数与真实逐单元删除（LOO）概率降幅 `dp_j = p_full[pred] - p_del_j[pred]` 的相关系数，衡量**因果忠实度**。
- **Unit Q ↑**：归一化首位删除质量 `dp[argmax(score)] / max(dp)`，衡量排第一的单元是否真正是最大因果支点。
- **Hit@1 / Recall@5 / AUROC ↑**：在 `jevidence_eval`（3,279 题）上与人工标注证据单元的重合度（人工标签**仅用于评测**）。
- **N ↑（必要性 / 删除降幅）**：**删除**所选原文片段后，预测选项 log-odds 边际的下降量（`m_full - m_delete`）；越大说明删掉的内容越关键。
- **D ↓（充分性损失 / 保留降幅）**：**仅保留**所选原文片段时的边际损失（`m_full - m_retain`）；越小说明仅凭选中片段就能保住原决策。
- **J ↑（综合行为归因分）**：归一化综合得分 `J = 10 · (N - D) / c`，同时奖励高必要性（N）与高充分性（低 D）。
- **字符 F1 / 完整组覆盖 ↑**：与人工引文的字符级 F1，以及完整人工证据组内每段召回均 ≥ 50% 的题目比例。

### 表一　同骨干单元级归因（`GS1-9B`）

在 `loo_test`（349 道共同有效题）与 `jevidence_eval`（3,279 题，人工证据不参与训练与选型）上评测：

| 方法 | 监督方式 | Unit Pearson ↑ | Unit Q ↑ | Hit@1 ↑ | Recall@5 ↑ | AUROC ↑ |
|---|---|---:|---:|---:|---:|---:|
| **`equal_weight_ca`** *（免训初始化）* | **零训练（等权）** | 0.5502 | 0.7701 | 87.28% | **84.50%** | **92.41%** |
| `jevidence`（`J3`，256 维） | 自动 LOO（2k 题） | 0.5028 | 0.7151 | 82.92% | 83.13% | 90.40% |
| `c512_ablation`（512 维） | 自动 LOO（2k 题） | 0.5610 | 0.7665 | 86.52% | 77.41% | 83.29% |
| `rich_attention`（`C_A768`，768 维） | 自动 LOO（2k 题） | 0.5883 | 0.7974 | 88.35% | 81.28% | 86.61% |
| `joint_*`（`JL-B`，512 维） | 自动联合教师（2k 题） | **0.6321** | **0.8441** | **89.08%** | 81.03% | 85.89% |

**读懂表一的两个关键说明**：
1. **既然免训 `equal_weight_ca` 的 AUROC（`92.41%`）最高，为什么还要训练？** 正因为 GS1 的分段双向注意力与决策强化学习在训练期就已经把 `<question>`、`<option>`、`<|decide|>` 对 `<state>` 的注意力路由训练成了证据检索通道，所以即使零拟合、等权聚合这 768 维角色注意力，也能在零成本下取得极强的广域单元排序。但训练大幅提升了**因果决策忠实度**（Unit Pearson `0.5502 → 0.6321`、Unit Q `0.7701 → 0.8441`、Hit@1 `87.28% → 89.08%`）。训练轨迹分析（[`docs/analysis/equal_weight_and_steps.md`](docs/analysis/equal_weight_and_steps.md)）表明，继续优化 LOO 删除目标会把分数锐化到最核心的决策支点上、弱化次要支撑单元；此外免训等权目前只验证了单元排序，尚未验证窗口级行为提取。
2. **受控「特征 × 监督」消融（996 道共同题）**：由于表一中 `JL-B` 使用了 2,000 道多域自动输入池（1k LOO + 500 合同 + 500 医学）而 `J3`/`C_A768` 使用了 2,000 道 LOO 输入，我们在**完全相同的 996 道训练题 / 100 道开发题、同预测候选与同教师响应**上重训了全部 `2 × 3` 格（详表见 [`docs/analysis/controlled_ablation.md`](docs/analysis/controlled_ablation.md)）。结果表明：在全部 3 种特征上，`LOO → 联合监督` 使**四项指标全部显著提升**（`Pearson +0.0185～+0.0755`、`Hit@1 +1.08～+3.43pp`、`Recall@5 +1.94～+5.57pp`、`AUROC +1.31～+4.79pp`，95% 区间全不含 0）；共同 996 题上 `联合监督 + C_A768` 取得最高 Pearson（`0.5953`）与 Hit@1（`88.33%`），`联合监督 + two_block` 取得最高 AUROC（`92.93%`）。

### 表二　受控「打分 × 解码」原文片段归因（预算 ≤ 64 Token）

冻结探针在两批独立留出新文档上同口径评测（**留出批 A / `fresh 320`** 与 **独立复测批 B / `replica 320`**，各含 8 个决策/QA/NLI 任务 × 40 篇去重新文档，任务等权宏平均）：

| 探针 + 解码器 | 批 A · J ↑ | 批 A · N ↑ | 批 A · D ↓ | 批 B · J ↑ | 批 B · N ↑ | 批 B · D ↓ |
|---|---:|---:|---:|---:|---:|---:|
| `jevidence` + Single64 | 1.446 | 1.358 | 0.969 | 2.941 | 1.471 | 0.910 |
| `jevidence` + Multi3 | 4.561 | 1.589 | 0.811 | 6.186 | 1.829 | 0.890 |
| `rich_attention` + Single64 | **5.785** | 1.634 | 0.567 | 6.622 | 1.674 | 0.539 |
| `rich_attention` + Multi3 | 10.042 | 1.953 | 0.362 | 13.042 | 2.239 | 0.239 |
| `joint_single`（`JL-B` + Single64） | 5.205 | 1.575 | 0.549 | **6.754** | 1.657 | 0.542 |
| **`joint_multi`（`JL-B` + Multi3）** | **11.975** | **2.050** | **0.139** | **13.157** | **2.205** | **0.191** |
| 同预算对照：随机窗（Random） | -11.457 | 0.563 | 1.868 | -12.289 | 0.581 | 1.966 |
| 同预算对照：首窗 / 尾窗 | -8.758 / -7.979 | 0.692 / 0.786 | 1.657 / 1.630 | -12.468 / -6.888 | 0.535 / 0.968 | 1.949 / 1.698 |

- **解码收益独立于打分器**：固定任意探针，`Multi3 − Single64` 在批 A 提升 `+3.12～+6.77 ΔJ`，在批 B 提升 `+3.24～+6.42 ΔJ`（95% 区间全部不含 0）。历史 `Both_G` 参照行见 [`docs/analysis/controlled_ablation.md`](docs/analysis/controlled_ablation.md)（两批上 `JL-B + Multi3` 均优于 `Both_G + Multi3`）。
- **因果归因与人类引文的取舍**：在 2,116 道决策正确且含人工引文的题目上，从 Single64 换为 Multi3 大幅提升行为 `J`（`+6.624`），但连续字符 F1 从 `55.85%` 降至 `53.54%`，完整组覆盖从 `33.23%` 降至 `21.38%`。

### 表三　可选人工适配（`human_adaptation`，显式启用）

在合同（ContractNLI）与医学（Evidence Inference）原版测试正例共 `2,341` 题上单独评测（`HUM` 使用合同、医学与 MultiRC 人工证据训练）：

| 方法 | 字符 F1 ↑ | 完整组覆盖 ↑ |
|---|---:|---:|
| `joint_single`（`JL-B`，纯自动） | 52.9% | 28.6% |
| **`human_adaptation`（`JL+HUM@1.0`，人工适配）** | **56.6%** | **33.4%** |

---

## 5. 在自定义数据上重建自动探针（完整 4 步流水线）

以下全部步骤**无需任何人工证据标注**（联合模式参数与评测脚本见 [`docs/reproduction.md`](docs/reproduction.md)）：

```bash
# 1. 校验格式并对训练/测试集做文档级去重（CPU）
python scripts/prepare_data.py --input train.jsonl --dedup-against test.jsonl --output train_clean.jsonl

# 2. 用冻结 GS1-9B 生成自动 LOO（或 --mode joint）监督标签并记录前向成本（GPU）
python scripts/generate_supervision.py --input train_clean.jsonl --mode loo \
  --output outputs/train_loo.jsonl --cost-out outputs/cost.json --cache-db cache/forwards.sqlite

# 3. 提取注意力特征并与自动监督配对打包为 .npz（GPU，每篇 1 次前向）
python scripts/extract_features.py --input train_clean.jsonl --supervision outputs/train_loo.jsonl \
  --mode loo --feature-mode rich_ca768 --two-block-k 8 --output cache/train_loo.npz
python scripts/extract_features.py --input dev.jsonl --supervision outputs/dev_loo.jsonl \
  --mode loo --feature-mode rich_ca768 --two-block-k 8 --output cache/dev_loo.npz

# 4. 按自动开发集 Q 选步拟合线性探针，导出自包含 JSON 权重清单（CPU）
python scripts/train_probe.py --mode loo --train cache/train_loo.npz --dev cache/dev_loo.npz \
  --feature-mode rich_ca768 --two-block-k 8 --name my_rich_probe --output outputs/my_rich_probe.json
```

---

## 6. 文档索引、研究附录与许可

- [`docs/methods.md`](docs/methods.md) — 注意力富集、自动联合监督与 DP 解码技术细节
- [`docs/supervision_and_generalization.md`](docs/supervision_and_generalization.md) — 免训 / 自动 / 人工监督分层与跨骨干泛化边界
- [`docs/reproduction.md`](docs/reproduction.md) — 完整复现与自定义训练命令
- [`docs/data_and_licensing.md`](docs/data_and_licensing.md) — 外部数据来源、许可说明与去重规则（不随仓分发原始正文）
- [`docs/analysis/controlled_ablation.md`](docs/analysis/controlled_ablation.md) — 受控消融完整数据（特征 × 监督 与 打分 × 解码）
- [`docs/analysis/equal_weight_and_steps.md`](docs/analysis/equal_weight_and_steps.md) — 免训等权为何有效，以及 LOO 训练步数与广域 AUROC 的目标错位分析
- [`docs/analysis/negative_results_and_limits.md`](docs/analysis/negative_results_and_limits.md) — 位置偏差诊断（DecisionPivot）、跨批反转与直接排序失败的经验教训

本仓库自有代码与轻量线性探针清单按 [Apache-2.0 许可](LICENSE) 发布；上游软件许可与外部数据条款见 [`THIRD_PARTY.md`](THIRD_PARTY.md)。
