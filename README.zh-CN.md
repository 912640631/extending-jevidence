# Extending Jevidence：从单元级决策归因到原文片段证据提取

[English README](README.md)

[GS1-9B](https://github.com/bigai-nlco/GS1) 是一种单次前向的结构化决策模型：给定 `(state, question, options)`，无需生成思维链，一次前向即可输出校准后的选项概率。本项目基于 [Jevidence](https://github.com/andrewncheng/jevidence)（`MIT`，`3f06928`）与 [GS1](https://github.com/bigai-nlco/GS1)（`Apache-2.0`，`5fd6036`），在冻结 `GS1-9B` 上训练轻量线性探针，同时实现**单元排序**与**原文片段提取定位**，并清晰区分**免训 / 纯自动路线**与**可选人工适配路线**。

```text
输入 (state, question, options)
   └─► 冻结 GS1-9B（1 次前向）─► 全注意力特征 ─► 轻量线性探针
                                                    ├── unit    （预定义单元排序）
                                                    ├── single  （连续原文片段，≤ 64 token）
                                                    └── multi3  （≤ 3 段分散片段，≤ 64 token）
```

**核心扩展与主线**：
1. **更强的决策归因**：顺着 GS1 角色注意力结构构造富注意力（`<question>`、`<option_i>`、候选差、`<|decide|>`）——**免训即超越训练后的上游 `J3`**（Pearson `0.5502` / AUROC `92.41%`）——并将单元 LOO 扩展为自动删除/保留联合监督（996 题受控消融四项指标全面显著提升）。
2. **扩展到原文片段提取定位**：从预切分单元排序推进到无需预分句的 token 打分与固定预算选段（`Single64` / `Multi3`），精确映射回原始 `state` 字符区间；在 640 篇留出新文档（8 任务）上，`Multi3` 对所有冻结探针均带来独立行为增益（`+3.1～+6.8 ΔJ`）。
3. **清晰分离自动泛化与人工适配**：上述免训与纯自动路线均零人工证据标注，跨任务泛化与重训门槛低；面向完整引文覆盖的人工适配（`human_adaptation`）物理隔离、按需显式开启。
4. **跨模型方法泛化与原生定位头对照**：在 `GS1-9B` 之外的 3 个异构决策模型（Gemma 4 12B `karpo-decision-12B`、纯因果 `StartLux-Decision-v1-9B`、4B 非因果 `pplx-decider-flash-v1.3`）上复现同一套 1 次前向、零人工标注流程，`Multi3 > Single64` 在 **18/18** 组对照中全面显著成立，`JL > J3` 在 **6/6** 模型-批次全正；在 `pplx-decider-flash-v1.3` 上，单前向 `JL + Multi3` 在行为 `J` 与人工引文 F1 上均大幅超越自带双前向有监督的 `locate-span` 头。

---

## 1. 同一样例的三种输出粒度（GS1-9B 实机核验）

输入为普通 JSONL，仅需 `state`、`question`、`options`（`units`、`allowed`、`option_keys` 可选，普通原文选段无需预分句）。以 [`examples/sample_requests.jsonl`](examples/sample_requests.jsonl) 中的条款样例为例（问题：*"Can a Standard tier account retain terminated archives for 90 days under a legal hold?"* → GS1-9B 预测 **`No, Standard accounts are limited to 30 days and ineligible for legal hold.`**, `p = 1.0000`）：

| 输出粒度 | 推荐方法 | 同一前向输出 |
|---|---|---|
| **单元排序** | `equal_weight_ca` *（免训）* 或 `rich_attention` | **#1** `Section 4. Enterprise accounts may purchase an optional 90-day legal hold add-on; however, standard tier accounts are ineligible for legal hold extensions.`<br>**#2** `Section 3. Upon account termination, customer archives remain downloadable for 30 calendar days before permanent erasure.` |
| **连续片段** | `joint_single`（`JL-B` + Single64） | 1 段 64-token 连续原文（`[292:613]`），覆盖 Section 3 与 Section 4。 |
| **分散多段** | `joint_multi`（`JL-B` + Multi3） | 3 段不重叠原文合计 64 token（`[70:166]`、`[292:415]`、`[482:571]`），分别定位 Standard 条款、30 天删除期限与无权购买 legal hold。 |

完整逐字符输出（含多来源 `allowed` 区域隔离与未提及问题标记 `status: "insufficient_evidence"`）见 [`examples/expected_outputs.json`](examples/expected_outputs.json)。

---

## 2. 安装与快速开始

安装后提供 `import attribution` 与 `gs1-attr` 命令行。离线测试与权重校验可在 **CPU 无模型环境**运行；实机推理需 GPU 与本地 `GS1-9B` 权重（见 [上游 GS1](https://github.com/bigai-nlco/GS1)）。

```bash
# 离线 / CPU（测试、权重校验、离线评测）
pip install -e ".[dev]"
python scripts/export_weights.py && pytest -q

# GPU 实机推理（安装实测依赖版本 + 上游 GS1）
pip install -e ".[gs1]"
pip install git+https://github.com/bigai-nlco/GS1.git@5fd6036
export ATTR_MODEL_DIR=/path/to/GS1-9B
```

```bash
gs1-attr --list-methods                                                          # 查看全部方法与监督标签
gs1-attr examples/sample_requests.jsonl --method joint_single                    # 默认连续原文归因（纯自动）
gs1-attr examples/sample_requests.jsonl --method joint_multi                     # 推荐分散多段归因（纯自动）
gs1-attr examples/sample_requests.jsonl --method equal_weight_ca --decoder unit  # 免训单元排序基线
```

```python
from attribution import AttributionEngine

engine = AttributionEngine(model_dir="/path/to/GS1-9B", device="cuda:0")
res = engine.extract(record, method="joint_multi", budget=64)
print(res.predicted_option, res.status, [(s.source, s.span, s.text) for s in res.segments])
```

---

## 3. 方法选型、GS1 动机与泛化潜力

**为什么构造富注意力？** GS1-9B 原生将输入编译为显式的 `<state>`、`<question>`、`<option>`、`<|decide|>` 分段双向结构，全网仅 **8 层稀疏全注意力**（`3, 7, 11, 15, 19, 23, 27, 31`）作为跨角色全局读取通道，并由顶部 `CrossAttentionDecisionHead` 做候选对比决策。直接从这 8 层读取 `[question, candidate_i, candidate_diff_i, decision]`（`C512`）相当于跨深度镜像 GS1 自身证据路由，再拼上游 `two_block(K=8)` 得 `C_A768`（768 维）。该角色对齐思路也可迁移到其他带全注意力与显式候选区间的多选模型（详述见 [`docs/methods.md`](docs/methods.md)）。

| 使用目标 | 公开方法 | 监督方式 | 含人工证据？ | 泛化潜力说明 |
|---|---|---|---|---|
| **零训练快速基线**（单元） | `equal_weight_ca` | **免训**（768 维等权和） | 否 | 零训练开销、迁移门槛最低（当前验证单元级） |
| **上游基线**（单元广域排序） | `jevidence`（`J3`） | 自动单元 LOO（256 维） | 否 | 可在新模型自动重训；广域 AUROC 强 |
| **低成本自动路线**（单元/窗口） | `rich_attention`（`C_A768`） | 自动单元 LOO（768 维） | 否 | 仅需 LOO 教师，Top-1 与窗口提取均强 |
| **默认连续可读片段** | `joint_single` | 自动联合（`JL-B`，512 维）+ Single64 | 否 | 统一探针，经 640 篇留出新文档核验 |
| **最强因果决策归因** | `joint_multi` | 自动联合（`JL-B`，512 维）+ Multi3 | 否 | 两批独立留出文档综合行为 `J` 均最高 |
| **产品级完整人工引文** | `human_adaptation` | 自动 `JL-B` + 人工权重（`HUM`） | **是（显式开启）** | 同域引文覆盖提升明显，域外需谨慎 |

*`joint_single` 与 `joint_multi` 共用同一套 `JL-B` 权重，仅默认解码器不同（可用 `--decoder` 任意组合）。人工权重严格隔离于 `weights/optional_human/`，删除后全部自动路线仍可正常运行。详见 [`docs/supervision_and_generalization.md`](docs/supervision_and_generalization.md)。*

---

## 4. 核心实验结果

<details>
<summary><b>指标速查</b>（Unit Pearson、Unit Q、N、D、J、Hit@1 / Recall@5 / AUROC、字符 F1 / 完整覆盖）</summary>

- **Unit Pearson ↑ / Unit Q ↑**：探针单元分数与真实逐单元 LOO 概率降幅 `dp_j = p_full[pred] - p_del_j[pred]` 的相关系数，及归一化首位删除质量 `dp[argmax(score)] / max(dp)`。
- **Hit@1 / Recall@5 / AUROC ↑**：在 `jevidence_eval`（3,279 题）上与人工标注证据单元的重合度（**仅作评测**）。
- **N ↑（必要性）**：**删除**所选片段后预测选项 log-odds 边际降幅（`m_full - m_delete`）。
- **D ↓（充分性损失）**：**仅保留**所选片段时的边际损失（`m_full - m_retain`）。
- **J ↑（综合行为分）**：归一化综合得分 `10 · (N - D) / c`（越高代表越必要且越充分）。
- **字符 F1 / 完整组覆盖 ↑**：与人工引文的字符级 F1，以及完整证据组内每段召回均 ≥ 50% 的比例。

</details>

### 表一　单元级归因（`GS1-9B`，`loo_test` 349 题 & `jevidence_eval` 3,279 题）

| 方法 | 监督方式 | Unit Pearson ↑ | Unit Q ↑ | Hit@1 ↑ | Recall@5 ↑ | AUROC ↑ |
|---|---|---:|---:|---:|---:|---:|
| **`equal_weight_ca`** *（免训）* | **零训练（等权）** | 0.5502 | 0.7701 | 87.28% | **84.50%** | **92.41%** |
| `jevidence`（`J3`，256 维） | 自动 LOO（2k） | 0.5028 | 0.7151 | 82.92% | 83.13% | 90.40% |
| `c512_ablation`（512 维） | 自动 LOO（2k） | 0.5610 | 0.7665 | 86.52% | 77.41% | 83.29% |
| `rich_attention`（`C_A768`，768 维） | 自动 LOO（2k） | 0.5883 | 0.7974 | 88.35% | 81.28% | 86.61% |
| `joint_*`（`JL-B`，512 维） | 自动联合教师（2k） | **0.6321** | **0.8441** | **89.08%** | 81.03% | 85.89% |

**结论**：免训 `equal_weight_ca` 已全面超过训练后的 `J3`；自动联合训练将因果忠实度（Pearson `0.6321`、Q `0.8441`）与 Top-1（`89.08%`）推至最高。

<details>
<summary><b>展开查看：免训 AUROC 更高为何还要训练？+ 996 题受控消融详情</b></summary>

1. **广域排序 vs 因果支点**：GS1 原生角色注意力赋予免训 `equal_weight_ca` 很强的广域 AUROC（`92.41%`），而 LOO/联合训练把分数锐化到核心决策支点上（Pearson 由 `0.5502 → 0.6321`），代价是次要证据召回略降；且在 `GS1-9B` 上免训目前只验证了单元级，未验证窗口行为提取。
2. **严格「特征 × 监督」受控消融（固定同一 996 训练题 / 100 开发题、同候选与同教师）**：表一中 `JL-B` 用了 2k 多域自动池而 `J3`/`C_A768` 用了 2k LOO 池；在严格对齐的 996 题上，`LOO → 联合监督` 使全部 3 种特征的**四项指标全部显著为正**（`Pearson +0.0185～+0.0755`、`Hit@1 +1.08～+3.43pp`、`Recall@5 +1.94～+5.57pp`、`AUROC +1.31～+4.79pp`，95% 区间不含 0），其中 `联合 + C_A768` Pearson 最高（`0.5953`），`联合 + two_block` AUROC 最高（`92.93%`）。完整 2×3 表见 [`docs/analysis/controlled_ablation.md`](docs/analysis/controlled_ablation.md)。
3. **跨骨干稳健性**：免训等权的高表现目前在三款 Qwen3.5 底座上稳健复现（`87.3%–89.2%` Hit@1），但在 Gemma 4 底座 `karpo-decision-12B` 上明显衰减至 `66.5%`；经过 1k 零人工自动拟合后可立即追平至 `88.6%` Hit@1 并将 Multi3 `J` 从 `7.07` 抬升至 `11.16`（详见表四）。

</details>

### 表二　受控「打分 × 解码」片段归因（预算 ≤ 64，8 个留出任务）

两批独立 320 篇留出文档（**批 A / `fresh 320`** 与 **批 B / `replica 320`**）上的任务等权宏平均 `J ↑`：

| 探针 | Single64（批 A / B） | Multi3（批 A / B） | Multi3 净增益 ΔJ（批 A / B） |
|---|---:|---:|---:|
| `jevidence`（`J3`） | 1.446 / 2.941 | 4.561 / 6.186 | +3.115 / +3.245 |
| `rich_attention`（`C_A768`） | **5.785** / 6.622 | 10.042 / 13.042 | +4.257 / +6.420 |
| **`joint_*`（`JL-B`）** | 5.205 / **6.754** | **11.975 / 13.157** | **+6.770 / +6.402** |
| 同预算对照：Random / Head / Tail | -11.457 / -8.758 / -7.979 *（A）* | -12.289 / -12.468 / -6.888 *（B）* | — |

**结论**：`Multi3` 在两批留出文档上对任意冻结探针均带来显著正收益（95% 区间全不含 0），且 `JL-B + Multi3` 综合表现最优（优于历史参照 `Both_G`）。

<details>
<summary><b>展开查看：完整 N / D 明细、历史 Both_G 参照及人工引文取舍</b></summary>

| 探针 + 解码器 | 批 A（J / N / D） | 批 B（J / N / D） |
|---|---:|---:|
| `jevidence` + Single64 | 1.446 / 1.358 / 0.969 | 2.941 / 1.471 / 0.910 |
| `jevidence` + Multi3 | 4.561 / 1.589 / 0.811 | 6.186 / 1.829 / 0.890 |
| `rich_attention` + Single64 | 5.785 / 1.634 / 0.567 | 6.622 / 1.674 / 0.539 |
| `rich_attention` + Multi3 | 10.042 / 1.953 / 0.362 | 13.042 / 2.239 / 0.239 |
| `joint_single`（`JL-B`） | 5.205 / 1.575 / 0.549 | 6.754 / 1.657 / 0.542 |
| `joint_multi`（`JL-B`） | **11.975 / 2.050 / 0.139** | **13.157 / 2.205 / 0.191** |
| `both_g_ref` + Single64 / Multi3 | 4.606 / 10.433 *（J）* | 5.751 / 12.693 *（J）* |

在 2,116 道决策正确且含人工引文题上，`Multi3` 显著抬高行为 `J`（`+6.624`），但连续字符 F1（`55.85% → 53.54%`）与完整组覆盖（`33.23% → 21.38%`）下降；需要完整引文时可显式启用下表的人工适配。

</details>

### 表三　可选人工适配（`human_adaptation`，显式启用）

合同（ContractNLI）与医学（Evidence Inference）原版测试正例（`n = 2,341`；`HUM` 使用合同、医学、MultiRC 人工证据训练）：

| 方法 | 字符 F1 ↑ | 完整组覆盖 ↑ |
|---|---:|---:|
| `joint_single`（`JL-B`，纯自动） | 52.9% | 28.6% |
| **`human_adaptation`（`JL+HUM@1.0`，人工适配）** | **56.6%** | **33.4%** |

### 表四　跨模型方法泛化验证（3 个异构决策模型，1k 受控自动池）

为验证**方法跨骨干泛化**（零人工标注 + `c_scale` 尺度校准独立重训，不做跨模型权重直迁），在 `GS1-9B` 之外的三个异构决策模型上跑通完整流程（冻结参考适配器见 [`examples/cross_backbone_adapters/`](examples/cross_backbone_adapters/)；跨模型探针权重不随仓库分发）：

| 模型（底座与注意力掩码） | 免训 `eq_ca` Hit@1 | 单元 `C_A768 - J3`（ΔPearson / ΔHit@1） | `fresh_320` `J`：`J3` / `C_A768` / `JL`（M3） | `replica_320` `J`：`J3` / `C_A768` / `JL`（M3） | `Multi3 − Single64`（`JL` ΔJ，批 A / B） |
|---|---:|---|---|---|---|
| **`karpo-decision-12B`** *（Gemma 4 12B，40 sliding + 8 full 双向）* | **66.5%** *（JL 88.6%）* | **+0.0113** / **+3.05pp** | 8.35 / 8.46 / **11.00** *（11.16\*）* | 8.43 / 10.06 / **12.03** *（13.12\*）* | **+3.78** / **+4.42** |
| **`StartLux-Decision-v1-9B`** *（Qwen3.5 9B，纯因果）* | **88.7%** *（JL 89.4%）* | **+0.1315** / **+8.11pp** | 4.36 / 7.20 / **7.00** *（7.51\*）* | 5.31 / 7.59 / **8.67** *（7.96\*）* | **+3.32** / **+4.11** |
| **`pplx-decider-flash-v1.3`** *（Qwen3.5 4B，全局非因果）* | **89.2%** *（JL 90.7%）* | -0.0081 / +0.40pp | 5.33 / 7.29 / **7.89** *（8.52\*）* | 5.93 / 8.95 / **10.21** *（10.44\*）* | **+3.21** / **+4.67** |

*\*括号内为 `C_A768 + JL`（Multi3）。因各模型温度与 `c_scale` 不同，严格只在同模型内部比较相对增益，不横比跨模型绝对 `J` 值。*

**结论**：`Multi3` 相对 `Single64` 在 **18/18** 组对照（3 模型 × 2 批次 × 3 探针）全部显著为正（95% CI 均不含 0）；`JL` 相对 `J3` 在 **6/6** 模型-批次全面领先（`+2.56～+4.28 ΔJ`）。完整单元指标、`C512` 分块诊断与配对区间见 [`docs/analysis/cross_backbone_generalization.md`](docs/analysis/cross_backbone_generalization.md)。

**骨干家族差异（Qwen3.5 vs. Gemma 4）与为什么需要自动训练**：在三款不同规模、掩码与读出头的 Qwen3.5（`24 linear + 8 full`）底座上（`GS1-9B`、`StartLux-9B`、`pplx-4B`），免训等权富注意力 `equal_weight_ca` 均开箱即达 `87.3%–89.2%` Hit@1（`92.4%–94.4%` AUROC）；而在 Gemma 4（`40 sliding + 8 full`）底座的 `karpo-decision-12B` 上，免训 `equal_weight_ca` 降至 `66.5%`（虽仍较免训 `two_block` 的 `46.5%` 提升 `+20.1pp`）。这并不意味着 Gemma 4 缺乏归因信号——经 1k 零人工自动拟合后，`karpo-12B` 迅速追平至 `86.3%`（`C_A768`）/ `88.6%`（`JL`）Hit@1，且 `fresh_320` Multi3 行为 `J` 由免训的 `7.07` 跃升至 `11.00–11.16`。分块诊断表明，相较于 Qwen3.5 稀疏全局层的相对同质检索，`karpo-12B` 的全局注意力头与角色块之间存在更强的功能分化与符号抵消（因 Gemma 4 家族仅测单一模型，此处作为已测混合架构与训练范式组合下的观测差异，不做单变量归因）。这也给出清晰的工程选型原则：**Qwen3.5 底座可用免训 `equal_weight_ca` 零成本冷启动，而迁移到异构骨干家族时，轻量自动拟合（LOO / JL）是释放并提纯归因信号的必要步骤。**

### 表五　`pplx-decider-flash-v1.3` 原生有监督 `locate-span` 系统级范式对照

在 `pplx-decider-flash-v1.3` 同批预测正确样本上，将单前向零人工探针（`B = 64`）与模型自带的双前向有监督 `locate-span` 专用头（LoRA + SpanHead，较优模板自然长度）并列对照：

| 方法 | 前向次数 | 人工标注需求 | 均值 tokens | `fresh_320` / `replica_320` `J ↑` | ContractNLI `char F1 / FullCov ↑` | Evidence Inference `char F1 / FullCov ↑` |
|---|---:|---|---:|---:|---:|---:|
| 原生 `locate-span`（较优模板） | 2 | 有监督专用头 | 7–11 | -15.89 / -15.62 | 18.8% / 11.4% | 20.5% / 18.7% |
| `JL + Single64` *（本项目）* | 1 | **零人工标注** | 59–64 | +4.89 / +6.32 | 57.1% / 34.8% | **50.0%** / 62.9% |
| **`JL + Multi3` *（本项目）*** | **1** | **零人工标注** | 59–64 | **+8.88 / +11.64** | **57.5% / 41.5%** | 49.3% / **67.0%** |
| **`C_A768+JL + Multi3` *（本项目）*** | **1** | **零人工标注** | 59–64 | **+9.31 / +11.56** | 56.6% / 38.4% | 49.7% / **67.7%** |

### 表六　下游领域微调与 FP8 量化中文长文泛化（`Elephant1`）

为验证方法在真实业务微调模型上的落地泛化，我们在 **`Elephant1`**（领域微调 Qwen3.5-9B，`block_bidirectional` + 7 分类 `slot_lm`，**TorchAO FP8 W8A8**）上执行同一套 1 次前向、零人工标注流程，按业务二元异常口径（`pred != "正常"`，`c_scale_abnormal = 3.8125`）评测。探针**仅在自然长文池（370 训练 / 92 开发）上拟合**，同时评测冻结自然长文（Track A）与源样本严格互斥的“正常+非正常”拼接长文（Track B，携带精确真值区间）；私有业务原文与业务探针权重不对外分发：

| 评测轨道 | 方法（默认 `B = 64`） | `J ↑` | `flip_to_normal ↑` | `keep_abnormal ↑` | `Char F1 / FullCov ↑` |
|---|---|---:|---:|---:|---:|
| **Track A：自然长文**（`n = 206`） | `random` / `eq_ca`（M3） | -1.10 / -0.04 | 6.3% / 20.4% | 49.0% / 79.6% | — |
| **Track A：自然长文**（`n = 206`） | `J3` / `C_A768` / `JL`（M3） | 0.53 / 0.72 / 0.74 | 26.7% / 32.0% / 30.1% | 90.3% / 94.7% / 94.7% | — |
| **Track A：自然长文**（`n = 206`） | **`C_A768+JL + Multi3`**（`B=64` / `B=128`） | **0.89** / **1.10** | **34.0%** / **41.8%** | **94.7%** / **97.6%** | — |
| **Track B-1：单点拼接**（`n = 247`，6 类均衡） | `random` / **`C_A768+JL + Multi3`** | -2.11 / **3.20** *（3.38 S64）* | 15.4% / **99.6%** | 13.8% / **96.8%** *（98.4% S64）* | 0.085 / **0.521（100.0%）** |
| **Track B-2：多点分散拼接**（`n = 120`，2–3 段） | `C_A768+JL + Single` / **`Multi3`** | 1.25 / **3.41** | 38.3% / **98.3%** | 97.5% / **100.0%** | 0.351（0%） / **0.683（84.2%）** |
| **超长滑窗（`> 2048` tok）**（`n = 67`） | **`JL + Multi3`**（`B=64` / `B=128`） | **0.47** / **0.59** | **19.4%** / **22.4%** | **92.5%** / **97.0%** | — |

**结论**：综合表四至表六，**`C_A768 + JL`（`--mode joint --feature-mode rich_ca768 --two-block-k 8`）+ `Multi3`** 是跨骨干与自定义业务域最稳健的纯自动推荐路线（Track A 上 `JL_m3 - eq_ca_m3 = +0.78 [+0.61, +0.95]`，Track B-2 上 `Multi3 - Single = +1.77 [+1.53, +2.01]`）。完整分析见 [`docs/analysis/domain_finetuned_generalization.md`](docs/analysis/domain_finetuned_generalization.md)；本仓库同步收录了通用中文分句器（`attribution.data.zh_units.split_zh_units`）与脱敏版合成定位集构造工具（[`examples/build_synthetic_needle_eval.py`](examples/build_synthetic_needle_eval.py)）。

---

## 5. 自定义训练、文档索引与许可

在自定义 JSONL 上重建纯自动探针（零人工标注）：
`scripts/prepare_data.py` → `scripts/generate_supervision.py` → `scripts/extract_features.py` → `scripts/train_probe.py`（完整命令见 [`docs/reproduction.md`](docs/reproduction.md)）。

- [`docs/methods.md`](docs/methods.md) — GS1 结构动机、富注意力构造、联合监督与 DP 解码细节
- [`docs/supervision_and_generalization.md`](docs/supervision_and_generalization.md) — 监督分层与跨骨干泛化边界
- [`docs/reproduction.md`](docs/reproduction.md) — 端到端复现与自定义训练指引
- [`docs/data_and_licensing.md`](docs/data_and_licensing.md) — 外部数据来源、去重规则与不分发原始正文说明
- [`docs/analysis/controlled_ablation.md`](docs/analysis/controlled_ablation.md) — 完整受控消融数据（特征 × 监督 & 打分 × 解码）
- [`docs/analysis/cross_backbone_generalization.md`](docs/analysis/cross_backbone_generalization.md) — 跨模型方法泛化（表四）、纯因果 `C512` 诊断与原生 `locate-span` 范式对照（表五）
- [`docs/analysis/domain_finetuned_generalization.md`](docs/analysis/domain_finetuned_generalization.md) — `Elephant1`（FP8 W8A8 微调中文审核模型）双轨泛化验证与超长滑窗分析（表六）
- [`examples/cross_backbone_adapters/`](examples/cross_backbone_adapters/) — `karpo-12B`、`StartLux-9B`、`pplx-4B` 的冻结参考适配器实现
- [`docs/analysis/equal_weight_and_steps.md`](docs/analysis/equal_weight_and_steps.md) 与 [`docs/analysis/negative_results_and_limits.md`](docs/analysis/negative_results_and_limits.md) — 训练轨迹、位置偏差与失败分析

代码与轻量探针清单采用 [Apache-2.0 许可](LICENSE)；上游许可与数据条款见 [`THIRD_PARTY.md`](THIRD_PARTY.md)。
