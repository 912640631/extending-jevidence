# DeciSpan：单前向、零人工标注的决策归因与原文证据片段提取

[English README](README.md) · `Apache-2.0` · `Python >= 3.11` · `默认零人工标注`

单前向结构化决策模型给定 `(上下文, 问题/任务, 候选项)` 后无需生成思维链，**单次前向**即可输出校准后的选项概率。本项目在 [Jevidence](https://github.com/andrewncheng/jevidence)（`MIT`，`3f06928`）基础上扩展，并受 [GS1](https://github.com/bigai-nlco/GS1)（`Apache-2.0`，`5fd6036`）结构启发，构建了通用轻量线性探针框架 **DeciSpan**（单个探针仅 6–19 KB）：在同一单次前向内同时实现**单元排序**与**原文字符级证据片段提取**。在技术与结构上，DeciSpan **不依赖 GS1 的模板格式或 XML 标签**——只需冻结底座的全局注意力层与可定位的功能角色区间（`BackboneProtocol`），全部默认路线均**零人工证据标注**，并已在多个异构决策骨干、中文长文及 FP8 量化场景下验证泛化能力。

```text
输入 (上下文, 问题/任务, 候选项)
   └─► 冻结决策底座（1 次前向）─► 角色对齐富注意力（RichAttn，6·LH）
                                      └─► 轻量线性探针（6–19 KB）
                                            ├── unit     （预定义单元排序）
                                            ├── single   （连续原文片段，≤ 64 token）
                                            └── multi3   （≤ 3 段分散片段，≤ 64 token）
```

**核心贡献**：
1. **骨干无关的角色对齐富注意力（`RichAttn`）与自动联合监督（`Auto-Joint`）**：在近决策两块注意力（`TwoBlock`，`2·LH`）基础上引入四块角色对齐全局注意力（`RoleAttn`，`4·LH`：查询区、预测选项区、选项对比差与决策读出位），构成 `6·LH` 维表示（128 头模型为 768 维）。在 Qwen3.5 家族公开基准上，**零训练等权求和（`zero_shot_rich`）即可超越训练后的上游 Jevidence 基线**（GS1-9B 上 Pearson `0.5502` / AUROC `92.41%`）；而将 `RichAttn` 与自动删除/保留联合监督（`Auto-Joint`）结合，则在原文片段归因（GS1-9B 上较免训再提升 `+2.5～+4.3 ΔJ`）、跨架构迁移（Gemma 4）与领域微调 FP8 中文长文（`J: -0.04 → +0.89`）中展现出训练的决定性价值。
2. **无需预分句的原文片段提取**：从预切分单元排序推进到 token 级打分与固定预算精确解码（`Single64` / `Multi3`），确定性映射回原文字符区间；在 640 篇留出新文档（8 任务）上，`Multi3` 对所有冻结打分器（含免训 `zero_shot_rich`）均带来 **`+3.1～+7.5`** 的综合行为归因分 `ΔJ` 净增益。
3. **跨异构骨干泛化并超越原生有监督定位头**：在 `GS1-9B` 之外的 3 个异构决策模型（Gemma 4 12B `karpo-decision-12B`、纯因果 `StartLux-Decision-v1-9B`、4B 非因果 `pplx-decider-flash-v1.3`）上复现同一套 1 次前向、零人工流程，`Multi3 > Single64` 在 **18/18** 组对照全面显著成立，`Auto-Joint > TwoBlock Auto-LOO` 在 **6/6** 模型-批次全正；在 `pplx-decider-flash-v1.3` 上，单前向 `RichAttn + Auto-Joint + Multi3` 在行为分 `J`、Precision、Recall 与字符 F1 上均大幅超越自带双前向有监督 `locate-span` 头。
4. **严格隔离自动归因与人工引文适配**：全部默认/推荐路线严格零人工证据标注；面向完整引文覆盖的人工适配（`human_citation`）物理隔离于 `weights/optional_human/`，仅按需显式开启。

---

## 1. 单次前向，三种输出粒度（GS1-9B 实机核验）

预置的 `GS1-9B` 参考适配器接受普通 JSONL（`state`、`question`、`options`；`units`、`allowed`、`option_keys` 均可选，普通原文选段无需预分句）。以 [`examples/sample_requests.jsonl`](examples/sample_requests.jsonl) 中的条款样例为例（问题：*"Can a Standard tier account retain terminated archives for 90 days under a legal hold?"* → GS1-9B 预测 **`No, Standard accounts are limited to 30 days and ineligible for legal hold.`**, `p = 1.0000`）：

| 输出粒度 | 公开方法 | 同一单次前向输出 |
|---|---|---|
| **单元排序** | `zero_shot_rich` *（免训）* 或 `rich_joint_multi --decoder unit` | **#1** `Section 4. Enterprise accounts may purchase an optional 90-day legal hold add-on; however, standard tier accounts are ineligible for legal hold extensions.`<br>**#2** `Section 3. Upon account termination, customer archives remain downloadable for 30 calendar days before permanent erasure.` |
| **连续片段** | `rich_joint_single` *（默认 `RichAttn + Auto-Joint` + Single64）* | 1 段 64-token 连续原文（`[267:571]`），完整覆盖 Section 3 与 Section 4。 |
| **分散多段** | `rich_joint_multi` *（默认 `RichAttn + Auto-Joint` + Multi3）* | 3 段不重叠原文合计 64 token（`[70:166]`、`[292:415]`、`[485:571]`），分别定位 Standard 条款、30 天删除期限与无权购买 legal hold。 |

完整逐字符输出（含多来源 `allowed` 区域隔离与未提及问题标记 `status: "insufficient_evidence"`）见 [`examples/expected_outputs.json`](examples/expected_outputs.json)。

---

## 2. 安装与快速开始

安装后提供 `import decispan` 与 `decispan` 命令行。离线单测与 SHA256 权重校验可在 **CPU 无模型环境**运行；实机推理需本地决策模型权重（如 `GS1-9B`，见 [上游 GS1](https://github.com/bigai-nlco/GS1)）。

```bash
# 离线 / CPU（测试、权重校验、离线评测）
pip install -e ".[dev]"
python scripts/export_weights.py && pytest -q

# GS1-9B 实机推理（安装实测依赖版本 + 上游 GS1）
pip install -e ".[gs1]"
pip install git+https://github.com/bigai-nlco/GS1.git@5fd6036
export ATTR_MODEL_DIR=/path/to/GS1-9B
```

```bash
decispan --list-methods                                                          # 查看全部公开方法与监督标签
decispan examples/sample_requests.jsonl                                          # 默认：rich_joint_multi（RichAttn + Auto-Joint + Multi3）
decispan examples/sample_requests.jsonl --method rich_joint_single               # 默认连续原文归因（Single64）
decispan examples/sample_requests.jsonl --method zero_shot_rich --decoder unit   # 免训单元排序基线
```

```python
from decispan import AttributionEngine

record = {
    "state": "Section 3. Archives remain downloadable for 30 days. Section 4. Standard accounts are ineligible for legal hold.",
    "question": "Can a Standard account retain archives for 90 days under a legal hold?",
    "options": ["Yes, for 90 days.", "No, limited to 30 days and ineligible for legal hold."],
}
engine = AttributionEngine(model_dir="/path/to/GS1-9B", device="cuda:0")
res = engine.extract(record, method="rich_joint_multi", budget=64)
print(res.predicted_option, res.status, [(s.source, s.span, s.text) for s in res.segments])
```

*（完整可运行脚本见 [`examples/quickstart.py`](examples/quickstart.py)。）*

---

## 3. 方法概览与选型指南

**为什么构造角色对齐富注意力（`RichAttn`）？** 无论底层是 Qwen3.5（`linear + full`）还是 Gemma 4（`sliding + full`），无论掩码是双向、分段双向还是纯因果，也无论读出头是交叉注意力还是线性/词表分类头，决策模型都依赖稀疏全局全注意力层（`L` 层 × `H` 头）将上下文证据路由至功能决策位。尽管 GS1 的 `(state, question, options)` 与 `CrossAttentionDecisionHead` 提供了最初的构造灵感，但本特征提取在结构上**完全独立于 GS1**：任何通过 `BackboneProtocol` 提供 `(上下文, 查询/任务, 候选项, 决策读出位)` token 区间的冻结骨干均可构造：
- **`RoleAttn`（`4·LH` 维；128 头模型为 512 维）**：以预测选项为条件的 `[query_row, candidate_row, candidate_diff, decision_row]`。
- **`TwoBlock`（`2·LH` 维；128 头模型为 256 维）**：上游 Jevidence 近决策两块特征（决策位 + 前 `K` 个 token 均值）。
- **`RichAttn`（`6·LH` 维；128 头模型为 768 维）**：`RoleAttn` 与 `TwoBlock(K=8)` 拼接。

将 `RichAttn` 与自动删除/保留/边界联合监督（`Auto-Joint`）结合，是 `GS1-9B` 开箱默认与跨模型/自定义领域重训的统一主推方案（原理见 [`docs/methods.md`](docs/methods.md)；公开术语与 JSON/权重内部键名对照见 [`docs/reproduction.md`](docs/reproduction.md#terminology-and-artifact-id-mapping)）。

| 使用目标 | 公开方法 | 特征 + 监督 + 解码 | 含人工证据？ | 说明 |
|---|---|---|---|---|
| **默认推荐：最强因果多段归因** | **`rich_joint_multi`** | `RichAttn + Auto-Joint + Multi3` | 否 | 统一默认开箱方案，跨模型与多段因果归因最优 |
| **默认推荐：连续可读片段** | **`rich_joint_single`** | `RichAttn + Auto-Joint + Single64` | 否 | 共用同一 `rich_joint_768` 权重，输出单段连续原文 |
| **零训练快速冷启动** | `zero_shot_rich` | `RichAttn`（Zero-Shot 等权和） | 否 | 零训练开销，在干净 Qwen3.5 基准上开箱即强 |
| **低教师成本自动路线** | `rich_loo` | `RichAttn + Auto-LOO` | 否 | 仅需 LOO 教师，Top-1 与窗口提取均强 |
| **上游基线** | `jevidence_loo` | `TwoBlock + Auto-LOO` | 否 | 上游 Jevidence 复现，广域单元 AUROC 强 |
| **产品级完整人工引文** | `human_citation` | `RoleAttn + Auto-Joint + Human` | **是（显式开启）** | 物理隔离于 `weights/optional_human/`，同域引文覆盖提升明显 |

*消融权重 `decision_joint`（`RoleAttn + Auto-Joint`）与 `decision_loo`（`RoleAttn + Auto-LOO`）同步收录供特征维度对照。删除 `weights/optional_human/` 后全部自动路线仍正常运行。详见 [`docs/supervision_and_generalization.md`](docs/supervision_and_generalization.md)。*

---

## 4. 核心实验结果

**指标速查**：
- **Unit Pearson ↑ / Unit Q ↑**：探针单元分数与真实逐单元 LOO 概率降幅 `dp_j = p_full - p_del_j` 的相关系数，及归一化首位删除质量 `dp[argmax] / max(dp)`。
- **Hit@1 / Recall@5 / AUROC ↑**：在 `jevidence_eval`（3,279 题）上与人工标注证据单元的重合度（**仅作评测**）。
- **N ↑ / D ↓ / J ↑**：**必要性**（删除所选片段后的边际降幅 `m_full - m_delete`）、**充分性损失**（仅保留所选片段的边际损失 `m_full - m_retain`）及归一化综合行为分 **`J = 10 · (N - D) / c`**（越高代表越必要且越充分）。
- **字符 F1 / 完整组覆盖 ↑**：与人工引文的字符级 F1，以及完整证据组内每段召回均 ≥ 50% 的比例。

### 表一　单元级归因（`GS1-9B`，`loo_test` 349 题 & `jevidence_eval` 3,279 题）

| 公开方法 | 特征 + 监督方式 | Unit Pearson ↑ | Unit Q ↑ | Hit@1 ↑ | Recall@5 ↑ | AUROC ↑ |
|---|---|---:|---:|---:|---:|---:|
| **`zero_shot_rich`** *（免训）* | `RichAttn` + **Zero-Shot** | 0.5502 | 0.7701 | 87.28% | **84.50%** | **92.41%** |
| `jevidence_loo` *（上游基线）* | `TwoBlock` + Auto-LOO（2k） | 0.5028 | 0.7151 | 82.92% | 83.13% | 90.40% |
| `decision_loo` *（消融）* | `RoleAttn` + Auto-LOO（2k） | 0.5610 | 0.7665 | 86.52% | 77.41% | 83.29% |
| `rich_loo` | `RichAttn` + Auto-LOO（2k） | 0.5883 | 0.7974 | 88.35% | 81.28% | 86.61% |
| `decision_joint` *（消融）* | `RoleAttn` + Auto-Joint（2k） | **0.6321** | 0.8441 | **89.08%** | 81.03% | 85.89% |
| **`rich_joint_*`** *（默认）* | `RichAttn` + Auto-Joint（2k） | 0.6292 | **0.8463** | 88.50% | 80.24% | 85.32% |

**免训 `zero_shot_rich` 在公开单元榜上已达 92.41% AUROC，为何还要训练探针？**
1. **在 `GS1-9B` 上显著提升因果支点与片段归因质量**：训练将分数锐化到决策支点，使单元 Pearson 从 `0.5502 → 0.63`、`Q` 从 `0.7701 → 0.8463`，并在原文片段归因（表二）上相对免训带来 **`+3.3～+4.3 ΔJ`（Single64）** 与 **`+2.5～+3.9 ΔJ`（Multi3）** 的大幅净增益。
2. **在领域微调、FP8 量化与异构底座上具有不可替代性**：公开英文基准上免训与训练探针表现接近，但在**领域微调 FP8 中文广告识别长文（`Elephant1-Ad`，表六）**的自然长文轨道上，免训 `zero_shot_rich` 退化至 `J = -0.04`（`keep_ad = 79.6%`），而零人工训练后的 `RichAttn + Auto-Joint` 跃升至 **`J = +0.89`**（`keep_ad = 94.7%`），在更大规模 3,622 条自然长文业务验证中进一步达到 **`J = 1.178`**（`flip = 51.3%`，`keep_ad = 97.6%`）；在 **Gemma 4（`karpo-12B`，表四）**上免训同样跌至 `66.5%` Hit@1（`J = 7.07`），经 1k 自动拟合后即恢复至 `88.6%` Hit@1（`J = 11.16`）。

<details>
<summary><b>展开查看：996 题严格受控 2×3「特征 × 监督」消融</b></summary>

在固定同一 996 训练题 / 100 开发题、同候选与同教师的受控消融中，`Auto-LOO → Auto-Joint` 使全部 3 种特征的**四项指标全面显著为正**（`Pearson +0.0185～+0.0755`、`Hit@1 +1.08～+3.43pp`、`Recall@5 +1.94～+5.57pp`、`AUROC +1.31～+4.79pp`，95% CI 均不含 0），且 **`RichAttn + Auto-Joint`** 在全部指标上优于 `RoleAttn + Auto-Joint`（Pearson `0.5953`、`Q 0.8137`、Hit@1 `88.33%`）。完整表见 [`docs/analysis/controlled_ablation.md`](docs/analysis/controlled_ablation.md)。

</details>

### 表二　受控「打分 × 解码」片段归因（`GS1-9B`，预算 ≤ 64，8 个留出任务）

两批独立 320 篇留出文档（**Batch A** 与 **Batch B**）上的任务等权宏平均行为分 `J ↑`：

| 打分器（公开方法） | Single64（Batch A / B） | Multi3（Batch A / B） | Multi3 净增益 ΔJ（Batch A / B） |
|---|---:|---:|---:|
| `zero_shot_rich`（`RichAttn`，Zero-Shot） | 1.138 / 3.395 | 8.606 / 9.102 | **+7.468** / +5.707 |
| `jevidence_loo`（`TwoBlock + Auto-LOO`） | 1.446 / 2.941 | 4.561 / 6.186 | +3.115 / +3.245 |
| `rich_loo`（`RichAttn + Auto-LOO`） | **5.785** / 6.622 | 10.042 / 13.042 | +4.257 / **+6.420** |
| `decision_joint`（`RoleAttn + Auto-Joint`） | 5.205 / **6.754** | **11.975 / 13.157** | +6.770 / +6.402 |
| **`rich_joint_*`（`RichAttn + Auto-Joint`，默认）** | 5.409 / 6.645 | 11.132 / 12.958 | +5.723 / +6.313 |
| 同预算对照：Random / Head / Tail | -11.457 / -8.758 / -7.979 *（A）* | -12.289 / -12.468 / -6.888 *（B）* | — |

**结论**：`Multi3` 在两批留出文档上对任意冻结打分器（含免训 `zero_shot_rich`，Batch A `+7.468 [+5.557, +9.322]`、Batch B `+5.707 [+3.551, +7.942]`）均带来显著正收益（95% 区间全不含 0）；即使在 `GS1-9B` 上，`Auto-Joint` 训练相比免训也带来显著净增益（Single64 `+4.27 / +3.25`，Multi3 `+2.53 / +3.86`）。**为何默认选择 `RichAttn` 而非 `RoleAttn`？** 尽管 `RoleAttn + Auto-Joint` 在 `GS1-9B` 上略高，但 `RichAttn` 可避免 `RoleAttn` 在 `pplx-4B` LOO 上的退化（表四），且在跨模型与下游长文上更稳健（`karpo-12B` Batch B `13.12` vs `12.03`；`Elephant1-Ad` Track A `0.89` vs `0.74`）。

<details>
<summary><b>展开查看：完整 N / D 明细与连续人工引文取舍</b></summary>

| 打分器 + 解码器 | Batch A（J / N / D） | Batch B（J / N / D） |
|---|---:|---:|
| `zero_shot_rich` + Single64 | 1.138 / 1.329 / 0.891 | 3.395 / 1.536 / 0.883 |
| `zero_shot_rich` + Multi3 | 8.606 / 1.725 / 0.376 | 9.102 / 1.928 / 0.547 |
| `jevidence_loo` + Single64 | 1.446 / 1.358 / 0.969 | 2.941 / 1.471 / 0.910 |
| `jevidence_loo` + Multi3 | 4.561 / 1.589 / 0.811 | 6.186 / 1.829 / 0.890 |
| `rich_loo` + Single64 | 5.785 / 1.634 / 0.567 | 6.622 / 1.674 / 0.539 |
| `rich_loo` + Multi3 | 10.042 / 1.953 / 0.362 | 13.042 / 2.239 / 0.239 |
| `decision_joint` + Single64 | 5.205 / 1.575 / 0.549 | 6.754 / 1.657 / 0.542 |
| `decision_joint` + Multi3 | 11.975 / 2.050 / 0.139 | 13.157 / 2.205 / 0.191 |
| **`rich_joint_single`（`RichAttn + Auto-Joint`）** | 5.409 / 1.622 / 0.571 | 6.645 / 1.653 / 0.551 |
| **`rich_joint_multi`（`RichAttn + Auto-Joint`）** | 11.132 / 1.963 / 0.165 | 12.958 / 2.212 / 0.224 |

在 2,116 道决策正确且含人工引文题上，`Multi3` 显著抬高行为分 `J`（`+6.624`），但连续字符 F1（`55.85% → 53.54%`）与完整组覆盖（`33.23% → 21.38%`）下降；需要完整引文时可显式启用下表的 `human_citation`。

</details>

### 表三　可选人工引文适配（`human_citation`，显式启用）

ContractNLI + Evidence Inference 原版测试正例（`n = 2,341`；人工权重使用 ContractNLI、Evidence Inference 与 MultiRC 人工证据训练，物理隔离于 `weights/optional_human/`）：

| 方法 | 字符 F1 ↑ | 完整组覆盖 ↑ |
|---|---:|---:|
| 纯自动路线（`Single64`，零人工标注） | 52.9% | 28.6% |
| **`human_citation`（显式开启，人工适配）** | **56.6%** | **33.4%** |

### 表四　跨模型方法泛化验证（3 个异构决策模型，1k 自动池）

零人工标注 + `c_scale` 尺度校准独立重训，不做跨模型权重直迁（参考适配器见 [`examples/cross_backbone_adapters/`](examples/cross_backbone_adapters/)；跨模型探针权重不随仓库分发）：

| 模型（底座与注意力掩码） | 免训 `RichAttn` Hit@1 | 单元 `RichAttn − TwoBlock`（ΔPearson / ΔHit@1） | Batch A `Multi3 J`：`TwoBlock+LOO` / `RichAttn+LOO` / `RichAttn+Joint` | Batch B `Multi3 J`：`TwoBlock+LOO` / `RichAttn+LOO` / `RichAttn+Joint` | `Multi3 − Single64`（`Auto-Joint` ΔJ，A / B） |
|---|---:|---|---|---|---|
| **`karpo-decision-12B`** *（Gemma 4 12B，40 sliding + 8 full 双向）* | **66.5%** *（Joint 88.6%）* | **+0.0113** / **+3.05pp** | 8.35 / 8.46 / **11.16** *（11.00 Role）* | 8.43 / 10.06 / **13.12** *（12.03 Role）* | **+3.78** / **+4.42** |
| **`StartLux-Decision-v1-9B`** *（Qwen3.5 9B，纯因果）* | **88.7%** *（Joint 89.4%）* | **+0.1315** / **+8.11pp** | 4.36 / 7.20 / **7.51** *（7.00 Role）* | 5.31 / 7.59 / **7.96** *（8.67 Role）* | **+3.32** / **+4.11** |
| **`pplx-decider-flash-v1.3`** *（Qwen3.5 4B，全局非因果）* | **89.2%** *（Joint 90.7%）* | -0.0081 / +0.40pp | 5.33 / 7.29 / **8.52** *（7.89 Role）* | 5.93 / 8.95 / **10.44** *（10.21 Role）* | **+3.21** / **+4.67** |

*\*因各模型温度与 `c_scale` 不同，严格只在同模型内部比较相对增益，不横比跨模型绝对 `J` 值。括号内 `Role` 为 512 维 `RoleAttn + Auto-Joint` 消融对照。完整明细与配对区间见 [`docs/analysis/cross_backbone_generalization.md`](docs/analysis/cross_backbone_generalization.md)。*

**结论**：`Multi3` 相对 `Single64` 在 **18/18** 组对照全部显著为正，`Auto-Joint` 相对 `TwoBlock + Auto-LOO` 在 **6/6** 模型-批次全面领先（`+2.56～+4.28 ΔJ`）。**Qwen3.5 vs. Gemma 4 家族差异**：免训 `zero_shot_rich` 在三款 Qwen3.5 底座上开箱即达 `87.3%–89.2%` Hit@1，而在 Gemma 4（`karpo-12B`）上因全局头功能分化降至 `66.5%`——经 1k 零人工自动拟合后即刻恢复至 `88.6%` Hit@1 与 `J = 11.16`。

### 表五　`pplx-decider-flash-v1.3` 原生有监督 `locate-span` 范式对照

在 `pplx-decider-flash-v1.3` 同批预测正确样本上，将单前向零人工探针（`B = 64`）与模型自带的双前向有监督 `locate-span` 专用头（LoRA + SpanHead，取较优模板的**自然完整输出长度**，未截断）并列对照：

| 方法 | 前向次数 | 人工标注需求 | 均值 tokens | Batch A / B `J ↑` | ContractNLI `F1 (P / R) / FullCov ↑` | Evidence Inference `F1 (P / R) / FullCov ↑` |
|---|---:|---|---:|---:|---:|---:|
| 原生 `locate-span`（较优模板） | 2 | 有监督专用头 | 7–11 | -15.89 / -15.62 | 18.8% (26.4 / 16.7) / 11.4% | 20.5% (25.1 / 19.0) / 18.7% |
| `RoleAttn + Auto-Joint + Single64` *（本项目）* | 1 | **零人工标注** | 59–64 | +4.89 / +6.32 | 57.1% (66.1 / 58.7) / 34.8% | **50.0%** (47.6 / 59.0) / 62.9% |
| `RoleAttn + Auto-Joint + Multi3` *（本项目）* | 1 | **零人工标注** | 59–64 | +8.88 / **+11.64** | **57.5%** (67.7 / 58.0) / **41.5%** | 49.3% (44.3 / 62.9) / 67.0% |
| **`RichAttn + Auto-Joint + Multi3` *（本项目默认）*** | **1** | **零人工标注** | 59–64 | **+9.31** / +11.56 | 56.6% (66.9 / 57.4) / 38.4% | 49.7% (45.1 / 62.7) / **67.7%** |

**为什么不只是片段长度优势？** 行为分 `J` 反映各自自然输出长度下的端到端因果充分性（`locate-span` 仅输出 7–11 tokens，在保留充分性上天然受限），而对长度公平的字符级 **Precision 与 Recall** 直接检验定位精度：我们的单前向探针在 ContractNLI 上 Precision 翻倍以上（`66.9%` vs `26.4%`），在 Evidence Inference 上 Precision 接近翻倍（`45.1%` vs `25.1%`），同时大幅提升 Recall。

<details>
<summary><b>展开查看：<code>pplx-decider-flash-v1.3</code> 真实样本并排输出对比（来自 <code>examples/sample_requests.jsonl</code>）</b></summary>

1. **分散条款样例（`ex_policy_distributed`）**——问题：*"Can a Standard tier account retain terminated archives for 90 days under a legal hold?"* → 模型预测 **`No, Standard accounts are limited to 30 days and ineligible for legal hold.`**（`p = 0.9998`）：
   - **原生 `locate-span`（2 次前向，模板 A & B）**：均返回 **`[]`（空）**，完全漏检分散在 Section 3/4 中的条款证据。
   - **本项目（`RichAttn + Auto-Joint + Multi3`，1 次前向）**：精准命中 `termination, customer archives remain downloadable for 30 calendar days before permanent erasure. / Section 4. Enterprise accounts may purchase an optional 90-day legal hold add-on; however, standard tier accounts are ineligible for legal hold` 及 Standard 条款首段；**删除所选片段即导致模型决策翻转（`1 → 0`）**。
2. **多源血压对比样例（`ex_multisource_allowed`）**——问题：*"Did the treatment reduce the patient's systolic blood pressure?"* → 模型预测 **`Systolic blood pressure decreased.`**（`p = 0.9992`）：
   - **原生 `locate-span`（2 次前向）**：模板 A 返回 **`[]`**；模板 B 仅抽出 4 个词 `"systolic blood pressure decreased"`（遗漏治疗前 `148 mmHg` 与治疗后 `126 mmHg` 数值）。
   - **本项目（`RichAttn + Auto-Joint + Multi3`，1 次前向，25 tokens）**：同时锁定三处关键事实：`"systolic blood pressure"`、`"148 mmHg"` 与 `"treatment, systolic blood pressure decreased to 126 mmHg with"`。

</details>

### 下游落地案例（表六）：领域微调中文广告长文与 FP8 量化泛化（`Elephant1-Ad`）

> *说明*：前五张表均基于公开开源模型与公开基准构建；本节为**私有领域微调模型落地案例**——在 **`Elephant1-Ad`**（基于 `Elephant1` 领域微调的中文广告识别模型，Qwen3.5-9B，`block_bidirectional` + 二分类 `slot_lm`（`广告` / `正常`），**TorchAO FP8 W8A8**）上验证真实业务迁移效果。私有业务原文与业务探针权重不对外分发，但本仓库开放了该案例沉淀的通用中文分句器（`decispan.data.zh_units.split_zh_units`）与脱敏合成定位集构造工具（[`examples/build_synthetic_needle_eval.py`](examples/build_synthetic_needle_eval.py)）。

探针**仅在自然长文池（受控消融 370 训练 / 92 开发，零人工片段标注）上拟合**，按广告识别二元口径（`ad` vs. `normal`，`c_scale_ad = 3.8125`）在冻结自然广告长文（Track A）、源样本互斥的“正常+广告”拼接长文（Track B，含精确真值区间）以及**大规模零重训业务验证集（`N = 5,370` 条中文广告长文，使用扩量自然池拟合的冻结 `RichAttn + Auto-Joint` 探针）**上评测：

| 评测轨道 | 方法（默认 `B = 64`） | `J ↑` | `flip_to_normal ↑` | `keep_ad ↑` | `Char F1 (FullCov) ↑` |
|---|---|---:|---:|---:|---:|
| **Track A：自然广告长文**（`n = 206`） | `Random`（Single64） / `Zero-Shot RichAttn`（Multi3） | -1.10 / -0.04 | 6.3% / 20.4% | 49.0% / 79.6% | — |
| **Track A：自然广告长文**（`n = 206`） | `TwoBlock+LOO` / `RichAttn+LOO` / `RoleAttn+Joint`（Multi3） | 0.53 / 0.72 / 0.74 | 26.7% / 32.0% / 30.1% | 90.3% / 94.7% / 94.7% | — |
| **Track A：自然广告长文**（`n = 206`） | **`RichAttn + Auto-Joint + Multi3`**（`B=64` / `B=128`） | **0.89** / **1.10** | **34.0%** / **41.8%** | **94.7%** / **97.6%** | — |
| **Track B-1：单点拼接**（`n = 247`，6 子类） | `Random` / `Zero-Shot RichAttn`（Multi3） | -2.11 / 3.07 | 15.4% / 96.8% | 13.8% / 95.5% | 0.085 / **0.575** (99.2%) |
| **Track B-1：单点拼接**（`n = 247`，6 子类） | **`RichAttn + Auto-Joint + Multi3`** *（Single64）* | **3.20** *（3.38）* | **99.6%** *（98.4%）* | **96.8%** *（98.4%）* | 0.521 (**100.0%**) |
| **Track B-2：多点分散拼接**（`n = 120`，2–3 段） | `Zero-Shot RichAttn`（Multi3） / `RichAttn+Joint`（Single64） | 3.05 / 1.25 | 85.0% / 38.3% | **100.0%** / 97.5% | **0.732** (70.8%) / 0.351 (0%) |
| **Track B-2：多点分散拼接**（`n = 120`，2–3 段） | **`RichAttn + Auto-Joint + Multi3`** | **3.41** | **98.3%** | **100.0%** | 0.683 (**84.2%**) |
| **超长滑窗（`> 2048` tok）**（`n = 67`） | **`RoleAttn + Auto-Joint + Multi3`**（`B=64` / `B=128`） | **0.47** / **0.59** | **19.4%** / **22.4%** | **92.5%** / **97.0%** | — |
| **规模化业务自然长文**（`n = 3,622`） | `Zero-Shot RichAttn` / **`RichAttn+Joint`（扩量，`B=64` / `128`）** | 0.53 / **1.18** / **1.34** | 37.8% / **51.3%** / **57.7%** | 85.5% / **97.6%** / **97.7%** | — |
| **规模化严格未见样本**（`n = 2,706`） | **`RichAttn + Auto-Joint + Multi3`**（扩量，零历史重合） | **1.21** | **53.5%** | **97.6%** | — |
| **规模化超长滑窗**（`n = 616`） | `Zero-Shot RichAttn` / **`RichAttn+Joint`（扩量，`B=64` / `128`）** | 0.14 / **0.82** / **0.91** | 30.8% / **39.6%** / **45.1%** | 78.7% / **95.6%** / **95.6%** | — |
| **规模化拼接定位**（单 `669` / 多 `463`） | **`RichAttn + Auto-Joint + Multi3`**（扩量，`B=64` / 多 `B=128`） | — | **99.7%** / **95.0%** (**98.9%**) | — | 0.533 (**100%**) / **0.672** (**83.2%** / **93.1%**) |

**结论——真实场景直接证明自动训练的有效性**：在公开英文基准上，免训 `Zero-Shot RichAttn` 与训练探针的单元排序表现相近；但在**领域微调 + FP8 量化中文广告长文**上，两者迅速拉开差距：在真实噪声自然长文（Track A）中，免训 `Zero-Shot RichAttn` 退化至 `J = -0.04`（`flip = 20.4%`，`keep_ad = 79.6%`），而零人工拟合的 `RichAttn + Auto-Joint` 将指标抬升至 **`J = +0.89`**（`+0.93`，`flip = 34.0%`，`keep_ad = 94.7%`；`B=128` 达 `+1.10`）。在 5,370 条规模化业务验证集上，扩量自然池冻结探针无需重训即在 3,622 条自然长文上取得 **`J = 1.178`**（`flip = 51.3%`，`keep_ad = 97.6%`），且在剔除全部历史重合后的 2,706 条严格纯未见样本上表现更高（`J = 1.210`，`flip = 53.5%`，`keep_ad = 97.6%`），验证无数据泄露虚高。完整分析见 [`docs/analysis/domain_finetuned_generalization.md`](docs/analysis/domain_finetuned_generalization.md)。

---

## 5. 运行开销与重训成本

由于 DeciSpan 运行在冻结决策底座之上，底座显存占用取决于具体模型；本归因层自身的增量开销极低：

- **推理延迟增量**：严格 **1 次前向**（0 额外前向；对比双前向定位头为 +100%）。在 `GS1-9B` 上（`ex_policy_distributed` 20 次均值实测），开启 8 层全注意力捕获 + 768 维线性探针打分 + 精确 `Multi3` DP 解码相对纯决策前向仅增加 **`+28.4 ms`（`+22.2%`，`127.6 ms → 156.0 ms`）**。
  - *理论优化空间*：上述 `+28.4 ms` 来自零侵入参考实现的工程开销（外挂 hook 在 FP32 下重算了 8 层 Q/K 投影与 RoPE、逐层触发多次 `.cpu()` 同步，且 `Multi3` DP 为纯 Python 循环），且受短样本分母放大。在生产服务集成中，通过直接复用原前向 Q/K、将去重后的角色 query 注意力与逐层可加线性打分（$s_t = \sum_l w_l^\top f_{l,t}$）融合在 GPU 端并仅回传一次标量向量，以及用 C++/Cython/Numba 实现 `Multi3` DP，可在**完全数值等价、零精度损失**的前提下将增量延迟压缩至 **`~1–2 ms`（约 `1–2%`）**量级。
- **权重体积**：每个导出的探针清单均为单个 **6–19 KB 的 JSON 文件**（线性权重 + SHA256 校验）。
- **自动重训成本**：零人工标注。在 ~1k 自动池上生成监督仅需冻结前向（`scripts/generate_supervision.py` 内置 SQLite 缓存并通过 `--cost-out` 自动统计前向与 token 开销）；线性探针拟合本身在 **CPU** 上数秒至数分钟即可完成。

---

## 6. 自定义训练、跨模型接入、文档索引与引用

在自定义 JSONL 数据或新决策骨干上重训默认 `RichAttn + Auto-Joint` 探针（零人工标注）：
`scripts/prepare_data.py` → `scripts/generate_supervision.py` → `scripts/extract_features.py` → `scripts/train_probe.py`（完整命令、`BackboneProtocol` 接入指南与术语-产物键名对照见 [`docs/reproduction.md`](docs/reproduction.md)）。

- [`docs/methods.md`](docs/methods.md) — 角色对齐富注意力、自动联合监督与精确 Multi3 DP 解码
- [`docs/supervision_and_generalization.md`](docs/supervision_and_generalization.md) — 监督分层与跨骨干泛化边界
- [`docs/reproduction.md`](docs/reproduction.md) — 端到端复现、自定义训练、`BackboneProtocol` 迁移与术语对照表
- [`docs/data_and_licensing.md`](docs/data_and_licensing.md) — 外部数据来源、去重规则与分发范围
- [`docs/analysis/controlled_ablation.md`](docs/analysis/controlled_ablation.md) — 严格受控 2×3 特征×监督 & 打分×解码消融
- [`docs/analysis/cross_backbone_generalization.md`](docs/analysis/cross_backbone_generalization.md) — 跨模型泛化（表四）、纯因果诊断与原生 `locate-span` 对照（表五）
- [`docs/analysis/domain_finetuned_generalization.md`](docs/analysis/domain_finetuned_generalization.md) — `Elephant1-Ad` 中文广告微调 FP8 案例（表六）、规模化业务验证与超长滑窗分析
- [`docs/analysis/equal_weight_and_steps.md`](docs/analysis/equal_weight_and_steps.md) 与 [`docs/analysis/negative_results_and_limits.md`](docs/analysis/negative_results_and_limits.md) — 训练轨迹、位置偏差、负结果与已知局限
- [`examples/cross_backbone_adapters/`](examples/cross_backbone_adapters/) — `karpo-12B`、`StartLux-9B`、`pplx-4B` 的参考适配器实现

### 许可与引用

代码与轻量探针清单采用 [Apache-2.0 许可](LICENSE)；上游致谢（`Jevidence`、`GS1`）、外部模型许可与数据条款见 [`THIRD_PARTY.md`](THIRD_PARTY.md)。引用请见 [`CITATION.cff`](CITATION.cff) 或使用：

```bibtex
@software{decispan2026,
  title   = {DeciSpan: Single-Forward, Zero-Human-Label Decision Attribution and Evidence Span Extraction},
  author  = {The DeciSpan Contributors},
  year    = {2026},
  version = {0.2.0},
  license = {Apache-2.0}
}
```
