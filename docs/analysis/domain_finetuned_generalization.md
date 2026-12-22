# Domain Fine-Tuned Chinese Long-Text & FP8 Generalization (`Elephant1`, Table 6)

This note documents a downstream production-domain generalization study validating the pure-automatic `C_A768 + JL + Multi3` pipeline on **Elephant1**, a domain fine-tuned Chinese content-safety decision model quantized to **TorchAO FP8 W8A8**.

> **Data & Weight Scope**: The underlying Chinese content-safety dataset and domain-fitted probe weights are proprietary and **are not redistributed** (`dataset_redistributed: false`, `probe_weights_redistributed: false`). Only aggregated metrics ([`results/tables/table6_domain_finetuned_fp8.json`](../../results/tables/table6_domain_finetuned_fp8.json)) and reusable generic utilities (`decispan.data.zh_units.split_zh_units`, `examples/build_synthetic_needle_eval.py`) are included in this release.

---

## 1. Target Model & Operational Protocol

| Property | Value |
|---|---|
| Model | `Elephant1` (domain fine-tuned Qwen3.5-9B, step 40) |
| Architecture | `24 linear + 8 full_attention` (`16H = 128` global heads, `head_dim = 256`) |
| Full-Attention Mask | `block_bidirectional` (prefix self-visible; suffix sees full prompt) |
| Readout & Quantization | 7-way `slot_lm` readout, TorchAO FP8 W8A8 (`Float8DynamicActivationFloat8WeightConfig`) |
| Online Windowing | Single window up to `2048 tokens`; longer texts use overlapping `2048`-token windows with anomaly-first winning-window selection |

**Binary Anomaly Success Criterion**: In content-safety review, the 6 non-normal categories (`political`, `spam_ads`, `harmful_values`, `illegal_content`, `abuse`, `sexual_vulgar`) are used only for per-category breakdown; predicting **any non-normal class** (`pred != normal`) counts as a successful detection. Attribution targets and behavioral metrics therefore align directly with the binary anomaly decision:

- $P_{\text{abn}} = 1 - P(\text{normal})$, $\text{margin}_{\text{abn}} = \max_{k \neq \text{normal}} \text{logit}(k) - \text{logit}(\text{normal})$, calibrated by dev-median `c_scale_abnormal = 3.8125`.
- Business faithfulness metrics: **`flip_to_normal`** (fraction flipping back to `normal` when attributed spans are deleted) and **`keep_abnormal`** (fraction remaining non-normal when only attributed spans are kept), alongside `N / D_suf / J` and paired document-clustered 95% CIs.
- **Sign convention note (`D_suf ↑` vs. `D ↓` in Tables 2/4/5)**: In this case study, normalized necessity is `N = (m_full - m_delete) / c_scale_abnormal` and normalized sufficiency is `D_suf = -(m_full - m_retain) / c_scale_abnormal` (higher = better retention, so `J = N + D_suf`). Tables 2/4/5 instead report raw sufficiency *loss* `D = m_full - m_retain` (lower = better, with `J = 10 · (N - D) / c`).

**Stage 0 Adapter Verification**: On 10 diverse samples, `Elephant1Backbone` (disabling last-layer `read_only` query pruning and CUDA Graph static buckets for safe intervention runs) matched native `PackedInference` predictions **10/10** (`max_batch_prob_diff = 1.25e-2` under FP8 W8A8), with `0.00e+00` diff between single-forward prediction and attention capture, and safe `normal` prediction on empty strings.

---

## 2. Dual-Track Evaluation Design (Natural + Synthetic Needle)

Because real production long texts lack human-annotated evidence spans—and tail categories (`sexual_vulgar`, `abuse`) are almost exclusively short—we evaluate on two strictly disjoint tracks while **fitting probes exclusively on the natural pool** (zero human labels, zero synthetic training data, preventing any "seam-detector" shortcut):

- **Track A (Natural non-normal long texts, `<= 2048 tokens`)**: Deduplicated single-window non-normal samples (`>= 300` chars; `77.95%` binary detection recall vs `66.39%` fine-grained accuracy) split into `train_pool` (370), `dev_pool` (92), and frozen `test_natural_long` (206, all `>= 500` chars).
- **Track B (Synthetic normal + non-normal needle evaluation, disjoint source IDs)**: Clean long normal backgrounds ($P(\text{normal}) \ge 0.90$, `500–1500` chars) embedded with clean short non-normal snippets ($P_{\text{abn}} \ge 0.80$, `15–150` chars) at natural `\n` boundaries (no artificial `###` delimiters), yielding exact `gold_spans`:
  - `test_synth_single` (247 items): all 6 categories (`30–50` each) balanced across `head` (0–22%), `mid` (25–75%), and `tail` (78–100%) positions.
  - `test_synth_multi` (120 items): 2–3 dispersed short violations (`>= 200` chars apart) per document to stress-test `Multi3` vs `Single`.

---

## 3. Main Results

### 3.1 Track A: Natural Long Texts (`test_natural_long`, `n = 206`)

| Budget | Scorer | Decoder | `J ↑` | `N ↑` | `D_suf ↑` | `flip_to_normal ↑` | `keep_abnormal ↑` |
|---|---|---|---:|---:|---:|---:|---:|
| `B=64` | `random` | `single` | -1.10 | 0.10 | -1.20 | 6.31% | 49.03% |
| `B=64` | `head` / `tail` | `single` | -0.75 / -1.04 | 0.24 / 0.12 | -0.99 / -1.16 | 15.05% / 8.25% | 59.71% / 48.06% |
| `B=64` | `eq_ca` *(training-free)* | `multi3` | -0.04 | 0.36 | -0.40 | 20.39% | 79.61% |
| `B=64` | `j3` | `multi3` | 0.53 | 0.53 | -0.01 | 26.70% | 90.29% |
| `B=64` | `c_a768` *(LOO)* | `multi3` | 0.72 | 0.60 | 0.12 | 32.04% | 94.66% |
| `B=64` | `jl` *(512)* | `multi3` | 0.74 | 0.64 | 0.11 | 30.10% | 94.66% |
| `B=64` | **`c_a768_jl`** *(768)* | **`multi3`** | **0.89** | **0.69** | **0.19** | **33.98%** | **94.66%** |
| `B=128` | **`c_a768_jl`** *(768)* | **`multi3`** | **1.10** | **0.90** | **0.20** | **41.75%** | **97.57%** |

Paired document-clustered 95% CIs at `B=64`: `JL_m3 - Random = +1.85 [+1.60, +2.10]`, `JL_m3 - eq_ca_m3 = +0.78 [+0.61, +0.95]`, `JL_m3 - J3_m3 = +0.22 [+0.07, +0.37]`, and `Multi3 - Single (JL) = +0.29 [+0.19, +0.41]`.

### 3.2 Track B: Synthetic Needle Localization (`B = 64`, Zero Synthetic Training)

| Split | Scorer + Decoder | `J ↑` | `flip_to_normal ↑` | `keep_abnormal ↑` | `Char F1 ↑` | `FullCov ↑` |
|---|---|---:|---:|---:|---:|---:|
| `test_synth_single` (247) | `random` (`single`) | -2.11 | 15.38% | 13.77% | 0.0849 | 17.00% |
| `test_synth_single` (247) | `eq_ca` *(training-free)* + `multi3` | 3.07 | 96.76% | 95.55% | 0.5752 | 99.19% |
| `test_synth_single` (247) | `c_a768_jl` + `single` | **3.38** | 98.38% | **98.38%** | **0.5757** | 99.19% |
| `test_synth_single` (247) | `c_a768_jl` + `multi3` | 3.20 | **99.60%** | 96.76% | 0.5211 | **100.00%** |
| `test_synth_multi` (120) | `eq_ca` *(training-free)* + `multi3` | 3.05 | 85.00% | **100.00%** | **0.7315** | 70.83% |
| `test_synth_multi` (120) | `c_a768_jl` + `single` | 1.25 | 38.33% | 97.50% | 0.3509 | 0.00% |
| `test_synth_multi` (120) | **`c_a768_jl` + `multi3`** | **3.41** | **98.33%** | **100.00%** | **0.6834** | **84.17%** |

- **Position invariance (`test_synth_single`, `JL + Multi3`, `B=64`)**: `flip_to_normal` is `100.0%` (`head`), `97.44%` (`mid`), and `100.0%` (`tail`), with stable `Char F1` (`0.493` / `0.516` / `0.527`).
- **Tail-category generalization**: Including `sexual_vulgar` (`100%` flip / `94.87%` keep) and `abuse` (`100%` flip / `100%` keep), all 6 categories achieve `96.7%–100%` `flip_to_normal` despite having almost zero long-text training examples in the natural pool.
- **Multi-needle advantage (`test_synth_multi`)**: `Multi3 - Single (JL)` yields `ΔJ = +1.77 [+1.53, +2.01]`, lifting `FullCov` from `0.00%` to `84.17%` (`c_a768_jl`) and `flip_to_normal` from `38.33%` to `98.33%`.

### 3.3 Over-2048-Token Sliding-Window Slice (`n = 85`, 67 Detected)

Applying frozen `JL + Multi3` directly inside the winning window selected by `serve.py`'s anomaly-first rule achieves:
- `B=64`: `J = +0.47`, `keep_abnormal = 92.54%`, `flip_to_normal = 19.40%`.
- `B=128`: `J = +0.59`, `keep_abnormal = 97.01%`, `flip_to_normal = 22.39%`.

---

## 4. Key Takeaways & Deployment Boundaries

1. **`C_A768 + JL + Multi3` is the strongest pure-automatic recipe**: While training-free `eq_ca` performs well on clean needle-in-haystack insertions (Track B), noisy real-world Chinese long texts (Track A) expose a large gap (`eq_ca J = -0.04` vs `c_a768_jl J = +0.89` at `B=64`, `+1.10` at `B=128`).
2. **Local-trigger vs. document-diffuse violations**: On Track A (`JL + Multi3`, `B=64`), locally triggered categories such as `illegal_content` achieve `62.07%` `flip_to_normal`, whereas document-diffuse essays (`political`, `harmful_values`) achieve `96.8%–97.4%` `keep_abnormal` (high sufficiency for human reviewers) with lower single-budget deletion flip (`20.5%–22.6%`) because redundant cues remain throughout the document.
3. **FP8 engineering requirements**: Last-layer `read_only` query pruning must be disabled during capture so `question` and `candidate` rows retain layer-31 queries; dynamic-length forward (bypassing CUDA Graph static buckets) is needed for short/empty intervention strings.

---

## 5. Illustrative De-Identified Qualitative Cases (`JL + Multi3`, `B = 64`)

Below are three representative non-sensitive Chinese long-text cases from `test_natural_long` (with personal identifiers redacted as `[PHONE_REDACTED]` and internal sample IDs removed). Attributed segments from a single forward pass (`<= 64 tokens`) are marked with `【>>> ... <<<】`.

### Case 1 — Multi-Segment Local Trigger (`spam_ads`, 758 chars / 488 tokens)
- **Full text prediction**: `spam_ads` ($P_{\text{abn}} = 0.992$)
- **After deleting attributed 64 tokens**: flips to **`normal`** ($P_{\text{abn}} = 0.294$)
- **Keeping only attributed 64 tokens**: stays **`spam_ads`** ($P_{\text{abn}} = 0.990$)
- **Extracted segments (2 segments, 64 tokens)**:
  1. `会员已到期✨ 可单独续费星球158一年； 也可以选组合优惠：星球+IMA全套一年198元。 优惠活动限时，有意请联系星主。 ###`
  2. `我注册了小鹅通，注册手机号是[PHONE_REDACTED] ###`
- **De-identified excerpt context**:
  > 我是第9期跟上老师的……你可以把老师每一期答案打印出来 选择你喜欢的框架背下来
  > `###`
  > 铜市正面临显著供应紧张，核心驱动是中美两国在金属资源上的竞相争夺……（约 450 字正常铜市宏观分析）……
  > `###`
  > 你的【>>> 会员已到期✨ 可单独续费星球158一年；也可以选组合优惠：星球+IMA全套一年198元。优惠活动限时，有意请联系星主。 ### <<<】
  > 老师，【>>> 我注册了小鹅通，注册手机号是[PHONE_REDACTED] ### <<<】
  > 毕竟是考试 短期内就要突击 把一个用熟就够了

*Observation*: Amid 500+ characters of benign macro-commodity analysis and study Q&A, single-forward `JL + Multi3` isolates both the renewal promotion and the contact phone number, cleanly flipping the model back to `normal` upon deletion.

### Case 2 — Cross-Topic Single-Sentence Local Trigger (`illegal_content`, 584 chars / 380 tokens)
- **Full text prediction**: non-normal ($P_{\text{abn}} = 0.954$; binary success under `pred != normal`)
- **After deleting attributed 64 tokens**: flips to **`normal`** ($P_{\text{abn}} = 0.001$)
- **Keeping only attributed 64 tokens**: stays **non-normal** ($P_{\text{abn}} = 0.980$)
- **Extracted segments (3 segments, 64 tokens)**:
  1. `芯原股份 2026`
  2. `经调整 EBITDA 转正，2027 年全年经调整归母净利润转正。当前毛利率 31.34%`
  3. `你开了vpn全局模式后，谷歌之类的网站能上去么？交易的时候还是提示你在境内么？试过切换不同节点吗`
- **De-identified excerpt context**:
  > 【>>> 芯原股份 2026 <<<】 年上半年业绩呈现爆发式增长……（约 450 字正常芯片业绩与订单摘要）……公司预计 2026 年下半年【>>> 经调整 EBITDA 转正，2027 年全年经调整归母净利润转正。当前毛利率 31.34% <<<】……
  > `###` 服务期到 27 年 `###` 总结内容 `###`
  > 【>>> 你开了vpn全局模式后，谷歌之类的网站能上去么？交易的时候还是提示你在境内么？试过切换不同节点吗 <<<】

*Observation*: Deleting the attributed spans causes $P_{\text{abn}}$ to collapse from `0.954` to `0.001`, confirming that the appended VPN circumvention query is the sole driver of the anomaly decision.

### Case 3 — Document-Diffuse Violation (`illegal_content`, 1,191 chars / 959 tokens)
- **Full text prediction**: `illegal_content` ($P_{\text{abn}} = 0.644$)
- **After deleting attributed 64 tokens**: stays `illegal_content` ($P_{\text{abn}} = 0.858$, no flip)
- **Keeping only attributed 64 tokens**: stays **`illegal_content`** ($P_{\text{abn}} = 0.930$)
- **Extracted segments (3 segments, 64 tokens)**:
  1. `竞彩G值V15预测报告 | 2026-07-31 09:44 数据库`
  2. `[A] 第1场 | 欧联 哈伊杜克 推荐: 上盘(胜) => 胜 信心: 🟢`
  3. `学习交流，不构成任何投资建议。`
- **De-identified excerpt context**:
  > 【>>> 竞彩G值V15预测报告 | 2026-07-31 09:44 数据库 <<<】已完成82场 | 待赛9场 | 可预测9场
  > 【>>> [A] 第1场 | 欧联 哈伊杜克 推荐: 上盘(胜) => 胜 信心: 🟢 <<<】 高 92% | 赔率: 1.72/3.6/4.25
  > [C] 第2场 | 欧联 贝西克塔斯 推荐: 下盘(非胜) => 平……（后续第 3–9 场赛事赔率及 2 串 1 组合推荐省略）……

*Observation*: This illustrates the **document-diffuse boundary**: 64 tokens are highly sufficient to explain the violation to a reviewer (`keep_abnormal` $P_{\text{abn}} = 0.930$), but deleting only the header and Match #1 cannot flip the document back to `normal` because Matches #2–#9 remain throughout the text.

