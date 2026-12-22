# Domain Fine-Tuned Chinese Long-Text Advertisement Detection & FP8 Generalization (`Elephant1-Ad`, Table 6)

This note documents a downstream production-domain generalization study validating the pure-automatic `C_A768 + JL + Multi3` pipeline on **`Elephant1-Ad`**, a binary Chinese advertisement-detection decision model fine-tuned from `Elephant1` and quantized to **TorchAO FP8 W8A8**.

> **Data & Weight Scope**: The underlying Chinese advertisement-detection dataset and domain-fitted probe weights are proprietary and **are not redistributed** (`dataset_redistributed: false`, `probe_weights_redistributed: false`). Only aggregated metrics ([`results/tables/table6_domain_finetuned_fp8.json`](../../results/tables/table6_domain_finetuned_fp8.json)) and reusable generic utilities (`decispan.data.zh_units.split_zh_units`, `examples/build_synthetic_needle_eval.py`) are included in this release.

---

## 1. Target Model & Operational Protocol

| Property | Value |
|---|---|
| Model | `Elephant1-Ad` (`Elephant1`-based domain fine-tuned Qwen3.5-9B for Chinese advertisement detection) |
| Architecture | `24 linear + 8 full_attention` (`16H = 128` global heads, `head_dim = 256`) |
| Full-Attention Mask | `block_bidirectional` (prefix self-visible; suffix sees full prompt) |
| Readout & Quantization | Binary `slot_lm` readout (`ad` vs. `normal`), TorchAO FP8 W8A8 (`Float8DynamicActivationFloat8WeightConfig`) |
| Online Windowing | Single window up to `2048 tokens`; longer texts use overlapping `2048`-token windows with ad-first winning-window selection |

**Binary Advertisement-Detection Target**: The model classifies each Chinese long text as **`ad`** or **`normal`**. Anonymized ad subtypes (`ad_subtype_a`–`ad_subtype_f`) are used solely for per-slice diagnostic breakdown; attribution targets and behavioral metrics align directly with the binary `ad` decision:

- $P_{\text{ad}} = P(\text{ad}) = 1 - P(\text{normal})$, $\text{margin}_{\text{ad}} = \text{logit}(\text{ad}) - \text{logit}(\text{normal})$, calibrated by dev-median `c_scale_ad = 3.8125`.
- Domain faithfulness metrics: **`flip_to_normal`** (fraction flipping from `ad` to `normal` when attributed spans are deleted) and **`keep_ad`** (fraction remaining `ad` when only attributed spans are kept), alongside `N / D_suf / J` and paired document-clustered 95% CIs.
- **Sign convention note (`D_suf ↑` vs. `D ↓` in Tables 2/4/5)**: In this case study, normalized necessity is `N = (m_full - m_delete) / c_scale_ad` and normalized sufficiency is `D_suf = -(m_full - m_retain) / c_scale_ad` (higher = better retention, so `J = N + D_suf`). Tables 2/4/5 instead report raw sufficiency *loss* `D = m_full - m_retain` (lower = better, with `J = 10 · (N - D) / c`).

**Stage 0 Adapter Verification**: On 10 diverse samples, the FP8 adapter (disabling last-layer `read_only` query pruning and CUDA Graph static buckets for safe intervention runs) matched native `PackedInference` predictions **10/10** (`max_batch_prob_diff = 1.25e-2` under FP8 W8A8), with `0.00e+00` diff between single-forward prediction and attention capture, and safe `normal` prediction on empty strings.

---

## 2. Dual-Track Evaluation Design (Natural + Synthetic Needle)

Because real production long texts lack human-annotated evidence spans—and short-tail ad patterns (`ad_subtype_e`, `ad_subtype_f`) are almost exclusively short—we evaluate on two strictly disjoint tracks while **fitting probes exclusively on the natural pool** (zero human labels, zero synthetic training data, preventing any "seam-detector" shortcut):

- **Track A (Natural long ad texts, `<= 2048 tokens`)**: Deduplicated single-window ad documents (`>= 300` chars; `77.95%` ad detection recall over `857` documents) split into `train_pool` (370), `dev_pool` (92), and frozen `test_natural_long` (206, all `>= 500` chars).
- **Track B (Synthetic normal + ad needle evaluation, disjoint source IDs)**: Clean long normal backgrounds ($P(\text{normal}) \ge 0.90$, `500–1500` chars) embedded with clean short ad snippets ($P_{\text{ad}} \ge 0.80$, `15–150` chars) at natural `\n` boundaries (no artificial `###` delimiters), yielding exact `gold_spans`:
  - `test_synth_single` (247 items): all 6 ad subtypes (`30–50` each) balanced across `head` (0–22%), `mid` (25–75%), and `tail` (78–100%) positions.
  - `test_synth_multi` (120 items): 2–3 dispersed short ad snippets (`>= 200` chars apart) per document to stress-test `Multi3` vs `Single`.

---

## 3. Controlled Ablation Results (370-Doc Natural Pool)

### 3.1 Track A: Natural Long Ad Texts (`test_natural_long`, `n = 206`)

| Budget | Scorer | Decoder | `J ↑` | `N ↑` | `D_suf ↑` | `flip_to_normal ↑` | `keep_ad ↑` |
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

| Split | Scorer + Decoder | `J ↑` | `flip_to_normal ↑` | `keep_ad ↑` | `Char F1 ↑` | `FullCov ↑` |
|---|---|---:|---:|---:|---:|---:|
| `test_synth_single` (247) | `random` (`single`) | -2.11 | 15.38% | 13.77% | 0.0849 | 17.00% |
| `test_synth_single` (247) | `eq_ca` *(training-free)* + `multi3` | 3.07 | 96.76% | 95.55% | 0.5752 | 99.19% |
| `test_synth_single` (247) | `c_a768_jl` + `single` | **3.38** | 98.38% | **98.38%** | **0.5757** | 99.19% |
| `test_synth_single` (247) | `c_a768_jl` + `multi3` | 3.20 | **99.60%** | 96.76% | 0.5211 | **100.00%** |
| `test_synth_multi` (120) | `eq_ca` *(training-free)* + `multi3` | 3.05 | 85.00% | **100.00%** | **0.7315** | 70.83% |
| `test_synth_multi` (120) | `c_a768_jl` + `single` | 1.25 | 38.33% | 97.50% | 0.3509 | 0.00% |
| `test_synth_multi` (120) | **`c_a768_jl` + `multi3`** | **3.41** | **98.33%** | **100.00%** | **0.6834** | **84.17%** |

- **Position invariance (`test_synth_single`, `JL + Multi3`, `B=64`)**: `flip_to_normal` is `100.0%` (`head`), `97.44%` (`mid`), and `100.0%` (`tail`), with stable `Char F1` (`0.493` / `0.516` / `0.527`).
- **Short-tail subtype generalization**: Including `ad_subtype_f` (`100%` flip / `94.87%` keep) and `ad_subtype_e` (`100%` flip / `100%` keep), all 6 ad subtypes achieve `96.7%–100%` `flip_to_normal` despite having almost zero long-text training examples in the natural pool.
- **Multi-needle advantage (`test_synth_multi`)**: `Multi3 - Single (JL)` yields `ΔJ = +1.77 [+1.53, +2.01]`, lifting `FullCov` from `0.00%` to `84.17%` (`c_a768_jl`) and `flip_to_normal` from `38.33%` to `98.33%`.

### 3.3 Over-2048-Token Sliding-Window Slice (`n = 85`, 67 Detected)

Applying frozen `JL + Multi3` directly inside the winning window selected by the ad-first sliding-window rule (`67/85 = 78.82%` ad recall) achieves:
- `B=64`: `J = +0.47`, `keep_ad = 92.54%`, `flip_to_normal = 19.40%`.
- `B=128`: `J = +0.59`, `keep_ad = 97.01%`, `flip_to_normal = 22.39%`.

---

## 4. Large-Scale Production Validation (`N = 5,370` Long Ad Documents, Zero Retraining)

To test out-of-sample generalization at production scale, we evaluated a frozen `RichAttn + Auto-Joint` (`c_a768_jl`) probe fitted on an expanded natural Chinese ad pool (with `Multi3` decoding, zero retraining on the validation set) across **5,370** long Chinese ad documents: **3,622** single-window natural long ads (`<= 2048` tokens), **616** over-2048 sliding-window ads, **669** single-needle insertions, and **463** multi-needle insertions.

### 4.1 Natural Long Ads (`n = 3,622`) & Over-2048 Sliding Window (`n = 616`)

| Track | Method (`B = 64` unless noted) | `J ↑` | `flip_to_normal ↑` | `keep_ad ↑` | Notes |
|---|---|---:|---:|---:|---|
| **Natural Long (`n = 3,622`)** | `Random` (`single`) | -1.390 | 5.88% | 36.75% | Near-random baseline |
| **Natural Long (`n = 3,622`)** | `Head` (`single`) | -0.496 | 22.64% | 60.30% | Misses mid/tail ad cues |
| **Natural Long (`n = 3,622`)** | `eq_ca` *(training-free)* + `multi3` | 0.530 | 37.80% | 85.51% | Untrained baseline |
| **Natural Long (`n = 3,622`)** | `c_a768_jl` (370-doc pool) + `multi3` | 1.120 | 49.86% | 96.88% | Controlled 370-doc probe |
| **Natural Long (`n = 3,622`)** | **`c_a768_jl` (expanded pool) + `multi3`** | **1.178** | **51.27%** | **97.57%** | **Best (`B=128`: `J=1.337 / flip 57.7% / keep 97.7%`)** |
| **Sliding Window (`n = 616`)** | `eq_ca` *(training-free)* + `multi3` | 0.142 | 30.84% | 78.73% | Degrades on ultra-long texts |
| **Sliding Window (`n = 616`)** | **`c_a768_jl` (expanded pool) + `multi3`** | **0.815** | **39.61%** | **95.62%** | **Best (`B=128`: `J=0.913 / flip 45.1% / keep 95.6%`)** |

- **Statistical significance (`n = 3,622`)**: At `B=64`, the expanded-pool `RichAttn + Auto-Joint + Multi3` probe achieves 95%-significant positive gains over `eq_ca` (`+0.648`), the 370-doc probe (`+0.058`), and the 512-dim `RoleAttn + Auto-Joint` probe (`+0.042`); `Multi3` improves over `Single64` (`J = 0.697`) by **`+0.480`**.
- **Strict unseen generalization audit (ruling out leakage)**: Removing all documents overlapping with any historical training or development pool leaves **2,706** strictly unseen single-window natural long ads, which score **higher** than the 916-document historical-overlap subset (`J = 1.210`, `flip = 53.47%`, `keep_ad = 97.56%` vs. `J = 1.083`, `flip = 44.76%`, `keep_ad = 97.60%`). Similarly, the **460** strictly unseen over-2048 sliding-window documents achieve `J = 0.850`, `flip = 43.91%`, `keep_ad = 95.22%`.
- **HTML-formatted documents (`n = 61`)**: Documents containing raw HTML tags (`<br>`, `<p>`) achieve `J = 0.976`, `flip = 42.62%`, and `keep_ad = 98.36%` at `B=64` without extra HTML stripping.

### 4.2 Scaled-Up Synthetic Needle Localization (`n = 669` Single + `n = 463` Multi)

| Track | Budget | Method | `FullCov ↑` | `flip_to_normal ↑` | `Char F1 ↑` |
|---|---|---|---:|---:|---:|
| **Single Needle (`n = 669`)** | `B=64` | `Head` (`single`) | 24.51% | 25.56% | 0.1209 |
| **Single Needle (`n = 669`)** | `B=64` | `eq_ca` + `multi3` | 99.85% | 96.71% | **0.5874** |
| **Single Needle (`n = 669`)** | `B=64` | **`c_a768_jl` (expanded) + `multi3`** | **100.00%** | **99.70%** | 0.5325 |
| **Multi-Needle (`n = 463`, `k=2/3`)** | `B=64` | `eq_ca` + `multi3` | 69.76% | 79.27% | 0.6682 |
| **Multi-Needle (`n = 463`, `k=2/3`)** | `B=64` | **`c_a768_jl` (expanded) + `multi3`** | **83.15%** | **95.03%** | **0.6723** |
| **Multi-Needle (`n = 463`, `k=2/3`)** | `B=128` | **`c_a768_jl` (expanded) + `multi3`** | **93.09%** | **98.92%** | 0.5875 |

- Across `head` (`203`), `mid` (`209`), and `tail` (`257`) single-needle positions, `FullCov` is **100.00%** in every slice (`flip = 99.5%–100.0%`, `Char F1 = 0.52–0.54`).
- Under `B=128` multi-needle evaluation, 2-needle insertions reach **99.12%** `FullCov` (`100%` flip) and 3-needle insertions reach **87.23%** `FullCov` (`97.9%` flip).

---

## 5. Key Takeaways & Deployment Boundaries

1. **`C_A768 + JL + Multi3` is the strongest pure-automatic recipe**: While training-free `eq_ca` performs well on clean needle-in-haystack insertions (Track B), noisy real-world Chinese ad long texts (Track A and the 3,622-doc production set) expose a large gap (`eq_ca J = -0.04` vs `c_a768_jl J = +0.89` on `n=206`; `0.530` vs `1.178` on `n=3,622`).
2. **Local-trigger vs. document-diffuse ad patterns**: On Track A (`JL + Multi3`, `B=64`), locally triggered promotional patterns (`ad_subtype_a`) achieve `62.07%` `flip_to_normal`, whereas document-diffuse advertorials (`ad_subtype_c`, `ad_subtype_d`) achieve `96.8%–97.4%` `keep_ad` (high sufficiency for human reviewers) with lower single-budget deletion flip (`20.5%–22.6%`) because redundant promotional cues remain throughout the document.
3. **FP8 engineering requirements**: Last-layer `read_only` query pruning must be disabled during capture so `question` and `candidate` rows retain layer-31 queries; dynamic-length forward (bypassing CUDA Graph static buckets) is needed for short/empty intervention strings.

---

## 6. Illustrative De-Identified Qualitative Cases (`JL + Multi3`, `B = 64`)

Below are two representative de-identified Chinese long-text advertisement cases from `test_natural_long` (with personal identifiers redacted as `[PHONE_REDACTED]` and internal sample IDs removed). Attributed segments from a single forward pass (`<= 64 tokens`) are marked with `【>>> ... <<<】`.

### Case 1 — Multi-Segment Local Ad Trigger (758 chars / 488 tokens)
- **Full text prediction**: `ad` ($P_{\text{ad}} = 0.992$)
- **After deleting attributed 64 tokens**: flips to **`normal`** ($P_{\text{ad}} = 0.294$)
- **Keeping only attributed 64 tokens**: stays **`ad`** ($P_{\text{ad}} = 0.990$)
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

*Observation*: Amid 500+ characters of benign macro-commodity analysis and study Q&A, single-forward `JL + Multi3` isolates both the paid-membership renewal promotion and the contact phone number, cleanly flipping the model back to `normal` upon deletion.

### Case 2 — Document-Diffuse Promotional Report (1,191 chars / 959 tokens)
- **Full text prediction**: `ad` ($P_{\text{ad}} = 0.644$)
- **After deleting attributed 64 tokens**: stays `ad` ($P_{\text{ad}} = 0.858$, no flip)
- **Keeping only attributed 64 tokens**: stays **`ad`** ($P_{\text{ad}} = 0.930$)
- **Extracted segments (3 segments, 64 tokens)**:
  1. `竞彩G值V15预测报告 | 2026-07-31 09:44 数据库`
  2. `[A] 第1场 | 欧联 哈伊杜克 推荐: 上盘(胜) => 胜 信心: 🟢`
  3. `学习交流，不构成任何投资建议。`
- **De-identified excerpt context**:
  > 【>>> 竞彩G值V15预测报告 | 2026-07-31 09:44 数据库 <<<】已完成82场 | 待赛9场 | 可预测9场
  > 【>>> [A] 第1场 | 欧联 哈伊杜克 推荐: 上盘(胜) => 胜 信心: 🟢 <<<】 高 92% | 赔率: 1.72/3.6/4.25
  > [C] 第2场 | 欧联 贝西克塔斯 推荐: 下盘(非胜) => 平……（后续第 3–9 场赛事赔率及 2 串 1 组合推荐省略）……

*Observation*: This illustrates the **document-diffuse boundary**: 64 tokens are highly sufficient to explain the promotional report to a reviewer (`keep_ad` $P_{\text{ad}} = 0.930$), but deleting only the header and Match #1 cannot flip the document back to `normal` because Matches #2–#9 repeat the same promotional format throughout the text.
