# Domain Fine-Tuned Chinese Long-Text & FP8 Generalization (`Elephant1`, Table 6)

This note documents a downstream production-domain generalization study validating the pure-automatic `C_A768 + JL + Multi3` pipeline on **Elephant1**, a domain fine-tuned Chinese content-safety decision model quantized to **TorchAO FP8 W8A8**.

> **Data & Weight Scope**: The underlying Chinese content-safety dataset and domain-fitted probe weights are proprietary and **are not redistributed** (`dataset_redistributed: false`, `probe_weights_redistributed: false`). Only aggregated metrics ([`results/tables/table6_domain_finetuned_fp8.json`](../../results/tables/table6_domain_finetuned_fp8.json)) and reusable generic utilities (`attribution.data.zh_units.split_zh_units`, `examples/build_synthetic_needle_eval.py`) are included in this release.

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
- Business faithfulness metrics: **`flip_to_normal`** (fraction flipping back to `normal` when attributed spans are deleted) and **`keep_abnormal`** (fraction remaining non-normal when only attributed spans are kept), alongside standard `N / D / J` and paired document-clustered 95% CIs.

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

| Budget | Scorer | Decoder | `J ↑` | `N ↑` | `D ↑` | `flip_to_normal ↑` | `keep_abnormal ↑` |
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
| `test_synth_single` (247) | `c_a768_jl` + `single` | **3.38** | 98.38% | **98.38%** | **0.5757** | 99.19% |
| `test_synth_single` (247) | `c_a768_jl` + `multi3` | 3.20 | **99.60%** | 96.76% | 0.5211 | **100.00%** |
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
