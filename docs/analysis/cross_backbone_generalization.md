# Cross-Backbone Method Generalization & Paradigm Comparison (Table 4 & Table 5)

This report summarizes end-to-end validation of the repository's **method**—role-aligned rich attention features, zero-human-label automatic supervision (`LOO` & scale-calibrated `JL`), and budgeted decoding (`unit` / `Single64` / `Multi3`)—across **three heterogeneous decision models outside `GS1-9B`**, plus a system-level paradigm comparison against `pplx-decider-flash-v1.3`'s native supervised `locate-span` head.

- **Protocol**: Controlled 1k automatic training pool (~996/1,000 train, 100 dev), zero human evidence labels, strict **1 forward pass** at inference time, budget `B = 64` tokens. Each probe is refitted independently on the target backbone's own full-attention heads (no cross-backbone weight transfer; cross-backbone probe weights are not redistributed).
- **Reference adapters**: Frozen, path-agnostic `BackboneProtocol` implementations are provided in [`examples/cross_backbone_adapters/`](../../examples/cross_backbone_adapters/).
- **Machine-readable tables**: [`results/tables/table4_cross_backbone.json`](../../results/tables/table4_cross_backbone.json) and [`results/tables/table5_pplx_locate_comparison.json`](../../results/tables/table5_pplx_locate_comparison.json).
- **Comparison discipline**: Because temperature and log-odds margin scale (`c_scale`) vary across backbones, compare **within-backbone relative gains and paired document-clustered 95% CIs only**—never raw absolute `J` across models.

## 1. Stage 0–1: Backbone Verification & Health Check

All three adapters passed Stage 0 verification (`max_capture_prob_diff == 0.0`, `max_vendor_prob_diff <= 1.2e-7`, 10/10 exact character-offset mapping roundtrips).

| Backbone | Architecture & Mask | `c_scale` (`loo_dev` median margin) | `jevidence_eval` Acc | `fresh_320` Acc | Training-Free `equal_weight_ca` Hit@1 | `fresh_320` Random `J` |
|---|---|---:|---:|---:|---:|---:|
| `karpo-decision-12B` | Gemma 4 12B (`40 sliding + 8 full`, global bidirectional, vocab option-code readout) | 1.920 | 0.9265 | 0.7531 | 0.6654 | -8.99 |
| `StartLux-Decision-v1-9B` | Qwen3.5 9B (`24 linear + 8 full`, pure causal mask, vocab letter readout) | 2.288 | 0.9280 | 0.8812 | 0.8866 | -5.90 |
| `pplx-decider-flash-v1.3` | Qwen3.5 4B (`24 linear + 8 full`, global non-causal, 255-way linear readout + native `locate-span`) | 2.176 | 0.9219 | 0.7625 | 0.8917 | -7.01 |

## 2. H1: Role-Aligned Rich Attention on Unit Attribution (`jevidence_eval`, 3,279 Questions)

| Backbone | Method | Unit Pearson ↑ | Hit@1 ↑ | Recall@5 ↑ | AUROC ↑ |
|---|---|---:|---:|---:|---:|
| `karpo-decision-12B` | `equal_weight_ca` *(training-free)* | 0.5043 | 0.6654 | 0.7453 | 0.8815 |
| `karpo-decision-12B` | `J3` (two_block K=11, LOO) | 0.5869 | 0.8329 | 0.8009 | 0.8847 |
| `karpo-decision-12B` | `C512` (LOO) | 0.6134 | 0.8625 | 0.7829 | 0.8570 |
| `karpo-decision-12B` | **`C_A768` (LOO)** | 0.5982 | 0.8634 | 0.7727 | 0.8505 |
| `karpo-decision-12B` | `JL` (C512, Joint) | 0.6595 | 0.8862 | 0.8185 | 0.8899 |
| `karpo-decision-12B` | `C_A768 + JL` (Joint) | 0.6652 | 0.8786 | 0.8242 | 0.8997 |
| `StartLux-Decision-v1-9B` | `equal_weight_ca` *(training-free)* | 0.7026 | 0.8866 | 0.8568 | 0.9331 |
| `StartLux-Decision-v1-9B` | `J3` (two_block K=11, LOO) | 0.5608 | 0.8127 | 0.7618 | 0.8298 |
| `StartLux-Decision-v1-9B` | `C512` (LOO) | 0.6956 | 0.8951 | 0.8298 | 0.8886 |
| `StartLux-Decision-v1-9B` | **`C_A768` (LOO)** | 0.6923 | 0.8939 | 0.8342 | 0.8864 |
| `StartLux-Decision-v1-9B` | `JL` (C512, Joint) | 0.6938 | 0.8939 | 0.8310 | 0.8931 |
| `StartLux-Decision-v1-9B` | `C_A768 + JL` (Joint) | 0.6767 | 0.8902 | 0.8191 | 0.8822 |
| `pplx-decider-flash-v1.3` | `equal_weight_ca` *(training-free)* | 0.7272 | 0.8917 | 0.8794 | 0.9435 |
| `pplx-decider-flash-v1.3` | `J3` (two_block K=11, LOO) | 0.6553 | 0.8661 | 0.8032 | 0.8702 |
| `pplx-decider-flash-v1.3` | `C512` (LOO) | 0.5710 | 0.8085 | 0.7586 | 0.8257 |
| `pplx-decider-flash-v1.3` | **`C_A768` (LOO)** | 0.6472 | 0.8701 | 0.7961 | 0.8486 |
| `pplx-decider-flash-v1.3` | `JL` (C512, Joint) | 0.7132 | 0.9073 | 0.8438 | 0.8936 |
| `pplx-decider-flash-v1.3` | `C_A768 + JL` (Joint) | 0.7390 | 0.9170 | 0.8604 | 0.9054 |

**Paired document-clustered 95% CI (`C_A768 - J3`, all 3,279 questions)**:

| Backbone | ΔPearson [95% CI] | ΔHit@1 [95% CI] | ΔRecall@5 [95% CI] | ΔAUROC [95% CI] |
|---|---|---|---|---|
| `karpo-decision-12B` | +0.0113 [+0.0035, +0.0193] | +0.0305 [+0.0175, +0.0436] | -0.0283 [-0.0373, -0.0193] | -0.0341 [-0.0404, -0.0277] |
| `StartLux-Decision-v1-9B` | +0.1315 [+0.1180, +0.1461] | +0.0811 [+0.0687, +0.0933] | +0.0724 [+0.0624, +0.0827] | +0.0566 [+0.0478, +0.0654] |
| `pplx-decider-flash-v1.3` | -0.0081 [-0.0160, -0.0004] | +0.0040 [-0.0077, +0.0155] | -0.0071 [-0.0160, +0.0017] | -0.0216 [-0.0288, -0.0144] |

### 2.1 `C512` Four-Block Diagnostics (Causal Option-Order Asymmetry Check)

| Backbone | Component | L2 Norm | Positive Weight % | Only-Block Hit@1 | Drop-Block Hit@1 (Full `C512`) |
|---|---|---:|---:|---:|---:|
| `karpo-decision-12B` | `question_row` | 35.845 | 52.34% | 0.6917 | 0.8341 (0.8625) |
| `karpo-decision-12B` | `candidate_row` | 40.930 | 45.31% | 0.7490 | 0.6941 (0.8625) |
| `karpo-decision-12B` | `candidate_diff` | 70.083 | 57.81% | 0.5566 | 0.8618 (0.8625) |
| `karpo-decision-12B` | `decision_row` | 58.976 | 49.22% | 0.3910 | 0.8262 (0.8625) |
| `StartLux-Decision-v1-9B` | `question_row` | 12.208 | 34.38% | 0.7347 | 0.8771 (0.8951) |
| `StartLux-Decision-v1-9B` | `candidate_row` | 12.884 | 35.16% | 0.8942 | 0.8722 (0.8951) |
| `StartLux-Decision-v1-9B` | `candidate_diff` | 15.302 | 47.66% | 0.6825 | 0.8963 (0.8951) |
| `StartLux-Decision-v1-9B` | `decision_row` | 18.851 | 65.62% | 0.7810 | 0.8850 (0.8951) |
| `pplx-decider-flash-v1.3` | `question_row` | 24.272 | 50.00% | 0.3434 | 0.8692 (0.8085) |
| `pplx-decider-flash-v1.3` | `candidate_row` | 24.371 | 50.00% | 0.8448 | 0.6167 (0.8085) |
| `pplx-decider-flash-v1.3` | `candidate_diff` | 33.401 | 49.22% | 0.6590 | 0.7646 (0.8085) |
| `pplx-decider-flash-v1.3` | `decision_row` | 43.562 | 48.44% | 0.7304 | 0.7813 (0.8085) |

**H1 Takeaway & Boundaries**:
- On pure-causal **`StartLux-Decision-v1-9B`**, role-aligned `C_A768` delivers massive gains over `J3` across all four unit metrics (`+0.1315` Pearson, `+8.11pp` Hit@1, `+7.24pp` Recall@5, `+5.66pp` AUROC). Block diagnostics show that `candidate_row` (`0.8942` alone) and `decision_row` (`0.7810` alone) drive localization while `candidate_diff` contributes marginally (`drop_hit@1 = 0.8963` vs `0.8951` full), consistent with causal option-order asymmetry.
- On **`karpo-decision-12B`** (Gemma 4 bidirectional), `C_A768` improves Pearson (`+0.0113`) and Hit@1 (`+3.05pp`) over `J3` with the familiar Top-1 vs. broad-AUROC trade-off (`-3.41pp` AUROC).
- On **`pplx-decider-flash-v1.3`** (Qwen3.5 4B non-causal), training-free `equal_weight_ca` already reaches `0.7272` Pearson / `89.17%` Hit@1 / `94.35%` AUROC; under LOO fitting, `C512` alone trails `J3` (`80.85%` vs `86.61%` Hit@1) due to a noisy `question_row` block (`drop_question_row` raises Hit@1 to `86.92%`), and concatenating `two_block` (`C_A768`) recovers Hit@1 (`87.01%`).

### 2.2 Backbone Family Contrast: Qwen3.5 (`Linear + Full`) vs. Gemma 4 (`Sliding + Full`)

Comparing training-free vs. automatically fitted probes across all four tested models highlights a clear architectural contrast between the three Qwen3.5 backbones and the Gemma 4 backbone:

| Backbone | Base Family & Hybrid Layers | Untrained `eq_tb` Hit@1 | Untrained `eq_ca` Hit@1 / AUROC | Trained `C_A768` / `JL` Hit@1 | `fresh_320` Multi3 `J` (`eq_ca` → best `JL`) |
|---|---|---:|---:|---:|---:|
| `GS1-9B` | Qwen3.5 9B (`24 linear + 8 full`) | — | **87.28%** / 92.41% | 88.35% / **89.08%** *(2k)* | — → 11.98 |
| `StartLux-Decision-v1-9B` | Qwen3.5 9B (`24 linear + 8 full`) | 86.31% | **88.66%** / 93.31% | 89.39% / 89.39% | 5.60 → **7.51** |
| `pplx-decider-flash-v1.3` | Qwen3.5 4B (`24 linear + 8 full`) | 85.97% | **89.17%** / 94.35% | 87.01% / **91.70%** *(JL768)* | 6.60 → **8.52** |
| `karpo-decision-12B` | Gemma 4 12B (`40 sliding + 8 full`) | **46.45%** | **66.54%** / 88.15% | **86.34%** / **88.62%** | 7.07 → **11.16** |

- **Qwen3.5 (`24 linear + 8 full`) shows consistent zero-training alignment**: Across 9B and 4B scales, segmented-bidirectional / pure-causal / global non-causal masks, and three distinct readout heads, equal-weight summation of the 8 full-attention layers (`equal_weight_ca`) already achieves `87.3%–89.2%` Hit@1 (`92.4%–94.4%` AUROC) and surpasses trained `J3`.
- **Gemma 4 (`40 sliding + 8 full`, `karpo-12B`) requires learned head/block reweighting**: Untrained `equal_weight_ca` drops to `66.54%` Hit@1 (still `+20.09pp` above untrained `equal_weight_tb` at `46.45%`) and trails trained `J3` on both unit localization and `fresh_320` Multi3 (`J = 7.07` vs `8.35`). However, 1k zero-human-label fitting closes the entire gap (`86.34%` `C_A768` / `88.62%` `JL` Hit@1; `fresh_320` Multi3 `J = 11.00–11.16`), and the `C512` diagnostics above show stark role asymmetry (`decision_row` alone is only `39.10%` Hit@1 vs. `74.90%` for `candidate_row`, with high L2 norms and near-50/50 weight signs across heads).
- **Methodological boundary**: Because only one Gemma 4 decision model was evaluated (simultaneously changing base family, sliding-window vs. linear-attention hybrid layout, template, and training recipe), we report this as an observed routing difference across heterogeneous backbone families rather than attributing it to a single isolated variable. Practically, it explains **why lightweight automatic fitting remains essential** even when training-free `equal_weight_ca` looks near-ceiling on Qwen3.5 backbones.

## 3. H2 & H3: Controlled Scoring × Decoding Span Attribution (`B = 64`)

### 3.1 Batch A (`fresh_320`) Behavioral `J ↑` Summary

| Backbone | Random `J` | Head `J` | Tail `J` | `J3` (S64 / M3) | `C_A768` (S64 / M3) | `JL` (S64 / M3) | `C_A768+JL` (S64 / M3) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `karpo-decision-12B` | -8.99 | -7.77 | -7.00 | 5.33 / 8.35 | 5.71 / 8.46 | 7.22 / 10.99 | 6.41 / 11.16 |
| `StartLux-Decision-v1-9B` | -5.90 | -4.55 | -3.23 | 3.08 / 4.36 | 3.97 / 7.20 | 3.68 / 7.00 | 4.22 / 7.51 |
| `pplx-decider-flash-v1.3` | -7.01 | -7.14 | -3.61 | 2.11 / 5.33 | 4.50 / 7.29 | 4.68 / 7.89 | 5.17 / 8.52 |

**Batch A (`fresh_320`) Paired Document-Clustered 95% CI (H2: `JL - LOO`; H3: `Multi3 - Single64`)**:

| Backbone | ΔJ(`JL - C_A768`, M3) | ΔJ(`JL768 - C_A768`, M3) | ΔJ(`JL - J3`, M3) | ΔJ(`M3 - S64`, `JL`) | ΔJ(`M3 - S64`, `C_A768`) | ΔJ(`M3 - S64`, `J3`) |
|---|---|---|---|---|---|---|
| `karpo-decision-12B` | +2.53 [+1.19, +3.91] | +2.70 [+1.31, +4.11] | +2.65 [+0.86, +4.46] | +3.78 [+2.04, +5.54] | +2.76 [+1.10, +4.43] | +3.02 [+1.27, +4.71] |
| `StartLux-Decision-v1-9B` | -0.20 [-0.89, +0.46] | +0.31 [-0.33, +0.95] | +2.64 [+1.65, +3.63] | +3.32 [+2.25, +4.38] | +3.23 [+2.14, +4.34] | +1.28 [+0.10, +2.47] |
| `pplx-decider-flash-v1.3` | +0.60 [-0.33, +1.55] | +1.24 [+0.31, +2.15] | +2.56 [+1.35, +3.77] | +3.21 [+1.94, +4.45] | +2.79 [+1.55, +4.04] | +3.22 [+1.88, +4.60] |

### 3.2 Batch B (`replica_320`) Behavioral `J ↑` Summary

| Backbone | Random `J` | Head `J` | Tail `J` | `J3` (S64 / M3) | `C_A768` (S64 / M3) | `JL` (S64 / M3) | `C_A768+JL` (S64 / M3) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `karpo-decision-12B` | -10.53 | -10.22 | -5.25 | 5.82 / 8.43 | 6.36 / 10.06 | 7.62 / 12.03 | 8.46 / 13.12 |
| `StartLux-Decision-v1-9B` | -6.69 | -6.54 | -3.79 | 3.03 / 5.31 | 4.37 / 7.59 | 4.56 / 8.67 | 4.38 / 7.96 |
| `pplx-decider-flash-v1.3` | -7.93 | -8.00 | -3.59 | 3.18 / 5.93 | 4.82 / 8.95 | 5.53 / 10.21 | 5.17 / 10.44 |

**Batch B (`replica_320`) Paired Document-Clustered 95% CI (H2: `JL - LOO`; H3: `Multi3 - Single64`)**:

| Backbone | ΔJ(`JL - C_A768`, M3) | ΔJ(`JL768 - C_A768`, M3) | ΔJ(`JL - J3`, M3) | ΔJ(`M3 - S64`, `JL`) | ΔJ(`M3 - S64`, `C_A768`) | ΔJ(`M3 - S64`, `J3`) |
|---|---|---|---|---|---|---|
| `karpo-decision-12B` | +1.98 [+0.26, +3.68] | +3.06 [+1.31, +4.80] | +3.61 [+1.99, +5.24] | +4.42 [+2.73, +6.08] | +3.70 [+1.92, +5.55] | +2.61 [+0.76, +4.40] |
| `StartLux-Decision-v1-9B` | +1.08 [+0.46, +1.73] | +0.37 [-0.30, +1.02] | +3.35 [+2.47, +4.30] | +4.11 [+3.05, +5.19] | +3.22 [+2.18, +4.30] | +2.29 [+1.16, +3.46] |
| `pplx-decider-flash-v1.3` | +1.26 [+0.37, +2.18] | +1.49 [+0.57, +2.45] | +4.28 [+3.09, +5.47] | +4.67 [+3.51, +5.89] | +4.12 [+2.84, +5.43] | +2.75 [+1.43, +4.09] |

**H2 & H3 Takeaway**:
- **H3 (`Multi3 > Single64`) holds in 18 / 18 cells** across all 3 backbones × 2 independent 320-doc batches × 3 frozen probes (`+1.28` to `+4.67 ΔJ`, every 95% CI excludes 0), and every learned method exceeds `Random / Head / Tail` controls by large margins.
- **H2 (`JL > LOO`)**: Under Multi3, scale-calibrated `JL` outperforms `J3` in **6 / 6** model-batch cells (`+2.56` to `+4.28 ΔJ`, all 95% CIs exclude 0). Relative to `C_A768`, `JL` (`C512` or `C_A768+JL`) is significantly positive on `karpo-decision-12B` (both batches), `pplx-decider-flash-v1.3` (`C_A768+JL` both batches; `JL` significant on `replica_320`), and `StartLux-Decision-v1-9B` (`JL` significant on `replica_320`, statistically tied on `fresh_320`).

## 4. H4: System-Level Paradigm Comparison vs. Native `locate-span` (`pplx-decider-flash-v1.3`)

On identical decision-correct items, we compare our **1-forward, zero-human-label linear probes** (`Single64` / `Multi3`, `B = 64`) against `pplx-decider-flash-v1.3`'s **native 2-forward, supervised `locate-span` adapter** (LoRA + SpanHead; two prompt templates A/B evaluated at both natural length and ≤64-token truncation).

### 4.1 Decision Behavioral Attribution (`fresh_320` & `replica_320`, Decision-Correct Items)

| Split | Method | Forwards | Mean Tokens | `N ↑` | `D ↓` | `J ↑` [95% CI] | `flip ↑` | `keep ↑` |
|---|---|---:|---:|---:|---:|---|---:|---:|
| `fresh_320` (n=244/320) | Native `locate-span` (Template A, natural) | 2 | 8.9 | 0.25 | 3.71 | -15.89 [-17.44, -14.34] | 0.029 | 0.496 |
| `fresh_320` (n=244/320) | Native `locate-span` (Template A, ≤64 tok) | 2 | 3.8 | 0.24 | 3.74 | -16.10 [-17.59, -14.58] | 0.020 | 0.492 |
| `fresh_320` (n=244/320) | Native `locate-span` (Template B, natural) | 2 | 9.1 | 0.20 | 3.90 | -17.02 [-18.52, -15.59] | 0.020 | 0.463 |
| `fresh_320` (n=244/320) | `J3 + Multi3` | 1 | 58.5 | 2.24 | 1.07 | 5.34 [3.85, 6.82] | 0.283 | 0.844 |
| `fresh_320` (n=244/320) | `C_A768 + Multi3` | 1 | 58.6 | 2.45 | 0.75 | 7.80 [6.38, 9.23] | 0.336 | 0.889 |
| `fresh_320` (n=244/320) | `JL + Single64` | 1 | 58.9 | 2.05 | 0.99 | 4.89 [3.24, 6.49] | 0.275 | 0.844 |
| `fresh_320` (n=244/320) | **`JL + Multi3`** | 1 | 58.7 | 2.59 | 0.66 | 8.88 [7.35, 10.38] | 0.344 | 0.885 |
| `fresh_320` (n=244/320) | **`C_A768+JL + Multi3`** | 1 | 58.7 | 2.61 | 0.59 | 9.31 [7.82, 10.82] | 0.344 | 0.926 |
| `replica_320` (n=252/320) | Native `locate-span` (Template A, natural) | 2 | 7.0 | 0.22 | 3.62 | -15.62 [-17.14, -14.05] | 0.028 | 0.488 |
| `replica_320` (n=252/320) | Native `locate-span` (Template A, ≤64 tok) | 2 | 3.5 | 0.19 | 3.65 | -15.89 [-17.34, -14.34] | 0.020 | 0.480 |
| `replica_320` (n=252/320) | Native `locate-span` (Template B, natural) | 2 | 9.1 | 0.14 | 3.78 | -16.70 [-18.18, -15.30] | 0.020 | 0.480 |
| `replica_320` (n=252/320) | `J3 + Multi3` | 1 | 59.0 | 2.63 | 0.99 | 7.53 [5.86, 9.27] | 0.369 | 0.845 |
| `replica_320` (n=252/320) | `C_A768 + Multi3` | 1 | 58.9 | 2.73 | 0.58 | 9.87 [8.40, 11.40] | 0.381 | 0.901 |
| `replica_320` (n=252/320) | `JL + Single64` | 1 | 59.3 | 2.25 | 0.88 | 6.32 [4.69, 7.99] | 0.341 | 0.825 |
| `replica_320` (n=252/320) | **`JL + Multi3`** | 1 | 58.9 | 3.02 | 0.49 | 11.64 [10.04, 13.13] | 0.437 | 0.913 |
| `replica_320` (n=252/320) | **`C_A768+JL + Multi3`** | 1 | 59.1 | 3.02 | 0.50 | 11.56 [9.99, 13.13] | 0.437 | 0.929 |

### 4.2 Human Citation Alignment (ContractNLI & Evidence Inference Decision-Correct Positives)

| Dataset | Method | Forwards | Supervision | Mean Tokens | `char F1 ↑` [95% CI] | Precision | Recall | `FullCov ↑` |
|---|---|---:|---|---:|---|---:|---:|---:|
| ContractNLI (n=1067/1188) | Native `locate-span` (best Template B, natural) | 2 | Supervised LoRA+SpanHead | 9.1 | 0.1882 [0.1645, 0.2129] | 0.2640 | 0.1668 | 0.1143 |
| ContractNLI (n=1067/1188) | Native `locate-span` (Template A, natural) | 2 | Supervised LoRA+SpanHead | 7.7 | 0.1602 [0.1392, 0.1825] | 0.2332 | 0.1416 | 0.0956 |
| ContractNLI (n=1067/1188) | Native `locate-span` (Template B, ≤64 tok) | 2 | Supervised LoRA+SpanHead | 8.7 | 0.1864 [0.1625, 0.2109] | 0.2646 | 0.1634 | 0.1106 |
| ContractNLI (n=1067/1188) | `J3 + Single64` | 1 | Zero human labels | 63.9 | 0.5659 [0.5486, 0.5825] | 0.6577 | 0.5818 | 0.3533 |
| ContractNLI (n=1067/1188) | `C_A768 + Single64` | 1 | Zero human labels | 63.9 | 0.5361 [0.5182, 0.5547] | 0.6192 | 0.5552 | 0.3299 |
| ContractNLI (n=1067/1188) | `JL + Single64` | 1 | Zero human labels | 63.9 | 0.5709 [0.5525, 0.5895] | 0.6609 | 0.5872 | 0.3477 |
| ContractNLI (n=1067/1188) | **`JL + Multi3`** | 1 | Zero human labels | 63.4 | 0.5749 [0.5588, 0.5902] | 0.6768 | 0.5804 | 0.4152 |
| ContractNLI (n=1067/1188) | **`C_A768+JL + Multi3`** | 1 | Zero human labels | 63.5 | 0.5662 [0.5515, 0.5807] | 0.6687 | 0.5739 | 0.3843 |
| Evidence Inference (n=1074/1153) | Native `locate-span` (best Template B, natural) | 2 | Supervised LoRA+SpanHead | 11.4 | 0.2049 [0.1799, 0.2305] | 0.2514 | 0.1897 | 0.1872 |
| Evidence Inference (n=1074/1153) | Native `locate-span` (Template A, natural) | 2 | Supervised LoRA+SpanHead | 12.5 | 0.2019 [0.1789, 0.2251] | 0.2363 | 0.1910 | 0.1890 |
| Evidence Inference (n=1074/1153) | Native `locate-span` (Template B, ≤64 tok) | 2 | Supervised LoRA+SpanHead | 11.0 | 0.2039 [0.1792, 0.2298] | 0.2517 | 0.1875 | 0.1872 |
| Evidence Inference (n=1074/1153) | `J3 + Single64` | 1 | Zero human labels | 63.9 | 0.4432 [0.4143, 0.4735] | 0.4233 | 0.5222 | 0.5587 |
| Evidence Inference (n=1074/1153) | `C_A768 + Single64` | 1 | Zero human labels | 63.9 | 0.4640 [0.4363, 0.4916] | 0.4412 | 0.5450 | 0.5819 |
| Evidence Inference (n=1074/1153) | `JL + Single64` | 1 | Zero human labels | 63.9 | 0.4998 [0.4731, 0.5269] | 0.4762 | 0.5897 | 0.6285 |
| Evidence Inference (n=1074/1153) | **`JL + Multi3`** | 1 | Zero human labels | 63.6 | 0.4926 [0.4737, 0.5108] | 0.4433 | 0.6287 | 0.6704 |
| Evidence Inference (n=1074/1153) | **`C_A768+JL + Multi3`** | 1 | Zero human labels | 63.6 | 0.4972 [0.4783, 0.5168] | 0.4510 | 0.6274 | 0.6769 |

**H4 Takeaway**: Native `locate-span` extracts ultra-short verbatim snippets (~7–12 tokens) via a separate second forward pass, which under-covers causal decision evidence (`J = -15.89 / -15.62`, `flip = 2.8–2.9%`) and long-form clause citations (`char F1 = 18.8%` on ContractNLI, `20.5%` on Evidence Inference). Within a single decision forward pass and zero human labels, `JL + Multi3` (`~59–64` tokens) achieves `J = +8.88 / +11.64` (`flip = 34.4–43.7%`, `keep = 88.5–91.3%`) and `char F1 = 57.5%` / `49.3%` (`FullCov = 41.5%` / `67.0%`).
