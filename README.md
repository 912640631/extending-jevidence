# Extending Jevidence: From Unit-Level Decision Attribution to Span-Level Evidence Extraction

[中文版 README](README.zh-CN.md)

[GS1-9B](https://github.com/bigai-nlco/GS1) predicts calibrated option probabilities for `(state, question, options)` in **one forward pass** without chain-of-thought generation. Building on [Jevidence](https://github.com/andrewncheng/jevidence) (`MIT`, `3f06928`) and [GS1](https://github.com/bigai-nlco/GS1) (`Apache-2.0`, `5fd6036`), this repository trains lightweight linear probes on frozen `GS1-9B` attention to both **rank context units** and **extract original-text evidence spans**—while clearly separating **training-free / automatic routes** from **opt-in human adaptation**.

```text
Input (state, question, options)
   └─► Frozen GS1-9B (1 forward) ─► Full-Attention Features ─► Linear Probe
                                                                   ├── unit    (ranked sentences / clauses)
                                                                   ├── single  (contiguous span, ≤ 64 tokens)
                                                                   └── multi3  (≤ 3 distributed segments, ≤ 64 tokens)
```

**What This Repository Adds**:
1. **Stronger decision attribution**: Enriches near-decision attention with GS1's role-aligned full attention (`<question>`, `<option_i>`, candidate diff, `<|decide|>`)—beating the trained `J3` baseline **even with zero training** (`0.5502` Pearson, `92.41%` AUROC)—and extends unit LOO to automatic deletion/retention joint supervision (significant gains on all 4 metrics across all features in a 996-question controlled ablation).
2. **Span-level original-text extraction**: Moves beyond pre-segmented unit ranking to token-level scoring and budgeted decoding (`Single64` / `Multi3`) mapped to exact character offsets in `state`; across 640 held-out documents (8 tasks), `Multi3` adds `+3.1` to `+6.8 ΔJ` over `Single64` for every frozen probe.
3. **Clear separation of automatic generalization vs. human adaptation**: All training-free and automatic routes use zero human evidence labels and generalize cleanly across tasks; product-oriented contiguous citation (`human_adaptation`) is physically isolated and opt-in.
4. **Cross-backbone generalization & paradigm validation**: Refitting the same 1-forward, zero-human-label pipeline on 3 heterogeneous backbones outside `GS1-9B` (`karpo-decision-12B` Gemma 4, pure-causal `StartLux-Decision-v1-9B`, and 4B `pplx-decider-flash-v1.3`) confirms `Multi3 > Single64` in **18/18** cells and `JL > J3` in **6/6** model-batch cells; on `pplx-decider-flash-v1.3`, 1-forward `JL + Multi3` strongly outperforms the native 2-forward supervised `locate-span` head on both behavioral `J` and human citation F1.

---

## 1. One Input, Three Granularities (Verified GS1-9B Output)

Input is plain JSONL with `state`, `question`, and `options` (`units`, `allowed`, and `option_keys` are optional; plain-text span extraction needs no pre-splitting). On the policy sample in [`examples/sample_requests.jsonl`](examples/sample_requests.jsonl) (*"Can a Standard tier account retain terminated archives for 90 days under a legal hold?"* → GS1-9B predicts **`No, Standard accounts are limited to 30 days and ineligible for legal hold.`**, `p = 1.0000`):

| Granularity | Method | Output from One Forward Pass |
|---|---|---|
| **Unit ranking** | `equal_weight_ca` *(training-free)* or `rich_attention` | **#1** `Section 4. Enterprise accounts may purchase an optional 90-day legal hold add-on; however, standard tier accounts are ineligible for legal hold extensions.`<br>**#2** `Section 3. Upon account termination, customer archives remain downloadable for 30 calendar days before permanent erasure.` |
| **Contiguous span** | `joint_single` (`JL-B` + Single64) | 1 contiguous 64-token excerpt (`[292:613]`) covering Section 3 & Section 4. |
| **Distributed spans** | `joint_multi` (`JL-B` + Multi3) | 3 non-overlapping segments totaling 64 tokens (`[70:166]`, `[292:415]`, `[482:571]`) pinpointing Standard tier terms, 30-day erasure, and legal-hold ineligibility. |

Exact verbatim outputs—including a multi-source `allowed`-region example and an unmentioned-question (`status: "insufficient_evidence"`) example—are saved in [`examples/expected_outputs.json`](examples/expected_outputs.json).

---

## 2. Installation & Quickstart

Installing the repository exposes `import attribution` and the `gs1-attr` CLI. Offline tests and weight checks run on **CPU with no model download**; live inference requires a GPU and local `GS1-9B` weights (see [upstream GS1](https://github.com/bigai-nlco/GS1)).

```bash
# Offline / CPU (tests, weight verification, offline evaluation)
pip install -e ".[dev]"
python scripts/export_weights.py && pytest -q

# Live GS1-9B GPU inference (adds tested runtime pins + upstream GS1)
pip install -e ".[gs1]"
pip install git+https://github.com/bigai-nlco/GS1.git@5fd6036
export ATTR_MODEL_DIR=/path/to/GS1-9B
```

```bash
gs1-attr --list-methods                                                    # list methods & supervision tags
gs1-attr examples/sample_requests.jsonl --method joint_single              # default contiguous span (auto)
gs1-attr examples/sample_requests.jsonl --method joint_multi               # best causal multi-span (auto)
gs1-attr examples/sample_requests.jsonl --method equal_weight_ca --decoder unit  # training-free unit ranking
```

```python
from attribution import AttributionEngine

engine = AttributionEngine(model_dir="/path/to/GS1-9B", device="cuda:0")
res = engine.extract(record, method="joint_multi", budget=64)
print(res.predicted_option, res.status, [(s.source, s.span, s.text) for s in res.segments])
```

---

## 3. Method Selection, GS1 Motivation & Generalization

**Why Rich Attention?** GS1-9B compiles requests into explicit `<state>`, `<question>`, `<option>`, and `<|decide|>` spans with segmented bidirectionality, uses only **8 sparse full-attention layers** (`3, 7, 11, 15, 19, 23, 27, 31`) as global token-to-token channels, and compares options via a native `CrossAttentionDecisionHead`. Extracting `[question, candidate_i, candidate_diff_i, decision]` (`C512`) from those 8 layers directly mirrors GS1's evidence-routing circuits; concatenating upstream `two_block(K=8)` gives `C_A768` (768-dim). The same role-aligned recipe transfers conceptually to other multiple-choice models exposing full attention (details in [`docs/methods.md`](docs/methods.md)).

| Goal | Method | Supervision | Human Labels? | Generalization Profile |
|---|---|---|---|---|
| **Zero-training baseline** (unit) | `equal_weight_ca` | **None** (`ones(768)` sum) | No | Lowest setup cost; zero training forwards (unit-verified) |
| **Upstream baseline** (unit) | `jevidence` (`J3`) | Auto unit LOO (256-dim) | No | Auto-refittable; strong broad unit AUROC |
| **Low-cost auto** (unit / span) | `rich_attention` (`C_A768`) | Auto unit LOO (768-dim) | No | Only unit-LOO teacher needed; strong Top-1 & spans |
| **Default contiguous span** | `joint_single` | Auto joint (`JL-B`, 512-dim) + Single64 | No | Unified probe; verified on 640 held-out docs |
| **Best causal decision attribution** | `joint_multi` | Auto joint (`JL-B`, 512-dim) + Multi3 | No | Highest behavioral `J` on both held-out batches |
| **Complete human-style citation** | `human_adaptation` | Auto `JL-B` + Human weights (`HUM`) | **Yes (opt-in)** | Strong in-domain excerpt gain; weaker OOD guarantee |

*`joint_single` and `joint_multi` share the same `JL-B` probe and differ only by decoder (`--decoder` overrides any preset). Human weights live exclusively under `weights/optional_human/`; deleting that folder leaves every automatic route intact. See [`docs/supervision_and_generalization.md`](docs/supervision_and_generalization.md).*

---

## 4. Key Results

<details>
<summary><b>Metrics Glossary</b> (Unit Pearson, Unit Q, N, D, J, Hit@1 / Recall@5 / AUROC, Char F1 / Coverage)</summary>

- **Unit Pearson ↑ / Unit Q ↑**: Per-question correlation with true unit LOO probability drops `dp_j = p_full[pred] - p_del_j[pred]`, and normalized top-unit drop `dp[argmax(score)] / max(dp)`.
- **Hit@1 / Recall@5 / AUROC ↑**: Unit-level alignment with human-annotated evidence on `jevidence_eval` (3,279 questions; **evaluation only**).
- **N ↑ (Necessity)**: Log-odds margin drop when **deleting** selected span(s) (`m_full - m_delete`).
- **D ↓ (Sufficiency Loss)**: Margin loss when **retaining only** selected span(s) (`m_full - m_retain`).
- **J ↑ (Combined Behavioral Score)**: Normalized `10 · (N - D) / c` (higher = both necessary and sufficient).
- **Char F1 / Full-Group Coverage ↑**: Character overlap F1 and share of items where every span in a human evidence group reaches ≥ 50% recall.

</details>

### Table 1: Unit-Level Attribution (`GS1-9B`, `loo_test` 349 & `jevidence_eval` 3,279)

| Method | Supervision | Unit Pearson ↑ | Unit Q ↑ | Hit@1 ↑ | Recall@5 ↑ | AUROC ↑ |
|---|---|---:|---:|---:|---:|---:|
| **`equal_weight_ca`** *(untrained)* | **None (training-free)** | 0.5502 | 0.7701 | 87.28% | **84.50%** | **92.41%** |
| `jevidence` (`J3`, 256-dim) | Auto LOO (2k) | 0.5028 | 0.7151 | 82.92% | 83.13% | 90.40% |
| `c512_ablation` (512-dim) | Auto LOO (2k) | 0.5610 | 0.7665 | 86.52% | 77.41% | 83.29% |
| `rich_attention` (`C_A768`, 768-dim) | Auto LOO (2k) | 0.5883 | 0.7974 | 88.35% | 81.28% | 86.61% |
| `joint_*` (`JL-B`, 512-dim) | Auto Joint Teacher (2k) | **0.6321** | **0.8441** | **89.08%** | 81.03% | 85.89% |

**Takeaway**: Zero-training `equal_weight_ca` already outperforms trained `J3` across the board; automatic joint training pushes causal faithfulness (`Pearson 0.6321`, `Q 0.8441`) and Top-1 (`89.08%`) highest.

<details>
<summary><b>Why train if equal-weight has 92.41% AUROC? + Controlled 996-Question Ablation</b></summary>

1. **Broad ranking vs. causal pivot**: GS1's native role attention gives `equal_weight_ca` strong broad AUROC (`92.41%`), while LOO/Joint training sharpens scores onto the single causal pivot unit (raising Pearson from `0.5502 → 0.6321` at the cost of secondary-unit recall). Equal-weight is also only verified on unit ranking on `GS1-9B`, not span behavior.
2. **Strict Feature × Supervision Ablation (996 identical train / 100 dev questions, same candidates & teachers)**: Because Table 1's `JL-B` used a 2,000-doc multi-domain auto pool while `J3`/`C_A768` used 2,000 LOO docs, we retrained all `2 × 3` cells on the exact same 996 questions. Switching `LOO → Joint` improves **all 4 metrics** on all 3 features (`Pearson +0.0185..+0.0755`, `Hit@1 +1.08..+3.43pp`, `Recall@5 +1.94..+5.57pp`, `AUROC +1.31..+4.79pp`, all 95% CIs exclude 0), with `Joint + C_A768` reaching `0.5953` Pearson and `Joint + two_block` reaching `92.93%` AUROC. Full table in [`docs/analysis/controlled_ablation.md`](docs/analysis/controlled_ablation.md).
3. **Cross-backbone reliability**: Training-free equal-weight strength holds across all three Qwen3.5 backbones (`87.3%–89.2%` Hit@1) but drops sharply to `66.5%` on Gemma 4 (`karpo-decision-12B`), where 1k automatic fitting recovers `88.6%` Hit@1 and lifts Multi3 `J` from `7.07` to `11.16` (see Table 4).

</details>

### Table 2: Controlled Scoring × Decoding Span Attribution (Budget ≤ 64, 8 Held-Out Tasks)

Task-equal macro `J ↑` on two independent 320-document held-out batches (**Batch A / `fresh 320`** and **Batch B / `replica 320`**):

| Probe | Single64 (Batch A / B) | Multi3 (Batch A / B) | Multi3 Gain ΔJ (Batch A / B) |
|---|---:|---:|---:|
| `jevidence` (`J3`) | 1.446 / 2.941 | 4.561 / 6.186 | +3.115 / +3.245 |
| `rich_attention` (`C_A768`) | **5.785** / 6.622 | 10.042 / 13.042 | +4.257 / +6.420 |
| **`joint_*` (`JL-B`)** | 5.205 / **6.754** | **11.975 / 13.157** | **+6.770 / +6.402** |
| Controls: Random / Head / Tail | -11.457 / -8.758 / -7.979 *(A)* | -12.289 / -12.468 / -6.888 *(B)* | — |

**Takeaway**: `Multi3` improves behavioral attribution across every frozen probe in both batches (all 95% CIs exclude 0), and `JL-B + Multi3` achieves the best overall `J` (superseding the historical `Both_G` reference).

<details>
<summary><b>Full N / D Breakdown, Historical Both_G Reference & Excerpt Trade-Off</b></summary>

| Probe + Decoder | Batch A (J / N / D) | Batch B (J / N / D) |
|---|---:|---:|
| `jevidence` + Single64 | 1.446 / 1.358 / 0.969 | 2.941 / 1.471 / 0.910 |
| `jevidence` + Multi3 | 4.561 / 1.589 / 0.811 | 6.186 / 1.829 / 0.890 |
| `rich_attention` + Single64 | 5.785 / 1.634 / 0.567 | 6.622 / 1.674 / 0.539 |
| `rich_attention` + Multi3 | 10.042 / 1.953 / 0.362 | 13.042 / 2.239 / 0.239 |
| `joint_single` (`JL-B`) | 5.205 / 1.575 / 0.549 | 6.754 / 1.657 / 0.542 |
| `joint_multi` (`JL-B`) | **11.975 / 2.050 / 0.139** | **13.157 / 2.205 / 0.191** |
| `both_g_ref` + Single64 / Multi3 | 4.606 / 10.433 *(J)* | 5.751 / 12.693 *(J)* |

On 2,116 decision-correct questions with gold excerpts, `Multi3` raises behavioral `J` (`+6.624`) while lowering contiguous Char F1 (`55.85% → 53.54%`) and Full-Group Coverage (`33.23% → 21.38%`), motivating opt-in human adaptation below.

</details>

### Table 3: Optional Human Adaptation (`human_adaptation`, Opt-In)

ContractNLI + Evidence Inference original test positives (`n = 2,341`; `HUM` trained on ContractNLI, Evidence Inference, and MultiRC human evidence):

| Method | Char F1 ↑ | Full-Group Coverage ↑ |
|---|---:|---:|
| `joint_single` (`JL-B`, pure auto) | 52.9% | 28.6% |
| **`human_adaptation` (`JL+HUM@1.0`, opt-in)** | **56.6%** | **33.4%** |

### Table 4: Cross-Backbone Method Generalization (3 Heterogeneous Models, 1k Controlled Auto Pool)

To test **method portability** (refitting lightweight probes with zero human labels and `c_scale` margin calibration—no cross-backbone weight transfer), we ran the full pipeline on three models outside `GS1-9B` (reference adapters in [`examples/cross_backbone_adapters/`](examples/cross_backbone_adapters/); cross-backbone probe weights are not redistributed):

| Backbone (Architecture & Mask) | Training-Free `eq_ca` Hit@1 | Unit `C_A768` vs `J3` (ΔPearson / ΔHit@1) | `fresh_320` `J`: `J3` / `C_A768` / `JL` (M3) | `replica_320` `J`: `J3` / `C_A768` / `JL` (M3) | `Multi3 − Single64` (`JL` ΔJ, A / B) |
|---|---:|---|---|---|---|
| **`karpo-decision-12B`** *(Gemma 4 12B, 40 sliding + 8 full, bidirectional)* | **66.5%** *(JL 88.6%)* | **+0.0113** / **+3.05pp** | 8.35 / 8.46 / **11.00** *(11.16\*)* | 8.43 / 10.06 / **12.03** *(13.12\*)* | **+3.78** / **+4.42** |
| **`StartLux-Decision-v1-9B`** *(Qwen3.5 9B, pure causal)* | **88.7%** *(JL 89.4%)* | **+0.1315** / **+8.11pp** | 4.36 / 7.20 / **7.00** *(7.51\*)* | 5.31 / 7.59 / **8.67** *(7.96\*)* | **+3.32** / **+4.11** |
| **`pplx-decider-flash-v1.3`** *(Qwen3.5 4B, global non-causal)* | **89.2%** *(JL 90.7%)* | -0.0081 / +0.40pp | 5.33 / 7.29 / **7.89** *(8.52\*)* | 5.93 / 8.95 / **10.21** *(10.44\*)* | **+3.21** / **+4.67** |

*\*Values in parentheses show `C_A768 + JL` (Multi3). Raw `J` scales depend on each model's temperature/`c_scale` and are compared strictly within each backbone.*

**Takeaway**: `Multi3` improves behavioral `J` over `Single64` in **18/18** cells (3 models × 2 batches × 3 probes, all 95% CIs exclude 0), and `JL` beats `J3` in **6/6** model-batch cells (`+2.56` to `+4.28 ΔJ`). Complete unit, block-diagnostic, and CI tables are in [`docs/analysis/cross_backbone_generalization.md`](docs/analysis/cross_backbone_generalization.md).

**Backbone Family Contrast (Qwen3.5 vs. Gemma 4) & Why Automatic Fitting Matters**: Across all three Qwen3.5 (`24 linear + 8 full`) backbones (`GS1-9B`, `StartLux-9B`, `pplx-4B`), training-free `equal_weight_ca` works strongly out of the box (`87.3%–89.2%` Hit@1, `92.4%–94.4%` AUROC) regardless of scale, mask, or readout head. By contrast, on Gemma 4 (`40 sliding + 8 full`, `karpo-decision-12B`), training-free `equal_weight_ca` drops to `66.5%` Hit@1 (still `+20.1pp` over training-free `two_block` at `46.5%`). Crucially, the attribution signal is not absent—fitting a 1k zero-human-label linear probe immediately closes the gap to `86.3%` (`C_A768`) / `88.6%` (`JL`) Hit@1 and lifts `fresh_320` Multi3 `J` from `7.07` (training-free) to `11.00–11.16`. Block diagnostics indicate stronger head/role heterogeneity and sign cancellation across `karpo-12B`'s 8 global layers than in Qwen3.5's sparse full-attention layers (observed on a single Gemma 4 decision model alongside its sliding-window hybrid layout and training recipe, so we avoid single-variable causal attribution). Practically, **training-free `equal_weight_ca` is a strong zero-cost starting point on Qwen3.5-family backbones, whereas lightweight automatic fitting (`LOO` / `JL`) is essential for reliable generalization to heterogeneous backbone families.**

### Table 5: System-Level Comparison vs. Native Supervised `locate-span` (`pplx-decider-flash-v1.3`)

On identical decision-correct items of `pplx-decider-flash-v1.3`, we compare 1-forward zero-human-label linear probes (`B = 64`) against the model's native 2-forward supervised `locate-span` adapter (LoRA + SpanHead, best template at natural length):

| Method | Forwards | Human Labels | Mean Tokens | `fresh_320` / `replica_320` `J ↑` | ContractNLI `char F1 / FullCov ↑` | Evidence Inference `char F1 / FullCov ↑` |
|---|---:|---|---:|---:|---:|---:|
| Native `locate-span` (best template) | 2 | Supervised head | 7–11 | -15.89 / -15.62 | 18.8% / 11.4% | 20.5% / 18.7% |
| `JL + Single64` *(ours)* | 1 | **Zero** | 59–64 | +4.89 / +6.32 | 57.1% / 34.8% | **50.0%** / 62.9% |
| **`JL + Multi3` *(ours)*** | **1** | **Zero** | 59–64 | **+8.88 / +11.64** | **57.5% / 41.5%** | 49.3% / **67.0%** |
| **`C_A768+JL + Multi3` *(ours)*** | **1** | **Zero** | 59–64 | **+9.31 / +11.56** | 56.6% / 38.4% | 49.7% / **67.7%** |

### Table 6: Domain Fine-Tuned Chinese Long-Text & FP8 Generalization (`Elephant1`)

To validate downstream deployment beyond English general-purpose BF16 benchmarks, we ran the same 1-forward zero-human-label pipeline on **`Elephant1`** (domain fine-tuned Qwen3.5-9B, `block_bidirectional` + 7-way `slot_lm`, **TorchAO FP8 W8A8**) under a binary anomaly criterion (`pred != normal`, `c_scale_abnormal = 3.8125`). Probes are fitted **only on the natural long-text pool** (370 train / 92 dev) and evaluated on both natural long texts (Track A) and disjoint synthetic normal+abnormal needle sets with exact `gold_spans` (Track B); proprietary texts and domain probe weights are not redistributed:

| Evaluation Track | Method (`B = 64` unless noted) | `J ↑` | `flip_to_normal ↑` | `keep_abnormal ↑` | `Char F1 / FullCov ↑` |
|---|---|---:|---:|---:|---:|
| **Track A: Natural Long Texts** (`n = 206`) | `random` / `eq_ca` (M3) | -1.10 / -0.04 | 6.3% / 20.4% | 49.0% / 79.6% | — |
| **Track A: Natural Long Texts** (`n = 206`) | `J3` / `C_A768` / `JL` (M3) | 0.53 / 0.72 / 0.74 | 26.7% / 32.0% / 30.1% | 90.3% / 94.7% / 94.7% | — |
| **Track A: Natural Long Texts** (`n = 206`) | **`C_A768+JL + Multi3`** (`B=64` / `B=128`) | **0.89** / **1.10** | **34.0%** / **41.8%** | **94.7%** / **97.6%** | — |
| **Track B-1: Single-Needle** (`n = 247`, 6 cats) | `random` / **`C_A768+JL + Multi3`** | -2.11 / **3.20** *(3.38 S64)* | 15.4% / **99.6%** | 13.8% / **96.8%** *(98.4% S64)* | 0.085 / **0.521 (100.0%)** |
| **Track B-2: Multi-Needle** (`n = 120`, 2–3 spans) | `C_A768+JL + Single` / **`Multi3`** | 1.25 / **3.41** | 38.3% / **98.3%** | 97.5% / **100.0%** | 0.351 (0%) / **0.683 (84.2%)** |
| **Sliding Window (`> 2048` tok)** (`n = 67`) | **`JL + Multi3`** (`B=64` / `B=128`) | **0.47** / **0.59** | **19.4%** / **22.4%** | **92.5%** / **97.0%** | — |

**Takeaway**: Combined with Tables 4–5, **`C_A768 + JL` (`--mode joint --feature-mode rich_ca768 --two-block-k 8`) + `Multi3`** is the recommended pure-automatic recipe for cross-backbone and custom-domain refitting (`JL_m3 - eq_ca_m3 = +0.78 [+0.61, +0.95]` on Track A; `Multi3 - Single = +1.77 [+1.53, +2.01]` on Track B-2). Full details are in [`docs/analysis/domain_finetuned_generalization.md`](docs/analysis/domain_finetuned_generalization.md); reusable Chinese unit splitting (`attribution.data.zh_units.split_zh_units`) and the generic synthetic needle builder ([`examples/build_synthetic_needle_eval.py`](examples/build_synthetic_needle_eval.py)) are included.

---

## 5. Custom Training, Docs & License

To train an automatic probe on your own JSONL data (zero human labels):
`scripts/prepare_data.py` → `scripts/generate_supervision.py` → `scripts/extract_features.py` → `scripts/train_probe.py` (full commands in [`docs/reproduction.md`](docs/reproduction.md)).

- [`docs/methods.md`](docs/methods.md) — GS1 architectural motivation, feature layout, joint supervision & DP decoding
- [`docs/supervision_and_generalization.md`](docs/supervision_and_generalization.md) — Supervision taxonomy & cross-backbone portability
- [`docs/reproduction.md`](docs/reproduction.md) — End-to-end reproduction & custom training commands
- [`docs/data_and_licensing.md`](docs/data_and_licensing.md) — External datasets, deduplication rules & why raw texts are excluded
- [`docs/analysis/controlled_ablation.md`](docs/analysis/controlled_ablation.md) — Complete Feature × Supervision & Scoring × Decoding tables
- [`docs/analysis/cross_backbone_generalization.md`](docs/analysis/cross_backbone_generalization.md) — Cross-backbone validation (Table 4), `C512` causal diagnostics & `locate-span` comparison (Table 5)
- [`docs/analysis/domain_finetuned_generalization.md`](docs/analysis/domain_finetuned_generalization.md) — Downstream Chinese fine-tuned FP8 generalization on `Elephant1` (Table 6), dual-track evaluation & sliding-window slice
- [`examples/cross_backbone_adapters/`](examples/cross_backbone_adapters/) — Frozen reference `BackboneProtocol` adapters for `karpo-12B`, `StartLux-9B`, and `pplx-4B`
- [`docs/analysis/equal_weight_and_steps.md`](docs/analysis/equal_weight_and_steps.md) & [`docs/analysis/negative_results_and_limits.md`](docs/analysis/negative_results_and_limits.md) — Step trajectory, position bias & failure modes

Released under [Apache-2.0](LICENSE); upstream licenses and dataset notices are in [`THIRD_PARTY.md`](THIRD_PARTY.md).
