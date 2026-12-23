# DeciSpan: Single-Forward, Zero-Human-Label Decision Attribution and Evidence Span Extraction

[中文版 README](README.zh-CN.md) · `Apache-2.0` · `Python >= 3.11` · `Zero Human Labels (Default)`

Single-forward decision models predict calibrated option probabilities from a structured prompt `(context, query/task, options)` in **one forward pass** without chain-of-thought generation. Building on [Jevidence](https://github.com/andrewncheng/jevidence) (`MIT`, `3f06928`) and initially inspired by [GS1](https://github.com/bigai-nlco/GS1) (`Apache-2.0`, `5fd6036`), **DeciSpan** extracts lightweight linear probes (6–19 KB) from frozen global attention layers to both **rank context units** and **extract exact original-text evidence spans** in the same single forward pass. Structurally, DeciSpan does **not** depend on GS1's prompt schema or XML tags: it only requires identifiable functional role token spans and global attention layers (`BackboneProtocol`), uses **zero human evidence labels** across all default routes, and generalizes across heterogeneous decision backbones, languages, and FP8 quantization.

```text
Input (context, query/task, options)
   └─► Frozen Decision Backbone (1 forward) ─► Role-Aligned Rich Attention (RichAttn, 6·LH)
                                                      └─► Linear Probe (6–19 KB)
                                                            ├── unit     (ranked sentences / clauses)
                                                            ├── single   (contiguous span, ≤ 64 tokens)
                                                            └── multi3   (≤ 3 distributed segments, ≤ 64 tokens)
```

**Core Contributions**:
1. **Backbone-agnostic Role-Aligned Rich Attention (`RichAttn`) & Automatic Joint Supervision (`Auto-Joint`)**: Enriches near-decision attention (`TwoBlock`, `2·LH`) with four role-aligned global attention blocks (`RoleAttn`, `4·LH`: query, predicted option, option contrast, and decision readout) for a `6·LH` representation (`768`-dim on 128-head models). On clean public benchmarks with Qwen3.5-family backbones, even **zero-training equal-weight summation (`zero_shot_rich`)** beats the trained upstream Jevidence baseline (`0.5502` Pearson, `92.41%` AUROC on GS1-9B). Pairing `RichAttn` with automatic deletion/retention joint supervision (`Auto-Joint`) forms our unified default recipe—and proves decisive on span attribution (`+2.5` to `+4.3 ΔJ` over zero-shot on GS1-9B), cross-architecture porting (Gemma 4), and domain fine-tuned FP8 Chinese long texts (`J: -0.04 → +0.89`).
2. **Original-text span extraction without pre-splitting**: Moves beyond pre-segmented unit ranking to token-level scoring and exact budgeted decoding (`Single64` / `Multi3`) mapped deterministically to character offsets in the original text. Across 640 held-out documents (8 tasks), `Multi3` improves behavioral attribution score `J` by **`+3.1` to `+7.5`** over `Single64` for every frozen scorer—including training-free `zero_shot_rich`.
3. **Cross-backbone generality & outperforming native supervised span heads**: Refitting the same 1-forward, zero-human-label recipe on 3 heterogeneous backbones outside `GS1-9B` (`karpo-decision-12B` Gemma 4, pure-causal `StartLux-Decision-v1-9B`, and 4B `pplx-decider-flash-v1.3`) confirms `Multi3 > Single64` in **18/18** cells and `Auto-Joint > TwoBlock Auto-LOO` in **6/6** model-batch cells. On `pplx-decider-flash-v1.3`, 1-forward `RichAttn + Auto-Joint + Multi3` strongly outperforms the native 2-forward supervised `locate-span` head on behavioral `J`, Precision, Recall, and Char F1.
4. **Strict separation of automatic attribution vs. optional human citation**: Every default and recommended route uses zero human evidence labels; product-oriented contiguous citation (`human_citation`) is physically isolated under `weights/optional_human/` and opt-in only.

---

## 1. One Forward Pass, Three Granularities (Verified GS1-9B Output)

For the shipped `GS1-9B` reference adapter, input is plain JSONL with `state`, `question`, and `options` (`units`, `allowed`, and `option_keys` are optional; plain-text span extraction needs no pre-splitting). On the policy sample in [`examples/sample_requests.jsonl`](examples/sample_requests.jsonl) (*"Can a Standard tier account retain terminated archives for 90 days under a legal hold?"* → GS1-9B predicts **`No, Standard accounts are limited to 30 days and ineligible for legal hold.`**, `p = 1.0000`):

| Granularity | Method | Output from the Same Single Forward Pass |
|---|---|---|
| **Unit ranking** | `zero_shot_rich` *(training-free)* or `rich_joint_multi --decoder unit` | **#1** `Section 4. Enterprise accounts may purchase an optional 90-day legal hold add-on; however, standard tier accounts are ineligible for legal hold extensions.`<br>**#2** `Section 3. Upon account termination, customer archives remain downloadable for 30 calendar days before permanent erasure.` |
| **Contiguous span** | `rich_joint_single` *(default `RichAttn + Auto-Joint` + Single64)* | 1 contiguous 64-token excerpt (`[267:571]`) covering Section 3 & Section 4. |
| **Distributed spans** | `rich_joint_multi` *(default `RichAttn + Auto-Joint` + Multi3)* | 3 non-overlapping segments totaling 64 tokens (`[70:166]`, `[292:415]`, `[485:571]`) pinpointing Standard tier terms, 30-day erasure, and legal-hold ineligibility. |

Exact verbatim outputs—including a multi-source `allowed`-region example and an unmentioned-question (`status: "insufficient_evidence"`) example—are saved in [`examples/expected_outputs.json`](examples/expected_outputs.json).

---

## 2. Installation & Quickstart

Installing the repository exposes `import decispan` and the `decispan` CLI. Offline tests and SHA256 weight verification run on **CPU with no model download**; live inference requires a local checkpoint (e.g., `GS1-9B`, see [upstream GS1](https://github.com/bigai-nlco/GS1)).

```bash
# Offline / CPU (tests, weight verification, offline evaluation)
pip install -e ".[dev]"
python scripts/export_weights.py && pytest -q

# Live GS1-9B inference (tested runtime pins + upstream GS1)
pip install -e ".[gs1]"
pip install git+https://github.com/bigai-nlco/GS1.git@5fd6036
export ATTR_MODEL_DIR=/path/to/GS1-9B
```

```bash
decispan --list-methods                                                          # list methods & supervision tags
decispan examples/sample_requests.jsonl                                          # default: rich_joint_multi (RichAttn + Auto-Joint + Multi3)
decispan examples/sample_requests.jsonl --method rich_joint_single               # default contiguous span (Single64)
decispan examples/sample_requests.jsonl --method zero_shot_rich --decoder unit   # training-free unit ranking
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

*(See [`examples/quickstart.py`](examples/quickstart.py) for a full runnable script over `sample_requests.jsonl`.)*

---

## 3. Method Overview & Selection Guide

**Why Role-Aligned Rich Attention (`RichAttn`)?** Across heterogeneous single-forward decision models (whether hybrid `linear + full` like Qwen3.5 or `sliding + full` like Gemma 4, bidirectional or pure causal, cross-attention or linear/vocab readout), sparse global full-attention layers (`L` layers × `H` heads) carry token-to-token evidence from context tokens to functional decision roles. While GS1's `(state, question, options)` layout and `CrossAttentionDecisionHead` provided the initial design inspiration, the feature construction itself is **architecture- and template-agnostic**: any backbone that exposes token spans for `(context, query/task, candidate options, decision readout)` via `BackboneProtocol` yields:
- **`RoleAttn` (`4·LH` dims; 512 on 128-head models)**: `[query_row, candidate_row, candidate_diff, decision_row]` conditioned on the predicted option.
- **`TwoBlock` (`2·LH` dims; 256 on 128-head models)**: upstream Jevidence near-decision attention (`decision_row` + mean over the preceding `K` tokens).
- **`RichAttn` (`6·LH` dims; 768 on 128-head models)**: concatenation of `RoleAttn` and `TwoBlock(K=8)`.

Combining `RichAttn` with automatic deletion/retention/boundary joint supervision (`Auto-Joint`) is our unified default recipe for both out-of-the-box `GS1-9B` inference and cross-backbone / custom-domain refitting (details in [`docs/methods.md`](docs/methods.md); internal artifact/JSON key mappings are in [`docs/reproduction.md`](docs/reproduction.md#terminology-and-artifact-id-mapping)).

| Goal | Public Method | Feature + Supervision + Decoder | Human Labels? | Notes |
|---|---|---|---|---|
| **Default distributed attribution** | **`rich_joint_multi`** | `RichAttn + Auto-Joint + Multi3` | No | Unified default recipe; strongest causal multi-span attribution |
| **Default contiguous span** | **`rich_joint_single`** | `RichAttn + Auto-Joint + Single64` | No | Shares the exact same `rich_joint_768` probe; 1 readable excerpt |
| **Zero-training baseline** | `zero_shot_rich` | `RichAttn` (Zero-Shot `ones` sum) | No | Zero setup cost; strong out of the box on clean Qwen3.5 benchmarks |
| **Low-teacher-cost auto** | `rich_loo` | `RichAttn + Auto-LOO` | No | Only unit-LOO teacher needed; strong Top-1 & spans |
| **Upstream baseline** | `jevidence_loo` | `TwoBlock + Auto-LOO` | No | Upstream Jevidence reproduction; strong broad unit AUROC |
| **Complete human-style citation** | `human_citation` | `RoleAttn + Auto-Joint + Human` | **Yes (opt-in)** | Physically isolated under `weights/optional_human/`; in-domain citation boost |

*Ablation probes `decision_joint` (`RoleAttn + Auto-Joint`) and `decision_loo` (`RoleAttn + Auto-LOO`) are also shipped for controlled feature-dimension comparisons. Deleting `weights/optional_human/` leaves every automatic route intact. See [`docs/supervision_and_generalization.md`](docs/supervision_and_generalization.md).*

---

## 4. Key Experimental Results

**Quick Metric Guide**:
- **Unit Pearson ↑ / Unit Q ↑**: Correlation with true leave-one-out (LOO) probability drops `dp_j = p_full - p_del_j` and normalized top-unit drop `dp[argmax] / max(dp)`.
- **Hit@1 / Recall@5 / AUROC ↑**: Unit-level alignment with human-annotated evidence on `jevidence_eval` (3,279 questions; **evaluation only**).
- **N ↑ / D ↓ / J ↑**: Behavioral **Necessity** (`m_full - m_delete`), **Sufficiency Loss** (`m_full - m_retain`), and normalized combined score **`J = 10 · (N - D) / c`** (higher = both necessary and sufficient).
- **Char F1 / Full-Group Coverage ↑**: Character overlap F1 and share of items where every span in a human evidence group reaches ≥ 50% recall.

### Table 1: Unit-Level Attribution (`GS1-9B`, `loo_test` 349 & `jevidence_eval` 3,279)

| Public Method | Feature + Supervision | Unit Pearson ↑ | Unit Q ↑ | Hit@1 ↑ | Recall@5 ↑ | AUROC ↑ |
|---|---|---:|---:|---:|---:|---:|
| **`zero_shot_rich`** *(untrained)* | `RichAttn` + **Zero-Shot** | 0.5502 | 0.7701 | 87.28% | **84.50%** | **92.41%** |
| `jevidence_loo` *(upstream baseline)* | `TwoBlock` + Auto-LOO (2k) | 0.5028 | 0.7151 | 82.92% | 83.13% | 90.40% |
| `decision_loo` *(ablation)* | `RoleAttn` + Auto-LOO (2k) | 0.5610 | 0.7665 | 86.52% | 77.41% | 83.29% |
| `rich_loo` | `RichAttn` + Auto-LOO (2k) | 0.5883 | 0.7974 | 88.35% | 81.28% | 86.61% |
| `decision_joint` *(ablation)* | `RoleAttn` + Auto-Joint (2k) | **0.6321** | 0.8441 | **89.08%** | 81.03% | 85.89% |
| **`rich_joint_*`** *(default)* | `RichAttn` + Auto-Joint (2k) | 0.6292 | **0.8463** | 88.50% | 80.24% | 85.32% |

**Why train a probe when `zero_shot_rich` already reaches 92.41% AUROC on public units?**
1. **Causal pivot & span faithfulness on `GS1-9B`**: Training sharpens attention onto the causal decision pivot—lifting unit Pearson (`0.5502 → 0.63`) and `Q` (`0.7701 → 0.8463`), and delivering **`+3.3` to `+4.3 ΔJ`** on `Single64` and **`+2.5` to `+3.9 ΔJ`** on `Multi3` span attribution (Table 2).
2. **Essential under domain shift, FP8 quantization, and non-Qwen architectures**: On public Qwen3.5 unit benchmarks, zero-shot and trained probes look close; however, on **domain fine-tuned FP8 Chinese natural long texts (`Elephant1-Ad`, Table 6)**, zero-shot degrades to `J = -0.04` (`keep_ad = 79.6%`) while `RichAttn + Auto-Joint` reaches **`J = +0.89`** (`keep_ad = 94.7%`), and scales to **`J = 1.178`** (`flip = 51.3%`, `keep_ad = 97.6%`) across 3,622 held-out natural ad documents. Likewise, on **Gemma 4 (`karpo-12B`, Table 4)**, zero-shot drops to `66.5%` Hit@1 (`J = 7.07`) and 1k automatic fitting immediately recovers `88.6%` Hit@1 (`J = 11.16`).

<details>
<summary><b>Strict 996-Question Controlled 2×3 Feature × Supervision Ablation</b></summary>

With identical 996 train / 100 dev questions, candidates, and teacher responses, switching `Auto-LOO → Auto-Joint` improves **all 4 metrics** on all 3 features (`Pearson +0.0185..+0.0755`, `Hit@1 +1.08..+3.43pp`, `Recall@5 +1.94..+5.57pp`, `AUROC +1.31..+4.79pp`; all 95% CIs exclude 0), with **`RichAttn + Auto-Joint`** beating `RoleAttn + Auto-Joint` on every metric (`Pearson 0.5953`, `Q 0.8137`, `Hit@1 88.33%`). Full table in [`docs/analysis/controlled_ablation.md`](docs/analysis/controlled_ablation.md).

</details>

### Table 2: Controlled Scoring × Decoding Span Attribution (`GS1-9B`, Budget ≤ 64, 8 Held-Out Tasks)

Task-equal macro behavioral score `J ↑` on two independent 320-document held-out batches (**Batch A** and **Batch B**):

| Scorer (Public Method) | Single64 (Batch A / B) | Multi3 (Batch A / B) | Multi3 Gain ΔJ (Batch A / B) |
|---|---:|---:|---:|
| `zero_shot_rich` (`RichAttn`, Zero-Shot) | 1.138 / 3.395 | 8.606 / 9.102 | **+7.468** / +5.707 |
| `jevidence_loo` (`TwoBlock + Auto-LOO`) | 1.446 / 2.941 | 4.561 / 6.186 | +3.115 / +3.245 |
| `rich_loo` (`RichAttn + Auto-LOO`) | **5.785** / 6.622 | 10.042 / 13.042 | +4.257 / **+6.420** |
| `decision_joint` (`RoleAttn + Auto-Joint`) | 5.205 / **6.754** | **11.975 / 13.157** | +6.770 / +6.402 |
| **`rich_joint_*` (`RichAttn + Auto-Joint`, default)** | 5.409 / 6.645 | 11.132 / 12.958 | +5.723 / +6.313 |
| Same-budget controls: Random / Head / Tail | -11.457 / -8.758 / -7.979 *(A)* | -12.289 / -12.468 / -6.888 *(B)* | — |

**Takeaway**: `Multi3` improves behavioral attribution across every frozen scorer in both batches—including training-free `zero_shot_rich` (`+7.468 [+5.557, +9.322]` on Batch A, `+5.707 [+3.551, +7.942]` on Batch B; all 95% CIs exclude 0). Even on `GS1-9B`, automatic joint training improves substantially over `zero_shot_rich` (`+4.27 / +3.25` on `Single64`; `+2.53 / +3.86` on `Multi3`). **Why default `RichAttn` over `RoleAttn`?** Although `RoleAttn + Auto-Joint` slightly edges `RichAttn + Auto-Joint` on `GS1-9B`, `RichAttn` prevents the `RoleAttn` LOO drop on `pplx-4B` (Table 4) and achieves stronger cross-backbone and downstream generalization (`karpo-12B` Batch B `13.12` vs `12.03`; `Elephant1-Ad` Track A `0.89` vs `0.74`).

<details>
<summary><b>Full N / D Breakdown & Contiguous Citation Trade-Off</b></summary>

| Scorer + Decoder | Batch A (J / N / D) | Batch B (J / N / D) |
|---|---:|---:|
| `zero_shot_rich` + Single64 | 1.138 / 1.329 / 0.891 | 3.395 / 1.536 / 0.883 |
| `zero_shot_rich` + Multi3 | 8.606 / 1.725 / 0.376 | 9.102 / 1.928 / 0.547 |
| `jevidence_loo` + Single64 | 1.446 / 1.358 / 0.969 | 2.941 / 1.471 / 0.910 |
| `jevidence_loo` + Multi3 | 4.561 / 1.589 / 0.811 | 6.186 / 1.829 / 0.890 |
| `rich_loo` + Single64 | 5.785 / 1.634 / 0.567 | 6.622 / 1.674 / 0.539 |
| `rich_loo` + Multi3 | 10.042 / 1.953 / 0.362 | 13.042 / 2.239 / 0.239 |
| `decision_joint` + Single64 | 5.205 / 1.575 / 0.549 | 6.754 / 1.657 / 0.542 |
| `decision_joint` + Multi3 | 11.975 / 2.050 / 0.139 | 13.157 / 2.205 / 0.191 |
| **`rich_joint_single` (`RichAttn + Auto-Joint`)** | 5.409 / 1.622 / 0.571 | 6.645 / 1.653 / 0.551 |
| **`rich_joint_multi` (`RichAttn + Auto-Joint`)** | 11.132 / 1.963 / 0.165 | 12.958 / 2.212 / 0.224 |

On 2,116 decision-correct questions with gold excerpts, `Multi3` raises behavioral `J` (`+6.624`) while lowering contiguous Char F1 (`55.85% → 53.54%`) and Full-Group Coverage (`33.23% → 21.38%`), motivating optional `human_citation` below.

</details>

### Table 3: Optional Human Citation Adaptation (`human_citation`, Opt-In)

ContractNLI + Evidence Inference test positives (`n = 2,341`; human weights trained on ContractNLI, Evidence Inference, and MultiRC human evidence and physically isolated under `weights/optional_human/`):

| Method | Char F1 ↑ | Full-Group Coverage ↑ |
|---|---:|---:|
| Pure automatic (`Single64`, zero human labels) | 52.9% | 28.6% |
| **`human_citation` (`opt-in`, human-adapted)** | **56.6%** | **33.4%** |

### Table 4: Cross-Backbone Method Generalization (3 Heterogeneous Models, 1k Auto Pool)

Refitting lightweight probes with zero human labels and `c_scale` margin calibration—no cross-backbone weight transfer (reference adapters in [`examples/cross_backbone_adapters/`](examples/cross_backbone_adapters/); cross-backbone probe weights are not redistributed):

| Backbone (Architecture & Mask) | Zero-Shot `RichAttn` Hit@1 | Unit `RichAttn` vs `TwoBlock` (ΔPearson / ΔHit@1) | Batch A `Multi3 J`: `TwoBlock+LOO` / `RichAttn+LOO` / `RichAttn+Joint` | Batch B `Multi3 J`: `TwoBlock+LOO` / `RichAttn+LOO` / `RichAttn+Joint` | `Multi3 − Single64` (`Auto-Joint` ΔJ, A / B) |
|---|---:|---|---|---|---|
| **`karpo-decision-12B`** *(Gemma 4 12B, 40 sliding + 8 full, bidirectional)* | **66.5%** *(Joint 88.6%)* | **+0.0113** / **+3.05pp** | 8.35 / 8.46 / **11.16** *(11.00 Role)* | 8.43 / 10.06 / **13.12** *(12.03 Role)* | **+3.78** / **+4.42** |
| **`StartLux-Decision-v1-9B`** *(Qwen3.5 9B, pure causal)* | **88.7%** *(Joint 89.4%)* | **+0.1315** / **+8.11pp** | 4.36 / 7.20 / **7.51** *(7.00 Role)* | 5.31 / 7.59 / **7.96** *(8.67 Role)* | **+3.32** / **+4.11** |
| **`pplx-decider-flash-v1.3`** *(Qwen3.5 4B, global non-causal)* | **89.2%** *(Joint 90.7%)* | -0.0081 / +0.40pp | 5.33 / 7.29 / **8.52** *(7.89 Role)* | 5.93 / 8.95 / **10.44** *(10.21 Role)* | **+3.21** / **+4.67** |

*\*Raw `J` scales depend on each model's temperature/`c_scale` and are compared strictly within each backbone. Values in parentheses (`Role`) show the 512-dim `RoleAttn + Auto-Joint` ablation. Complete unit, block-diagnostic, and CI tables are in [`docs/analysis/cross_backbone_generalization.md`](docs/analysis/cross_backbone_generalization.md).*

**Takeaway**: `Multi3` beats `Single64` in **18/18** cells (all 95% CIs exclude 0), and `Auto-Joint` beats `TwoBlock + Auto-LOO` in **6/6** model-batch cells (`+2.56` to `+4.28 ΔJ`). **Qwen3.5 vs. Gemma 4 contrast**: `zero_shot_rich` works out of the box across all three Qwen3.5 backbones (`87.3%–89.2%` Hit@1), whereas on Gemma 4 (`karpo-12B`) head/role heterogeneity causes zero-shot to drop to `66.5%`—and 1k automatic fitting immediately recovers `88.6%` Hit@1 and `J = 11.16`.

### Table 5: Paradigm Comparison vs. Native Supervised `locate-span` (`pplx-decider-flash-v1.3`)

On identical decision-correct items of `pplx-decider-flash-v1.3`, we compare 1-forward zero-human-label linear probes (`B = 64`) against the model's native 2-forward supervised `locate-span` adapter (LoRA + SpanHead, best template at its **natural full output length** without truncation):

| Method | Forwards | Human Labels | Mean Tokens | Batch A / B `J ↑` | ContractNLI `F1 (P / R) / FullCov ↑` | Evidence Inference `F1 (P / R) / FullCov ↑` |
|---|---:|---|---:|---:|---:|---:|
| Native `locate-span` (best template) | 2 | Supervised head | 7–11 | -15.89 / -15.62 | 18.8% (26.4 / 16.7) / 11.4% | 20.5% (25.1 / 19.0) / 18.7% |
| `RoleAttn + Auto-Joint + Single64` *(ours)* | 1 | **Zero** | 59–64 | +4.89 / +6.32 | 57.1% (66.1 / 58.7) / 34.8% | **50.0%** (47.6 / 59.0) / 62.9% |
| `RoleAttn + Auto-Joint + Multi3` *(ours)* | 1 | **Zero** | 59–64 | +8.88 / **+11.64** | **57.5%** (67.7 / 58.0) / **41.5%** | 49.3% (44.3 / 62.9) / 67.0% |
| **`RichAttn + Auto-Joint + Multi3` *(ours, default)*** | **1** | **Zero** | 59–64 | **+9.31** / +11.56 | 56.6% (66.9 / 57.4) / 38.4% | 49.7% (45.1 / 62.7) / **67.7%** |

**Why isn't this merely a span-length effect?** Behavioral `J` reflects end-to-end causal sufficiency at each method's natural output length (where `locate-span`'s 7–11 token spans suffer on retention), while length-fair character-level **Precision and Recall** isolate localization accuracy: our 1-forward probe more than doubles Precision on ContractNLI (`66.9%` vs `26.4%`) and nearly doubles it on Evidence Inference (`45.1%` vs `25.1%`) alongside large Recall gains.

<details>
<summary><b>Verified Side-by-Side Real Output on <code>pplx-decider-flash-v1.3</code> (from <code>examples/sample_requests.jsonl</code>)</b></summary>

1. **Distributed policy clauses (`ex_policy_distributed`)** — *"Can a Standard tier account retain terminated archives for 90 days under a legal hold?"* → Model predicts **`No, Standard accounts are limited to 30 days and ineligible for legal hold.`** (`p = 0.9998`):
   - **Native `locate-span` (2 forwards, Template A & B)**: returns **`[]` (empty)** — misses both distributed clauses entirely.
   - **Ours (`RichAttn + Auto-Joint + Multi3`, 1 forward)**: extracts `termination, customer archives remain downloadable for 30 calendar days before permanent erasure. / Section 4. Enterprise accounts may purchase an optional 90-day legal hold add-on; however, standard tier accounts are ineligible for legal hold` (plus Standard tier header); **deleting the extracted spans flips the model's decision (`1 → 0`)**.
2. **Multi-source clinical comparison (`ex_multisource_allowed`)** — *"Did the treatment reduce the patient's systolic blood pressure?"* → Model predicts **`Systolic blood pressure decreased.`** (`p = 0.9992`):
   - **Native `locate-span` (2 forwards)**: Template A returns **`[]`**; Template B returns only 4 words: `"systolic blood pressure decreased"` (missing both `148 mmHg` baseline and `126 mmHg` follow-up).
   - **Ours (`RichAttn + Auto-Joint + Multi3`, 1 forward, 25 tokens)**: pinpoints all three distributed facts: `"systolic blood pressure"`, `"148 mmHg"`, and `"treatment, systolic blood pressure decreased to 126 mmHg with"`.

</details>

### Downstream Case Study (Table 6): Domain Fine-Tuned Chinese Long-Text Ad Detection & FP8 Quantization (`Elephant1-Ad`)

> *Note*: Unlike Tables 1–5 (all built on public open-weight models and public benchmarks), this section is a **private downstream case study** on **`Elephant1-Ad`** (a binary Chinese advertisement-detection model fine-tuned from `Elephant1`, Qwen3.5-9B, `block_bidirectional` + binary `slot_lm` (`ad` vs. `normal`), **TorchAO FP8 W8A8**) validating real-world deployment beyond English BF16 benchmarks. Proprietary texts and domain probe weights are not redistributed; reusable Chinese sentence splitting (`decispan.data.zh_units.split_zh_units`) and the synthetic needle benchmark builder ([`examples/build_synthetic_needle_eval.py`](examples/build_synthetic_needle_eval.py)) are open-sourced here.

Probes are fitted **only on the natural long-text pool** (370 train / 92 dev for controlled ablation; zero human span labels) under binary advertisement scoring (`ad` vs. `normal`, `c_scale_ad = 3.8125`), and evaluated on held-out natural long ad documents (Track A), disjoint synthetic normal+ad needle sets with exact `gold_spans` (Track B), and a **large-scale zero-retraining production validation (`N = 5,370` long Chinese ad documents)** using a frozen `RichAttn + Auto-Joint` probe fitted on an expanded natural pool:

| Evaluation Track | Method (`B = 64` unless noted) | `J ↑` | `flip_to_normal ↑` | `keep_ad ↑` | `Char F1 (FullCov) ↑` |
|---|---|---:|---:|---:|---:|
| **Track A: Natural Long Ads** (`n = 206`) | `Random` (`Single64`) / `Zero-Shot RichAttn` (`Multi3`) | -1.10 / -0.04 | 6.3% / 20.4% | 49.0% / 79.6% | — |
| **Track A: Natural Long Ads** (`n = 206`) | `TwoBlock+LOO` / `RichAttn+LOO` / `RoleAttn+Joint` (`Multi3`) | 0.53 / 0.72 / 0.74 | 26.7% / 32.0% / 30.1% | 90.3% / 94.7% / 94.7% | — |
| **Track A: Natural Long Ads** (`n = 206`) | **`RichAttn + Auto-Joint + Multi3`** (`B=64` / `B=128`) | **0.89** / **1.10** | **34.0%** / **41.8%** | **94.7%** / **97.6%** | — |
| **Track B-1: Single-Needle** (`n = 247`, 6 subtypes) | `Random` / `Zero-Shot RichAttn` (`Multi3`) | -2.11 / 3.07 | 15.4% / 96.8% | 13.8% / 95.5% | 0.085 / **0.575** (99.2%) |
| **Track B-1: Single-Needle** (`n = 247`, 6 subtypes) | **`RichAttn + Auto-Joint + Multi3`** *(Single64)* | **3.20** *(3.38)* | **99.6%** *(98.4%)* | **96.8%** *(98.4%)* | 0.521 (**100.0%**) |
| **Track B-2: Multi-Needle** (`n = 120`, 2–3 spans) | `Zero-Shot RichAttn` (`Multi3`) / `RichAttn+Joint` (`Single64`) | 3.05 / 1.25 | 85.0% / 38.3% | **100.0%** / 97.5% | **0.732** (70.8%) / 0.351 (0%) |
| **Track B-2: Multi-Needle** (`n = 120`, 2–3 spans) | **`RichAttn + Auto-Joint + Multi3`** | **3.41** | **98.3%** | **100.0%** | 0.683 (**84.2%**) |
| **Sliding Window (`> 2048` tok)** (`n = 67`) | **`RoleAttn + Auto-Joint + Multi3`** (`B=64` / `B=128`) | **0.47** / **0.59** | **19.4%** / **22.4%** | **92.5%** / **97.0%** | — |
| **Scaled Prod. Natural Long** (`n = 3,622`) | `Zero-Shot RichAttn` / **`RichAttn+Joint` (exp., `B=64` / `128`)** | 0.53 / **1.18** / **1.34** | 37.8% / **51.3%** / **57.7%** | 85.5% / **97.6%** / **97.7%** | — |
| **Scaled Prod. Strict Unseen** (`n = 2,706`) | **`RichAttn + Auto-Joint + Multi3`** (exp., zero overlap) | **1.21** | **53.5%** | **97.6%** | — |
| **Scaled Prod. Sliding Window** (`n = 616`) | `Zero-Shot RichAttn` / **`RichAttn+Joint` (exp., `B=64` / `128`)** | 0.14 / **0.82** / **0.91** | 30.8% / **39.6%** / **45.1%** | 78.7% / **95.6%** / **95.6%** | — |
| **Scaled Prod. Needles** (`669` S / `463` M) | **`RichAttn + Auto-Joint + Multi3`** (exp., `B=64` / M `B=128`) | — | **99.7%** / **95.0%** (**98.9%**) | — | 0.533 (**100%**) / **0.672** (**83.2%** / **93.1%**) |

**Takeaway — Why Automatic Probe Training Matters in Practice**: Unlike public English benchmarks where `Zero-Shot RichAttn` and trained probes score closely on unit ranking, **domain fine-tuned FP8 Chinese long texts clearly separate trained probes from untrained attention**: on real noisy ad documents (Track A), `Zero-Shot RichAttn` collapses to `J = -0.04` (`flip = 20.4%`, `keep_ad = 79.6%`), whereas `RichAttn + Auto-Joint` fitted with zero human labels reaches **`J = +0.89`** (`+0.93`, `flip = 34.0%`, `keep_ad = 94.7%`; `+1.10` at `B=128`). On the larger 5,370-document production validation set, the frozen expanded-pool `RichAttn + Auto-Joint + Multi3` probe generalizes with zero retraining to **`J = 1.178`** (`flip = 51.3%`, `keep_ad = 97.6%`) on 3,622 natural long ads—and performs even higher on the 2,706 strictly unseen documents (`J = 1.210`, `flip = 53.5%`, `keep_ad = 97.6%`), confirming zero data-leakage inflation. Full analysis is in [`docs/analysis/domain_finetuned_generalization.md`](docs/analysis/domain_finetuned_generalization.md).

---

## 5. Runtime Overhead & Refitting Cost

Because DeciSpan operates on frozen backbones, memory footprint is determined by the chosen backbone itself; the attribution layer adds only minimal incremental cost:

- **Inference overhead**: Strictly **1 forward pass** (0 extra model passes, vs. +100% for 2-forward span heads). On `GS1-9B` (20-run average on `ex_policy_distributed`), enabling 8-layer full-attention capture + 768-dim linear scoring + exact `Multi3` DP decoding adds **`+28.4 ms` (`+22.2%`, `127.6 ms → 156.0 ms`)** over a plain decision forward pass.
  - *Optimization headroom*: This `+28.4 ms` reflects the non-intrusive Python reference hook (which recomputes Q/K projections + RoPE in FP32 outside `attn.forward`, triggers per-layer `.cpu()` syncs, and runs `Multi3` DP in a pure-Python loop) on a short prompt. In a production serving integration—reusing the forward pass's existing Q/K states, fusing deduplicated role-query attention and additive linear scoring ($s_t = \sum_l w_l^\top f_{l,t}$) on GPU with a single scalar D2H transfer, and compiling `Multi3` DP in C++/Cython/Numba—the incremental latency is lossless and theoretically reducible to **`~1–2 ms` (`~1–2%`)**.
- **Artifact footprint**: Each exported probe manifest is a single **6–19 KB JSON file** (linear weights + SHA256 digest).
- **Automatic refitting cost**: Zero human labels. Generating automatic supervision on a ~1k training pool requires only frozen forward passes (cached in SQLite via `scripts/generate_supervision.py`, with exact forward/token accounting via `--cost-out`); linear probe fitting itself runs on **CPU** in seconds to a couple of minutes.

---

## 6. Custom Training, Cross-Backbone Porting, Docs & Citation

To refit the default `RichAttn + Auto-Joint` probe on your own JSONL data or a new decision backbone (zero human labels):
`scripts/prepare_data.py` → `scripts/generate_supervision.py` → `scripts/extract_features.py` → `scripts/train_probe.py` (full commands, `BackboneProtocol` guide, and terminology-to-artifact mapping in [`docs/reproduction.md`](docs/reproduction.md)).

- [`docs/methods.md`](docs/methods.md) — Role-aligned rich attention, automatic joint supervision & exact Multi3 DP decoding
- [`docs/supervision_and_generalization.md`](docs/supervision_and_generalization.md) — Supervision taxonomy & cross-backbone portability
- [`docs/reproduction.md`](docs/reproduction.md) — End-to-end reproduction, custom training, `BackboneProtocol` porting & artifact ID mapping
- [`docs/data_and_licensing.md`](docs/data_and_licensing.md) — External datasets, deduplication hygiene & distribution scope
- [`docs/analysis/controlled_ablation.md`](docs/analysis/controlled_ablation.md) — Controlled 2×3 Feature × Supervision & Scoring × Decoding tables
- [`docs/analysis/cross_backbone_generalization.md`](docs/analysis/cross_backbone_generalization.md) — Cross-backbone validation (Table 4), causal diagnostics & `locate-span` comparison (Table 5)
- [`docs/analysis/domain_finetuned_generalization.md`](docs/analysis/domain_finetuned_generalization.md) — `Elephant1-Ad` Chinese fine-tuned FP8 ad-detection case study (Table 6), scaled production validation & sliding-window analysis
- [`docs/analysis/equal_weight_and_steps.md`](docs/analysis/equal_weight_and_steps.md) & [`docs/analysis/negative_results_and_limits.md`](docs/analysis/negative_results_and_limits.md) — Step trajectory, position bias, negative results & known limitations
- [`examples/cross_backbone_adapters/`](examples/cross_backbone_adapters/) — Reference `BackboneProtocol` adapters for `karpo-12B`, `StartLux-9B`, and `pplx-4B`

### License & Citation

Released under [Apache-2.0](LICENSE); upstream credits (`Jevidence`, `GS1`), external model licenses, and dataset notices are in [`THIRD_PARTY.md`](THIRD_PARTY.md). See [`CITATION.cff`](CITATION.cff) or use:

```bibtex
@software{decispan2026,
  title   = {DeciSpan: Single-Forward, Zero-Human-Label Decision Attribution and Evidence Span Extraction},
  author  = {The DeciSpan Contributors},
  year    = {2026},
  version = {0.2.0},
  license = {Apache-2.0}
}
```
