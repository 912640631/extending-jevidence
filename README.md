# Extending Jevidence: From Unit-Level Decision Attribution to Span-Level Evidence Extraction

[中文版 README](README.zh-CN.md)

**Core question**: Given a frozen System-One decision model (`GS1-9B`), how can we use the model's own behavior to train lightweight linear probes that both **rank predefined context units** and **extract contiguous or distributed original-text evidence spans** in a single forward pass—and clearly separate **training-free / automatically supervised routes** (strong generalization potential) from **human-supervised adaptation**?

This project builds upon [Jevidence](https://github.com/andrewncheng/jevidence) (`MIT`, commit `3f06928`) and [GS1](https://github.com/bigai-nlco/GS1) (`Apache-2.0`, commit `5fd6036`). See [`THIRD_PARTY.md`](THIRD_PARTY.md) for upstream attributions and differences from official Jeff checkpoints.

---

## 1. One Input, Three Granularities (Verified Live GS1-9B Output)

On the self-written policy example in [`examples/sample_requests.jsonl`](examples/sample_requests.jsonl) (*"Can a Standard tier account retain terminated archives for 90 days under a legal hold?"* → GS1-9B predicts **`No, Standard accounts are limited to 30 days and ineligible for legal hold.`**, `p = 1.0000`), a single forward pass produces:

- **Unit Ranking — Training-Free `equal_weight_ca` (Step 0, zero labels)** or **`rich_attention` (`C_A768`)**:
  - **Rank 1 (`unit #4`)**: `Section 4. Enterprise accounts may purchase an optional 90-day legal hold add-on; however, standard tier accounts are ineligible for legal hold extensions.`
  - **Rank 2 (`unit #3`)**: `Section 3. Upon account termination, customer archives remain downloadable for 30 calendar days before permanent erasure.`
- **Contiguous Span — `joint_single` (`JL-B + Single64`, budget ≤ 64 tokens, zero human labels)**:
  - `[document 292:613, tok 82..145]` → contiguous excerpt spanning Section 3 and Section 4 (`used_token_length = 64`).
- **Distributed Multi-Segment — `joint_multi` (`JL-B + Multi3`, ≤ 3 segments, budget ≤ 64 tokens)**:
  - Captures up to 3 non-overlapping decision-critical fragments without concatenating them; on multi-source inputs (`ex_multisource_allowed`), `Multi3` automatically cites both `lab_report_a` and `followup_note_b` while strictly excluding disallowed context headers.

All verified outputs (including multi-source `allowed` regions and `empty_policy="flag"` on unmentioned queries) are recorded in [`examples/expected_outputs.json`](examples/expected_outputs.json).

---

## 2. Installation & Quickstart

```bash
pip install -e ".[dev]"
# For live GS1-9B inference/supervision on GPU, install upstream GS1 and tested runtime pins:
pip install -e ".[gs1]"
pip install git+https://github.com/bigai-nlco/GS1.git@5fd6036
```

Point `ATTR_MODEL_DIR` to a local `GS1-9B` checkpoint (no paths are hardcoded):

```bash
export ATTR_MODEL_DIR=/path/to/GS1-9B

# Inspect available public methods and supervision tags
gs1-attr --list-methods

# Default contiguous span attribution (JL-B + Single64, zero human labels)
gs1-attr examples/sample_requests.jsonl --method joint_single

# Distributed multi-segment decision attribution (JL-B + Multi3, zero human labels)
gs1-attr examples/sample_requests.jsonl --method joint_multi

# Unit-level ranking: Rich Attention (C_A768) or Training-Free Equal-Weight (Step 0)
gs1-attr examples/sample_requests.jsonl --method rich_attention --decoder unit
gs1-attr examples/sample_requests.jsonl --method equal_weight_ca --decoder unit

# Explicit opt-in Human Adaptation (JL+HUM@1.0)
gs1-attr examples/sample_requests.jsonl --method human_adaptation
```

Python API (see [`examples/quickstart.py`](examples/quickstart.py)):

```python
from attribution import AttributionEngine

engine = AttributionEngine(model_dir="/path/to/GS1-9B", device="cuda:0")
res = engine.extract(record, method="joint_multi", budget=64)
print(res.predicted_option, res.status, [(s.source, s.span, s.text) for s in res.segments])
```

---

## 3. Technical Extensions & Generalization Taxonomy

### What We Extend Over Upstream Jevidence
1. **Attention Enrichment (`two_block` → `C512` → `C_A768`)**: Extends near-decision `two_block` (256-dim) with four decision-centric attention blocks `[question, predicted_candidate, candidate_diff, decision]` (`C512`, 512-dim) and their concatenation `C_A768` (768-dim). Even **zero-training equal-weight `C_A768` (Step 0)** already surpasses the trained `J3` baseline on every unit metric.
2. **Automatic Joint Supervision (`LOO` → `JL`)**: Expands unit LOO deletion targets to joint deletion/retention window and boundary interventions (`1:1:1`), trained offline while keeping inference strictly **one full-input forward pass** plus a linear dot product.
3. **Output Granularity (`Unit` → `Single64` / `Multi3`)**: Decouples token scoring from budgeted span decoding, supporting contiguous `Single64`, exact DP `Multi3` (≤ 3 segments), `allowed` region scoping, and multi-source separation.

### Supervision & Generalization Potential

| Public Method | Internal ID | Supervision / Labels | Human Evidence? | Recommended Use | Generalization Profile |
|---|---|---|---|---|---|
| `equal_weight_ca` | `C_A_K8` Step 0 | **None (training-free)** | No | Zero-cost unit ranking baseline | Highest portability; feature layout fixed on GS1-9B (unit-verified) |
| `jevidence` | `J3` | Auto LOO (`dp`, dev `Q`) | No | Upstream baseline (strong broad AUROC) | Auto-refittable on any full-attention model |
| `rich_attention` | `C_A_K8` (step 120) | Auto LOO (`dp`, dev `Q`) | No | Low-teacher-cost unit & span attribution | Auto-refittable; strong Top-1 & Single64/Multi3 |
| `joint_single` | `JL-B` + Single64 | Auto joint teacher (dev `S`) | No | **Default contiguous span attribution** | Strongest unified probe; verified on 640 held-out docs |
| `joint_multi` | `JL-B` + Multi3 | Auto joint teacher (dev `S`) | No | **Recommended multi-segment attribution** | Highest behavioral `J` on both `fresh 320` & `replica 320` |
| `both_g_ref` | `Both_G` + Multi3 | Auto joint teacher (R2B/R3) | No | Historical R3/R4 table reproduction | Retained as frozen reference (`JL-B` supersedes it) |
| `human_adaptation` | `JL+HUM@1.0` | Auto JL + Human evidence | **Yes (opt-in)** | Product citation / full-group coverage | Strong in-domain excerpt gain; weaker OOD guarantee |

> **Pure-auto isolation**: Removing `weights/optional_human/` leaves every automatic method (`equal_weight_ca`, `jevidence`, `rich_attention`, `joint_single`, `joint_multi`, `both_g_ref`) 100% functional (covered by unit tests).

See [`docs/supervision_and_generalization.md`](docs/supervision_and_generalization.md) for the complete taxonomy.

---

## 4. Main Results & Controlled Ablations

### Table 1: Same-Backbone Unit-Level Attribution (`GS1-9B`)

Evaluated on `loo_test` (349 common valid questions) and `jevidence_eval` (3,279 questions, human evidence used **for evaluation only**).

| Method | Supervision | Unit Pearson ↑ | loo Q ↑ | Hit@1 ↑ | Recall@5 ↑ | AUROC ↑ |
|---|---|---:|---:|---:|---:|---:|
| **Equal-weight C_A (Step 0)** | **None (training-free)** | **0.5502** | **0.7701** | **87.28%** | **84.50%** | **92.41%** |
| Jevidence (`J3`) | Auto LOO (2k) | 0.5028 | 0.7151 | 82.92% | 83.13% | 90.40% |
| Decision Attention (`C512`) | Auto LOO (2k) | 0.5610 | 0.7665 | 86.52% | 77.41% | 83.29% |
| Rich Attention (`C_A768`, K=8) | Auto LOO (2k, step 120) | 0.5883 | 0.7974 | 88.35% | 81.28% | 86.61% |
| Joint Attribution (`JL-B raw`) | Auto Joint Teacher (2k) | **0.6321** | **0.8441** | **89.08%** | 81.03% | 85.89% |

*Controlled Feature × Supervision Ablation (`feat_sup`, identical 996 train / 100 dev questions, same candidates & teachers)*: Switching `LOO → JL` significantly improves **all 4 metrics** across all 3 features (`Pearson +0.0185..+0.0755`, `Hit@1 +1.08..+3.43pp`, `Recall@5 +1.94..+5.57pp`, `AUROC +1.31..+4.79pp`, all 95% CIs exclude 0). Under `JL`, `C_A768` achieves the highest Pearson (`0.5953`) and Hit@1 (`88.33%`), while `JL + two_block` achieves the highest broad Recall@5 (`85.69%`) and AUROC (`92.93%`). Full 2×3 table in [`docs/analysis/controlled_ablation.md`](docs/analysis/controlled_ablation.md).

### Table 2: Controlled Scoring × Decoding Span Attribution (Budget ≤ 64)

Frozen scorers evaluated identically on **fresh 320** held-out documents (8 tasks) and independently replicated on **replica 320** (320 additional held-out documents), task-equal macro averages:

| Method | Fresh 320 J ↑ | Fresh N ↑ | Fresh D ↓ | Replica 320 J ↑ | Replica N ↑ | Replica D ↓ |
|---|---:|---:|---:|---:|---:|---:|
| `J3` + Single64 | 1.446 | 1.358 | 0.969 | 2.941 | 1.471 | 0.910 |
| `J3` + Multi3 | 4.561 | 1.589 | 0.811 | 6.186 | 1.829 | 0.890 |
| `C_A768` + Single64 | **5.785** | 1.634 | 0.567 | 6.622 | 1.674 | 0.539 |
| `C_A768` + Multi3 | 10.042 | 1.953 | 0.362 | 13.042 | 2.239 | 0.239 |
| `JL-B` + Single64 (`joint_single`) | 5.205 | 1.575 | 0.549 | **6.754** | 1.657 | 0.542 |
| **`JL-B` + Multi3 (`joint_multi`)** | **11.975** | **2.050** | **0.139** | **13.157** | **2.205** | **0.191** |
| `Both_G` + Single64 (ref) | 4.606 | 1.579 | 0.642 | 5.751 | 1.614 | 0.636 |
| `Both_G` + Multi3 (ref) | 10.433 | 1.910 | 0.228 | 12.693 | 2.168 | 0.222 |
| Control: Random (same budget) | -11.457 | 0.563 | 1.868 | -12.289 | 0.581 | 1.966 |
| Control: Head / Tail | -8.758 / -7.979 | 0.692 / 0.786 | 1.657 / 1.630 | -12.468 / -6.888 | 0.535 / 0.968 | 1.949 / 1.698 |

- **Decoding gain is orthogonal to the scorer**: `Multi3 − Single64` yields `+3.115` to `+6.770 ΔJ` on fresh and `+3.245` to `+6.942 ΔJ` on replica across all 4 frozen probes (all 95% CIs exclude 0).
- **Behavioral attribution vs. human citation trade-off**: On 2,116 decision-correct items with gold excerpts (historical R4 analysis), `Multi3` raises behavioral `J` (`+6.624`) while lowering contiguous character F1 (`55.85% → 53.54%`) and full-group coverage (`33.23% → 21.38%`).

### Table 3: Optional Human Adaptation (`human_adaptation`, Opt-In)

Evaluated on ContractNLI + Evidence Inference original test positives (`n = 2,341`). `HUM` is trained on ContractNLI, Evidence Inference, and MultiRC human evidence splits and kept strictly separate from automatic decision attribution:

| Method | Char F1 ↑ | Full-Group Coverage ↑ |
|---|---:|---:|
| `JL-B` raw (`joint_single`, pure auto) | 52.9% | 28.6% |
| **`JL+HUM@1.0` (`human_adaptation`, opt-in)** | **56.6%** | **33.4%** |

---

## 5. Generating Automatic Supervision & Rebuilding Probes

```bash
# 1. Validate & deduplicate your own JSONL inputs
python scripts/prepare_data.py --input train.jsonl --dedup-against test.jsonl --output train_clean.jsonl

# 2. Generate purely automatic LOO or joint-teacher supervision (logs forward/token cost)
python scripts/generate_supervision.py --input train_clean.jsonl --mode loo \
  --output outputs/train_loo.jsonl --cost-out outputs/cost.json --cache-db cache/forwards.sqlite

# 3. Train and export a self-contained probe manifest
python scripts/train_probe.py --mode loo --train cache/train.npz --dev cache/dev.npz \
  --feature-mode rich_ca768 --two-block-k 8 --output outputs/custom_probe.json

# 4. Verify shipped weight manifests and run offline tests
python scripts/export_weights.py
pytest -q
```

---

## 6. Documentation, Limitations & License

- [`docs/methods.md`](docs/methods.md) — Feature construction, joint supervision, and DP decoding details
- [`docs/supervision_and_generalization.md`](docs/supervision_and_generalization.md) — Auto vs. human supervision taxonomy & backbone portability
- [`docs/reproduction.md`](docs/reproduction.md) — Step-by-step reproduction and custom training commands
- [`docs/data_and_licensing.md`](docs/data_and_licensing.md) — External dataset sources, licenses, and deduplication rules (no external texts redistributed)
- [`docs/analysis/controlled_ablation.md`](docs/analysis/controlled_ablation.md) — Controlled experiments (`feat_sup` and `score_decode` + `replica`)
- [`docs/analysis/equal_weight_and_steps.md`](docs/analysis/equal_weight_and_steps.md) — Training-free Step-0 Equal-Weight `C_A` & objective-misalignment trajectory
- [`docs/analysis/negative_results_and_limits.md`](docs/analysis/negative_results_and_limits.md) — DecisionPivot location bias, cross-batch reversals, and `jrank` / `active_j` lessons

Code and lightweight linear probe manifests in this repository are released under the [Apache-2.0 License](LICENSE). See [`THIRD_PARTY.md`](THIRD_PARTY.md) for upstream licenses and external dataset terms.
