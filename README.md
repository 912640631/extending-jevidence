# Extending Jevidence: From Unit-Level Decision Attribution to Span-Level Evidence Extraction

[中文版 README](README.zh-CN.md)

**What is this project?**
[GS1-9B](https://github.com/bigai-nlco/GS1) is a single-forward typed decision model: given a context document (`state`), a `question`, and candidate `options`, it predicts calibrated option probabilities in **one forward pass** without chain-of-thought generation. [Jevidence](https://github.com/andrewncheng/jevidence) showed how to score **pre-segmented context units** (e.g., sentences) from that same forward pass using a linear probe over near-decision attention.

This repository extends Jevidence on frozen `GS1-9B` in two directions while strictly separating **training-free / automatically supervised routes** (strong generalization potential) from **optional human-evidence adaptation**:

1. **Stronger decision attribution**: Enriching near-decision attention with question, candidate, and candidate-difference attention (which already beats the trained baseline **even with zero training**), and expanding unit deletion (`LOO`) supervision to automatic deletion/retention window and boundary supervision.
2. **Span-level original-text extraction**: Moving beyond pre-segmented unit ranking to token-level scoring and budgeted span decoding—extracting either a single contiguous excerpt (`Single64`) or up to 3 distributed segments (`Multi3`) mapped back to exact character offsets in `state`.

```text
Input (state, question, options)
   │
   ▼  [1 forward pass of frozen GS1-9B]
Predicted Option + Calibrated Probabilities + Full-Attention Features
   │
   ▼  [Linear dot product: training-free OR auto probe OR opt-in human-adapted probe]
Token / Unit Attribution Scores
   │
   ├──► unit          → Ranked context units (sentences / clauses)
   ├──► single        → Best contiguous excerpt (budget ≤ 64 tokens)
   └──► multi3        → Up to 3 distributed segments (exact DP, budget ≤ 64 tokens)
```

Built on [Jevidence](https://github.com/andrewncheng/jevidence) (`MIT`, `3f06928`) and [GS1](https://github.com/bigai-nlco/GS1) (`Apache-2.0`, `5fd6036`). See [`THIRD_PARTY.md`](THIRD_PARTY.md) for upstream attributions and differences from official Jeff checkpoints.

### Why Rich Attention? (Motivated by GS1's Architecture)

Our enriched attention features (`C512` → `C_A768`) are directly motivated by three architectural properties of **GS1-9B** rather than ad-hoc feature engineering:

- **Role-delimited template & segmented bidirectionality**: GS1 compiles every request into explicit `<state>`, `<question>`, `<option>`, and terminal `<|decide|>` token spans. In full-attention layers, `<question>` reads `<state>`, sibling `<option>` blocks attend to `<state>` and to each other, and `<|decide|>` reads all preceding roles. Upstream Jevidence's `two_block` only inspects the last `K+1` positions near `<|decide|>`, leaving explicit question and option queries unused.
- **8 sparse full-attention layers**: GS1-9B interleaves 3 causal Gated DeltaNet layers with 1 full-attention layer (`layers 3, 7, 11, 15, 19, 23, 27, 31`). These 8 full-attention layers are the sole global token-to-token channel through which decision roles query arbitrary `<state>` positions, making multi-role capture cheap (`8 × 16 = 128` heads per block).
- **Mirroring GS1's native decision head in backbone attention**: GS1's top `CrossAttentionDecisionHead` compares candidate queries against state memory. Reading `[question_row, candidate_i_row, candidate_diff_i, decision_row]` (`C512`, 512-dim) from all 8 full-attention layers mirrors that comparative retrieval across depth while keeping fine-grained token alignment; concatenating `two_block(K=8)` yields `C_A768` (768-dim), preserving broad contextual ranking alongside sharp decision pivots.

This role-aligned design is native to GS1, yet the underlying recipe—extracting `[question, candidate_i, candidate_diff, decision] + two_block`—transfers conceptually to any multiple-choice model exposing full-attention layers and option spans (subject to refitting on the new backbone's heads and attention mask).

---

## 1. Input Format & Verified GS1-9B Output (One Input, Three Granularities)

### Minimal Input JSONL
Each line specifies `state`, `question`, and `options` (`units`, `allowed`, and `option_keys` are optional—plain-text span extraction does **not** require pre-splitting units):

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

### Live GS1-9B Output on This Example (`examples/sample_requests.jsonl`)
GS1-9B predicts option `1` (**`No, Standard accounts are limited to 30 days and ineligible for legal hold.`**, `p = 1.0000`). From that same forward pass:

- **Unit Ranking** — `equal_weight_ca` *(training-free, zero labels)* or `rich_attention` *(auto LOO)*:
  1. `unit #4`: `"Section 4. Enterprise accounts may purchase an optional 90-day legal hold add-on; however, standard tier accounts are ineligible for legal hold extensions."`
  2. `unit #3`: `"Section 3. Upon account termination, customer archives remain downloadable for 30 calendar days before permanent erasure."`
- **Contiguous Span (`joint_single`, Single64, 64 tokens, zero human labels)**:
  - `[document 292:613]`: `". Upon account termination, customer archives remain downloadable for 30 calendar days before permanent erasure.\nSection 4. Enterprise accounts may purchase an optional 90-day legal hold add-on; however, standard tier accounts are ineligible for legal hold extensions.\nSection 5. All billing disputes must be submitted in"`
- **Distributed Multi-Segment (`joint_multi`, Multi3, 3 segments totaling 64 tokens, zero human labels)**:
  - Segment 1 `[70:166]`: `"1. Standard accounts receive 500 GB of encrypted regional storage across two availability zones."`
  - Segment 2 `[292:415]`: `". Upon account termination, customer archives remain downloadable for 30 calendar days before permanent erasure.\nSection 4."`
  - Segment 3 `[482:571]`: `"-on; however, standard tier accounts are ineligible for legal hold extensions.\nSection 5."`

[`examples/expected_outputs.json`](examples/expected_outputs.json) also includes live outputs for a **multi-source `allowed`-region example** (citing `lab_report_a` and `followup_note_b` while excluding disallowed headers) and an **unmentioned-question example** (`status: "insufficient_evidence"`).

---

## 2. Installation & Quickstart

### CPU / Offline Setup (Tests, Weight Checks, Offline Evaluation)
No GPU or `GS1-9B` checkpoint is needed to run the test suite or evaluation scripts. Installing the repository provides the `attribution` Python package (`import attribution`) and the `gs1-attr` CLI:

```bash
pip install -e ".[dev]"
python scripts/export_weights.py   # verify shipped linear probe manifests (SHA256)
pytest -q                          # run 15 offline unit & integration tests
```

### GPU / Live GS1-9B Inference Setup
To run live attribution or generate automatic supervision on `GS1-9B`, install the tested runtime pins plus upstream `GS1`, and download the `GS1-9B` weights following [upstream GS1 instructions](https://github.com/bigai-nlco/GS1):

```bash
pip install -e ".[gs1]"
pip install git+https://github.com/bigai-nlco/GS1.git@5fd6036
export ATTR_MODEL_DIR=/path/to/GS1-9B
```

### CLI & Python API

```bash
# List all public methods with supervision tags (training-free / auto / human-adapted)
gs1-attr --list-methods

# Default contiguous span attribution (auto joint probe + Single64, zero human labels)
gs1-attr examples/sample_requests.jsonl --method joint_single

# Distributed multi-segment decision attribution (same auto joint probe + Multi3)
gs1-attr examples/sample_requests.jsonl --method joint_multi

# Unit ranking: Rich Attention (auto LOO) or Training-Free Equal-Weight (zero labels)
gs1-attr examples/sample_requests.jsonl --method rich_attention --decoder unit
gs1-attr examples/sample_requests.jsonl --method equal_weight_ca --decoder unit

# Opt-in Human Adaptation for product-style contiguous excerpts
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

## 3. Which Method Should I Choose? (Supervision & Generalization)

> **Note on presets vs. decoders**: `joint_single` and `joint_multi` share the **exact same 512-dim automatic probe (`JL-B`)** and differ only in their default decoder (`single` vs. `multi3`). You can override any method's decoder via `--decoder {unit,single,single_scope,multi3,dual_free,source_split}`.

| Goal | Public Method | Supervision Used | Human Evidence? | Generalization Profile |
|---|---|---|---|---|
| **Zero-training baseline** (unit ranking) | `equal_weight_ca` | **None** (equal-weight sum of 768 attention channels) | No | Lowest setup cost; no training forwards needed (verified on unit ranking) |
| **Upstream baseline** (broad unit AUROC) | `jevidence` | Auto unit-LOO (`two_block`, 256-dim) | No | Auto-refittable on any full-attention model |
| **Low-teacher-cost** unit or span attribution | `rich_attention` | Auto unit-LOO (`C_A768`, 768-dim) | No | Needs only unit-LOO forwards; strong unit Top-1 and span extraction |
| **Default contiguous span** (readable excerpt) | `joint_single` | Auto joint teacher (`JL-B`, 512-dim) + Single64 | No | Strong unified probe; verified across 640 held-out docs (8 tasks) |
| **Best causal decision attribution** (multi-span) | `joint_multi` | Auto joint teacher (`JL-B`, 512-dim) + Multi3 | No | Highest behavioral fidelity (`J`) on both held-out batches |
| **Product citation / complete excerpt coverage** | `human_adaptation` | Auto `JL-B` + Human evidence auxiliary weights | **Yes (opt-in)** | Strong in-domain excerpt gain; weaker out-of-domain guarantee |

- **Strict pure-auto isolation**: Human adaptation weights live solely in `weights/optional_human/hum_512.json`. Deleting `weights/optional_human/` leaves every automatic and training-free method 100% functional (enforced by tests).
- A frozen historical reference (`both_g_ref`) is also shipped for exact reproduction of earlier Multi3 reports; `joint_multi` (`JL-B + Multi3`) supersedes it on all held-out batches.
- Detailed taxonomy & backbone portability boundaries: [`docs/supervision_and_generalization.md`](docs/supervision_and_generalization.md).

---

## 4. Metrics Glossary & Main Results

### Metrics Used Below
- **Unit Pearson ↑**: Per-question Pearson correlation between probe unit scores and true leave-one-out (LOO) probability drops `dp_j = p_full[pred] - p_del_j[pred]` (measures **causal faithfulness**).
- **Unit Q ↑**: Normalized top-unit drop quality `dp[argmax(score)] / max(dp)` (measures whether the #1-ranked unit is the true causal pivot).
- **Hit@1 / Recall@5 / AUROC ↑**: Unit-level overlap with human-annotated evidence on `jevidence_eval` (3,279 questions; human labels used **for evaluation only**).
- **N ↑ (Necessity / Deletion Drop)**: Drop in predicted-option log-odds margin when **deleting** the extracted span(s) (`m_full - m_delete`). Higher = the extracted text truly mattered.
- **D ↓ (Sufficiency Loss / Retention Drop)**: Margin loss when **retaining only** the extracted span(s) (`m_full - m_retain`). Lower = the extracted text alone preserves the decision.
- **J ↑ (Combined Behavioral Score)**: Scale-normalized behavioral attribution score `J = 10 · (N - D) / c` (higher = both necessary and sufficient).
- **Char F1 / Full-Group Coverage ↑**: Character-level overlap F1 and share of questions where every span in a human evidence group reaches ≥ 50% recall.

### Table 1: Same-Backbone Unit-Level Attribution (`GS1-9B`)

Evaluated on `loo_test` (349 valid questions) and `jevidence_eval` (3,279 questions; human labels never used in training or selection):

| Method | Supervision | Unit Pearson ↑ | Unit Q ↑ | Hit@1 ↑ | Recall@5 ↑ | AUROC ↑ |
|---|---|---:|---:|---:|---:|---:|
| **`equal_weight_ca`** *(untrained init)* | **None (training-free)** | 0.5502 | 0.7701 | 87.28% | **84.50%** | **92.41%** |
| `jevidence` (`J3`, 256-dim) | Auto LOO (2k docs) | 0.5028 | 0.7151 | 82.92% | 83.13% | 90.40% |
| `c512_ablation` (512-dim) | Auto LOO (2k docs) | 0.5610 | 0.7665 | 86.52% | 77.41% | 83.29% |
| `rich_attention` (`C_A768`, 768-dim) | Auto LOO (2k docs) | 0.5883 | 0.7974 | 88.35% | 81.28% | 86.61% |
| `joint_*` (`JL-B`, 512-dim) | Auto Joint Teacher (2k docs) | **0.6321** | **0.8441** | **89.08%** | 81.03% | 85.89% |

**Two key nuances to read Table 1 accurately**:
1. **Why train if `equal_weight_ca` already has the highest AUROC (`92.41%`)?** Because GS1's segmented bidirectionality and RL decision training already turn `<question>`, `<option>`, and `<|decide|>` attention into evidence-retrieval circuits, even an untrained equal-weight sum over all 768 channels excels at broad unit ranking at zero cost. Training, however, markedly improves **causal decision faithfulness** (Unit Pearson `0.5502 → 0.6321`, Unit Q `0.7701 → 0.8441`, Hit@1 `87.28% → 89.08%`). As shown in [`docs/analysis/equal_weight_and_steps.md`](docs/analysis/equal_weight_and_steps.md), optimizing LOO deletion sharpens scores onto the single causal pivot unit at the expense of secondary supporting units. Moreover, `equal_weight_ca` is verified only on unit ranking, not span-level behavioral extraction.
2. **Controlled Feature × Supervision Ablation (996 common questions)**: Because `JL-B` above used a 2,000-doc multi-domain auto pool (1k LOO + 500 ContractNLI + 500 Evidence Inference inputs) while `J3`/`C_A768` used 2,000 LOO docs, we retrained all `2 × 3` cells on the **exact same 996 train / 100 dev questions, candidates, and teachers** ([`docs/analysis/controlled_ablation.md`](docs/analysis/controlled_ablation.md)). On that common subset, switching `LOO → Joint` significantly improves **all 4 metrics** across all 3 features (`Pearson +0.0185..+0.0755`, `Hit@1 +1.08..+3.43pp`, `Recall@5 +1.94..+5.57pp`, `AUROC +1.31..+4.79pp`, all 95% CIs exclude 0), with `Joint + C_A768` reaching `0.5953` Pearson / `88.33%` Hit@1 and `Joint + two_block` reaching `92.93%` AUROC.

### Table 2: Controlled Scoring × Decoding Span Attribution (Budget ≤ 64 Tokens)

Frozen probes evaluated identically on two independent held-out sets (**Batch A / `fresh 320`** and **Replication Batch B / `replica 320`**, each 320 deduplicated documents across 8 decision/QA/NLI tasks, task-equal macro averages):

| Probe + Decoder | Batch A J ↑ | Batch A N ↑ | Batch A D ↓ | Batch B J ↑ | Batch B N ↑ | Batch B D ↓ |
|---|---:|---:|---:|---:|---:|---:|
| `jevidence` + Single64 | 1.446 | 1.358 | 0.969 | 2.941 | 1.471 | 0.910 |
| `jevidence` + Multi3 | 4.561 | 1.589 | 0.811 | 6.186 | 1.829 | 0.890 |
| `rich_attention` + Single64 | **5.785** | 1.634 | 0.567 | 6.622 | 1.674 | 0.539 |
| `rich_attention` + Multi3 | 10.042 | 1.953 | 0.362 | 13.042 | 2.239 | 0.239 |
| `joint_single` (`JL-B` + Single64) | 5.205 | 1.575 | 0.549 | **6.754** | 1.657 | 0.542 |
| **`joint_multi` (`JL-B` + Multi3)** | **11.975** | **2.050** | **0.139** | **13.157** | **2.205** | **0.191** |
| Control: Random (same budget) | -11.457 | 0.563 | 1.868 | -12.289 | 0.581 | 1.966 |
| Control: Head / Tail | -8.758 / -7.979 | 0.692 / 0.786 | 1.657 / 1.630 | -12.468 / -6.888 | 0.535 / 0.968 | 1.949 / 1.698 |

- **Decoding gain is independent of the scorer**: `Multi3 − Single64` adds `+3.12` to `+6.77 ΔJ` on Batch A and `+3.24` to `+6.42 ΔJ` on Batch B across all probes (all 95% CIs exclude 0). Historical `Both_G` reference rows are reported in [`docs/analysis/controlled_ablation.md`](docs/analysis/controlled_ablation.md) (`JL-B + Multi3` beats `Both_G + Multi3` on both batches).
- **Causal attribution vs. human citation trade-off**: On 2,116 decision-correct questions with gold excerpts, switching from Single64 to Multi3 raises behavioral `J` (`+6.624`) while reducing contiguous character F1 (`55.85% → 53.54%`) and full-group coverage (`33.23% → 21.38%`).

### Table 3: Optional Human Adaptation (`human_adaptation`, Opt-In)

Evaluated separately on ContractNLI + Evidence Inference original test positives (`n = 2,341`). Human evidence weights (`HUM`) are trained on ContractNLI, Evidence Inference, and MultiRC human evidence splits:

| Method | Char F1 ↑ | Full-Group Coverage ↑ |
|---|---:|---:|
| `joint_single` (`JL-B`, pure auto) | 52.9% | 28.6% |
| **`human_adaptation` (`JL+HUM@1.0`, opt-in)** | **56.6%** | **33.4%** |

---

## 5. Rebuilding an Automatic Probe on Your Own Data

All four steps use **zero human evidence annotations** (see [`docs/reproduction.md`](docs/reproduction.md) for joint-mode flags and evaluation scripts):

```bash
# 1. Validate schema & deduplicate train against test (CPU)
python scripts/prepare_data.py --input train.jsonl --dedup-against test.jsonl --output train_clean.jsonl

# 2. Generate automatic LOO (or --mode joint) targets from frozen GS1-9B (GPU, logs forward cost)
python scripts/generate_supervision.py --input train_clean.jsonl --mode loo \
  --output outputs/train_loo.jsonl --cost-out outputs/cost.json --cache-db cache/forwards.sqlite

# 3. Extract frozen attention features & pair with targets into training/dev .npz bundles (GPU, 1 forward/doc)
python scripts/extract_features.py --input train_clean.jsonl --supervision outputs/train_loo.jsonl \
  --mode loo --feature-mode rich_ca768 --two-block-k 8 --output cache/train_loo.npz
python scripts/extract_features.py --input dev.jsonl --supervision outputs/dev_loo.jsonl \
  --mode loo --feature-mode rich_ca768 --two-block-k 8 --output cache/dev_loo.npz

# 4. Fit linear probe with automatic dev-Q selection & export self-contained JSON manifest (CPU)
python scripts/train_probe.py --mode loo --train cache/train_loo.npz --dev cache/dev_loo.npz \
  --feature-mode rich_ca768 --two-block-k 8 --name my_rich_probe --output outputs/my_rich_probe.json
```

---

## 6. Documentation, Limitations & License

- [`docs/methods.md`](docs/methods.md) — Attention enrichment, automatic joint supervision, and DP decoding details
- [`docs/supervision_and_generalization.md`](docs/supervision_and_generalization.md) — Supervision taxonomy and cross-backbone portability boundaries
- [`docs/reproduction.md`](docs/reproduction.md) — End-to-end reproduction and custom training commands
- [`docs/data_and_licensing.md`](docs/data_and_licensing.md) — External dataset sources, licenses, and deduplication rules (no external texts redistributed)
- [`docs/analysis/controlled_ablation.md`](docs/analysis/controlled_ablation.md) — Full controlled ablation tables (Feature × Supervision & Scoring × Decoding)
- [`docs/analysis/equal_weight_and_steps.md`](docs/analysis/equal_weight_and_steps.md) — Why untrained equal-weight attention works & how LOO training trades off broad AUROC
- [`docs/analysis/negative_results_and_limits.md`](docs/analysis/negative_results_and_limits.md) — Position bias analysis (DecisionPivot), cross-batch reversals, and failed pairwise J-ranking experiments

Code and lightweight linear probe manifests are released under the [Apache-2.0 License](LICENSE). Upstream software licenses and external dataset terms are listed in [`THIRD_PARTY.md`](THIRD_PARTY.md).
