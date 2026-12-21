# Data Provenance, Deduplication, and Distribution Scope

## 1. What Is and Is Not Distributed

- **Distributed in this repository**:
  - Source code (`src/attribution/`, `scripts/`, `tests/`).
  - Lightweight linear probe manifests (`weights/*.json`, 6–19 KB each; optional human weights isolated in `weights/optional_human/`).
  - Aggregated metric tables and provenance summaries (`results/tables/*.json`, `results/provenance.json`).
  - Self-written synthetic examples (`examples/sample_requests.jsonl`).
- **Excluded by default**:
  - Raw or prepared external texts (`data/raw/`, `data/prepared/`).
  - Per-question records containing quoted external excerpts.
  - GS1-9B model weights, SQLite caches, feature tensors, and machine-specific paths.

## 2. External Dataset Sources

Because upstream datasets carry heterogeneous licenses (including `restricted` and `unclear` subsets), users must download them directly from the original publishers:

| Dataset | Source URL | Role in Benchmarks |
|---|---|---|
| Jevidence Data | <https://huggingface.co/datasets/jevidence-lab/jevidence-data> | LOO train/dev splits (`loo_train_pearson` 2,000 / `loo_dev_pearson` 300) and 7-source `jevidence_eval` (3,279) / `loo_test` (350) |
| ContractNLI | <https://stanfordnlp.github.io/contract-nli/> | Auto teacher inputs (500), optional HUM training, Table 3 excerpt test (`NotMentioned` treated as empty evidence) |
| Evidence Inference 2.0 | <https://evidence-inference.ebm-nlp.com/download/> | Auto teacher inputs (500), optional HUM training, Table 3 excerpt test, fresh/replica medical tasks |
| ERASER (MultiRC) | <https://www.eraserbenchmark.com/> | Optional HUM training (sentence-level supervision) |
| Proprietary Chinese Content-Safety Eval (`Elephant1`, Table 6) | *Internal / not redistributed* | Aggregated metrics (`results/tables/table6_domain_finetuned_fp8.json`) plus 3 de-identified non-sensitive qualitative examples in `docs/analysis/domain_finetuned_generalization.md`; raw dataset, full per-sample records, and domain-fitted probe weights are excluded |

## 3. Deduplication & Split Hygiene

All benchmark splits enforce strict document-level isolation with priority `test > dev > train`:
1. Remove official upstream overlap lists first (`135 / 7` overlap entries).
2. Remove exact normalized-text SHA256 duplicates (Unicode NFKC, lowercasing, punctuation/whitespace collapse).
3. Remove near-duplicate documents whose word 5-gram Jaccard similarity reaches `>= 0.85` (for documents with `>= 10` words; `>= 0.80` for held-out R4/fresh/replica document locking).

Reusable deduplication logic is provided in `attribution.data.splits.deduplicate_documents` and `scripts/prepare_data.py`.
