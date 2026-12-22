# Controlled Ablations: Feature vs. Supervision & Scoring vs. Decoding

Before publishing, two controlled experiments were completed (2026-12-18) to cleanly separate factors that were confounded in earlier heterogeneous runs.

## 1. Control 1 (`feat_sup`): Feature vs. Supervision (2 × 3 Grid)

**Why it was needed**: In the original Table 1, `J3` and `C_A768` were trained on 2,000 LOO questions whereas `JL-B` was trained on 1,000 LOO + 500 ContractNLI + 500 Evidence Inference inputs. Those rows could not be read as a controlled ablation.

**Protocol**: Identical 996 training questions (`auto_train_loo` with matched full-input predicted candidate; 4 mismatches excluded), identical 100 automatic dev questions (`auto_dev_loo`), identical predicted candidates, reused teacher responses (`23,027` LOO unit labels; `32,431` teacher intervals, `24,046` single spans, `13,580` boundary endpoints), evaluated on `loo_test` (349 common) and `jevidence_eval` (3,279 main / 2,973 decision-correct). `JL` averaged over seeds `42/43/44`.

| Supervision | Feature | Unit Pearson ↑ | loo Q ↑ | Hit@1 ↑ | Recall@5 ↑ | AUROC ↑ |
|---|---|---:|---:|---:|---:|---:|
| LOO | two_block (256) | 0.5041 | 0.7240 | 84.02% | 81.71% | 88.63% |
| LOO | C512 (512) | 0.5064 | 0.7370 | 83.38% | 75.03% | 81.52% |
| LOO | C_A768 (768) | 0.5768 | 0.8090 | 87.25% | 79.81% | 85.85% |
| JL | two_block (256) | 0.5435 | 0.7444 | 87.45% | **85.69%** | **92.93%** |
| JL | C512 (512) | 0.5819 | 0.8030 | 86.71% | 80.60% | 86.30% |
| JL | C_A768 (768) | **0.5953** | **0.8137** | **88.33%** | 81.75% | 87.17% |

**Takeaways**:
1. **Supervision gain is larger and uniformly positive**: Switching `LOO -> JL` improves **all four metrics** on **all three features** with 95% CIs excluding 0 (`Pearson +0.0185..+0.0755`, `Hit@1 +1.08..+3.43pp`, `Recall@5 +1.94..+5.57pp`, `AUROC +1.31..+4.79pp`).
2. **Feature enrichment is a sharp trade-off, not a free lunch**: `C512` alone hurts broad recall/AUROC; combining with `two_block` (`C_A768`) recovers significantly over `C512` on every metric and beats `two_block` on Pearson (`+0.0727` LOO / `+0.0518` JL), while trading off Recall@5 and AUROC relative to `two_block` (notably `JL + two_block` achieves the highest AUROC at `92.93%`).

## 2. Control 2 (`score_decode` + `replica`): Scoring vs. Decoding

**Protocol**: Four frozen scorers (`J3`, `C_A768`, `JL-B`, `Both_G`) evaluated uniformly across `Unit`, `Single64`, and `Multi3` (budget ≤ 64) plus same-budget `random`, `head`, and `tail` controls on **fresh 320** held-out documents (8 tasks × 40 docs) and independently replicated on **replica 320** (320 additional held-out docs). Token-to-unit overlap aggregation matched existing unit outputs, and the Single64/Multi3 decoder matched frozen reference windows `328/328` exactly.

| Method | Fresh 320 J ↑ | Fresh N ↑ | Fresh D ↓ | Replica 320 J ↑ | Replica N ↑ | Replica D ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Zero-Shot RichAttn (`zero_shot_rich`) Single64 | 1.138 | 1.329 | 0.891 | 3.395 | 1.536 | 0.883 |
| Zero-Shot RichAttn (`zero_shot_rich`) Multi3 | 8.606 | 1.725 | 0.376 | 9.102 | 1.928 | 0.547 |
| J3 Single64 | 1.446 | 1.358 | 0.969 | 2.941 | 1.471 | 0.910 |
| J3 Multi3 | 4.561 | 1.589 | 0.811 | 6.186 | 1.829 | 0.890 |
| C_A768 Single64 | **5.785** | 1.634 | 0.567 | 6.622 | 1.674 | 0.539 |
| C_A768 Multi3 | 10.042 | 1.953 | 0.362 | 13.042 | 2.239 | 0.239 |
| JL-B Single64 | 5.205 | 1.575 | 0.549 | **6.754** | 1.657 | 0.542 |
| **JL-B Multi3** | **11.975** | **2.050** | **0.139** | **13.157** | **2.205** | **0.191** |
| Both_G Single64 (ref) | 4.606 | 1.579 | 0.642 | 5.751 | 1.614 | 0.636 |
| **RichAttn + Auto-Joint (`rich_joint_single`, default)** | 5.409 | 1.622 | 0.571 | 6.645 | 1.653 | 0.551 |
| **RichAttn + Auto-Joint (`rich_joint_multi`, default)** | 11.132 | 1.963 | 0.165 | 12.958 | 2.212 | 0.224 |
| Both_G Multi3 (ref) | 10.433 | 1.910 | 0.228 | 12.693 | 2.168 | 0.222 |
| Control: Random | -11.457 | 0.563 | 1.868 | -12.289 | 0.581 | 1.966 |
| Control: Head | -8.758 | 0.692 | 1.657 | -12.468 | 0.535 | 1.949 |
| Control: Tail | -7.979 | 0.786 | 1.630 | -6.888 | 0.968 | 1.698 |

**Takeaways**:
1. **Decoding gain is independent and robust**: `Multi3 - Single64` is strongly positive across all 4 scorers in both batches (`+3.115` to `+6.770` fresh; `+3.245` to `+6.942` replica; all 95% CIs exclude 0).
2. **`JL-B` unifies Single64 and Multi3 cleanly**: `JL-B Multi3` beats `Both_G Multi3` significantly on fresh (`+1.542 [+0.568, +2.521]`) and stays ahead on replica (`+0.464`), and pairing the same `Auto-Joint` recipe with `RichAttn` (`rich_joint_768`) yields the unified public default for both contiguous (`rich_joint_single`) and distributed (`rich_joint_multi`) extraction across `GS1-9B`, cross-backbone models, and downstream domains (while retaining 512-dim `decision_joint` / `JL-B` for ablation and `Both_G` as a historical reference).
3. **Batch variance disclosed**: `JL-B Multi3` leads `C_A768 Multi3` significantly on fresh (`+1.933`), whereas both tie closely on replica (`13.157` vs `13.042`). On Single64, `C_A768` and `JL-B` tie within confidence intervals on both batches.
