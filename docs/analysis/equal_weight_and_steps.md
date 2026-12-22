# Training-Free Equal-Weight Rich Attention & Step Trajectory Diagnostics

During `jev_rich` evaluation of `C_A_K8` (768-dim `C512 + two_block K=8`), recording the full Adam optimization trajectory from Step 0 revealed two important mechanistic insights.

## Step Trajectory on GS1-9B (`C_A_K8`, LOO Negative-Pearson Fit)

| Step | dev Q | loo_test Pearson ↑ | loo_test Q ↑ | Hit@1 ↑ | Recall@5 ↑ | AUROC ↑ | Role |
|---:|---:|---:|---:|---:|---:|---:|---|
| **0 (Equal-Weight)** | 0.5684 | **0.5502** | **0.7701** | **87.28%** | **84.50%** | **92.41%** | **Training-free baseline (zero labels)** |
| 20 | 0.6121 | 0.5721 | 0.8035 | 89.05% | 84.77% | 91.28% | Diagnostic only |
| 40 | 0.6456 | 0.6019 | 0.8179 | 90.67% | 85.82% | 90.73% | Diagnostic peak (observed via human eval; NOT an auto selector) |
| 80 | 0.6761 | 0.6029 | 0.8134 | 89.91% | 84.73% | 89.24% | Diagnostic only |
| **120 (Selected by dev Q)** | **0.7200** | **0.5883** | **0.7974** | **88.35%** | **81.28%** | **86.61%** | **Official automatic `rich_loo` probe** |
| 520 | 0.6723 | 0.5028 | 0.7285 | 84.96% | 74.87% | 80.84% | Overfitted to LOO `dp` |

## Key Implications

1. **Pure attention enrichment works out of the box**: Step 0 (summing all 768 channels with equal weight `1.0`, zero LOO forwards, zero human labels) already surpasses the 2,000-question trained `J3` baseline on **every** unit metric (`+0.0474` Pearson, `+4.36pp` Hit@1, `+1.37pp` Recall@5, `+2.01pp` AUROC).
2. **Why `C_A768` loses broad recall after training**: `AUROC` declines monotonically from Step 0 (`92.41%`) to Step 520 (`80.84%`). The broad ranking drop is **not** inherent to the 768-dim feature space; rather, optimizing the unit deletion objective `dp` sharpens the probe toward decision-critical pivot units at the expense of secondary supporting evidence.
3. **Token-level span behavioral verification (`GS1-9B`, Budget <= 64)**: Evaluating Step-0 `zero_shot_rich` (`ones(768)`) on the locked held-out batches confirms that `Multi3` improves sharply over `Single64` even without training:
   - **Batch A (`fresh_320`)**: `Single64 J = 1.138` (`N = 1.329, D = 0.891`) -> `Multi3 J = 8.606` (`N = 1.725, D = 0.376`), `ΔJ = +7.468 [+5.557, +9.322]`.
   - **Batch B (`replica_320`)**: `Single64 J = 3.395` (`N = 1.536, D = 0.883`) -> `Multi3 J = 9.102` (`N = 1.928, D = 0.547`), `ΔJ = +5.707 [+3.551, +7.942]`.
   - At the same time, trained `RichAttn + Auto-Joint` (`rich_joint_*`) still outperforms Step-0 `zero_shot_rich` by `+4.27 / +3.25 J` on `Single64` and `+2.53 / +3.86 J` on `Multi3`, and the gap widens dramatically on Gemma 4 (`Table 4`) and domain fine-tuned FP8 Chinese long texts (`Table 6`).
