# Negative Results, Reversals, and Known Limitations

To avoid cherry-picking best batches, we summarize key negative or nuanced findings from both the `GS1-9B` diagnostic branches and the cross-backbone generalization experiments:

1. **Position bias on DecisionPivot (single-point edits)**:
   - On DecisionPivot v1.1 single-point Core pairs (1,200 pairs), `JL-B Single64` trailed `C-refit Single64` (`-6.50pp [-8.50, -4.58]` Pair Hit@64), while dual-window (`2×32`) improved both (`JL +11.42pp`, `C +4.75pp`) and discrete Top-64 favored `JL` (`52.33%` vs `45.17%`).
   - Crucially, a trivial **Tail (last 64 tokens)** baseline achieved `43.08%` Pair Hit, beating all contiguous single/dual learned methods across budgets `B=8..256`. Location bias must always be controlled with Head/Tail/Random baselines.

2. **Cross-batch reversals in probe ranking (`attr_generalization`)**:
   - Candidate probes that beat `JL-B` on a first 320-doc batch (`fresh`) partially reversed on an independent 320-doc `replica` batch, primarily due to **retention loss `D`** (deletion-only evaluation missed retention degradation).
   - Automatic dev correlation `ΔRw` correlated weakly (`ρ ≈ 0.06–0.07`) with full-document `ΔJ` across probes on the same question.

3. **Fixed-candidate vs. full-document search (`jrank` & `active_j`)**:
   - Directly training linear probes on pairwise true-`J` differences (`RankJ`) improved fixed-candidate reranking (`+0.646 J`), but **degraded when searching the full document** (`-0.896 J` vs `JL-B`) due to out-of-pool high-score false positives.
   - Adding out-of-fold hard-window mining (`active_j`) eliminated the search reversal (`-1.423 -> +0.056`), yet net gain over `JL-B` remained small and batch-dependent (`+0.124 [-0.101, +0.356]`). Therefore, `JL-B` was retained as the primary probe.

4. **Cross-backbone nuances and boundaries (`Table 4` & `Table 5`)**:
   - **Training-free equal-weight strength does not transfer uniformly across backbone families (Qwen3.5 vs. Gemma 4)**: Across all three Qwen3.5 (`24 linear + 8 full`) models (`GS1-9B`, `StartLux-9B`, `pplx-4B`), training-free `zero_shot_rich` reaches `87.3%–89.2%` Hit@1 (`92.4%–94.4%` AUROC). On Gemma 4 (`40 sliding + 8 full`, `karpo-decision-12B`), however, `zero_shot_rich` drops to `66.54%` Hit@1 (vs. `46.45%` for untrained `two_block`) and `fresh_320` Multi3 `J = 7.07`, trailing trained `J3` (`83.29%` Hit@1, `J = 8.35`). Automatic 1k fitting closes the gap (`86.34%` `C_A768` / `88.62%` `JL` Hit@1; `fresh_320` Multi3 `J = 11.00–11.16`), confirming that attribution signal is present in Gemma 4's global layers but requires learned head/block reweighting rather than equal `+1` summation.
   - **No single unit feature dominates every metric on every backbone**: On `pplx-decider-flash-v1.3` (Qwen3.5 4B non-causal), training-free `zero_shot_rich` already achieves the highest broad unit ranking (`94.35%` AUROC / `89.17%` Hit@1), while LOO-fitted `C512` alone drops below `J3` (`80.85%` vs `86.61%` Hit@1) because of a noisy `question_row` block; concatenating `two_block` (`C_A768`) is needed to restore Hit@1 (`87.01%`). On `karpo-decision-12B`, `C_A768` improves Pearson and Hit@1 over `J3` while trading off Recall@5 and AUROC.
   - **Causal option-order asymmetry**: On pure-causal `StartLux-Decision-v1-9B`, `C_A768` beats `J3` strongly across all unit metrics (`+0.1315` Pearson, `+8.11pp` Hit@1), but 4-block ablation confirms `candidate_diff` has negligible marginal contribution once `candidate_row` and `decision_row` are present.
   - **Batch variance between `JL` and `C_A768` under Multi3**: On `StartLux-Decision-v1-9B`, `JL` is statistically tied with `C_A768` on `fresh_320` (`-0.20 [-0.89, +0.46]`) before pulling ahead on `replica_320` (`+1.08 [+0.46, +1.73]`).
   - **No cross-backbone weight transfer**: Shipped weights target `GS1-9B` only; cross-backbone probe weights are not redistributed, and raw absolute `J` values must never be compared across models with different temperatures or `c_scale`.

5. **Known engineering & input limits**:
   - `units` decoding requires meaningful short units (sentences/clauses); raw newline splits on long-paragraph documents (e.g., Evidence Inference) perform poorly compared to budgeted token windows.
   - Confidence thresholding cannot reliably separate answerable from unanswerable/empty-evidence items; observable no-evidence option detection (`empty_policy="flag"`) is used instead.

6. **Local-trigger vs. document-diffuse ad patterns on domain long texts (`Table 6`, `Elephant1-Ad`)**:
   - On real Chinese advertisement-detection long texts (`test_natural_long`, `B=64`), training-free `zero_shot_rich` degrades substantially (`J = -0.04`, `flip_to_normal = 20.39%`) even though it performs strongly on clean synthetic insertions (`flip_to_normal = 96.76%`). Automatic `C_A768 + JL` fitting is required for real noisy long texts (`J = +0.89` at `B=64`, `+1.10` at `B=128`, scaling to `J = 1.178` / `flip = 51.3%` / `keep_ad = 97.6%` on 3,622 production natural long ad documents).
   - Across natural ad subtypes (`JL + Multi3`, `B=64`), locally triggered promotional patterns (`ad_subtype_a`) flip back to `normal` at `62.07%` when 64 tokens are deleted, whereas document-diffuse advertorials (`ad_subtype_c`, `ad_subtype_d`) retain high sufficiency (`96.8%–97.4%` `keep_ad`) with lower single-budget deletion flip (`20.5%–22.6%`) because redundant promotional cues persist throughout the document.
