# Negative Results, Reversals, and Known Limitations

To avoid cherry-picking best batches, we summarize key negative or nuanced findings from our diagnostic branches:

1. **Position bias on DecisionPivot (single-point edits)**:
   - On DecisionPivot v1.1 single-point Core pairs (1,200 pairs), `JL-B Single64` trailed `C-refit Single64` (`-6.50pp [-8.50, -4.58]` Pair Hit@64), while dual-window (`2×32`) improved both (`JL +11.42pp`, `C +4.75pp`) and discrete Top-64 favored `JL` (`52.33%` vs `45.17%`).
   - Crucially, a trivial **Tail (last 64 tokens)** baseline achieved `43.08%` Pair Hit, beating all contiguous single/dual learned methods across budgets `B=8..256`. Location bias must always be controlled with Head/Tail/Random baselines.

2. **Cross-batch reversals in probe ranking (`attr_generalization`)**:
   - Candidate probes that beat `JL-B` on a first 320-doc batch (`fresh`) partially reversed on an independent 320-doc `replica` batch, primarily due to **retention loss `D`** (deletion-only evaluation missed retention degradation).
   - Automatic dev correlation `ΔRw` correlated weakly (`ρ ≈ 0.06–0.07`) with full-document `ΔJ` across probes on the same question.

3. **Fixed-candidate vs. full-document search (`jrank` & `active_j`)**:
   - Directly training linear probes on pairwise true-`J` differences (`RankJ`) improved fixed-candidate reranking (`+0.646 J`), but **degraded when searching the full document** (`-0.896 J` vs `JL-B`) due to out-of-pool high-score false positives.
   - Adding out-of-fold hard-window mining (`active_j`) eliminated the search reversal (`-1.423 -> +0.056`), yet net gain over `JL-B` remained small and batch-dependent (`+0.124 [-0.101, +0.356]`). Therefore, `JL-B` was retained as the primary probe.

4. **Known engineering & scientific limits**:
   - Current verified weights target **GS1-9B** only; cross-backbone validation (P1) is planned next.
   - `units` decoding requires meaningful short units (sentences/clauses); raw newline splits on long-paragraph documents (e.g., Evidence Inference) perform poorly compared to budgeted token windows.
   - Confidence thresholding cannot reliably separate answerable from unanswerable/empty-evidence items; observable no-evidence option detection (`empty_policy="flag"`) is used instead.
