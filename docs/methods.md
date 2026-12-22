# Method Overview: Role-Aligned Rich Attention, Automatic Joint Supervision, and Budgeted Span Decoding

This project addresses a general question: **given any frozen single-forward decision model, how can we use the model's own behavior to train lightweight linear probes that both rank predefined context units and extract contiguous or distributed original-text evidence spans in a single forward pass—with zero human evidence labels?**

We introduce three orthogonal extensions over upstream Jevidence, plus one explicitly optional human-adaptation layer.

## 1. Role-Aligned Rich Attention (`TwoBlock` -> `RoleAttn` -> `RichAttn`)

### Inspiration vs. Backbone-Agnostic Structure
Our initial prototype and pre-fitted reference weights target **`GS1-9B`**, whose `(state, question, options)` XML template, sparse global full-attention layers (`layers 3, 7, 11, 15, 19, 23, 27, 31`, `H=16` query heads each), and `CrossAttentionDecisionHead` directly inspired the four role-aligned query blocks below.

Crucially, however, **the method does not structurally depend on GS1's `(state, question, options)` schema, XML tags, segmented-bidirectional mask, or cross-attention decision head**. As verified across heterogeneous backbones (`karpo-decision-12B` Gemma 4, pure-causal `StartLux-Decision-v1-9B`, 4B non-causal `pplx-decider-flash-v1.3`, and FP8 Chinese binary `slot_lm` `Elephant1-Ad`), constructing `RichAttn` requires only two general preconditions exposed through `BackboneProtocol`:
1. **Global full-attention layers** (`L` layers × `H` query heads = `LH` heads; e.g. `LH = 128` on 8-layer × 16-head models) where decision roles can attend to context tokens.
2. **Token-span boundaries for functional roles**: context tokens, query/task tokens (if present), candidate option tokens, and the terminal decision readout position `T`.

### Feature Construction
Upstream Jevidence builds a `2·LH`-dim **`TwoBlock`** vector (`256`-dim when `LH = 128`):
- `A_T` (`LH`-dim): attention from the decision position `T` to context keys.
- `mean(A_{T-1..T-K})` (`LH`-dim): mean attention from the `K` positions immediately preceding `T`.

We construct **`RoleAttn`** (`4·LH`-dim; `512`-dim when `LH = 128`, internal key `C512`) from the same single forward pass, conditioned on the model's predicted candidate `i`:
1. `query_row` (`LH`-dim): mean attention from query/task tokens to context keys.
2. `candidate_row` (`LH`-dim): mean attention from predicted option `i` tokens to context keys.
3. `candidate_diff` (`LH`-dim): `candidate_i - mean_{k != i}(candidate_k)` (isolating evidence favoring the chosen option over its alternatives).
4. `decision_row` (`LH`-dim): attention from the terminal decision readout token `T` to context keys.

Concatenating `RoleAttn` with `TwoBlock(K=8)` gives **Rich Attention (`RichAttn`, `6·LH`-dim; `768`-dim when `LH = 128`, internal key `C_A768`)**. On clean public benchmarks with Qwen3.5-family backbones, even **without any training** (Step-0 equal-weight sum `ones(6·LH)`, `zero_shot_rich`), `RichAttn` already outperforms the trained upstream Jevidence baseline on every unit metric (`0.5502` Unit Pearson, `87.28%` Hit@1, `84.50%` Recall@5, `92.41%` AUROC on `GS1-9B`). Across heterogeneous architectures (Gemma 4) and domain fine-tuned FP8 Chinese long texts (`Elephant1-Ad`), automatic probe fitting on `RichAttn` becomes essential to suppress noisy heads and recover strong causal attribution.

## 2. Automatic Joint Supervision (`Auto-LOO` -> `Auto-Joint`)

- **Auto-LOO supervision** (`auto_loo`): deletes each context unit `j` once and records probability drop `dp_j = p_full[pred] - p_del_j[pred]`. A linear probe is fitted with per-question negative Pearson loss and selected by dev-set `Q`.
- **Auto-Joint supervision** (`auto_joint_teacher`, internal key `JL`): combines unit LOO deletion targets with **window deletion/retention interventions** (`N = m_full - m_delete`, `D = m_full - m_retain`, calibrated by backbone dev-median `c_scale`) and **boundary shift contrasts** (`1:1:1` weighting), selected on an automatic dev set via `S = (R_u + R_w) / 2`.
- Multiple intervention forwards occur **only during offline teacher generation**; inference always requires **one single full-input forward pass** plus a dot product (`O(T · D)`).

## 3. From Unit Ranking to Budgeted Span Decoding (`Unit` / `Single64` / `Multi3`)

All probes produce per-token scores `s_t` over valid context tokens:
- **Unit ranking (`unit`)**: aggregates `s_t` to units via character-overlap allocation (`normalize="sum"`) and sorts units descending.
- **Single64 (`single` / `single_scope`)**: selects the highest-scoring contiguous window of width `K = min(64, max(1, floor(T_valid / 2)), longest_run)` without crossing allowed-region boundaries when scoped.
- **Multi3 (`multi3`)**: exact dynamic programming selecting up to 3 non-overlapping segments totaling `K` tokens (supporting multi-run / multi-source knapsack constraints). Discontinuous segments are never concatenated; each segment maps deterministically back to half-open character offsets `[a, b)` in the original context.

## 4. Optional Human Adaptation (`human_citation`)

Decision attribution answers *"what drove the model's prediction?"*, whereas product citation often asks *"what contiguous human-readable excerpt justifies the answer?"*. Controlled experiments show these objectives diverge (e.g., `Multi3` raises behavioral `J` by `+6.6` while lowering contiguous full-group coverage from `33.23%` to `21.38%`). When complete human citation is required, an optional `RoleAttn` linear auxiliary scorer (trained on ContractNLI, Evidence Inference, and MultiRC human evidence) can be blended with the frozen automatic probe (`human_citation`). It is strictly opt-in and stored separately under `weights/optional_human/`.
