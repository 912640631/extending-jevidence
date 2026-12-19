# Method Overview: Extending Jevidence on Frozen GS1-9B

This project starts from a single question: **given a frozen System-One decision model (`GS1-9B`), how can we use the model's own behavior to train lightweight linear probes that both rank predefined context units and extract contiguous or distributed original-text evidence spans in a single forward pass?**

We introduce three orthogonal extensions over upstream Jevidence, plus one explicitly optional human-adaptation layer.

## 1. Enriched Attention Features (`two_block` -> `C512` -> `C_A768`)

### Architectural Motivation from GS1-9B
GS1-9B combines three structural design choices that directly inspire our feature layout:
1. **Role-delimited template & segmented bidirectionality (`xml_decision`)**: Every request is compiled into explicit `<state>`, `<question>`, `<option>`, and terminal `<|decide|>` spans. In full-attention layers, `<question>` attends to `<state>`, all sibling `<option>` segments attend to `<state>`, `<question>`, and one another, and `<|decide|>` attends to all preceding roles (while earlier roles cannot see `<|decide|>`).
2. **Sparse global full-attention layers**: GS1-9B interleaves 3 causal Gated DeltaNet layers with 1 full-attention layer (`layers 3, 7, 11, 15, 19, 23, 27, 31`, `H=16` query heads each). These `L=8` layers are the only global token-to-token channel connecting decision roles to arbitrary `<state>` tokens.
3. **Native `CrossAttentionDecisionHead`**: GS1's top decision head queries state memory with pooled question, decision, and candidate representations to compare options. Reading the four corresponding attention blocks across all 8 full-attention layers mirrors that comparative retrieval across depth while retaining token-level alignment and direct comparability with Jevidence's `two_block`.

### Feature Construction
Upstream Jevidence builds a 256-dim `two_block` vector from the `L=8` full-attention layers × `H=16` query heads of GS1-9B:
- `A_T` (128-dim): attention from the decision position `T` to state keys.
- `mean(A_{T-1..T-K})` (128-dim): mean attention from the `K` positions immediately preceding `T`.

We construct **decision-centric attention (`C512`, 512-dim)** from the same single forward pass, conditioned on the model's predicted candidate `i`:
1. `question_row` (128-dim): mean attention from `<question>` tokens to `<state>` keys.
2. `candidate_row` (128-dim): mean attention from predicted `<option_i>` tokens to `<state>` keys.
3. `candidate_diff` (128-dim): `candidate_i - mean_{k != i}(candidate_k)` (isolating evidence favoring the chosen option over its alternatives).
4. `decision_row` (128-dim): attention from the terminal `<|decide|>` token `T` to `<state>` keys.

Concatenating `C512` with `two_block(K=8)` gives **Rich Attention (`C_A768`, 768-dim)**. Because GS1's segmented bidirectionality and decision training already align these role queries with evidence retrieval, even **without any training** (Step-0 equal-weight sum `ones(768)`), `C_A768` already outperforms the trained `J3` baseline on every unit metric (`0.5502` Unit Pearson, `87.28%` Hit@1, `84.50%` Recall@5, `92.41%` AUROC).

## 2. Automatic Joint Supervision (`LOO` -> `JL`)

- **LOO supervision** (`auto_loo`): deletes each context unit `j` once and records probability drop `dp_j = p_full[pred] - p_del_j[pred]`. A linear probe is fitted with per-question negative Pearson loss and selected by dev-set `Q`.
- **Joint auto-supervision** (`auto_joint_teacher`, `JL`): combines unit LOO deletion targets with **window deletion/retention interventions** (`N = m_full - m_delete`, `D = m_full - m_retain`) and **boundary shift contrasts** (`1:1:1` weighting), selected on an automatic dev set via `S = (R_u + R_w) / 2`.
- Multiple intervention forwards occur **only during offline teacher generation**; inference always requires **one single full-input forward pass** plus a dot product (`O(T · D)`).

## 3. From Unit Ranking to Budgeted Span Decoding (`Unit` / `Single64` / `Multi3`)

All probes produce per-token scores `s_t` over valid memory tokens:
- **Unit ranking (`unit`)**: aggregates `s_t` to units via character-overlap allocation (`normalize="sum"`) and sorts units descending.
- **Single64 (`single` / `single_scope`)**: selects the highest-scoring contiguous window of width `K = min(64, max(1, floor(T_valid / 2)), longest_run)` without crossing allowed-region boundaries when scoped.
- **Multi3 (`multi3`)**: exact dynamic programming selecting up to 3 non-overlapping segments totaling `K` tokens (supporting multi-run / multi-source knapsack constraints). Discontinuous segments are never concatenated; each segment maps deterministically back to half-open character offsets `[a, b)` in the original `state`.

## 4. Optional Human Adaptation (`JL+HUM@1.0`)

Decision attribution answers *"what drove the model's prediction?"*, whereas product citation often asks *"what contiguous human-readable excerpt justifies the answer?"*. Controlled experiments show these objectives diverge (e.g., `Multi3` raises behavioral `J` by `+6.6` while lowering contiguous full-group coverage from `33.23%` to `21.38%`). When complete human citation is required, an optional 512-dim linear auxiliary scorer (`HUM`, trained on ContractNLI, Evidence Inference, and MultiRC human evidence) can be blended with frozen `JL-B` (`human_adaptation`). It is strictly opt-in and stored separately under `weights/optional_human/`.
