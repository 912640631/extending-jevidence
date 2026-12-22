# Supervision Taxonomy and Generalization Potential

A core design principle of this release is to state transparently **what each route requires to train/select** and **how strongly it is expected to generalize** to new tasks, domains, or backbones.

## 1. Taxonomy of Routes

| Route | Training & Selection Requirements | Human Evidence Labels? | Teacher Forward Cost | Generalization Potential & Caveats |
|---|---|---|---|---|
| **Equal-weight Rich Attention (`zero_shot_rich`)** | Fixed feature layout (`C512 + two_block K=8`), no weight fitting | **No** | **Zero** | **Lowest setup cost, but backbone-family dependent.** Strongly beats trained `J3` across all three Qwen3.5 (`24 linear + 8 full`) backbones (`87.28%` / `88.66%` / `89.17%` Hit@1 on `GS1-9B` / `StartLux-9B` / `pplx-4B`), but drops to `66.54%` Hit@1 on Gemma 4 (`karpo-12B`, still `+20.1pp` over untrained `two_block`). Best as a zero-cost Qwen3.5 baseline; heterogeneous families benefit strongly from automatic fitting. |
| **Auto LOO Probes (`jevidence_loo` J3, `decision_loo`, `rich_loo` C_A768)** | Raw inputs `(state, question, options, units)`, per-unit deletion forwards, automatic dev `Q` | **No** | Moderate (`~M+1` forwards/doc; ~48.9k for 2k docs; half for 1k controlled pool) | **Strong cross-task and cross-backbone automatic refit.** Requires unit segmentation for training targets and full-attention access. `C_A768` transfers well to span decoding (`Single64` / `Multi3`) across all four tested backbones. |
| **Auto Joint Probes (`rich_joint_single` / `rich_joint_multi` JL-B, `both_g_ref`)** | Raw inputs + automatic LOO, window, and boundary intervention teacher (`c_scale`-calibrated across backbones); automatic dev `S` | **No** | Higher (~39.2k new forwards per 1k LOO docs; ~83.4k for 2k full pool) | **Strongest behavioral attribution on held-out tasks across all four backbones.** Verified on `fresh 320` + `replica 320` (640 held-out docs, 8 tasks) on `GS1-9B`, `karpo-decision-12B`, `StartLux-Decision-v1-9B`, and `pplx-decider-flash-v1.3`. |
| **Budgeted Decoders (`single`, `single_scope`, `multi3`, `dual_free`, `source_split`)** | Token scores, budget `B`, optional `allowed` region boundaries | **No** | **Zero** (pure DP / scan) | **Task-, probe-, and backbone-agnostic.** `Multi3` delivers significant positive `ΔJ` over `Single64` in **100% of tested cells** (GS1-9B + 18/18 cross-backbone cells across 3 heterogeneous models and 2 batches). |
| **Optional Human Adaptation (`human_citation` JL+HUM@1.0)** | Gold human evidence spans/groups (ContractNLI, Evidence Inference, MultiRC) | **Yes** | Low (linear fit on cached features) | **Strong in-domain excerpt gain** (`char F1: 52.9% -> 56.6%`, `full coverage: 28.6% -> 33.4%`), **weaker out-of-domain guarantee** when citation style or domain shifts. Kept strictly opt-in. |
| **Input & Output Policies (`allowed` regions, `source_split`, `empty_policy`)** | Request schema (`allowed`, `units`, observable no-evidence option wording) | **No** | **Zero** | Input adaptation helpers; document their structural preconditions (e.g., `units` mode assumes short sentence/clause units, not multi-paragraph lines). |

## 2. Backbone Portability vs. Weight Transfer (Empirically Verified)

Two distinct questions should not be conflated:

1. **Method portability (empirically verified across 4 backbones)**: The three-stage automatic pipeline—role-aligned rich attention (`C512` / `C_A768`), zero-human-label supervision (`LOO` / `c_scale`-calibrated `JL`), and budgeted decoding (`Single64` / `Multi3`)—has been validated beyond `GS1-9B` on three heterogeneous decision models in [`docs/analysis/cross_backbone_generalization.md`](analysis/cross_backbone_generalization.md):
   - **`karpo-decision-12B`** (Gemma 4 12B, 40 sliding + 8 bidirectional full layers, option-code readout),
   - **`StartLux-Decision-v1-9B`** (Qwen3.5 9B, 24 linear + 8 **pure causal** full layers, letter readout), and
   - **`pplx-decider-flash-v1.3`** (Qwen3.5 4B, 24 linear + 8 global non-causal full layers, 255-way linear readout + native `locate-span`).

   Across all three models (using the 1k controlled automatic pool and `c_scale` margin normalization), `Multi3` improves behavioral `J` over `Single64` in **18/18** cells and `JL` beats `J3` in **6/6** model-batch cells. At the same time, backbone family and architecture clearly shape both zero-training usability and individual feature blocks: training-free `zero_shot_rich` works strongly out of the box on all three Qwen3.5 (`linear + full`) models (`87.3%–89.2%` Hit@1) but drops to `66.5%` on Gemma 4 (`sliding + full`, `karpo-12B`), where 1k automatic fitting recovers `88.6%` Hit@1 and lifts Multi3 `J` from `7.07` to `11.00–11.16`; meanwhile, pure-causal option-order asymmetry reduces `candidate_diff`'s marginal value on `StartLux-9B`, and `C512` alone underperforms `J3` on `pplx-4B` until combined with `two_block` in `C_A768`.

2. **Direct weight transfer (not supported)**: Shipped `weights/*.json` vectors are strictly tied to **`GS1-9B`** (layers `3, 7, 11, 15, 19, 23, 27, 31`, 16 query heads, `xml_decision` template). **Cross-backbone probe weights are not redistributed.** Moving to another backbone requires implementing `BackboneProtocol` (see frozen reference adapters in [`examples/cross_backbone_adapters/`](../examples/cross_backbone_adapters/)) and refitting a linear probe via `generate_supervision.py` (with `--c-scale-dev`), `extract_features.py`, and `train_probe.py`—or using training-free `zero_shot_rich`.

## 3. Exact Claims We Support vs. Claims We Avoid

- **Supported**: *"Probe training and model selection use zero human evidence annotations"* for all automatic routes (`zero_shot_rich`, `jevidence_loo`, `rich_loo`, `rich_joint_single`, `rich_joint_multi`) on both `GS1-9B` and the three cross-backbone validation models.
- **Avoided**: We never compare raw absolute `J` across different backbones (which have different temperatures and `c_scale`), never claim direct weight transfer across backbones, and never treat post-hoc best human-eval steps (such as `C_A_K8` step 40) as automatic models (reported strictly in [`docs/analysis/equal_weight_and_steps.md`](analysis/equal_weight_and_steps.md)).
