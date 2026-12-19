# Supervision Taxonomy and Generalization Potential

A core design principle of this release is to state transparently **what each route requires to train/select** and **how strongly it is expected to generalize** to new tasks, domains, or backbones.

## 1. Taxonomy of Routes

| Route | Training & Selection Requirements | Human Evidence Labels? | Teacher Forward Cost | Generalization Potential & Caveats |
|---|---|---|---|---|
| **Equal-weight Rich Attention (`equal_weight_ca`)** | Fixed feature layout (`C512 + two_block K=8`), no weight fitting | **No** | **Zero** | **Highest portability / lowest setup cost.** Already beats trained `J3` on all unit metrics (`0.5502` Pearson, `92.41%` AUROC). Feature layout was chosen on GS1-9B; token-level span behavior not yet benchmarked. |
| **Auto LOO Probes (`jevidence` J3, `c512_ablation`, `rich_attention` C_A768)** | Raw inputs `(state, question, options, units)`, per-unit deletion forwards, automatic dev `Q` | **No** | Moderate (`~M+1` forwards/doc; ~48.9k for 2k docs) | **Strong cross-task automatic refit.** Requires unit segmentation for training targets and full-attention access. `C_A768` transfers well to span decoding (`Single64` / `Multi3`) on held-out tasks. |
| **Auto Joint Probes (`joint_single` / `joint_multi` JL-B, `both_g_ref`)** | Raw inputs + automatic LOO, window, and boundary intervention teacher; automatic dev `S` | **No** | Higher (~39.2k new forwards per 1k LOO docs; ~83.4k for 2k full pool) | **Strongest behavioral attribution on held-out tasks.** Verified on `fresh 320` + `replica 320` (640 held-out docs, 8 tasks). Cross-backbone reuse requires refitting the linear probe on the new backbone's heads. |
| **Budgeted Decoders (`single`, `single_scope`, `multi3`, `dual_free`, `source_split`)** | Token scores, budget `B`, optional `allowed` region boundaries | **No** | **Zero** (pure DP / scan) | **Task- and probe-agnostic.** `Multi3` delivers `+3.1` to `+6.9` ΔJ across all four frozen scorers on both `fresh 320` and `replica 320`. |
| **Optional Human Adaptation (`human_adaptation` JL+HUM@1.0)** | Gold human evidence spans/groups (ContractNLI, Evidence Inference, MultiRC) | **Yes** | Low (linear fit on cached features) | **Strong in-domain excerpt gain** (`char F1: 52.9% -> 56.6%`, `full coverage: 28.6% -> 33.4%`), **weaker out-of-domain guarantee** when citation style or domain shifts. Kept strictly opt-in. |
| **Input & Output Policies (`allowed` regions, `source_split`, `empty_policy`)** | Request schema (`allowed`, `units`, observable no-evidence option wording) | **No** | **Zero** | Input adaptation helpers; document their structural preconditions (e.g., `units` mode assumes short sentence/clause units, not multi-paragraph lines). |

## 2. Backbone Portability vs. Weight Transfer

Two distinct questions should not be conflated:
1. **Method portability** (role-aligned rich attention + automatic LOO/joint supervision + Single64/Multi3 decoding): applies conceptually to any transformer-like decision model or multiple-choice LLM exposing full-attention weights, option spans, and candidate logits. That said, the feature extraction is especially natural and lightweight on **GS1-9B** because GS1 provides explicit role spans (`<state>`, `<question>`, `<option>`, `<|decide|>`), segmented bidirectionality across sibling options, and only 8 sparse full-attention layers; purely causal LLMs with dense full attention will differ in layer count and option-order asymmetry.
2. **Direct weight transfer** (reusing the shipped `weights/*.json` vectors): strictly tied to **GS1-9B** (layers `3, 7, 11, 15, 19, 23, 27, 31`, 16 query heads, `xml_decision` template). Moving to another backbone requires re-running `generate_supervision.py`, `extract_features.py`, and `train_probe.py` (or testing an equal-weight baseline over the new backbone's heads).

## 3. Exact Claims We Support vs. Claims We Avoid

- **Supported**: *"Probe training and model selection use zero human evidence annotations"* for all automatic routes (`equal_weight_ca`, `jevidence`, `rich_attention`, `joint_single`, `joint_multi`).
- **Avoided**: We never treat post-hoc best human-eval steps (such as `C_A_K8` step 40) as automatic models; they are reported strictly in [`docs/analysis/equal_weight_and_steps.md`](analysis/equal_weight_and_steps.md) as objective-misalignment diagnostics.
