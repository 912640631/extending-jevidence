# Reference Cross-Backbone Adapters

This directory contains **frozen, path-agnostic reference implementations** of
`attribution.backbones.BackboneProtocol` used to produce the cross-backbone
validation results in **Table 4** and **Table 5**
([`docs/analysis/cross_backbone_generalization.md`](../../docs/analysis/cross_backbone_generalization.md)).

> **Scope & Dependencies**
> - These adapters are **reference implementations**, not bundled runtime
>   backends. None of their upstream model packages are included in
>   `pyproject.toml`.
> - **Cross-backbone probe weights are not redistributed.** Shipped manifests
>   under `weights/` target `GS1-9B` only. To run learned probes on another
>   backbone, refit a linear probe with zero human labels using the 4-step
>   automatic pipeline below (or use the training-free `equal_weight_ca` route).

## Adapters Included

| File | Class | Target Backbone | Architecture & Attention Mask | Upstream Package / License |
|---|---|---|---|---|
| `karpo_gemma.py` | `KarpoGemmaBackbone` | `karpo-decision-12B` | Gemma 4 12B (`40 sliding + 8 full`, bidirectional) | `karpo-decision` (`Apache-2.0`) |
| `startlux.py` | `StartLuxBackbone` | `StartLux-Decision-v1-9B` | Qwen3.5 9B (`24 linear + 8 full`, pure causal) | `startlux_decision` (`CC-BY-NC-4.0`, non-commercial) |
| `pplx_decider.py` | `PplxDeciderBackbone` | `pplx-decider-flash-v1.3` | Qwen3.5 4B (`24 linear + 8 full`, non-causal + native `locate-span`) | `pplx_decider` (`Apache-2.0`, gated/private HF repo) |

Each adapter reuses the zero-dependency helpers in
`attribution.backbones.capture_utils` (`probs_rows`, `group_memory`,
`build_token_mapping_from_offsets`, `aggregate_capture_to_units`) and performs
lazy imports of upstream packages inside `__init__`.

## Usage Pattern (Refitting an Automatic Probe)

Install the target upstream package in a dedicated environment matching its
`torch`/`transformers` requirements (for example, `karpo-decision` requires
newer `transformers` than the `GS1-9B` pin), add `examples` to `PYTHONPATH`,
and pass `--backbone module:Class` to the standard scripts:

```bash
export PYTHONPATH="$PWD/examples:$PYTHONPATH"
export ATTR_MODEL_DIR=/path/to/checkpoint

# 1. Generate automatic joint supervision with dev-median c_scale calibration
python scripts/generate_supervision.py \
  --backbone cross_backbone_adapters.karpo_gemma:KarpoGemmaBackbone \
  --input my_train.jsonl --c-scale-dev my_dev.jsonl --mode joint \
  --output outputs/train_joint.jsonl --cache-db cache/karpo.sqlite

# 2. Extract single-forward attention features
python scripts/extract_features.py \
  --backbone cross_backbone_adapters.karpo_gemma:KarpoGemmaBackbone \
  --input my_train.jsonl --supervision outputs/train_joint.jsonl \
  --mode joint --feature-mode rich_ca768 --two-block-k 8 \
  --output cache/train_joint.npz

# 3. Train and export a self-contained linear probe manifest
python scripts/train_probe.py \
  --mode joint --train cache/train_joint.npz --dev cache/dev_joint.npz \
  --feature-mode rich_ca768 --two-block-k 8 \
  --backbone karpo-decision-12B --template karpo-blocks-v1 \
  --name karpo_jl_ca768 --output outputs/karpo_jl_ca768.json

# 4. Run single-forward span attribution with the refitted probe
gs1-attr examples/sample_requests.jsonl \
  --backbone cross_backbone_adapters.karpo_gemma:KarpoGemmaBackbone \
  --probe outputs/karpo_jl_ca768.json --decoder multi3 --budget 64
```
