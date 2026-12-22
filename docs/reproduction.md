# Reproduction and Custom Training Guide

## 1. Environment Setup

### CPU / Offline (Tests & Evaluation)
```bash
pip install -e ".[dev]"
python scripts/export_weights.py
pytest -q
```

### GPU / Live GS1-9B Inference & Supervision
Install the tested runtime pins plus upstream `GS1`, and download `GS1-9B` following [upstream GS1 instructions](https://github.com/bigai-nlco/GS1):

```bash
pip install -e ".[gs1]"
pip install git+https://github.com/bigai-nlco/GS1.git@5fd6036
```

Set runtime paths via environment variables (no paths are hardcoded):

```bash
export ATTR_MODEL_DIR=/path/to/GS1-9B
export ATTR_DATA_DIR=/path/to/local_data      # optional, only for benchmark evaluation
export ATTR_CACHE_DIR=/path/to/cache          # optional
export ATTR_OUTPUT_DIR=/path/to/outputs       # optional
```

## 2. Quick Inference on Your Own Inputs

```bash
# List public methods (shows training-free / auto / human-adapted tags)
decispan --list-methods

# Default contiguous span attribution (RichAttn + Auto-Joint + Single64, zero human labels)
decispan examples/sample_requests.jsonl --method rich_joint_single

# Distributed multi-segment decision attribution (same RichAttn + Auto-Joint probe + Multi3)
decispan examples/sample_requests.jsonl --method rich_joint_multi

# Unit-level ranking with RichAttn + Auto-LOO or training-free Zero-Shot RichAttn
decispan examples/sample_requests.jsonl --method rich_loo --decoder unit
decispan examples/sample_requests.jsonl --method zero_shot_rich --decoder unit

# Explicit opt-in Human Citation Adaptation
decispan examples/sample_requests.jsonl --method human_citation
```

## 3. Rebuilding an Automatic Probe on Custom Tasks (Complete 4-Step Pipeline)

1. **Validate & deduplicate** your local JSONL inputs (`state`, `question`, `options`, optional `units`) [CPU]:
   ```bash
   python scripts/prepare_data.py --input my_train.jsonl --dedup-against my_test.jsonl --output my_train_clean.jsonl
   ```
2. **Generate automatic supervision** (`--mode loo` or `--mode joint`; forward/token cost logged automatically) [GPU]:
   ```bash
   python scripts/generate_supervision.py --input my_train_clean.jsonl --mode loo \
     --output outputs/my_train_loo.jsonl --cost-out outputs/my_train_cost.json \
     --cache-db cache/forwards.sqlite
   python scripts/generate_supervision.py --input my_dev.jsonl --mode loo \
     --output outputs/my_dev_loo.jsonl --cache-db cache/forwards.sqlite
   ```
3. **Extract attention features & package `.npz` bundles** (one frozen forward per document; checks candidate alignment) [GPU]:
   ```bash
   python scripts/extract_features.py --input my_train_clean.jsonl --supervision outputs/my_train_loo.jsonl \
     --mode loo --feature-mode rich_ca768 --two-block-k 8 --output cache/train_loo.npz
   python scripts/extract_features.py --input my_dev.jsonl --supervision outputs/my_dev_loo.jsonl \
     --mode loo --feature-mode rich_ca768 --two-block-k 8 --output cache/dev_loo.npz
   ```
   *(For the default `--mode joint` recipe, pass `--mode joint --feature-mode rich_ca768 --two-block-k 8` to `generate_supervision.py`, `extract_features.py`, and `train_probe.py`.)*
4. **Train and export a self-contained probe manifest** [CPU]:
   ```bash
   python scripts/train_probe.py --mode loo --train cache/train_loo.npz --dev cache/dev_loo.npz \
     --feature-mode rich_ca768 --two-block-k 8 --name my_rich_probe --output outputs/my_rich_probe.json
   ```
5. **Verify weight integrity and run offline evaluation** [CPU]:
   ```bash
   python scripts/export_weights.py
   python scripts/evaluate_units.py --scores outputs/eval_rich.jsonl --baseline outputs/eval_j3.jsonl
   python scripts/evaluate_behavior.py --rows outputs/behavior_rows.jsonl --compare JL-B_multi3:JL-B_single
   ```

## 4. Porting to Another Backbone (`BackboneProtocol` & `c_scale` Calibration)

To apply this pipeline to another decision backbone (without modifying core package dependencies):

1. **Implement `decispan.backbones.BackboneProtocol`** (`total_heads`, `full_layers`, `identity()`, `predict_logits()`, `forward_capture()`), reusing the zero-dependency helpers in `decispan.backbones.capture_utils` (`probs_rows`, `group_memory`, `build_token_mapping_from_offsets`, `aggregate_capture_to_units`).
   - Frozen, path-agnostic reference implementations for `karpo-decision-12B`, `StartLux-Decision-v1-9B`, and `pplx-decider-flash-v1.3` are provided in [`examples/cross_backbone_adapters/`](../examples/cross_backbone_adapters/).
2. **Generate scale-calibrated automatic supervision** on a ~1k automatic training pool (using `--c-scale-dev` to compute the backbone's median log-odds margin on your dev split):
   ```bash
   python scripts/generate_supervision.py \
     --backbone my_pkg.my_adapter:MyBackbone --model-dir /path/to/checkpoint \
     --input my_train_1k.jsonl --c-scale-dev my_dev.jsonl --mode joint \
     --output outputs/train_joint.jsonl --cache-db cache/my_backbone.sqlite
   ```
3. **Extract features and train a backbone-specific linear probe** (recording the target `--backbone` and `--template` in the exported manifest):
   ```bash
   python scripts/extract_features.py \
     --backbone my_pkg.my_adapter:MyBackbone --model-dir /path/to/checkpoint \
     --input my_train_1k.jsonl --supervision outputs/train_joint.jsonl \
     --mode joint --feature-mode rich_ca768 --two-block-k 8 --output cache/train_joint.npz

   python scripts/train_probe.py \
     --mode joint --train cache/train_joint.npz --dev cache/dev_joint.npz \
     --feature-mode rich_ca768 --two-block-k 8 \
     --backbone my-backbone-id --template my-template-id \
     --name my_jl_probe --output outputs/my_jl_probe.json
   ```
4. **Run single-forward inference** using `--backbone` and `--probe`:
   ```bash
   decispan examples/sample_requests.jsonl \
     --backbone my_pkg.my_adapter:MyBackbone --model-dir /path/to/checkpoint \
     --probe outputs/my_jl_probe.json --decoder multi3 --budget 64
   ```

## Terminology and Artifact ID Mapping

The README uses self-explanatory public names (`RichAttn`, `RoleAttn`, `TwoBlock`, `Auto-LOO`, `Auto-Joint`). Machine-readable result tables (`results/tables/*.json`) and weight manifests (`weights/*.json`) preserve historical experiment keys for exact reproducibility:

| Public Term | CLI `--method` | Weight / Feature Key | Internal Table Key(s) |
|---|---|---|---|
| `Zero-Shot RichAttn` | `zero_shot_rich` | `rich_ca768` (`ones`) | `eq_ca`, `equal_weight_ca`, `zero_shot_rich` |
| `TwoBlock + Auto-LOO` | `jevidence_loo` | `weights/jevidence_loo_256.json` (`two_block`) | `J3`, `two_block` |
| `RoleAttn + Auto-LOO` | `decision_loo` | `weights/decision_loo_512.json` (`decision_c512`) | `C512` (LOO) |
| `RichAttn + Auto-LOO` | `rich_loo` | `weights/rich_loo_768.json` (`rich_ca768`) | `C_A768`, `C_A_K8` (LOO) |
| `RoleAttn + Auto-Joint` | `decision_joint` | `weights/decision_joint_512.json` (`decision_c512`) | `JL`, `JL-B`, `C512+JL` |
| `RichAttn + Auto-Joint` *(default)* | `rich_joint_single` / `rich_joint_multi` | `weights/rich_joint_768.json` (`rich_ca768`) | `C_A768+JL`, `c_a768_jl`, `JL768` |
| `Human Citation (Opt-In)` | `human_citation` | `weights/optional_human/human_citation_512.json` | `JL+HUM@1.0`, `human_citation` |
