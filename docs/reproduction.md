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
gs1-attr --list-methods

# Default contiguous span attribution (JL-B + Single64, zero human labels)
gs1-attr examples/sample_requests.jsonl --method joint_single

# Distributed multi-segment decision attribution (same JL-B probe + Multi3)
gs1-attr examples/sample_requests.jsonl --method joint_multi

# Unit-level ranking with Rich Attention (C_A768) or training-free Equal-Weight
gs1-attr examples/sample_requests.jsonl --method rich_attention --decoder unit
gs1-attr examples/sample_requests.jsonl --method equal_weight_ca --decoder unit

# Explicit opt-in Human Adaptation (JL+HUM@1.0)
gs1-attr examples/sample_requests.jsonl --method human_adaptation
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
   *(For `--mode joint`, pass `--mode joint --feature-mode decision_c512` to both `generate_supervision.py`, `extract_features.py`, and `train_probe.py`.)*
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
