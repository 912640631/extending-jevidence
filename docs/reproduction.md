# Reproduction and Custom Training Guide

## 1. Environment Setup

```bash
pip install -e ".[dev]"
# For live GS1-9B GPU inference/supervision, also install upstream GS1 and tested transformers/tokenizers:
pip install -e ".[gs1]"
pip install git+https://github.com/bigai-nlco/GS1.git@5fd6036
```

Set runtime paths via environment variables (no paths are hardcoded):

```bash
export ATTR_MODEL_DIR=/path/to/GS1-9B
export ATTR_DATA_DIR=/path/to/local_data      # optional, only for training/eval
export ATTR_CACHE_DIR=/path/to/cache          # optional
export ATTR_OUTPUT_DIR=/path/to/outputs       # optional
```

## 2. Quick Inference on Your Own Inputs

```bash
# List public methods (shows training-free / auto / human-adapted tags)
gs1-attr --list-methods

# Default contiguous span attribution (JL-B + Single64, zero human labels)
gs1-attr examples/sample_requests.jsonl --method joint_single

# Distributed multi-segment decision attribution (JL-B + Multi3)
gs1-attr examples/sample_requests.jsonl --method joint_multi

# Unit-level ranking with Rich Attention (C_A768) or training-free Equal-Weight C_A
gs1-attr examples/sample_requests.jsonl --method rich_attention --decoder unit
gs1-attr examples/sample_requests.jsonl --method equal_weight_ca --decoder unit

# Explicit opt-in Human Adaptation (JL+HUM@1.0)
gs1-attr examples/sample_requests.jsonl --method human_adaptation
```

## 3. Rebuilding an Automatic Probe on Custom Tasks

1. **Validate & deduplicate** your local JSONL inputs (`state`, `question`, `options`, optional `units`):
   ```bash
   python scripts/prepare_data.py --input my_train.jsonl --dedup-against my_test.jsonl --output my_train_clean.jsonl
   ```
2. **Generate automatic supervision** (LOO or joint teacher; forward cost logged automatically):
   ```bash
   python scripts/generate_supervision.py --input my_train_clean.jsonl --mode loo \
     --output outputs/my_train_loo.jsonl --cost-out outputs/my_train_cost.json \
     --cache-db cache/forwards.sqlite
   ```
3. **Train and export a self-contained probe manifest**:
   ```bash
   python scripts/train_probe.py --mode loo --train cache/train.npz --dev cache/dev.npz \
     --feature-mode rich_ca768 --two-block-k 8 --name my_rich_probe --output outputs/my_rich_probe.json
   ```
4. **Verify weight integrity and run offline evaluation**:
   ```bash
   python scripts/export_weights.py
   python scripts/evaluate_units.py --scores outputs/eval_rich.jsonl --baseline outputs/eval_j3.jsonl
   python scripts/evaluate_behavior.py --rows outputs/behavior_rows.jsonl --compare JL-B_multi3:JL-B_single
   ```
