#!/usr/bin/env python3
"""Extract frozen backbone attention features and pair them with automatic supervision into an NPZ bundle.

Bridges ``scripts/generate_supervision.py`` and ``scripts/train_probe.py``:
runs ONE full-input forward per input record, checks candidate alignment with
the generated supervision JSONL, and writes a training or dev ``.npz`` bundle.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from attribution.backbones.base import load_backbone
from attribution.data.splits import load_jsonl
from attribution.supervision.bundles import build_joint_bundle, build_loo_bundle, save_bundle


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, required=True, help="Raw input JSONL (state, question, options).")
    ap.add_argument("--supervision", type=Path, required=True, help="Supervision JSONL from generate_supervision.py.")
    ap.add_argument("--mode", choices=["loo", "joint"], required=True, help="Bundle format matching train_probe.py.")
    ap.add_argument("--feature-mode", choices=["two_block", "decision_c512", "rich_ca768"], default="rich_ca768")
    ap.add_argument("--two-block-k", type=int, default=None)
    ap.add_argument("--output", type=Path, required=True, help="Output .npz bundle path.")
    ap.add_argument(
        "--backbone",
        default="gs1",
        help="Backbone spec: 'gs1' (default) or 'module.path:ClassName'.",
    )
    ap.add_argument("--model-dir", type=Path, default=None, help="Path to backbone checkpoint (or ATTR_MODEL_DIR).")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    records = load_jsonl(args.input)
    if args.limit > 0:
        records = records[: args.limit]
    sup_rows = load_jsonl(args.supervision)

    backbone = load_backbone(args.backbone, model_dir=args.model_dir, device=args.device)
    if args.mode == "loo":
        bundle = build_loo_bundle(
            backbone,
            records,
            sup_rows,
            feature_mode=args.feature_mode,
            two_block_k=args.two_block_k,
        )
    else:
        bundle = build_joint_bundle(
            backbone,
            records,
            sup_rows,
            feature_mode=args.feature_mode,
            two_block_k=args.two_block_k,
        )
    save_bundle(args.output, bundle)
    print(json.dumps({"output": str(args.output), **bundle["meta"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
