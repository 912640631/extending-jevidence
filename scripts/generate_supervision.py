#!/usr/bin/env python3
"""Generate purely automatic LOO or joint-teacher supervision from raw JSONL inputs.

Supports GS1-9B (default) or any custom backbone implementing ``BackboneProtocol``
via ``--backbone module.path:ClassName``.  No human evidence annotations are read
or required.  Intervention forward responses are deduplicated in a portable SQLite
cache and exact forward/token costs are saved.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from attribution.backbones.base import load_backbone
from attribution.data.splits import load_jsonl, save_jsonl
from attribution.supervision.interventions import InterventionCache
from attribution.supervision.loo import generate_loo_targets
from attribution.supervision.teacher import estimate_margin_scale, generate_joint_teacher_labels


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, required=True, help="Raw input JSONL (state, question, options, optional units).")
    ap.add_argument("--mode", choices=["loo", "joint"], default="loo", help="Automatic supervision mode.")
    ap.add_argument("--output", type=Path, required=True, help="Output JSONL of automatic supervision labels.")
    ap.add_argument("--cost-out", type=Path, default=None, help="Optional JSON file recording forward/token cost.")
    ap.add_argument("--cache-db", type=Path, default=None, help="Optional SQLite forward cache path.")
    ap.add_argument(
        "--backbone",
        default="gs1",
        help="Backbone spec: 'gs1' (default) or 'module.path:ClassName'.",
    )
    ap.add_argument("--model-dir", type=Path, default=None, help="Path to backbone checkpoint (or ATTR_MODEL_DIR).")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument(
        "--c-scale",
        type=float,
        default=1.0,
        help="Log-odds margin scale normalizing joint window/boundary targets (default: 1.0).",
    )
    ap.add_argument(
        "--c-scale-dev",
        type=Path,
        default=None,
        help="Optional dev JSONL used to auto-estimate median margin c_scale (overrides --c-scale).",
    )
    ap.add_argument("--limit", type=int, default=0, help="Optional max number of records (0 = all).")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rows = load_jsonl(args.input)
    if args.limit > 0:
        rows = rows[: args.limit]
    backbone = load_backbone(args.backbone, model_dir=args.model_dir, device=args.device)
    ident = backbone.identity()
    ck = str(ident.get("files_sha256") or ident.get("model") or args.backbone)[:16]

    c_scale = float(args.c_scale)
    if args.c_scale_dev is not None:
        dev_rows = load_jsonl(args.c_scale_dev)
        c_scale = estimate_margin_scale(backbone, dev_rows)

    cache = InterventionCache(args.cache_db) if args.cache_db else None
    try:
        if args.mode == "loo":
            out_rows, cost = generate_loo_targets(backbone, rows, cache=cache, checkpoint_id=ck)
        else:
            out_rows, cost = generate_joint_teacher_labels(
                backbone, rows, c_scale=c_scale, cache=cache, checkpoint_id=ck, seed=args.seed
            )
    finally:
        if cache is not None:
            cache.close()

    save_jsonl(args.output, out_rows)
    cost_payload = {
        "mode": args.mode,
        "backbone": ident.get("model", args.backbone),
        "c_scale": c_scale,
        "records": len(out_rows),
        "human_labels_used": False,
        **cost.to_dict(),
    }
    if args.cost_out is not None:
        args.cost_out.parent.mkdir(parents=True, exist_ok=True)
        args.cost_out.write_text(json.dumps(cost_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(cost_payload, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
