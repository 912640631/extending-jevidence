"""Unified JSONL command-line interface for unit and span decision attribution."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .api import AttributionEngine
from .probes.linear import load_methods_registry


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="decispan",
        description="Unit-level and span-level decision attribution on frozen decision backbones (default: GS1-9B).",
    )
    p.add_argument("input", type=Path, nargs="?", help="Input JSONL file (state, question, options).")
    p.add_argument("--list-methods", action="store_true", help="Print available public methods and exit.")
    p.add_argument(
        "--backbone",
        default="gs1",
        help="Backbone spec: 'gs1' (default) or 'module.path:ClassName' implementing BackboneProtocol.",
    )
    p.add_argument("--model-dir", type=Path, default=None, help="Path to backbone checkpoint (or set ATTR_MODEL_DIR).")
    p.add_argument("--weights-dir", type=Path, default=None, help="Override weights directory.")
    p.add_argument("--configs-dir", type=Path, default=None, help="Override configs directory.")
    p.add_argument(
        "--probe",
        type=Path,
        default=None,
        help="Optional path to a custom probe manifest JSON (e.g., refitted for another backbone).",
    )
    p.add_argument("--device", default="cuda:0", help="Torch device (default: cuda:0).")
    p.add_argument(
        "--method",
        default="rich_joint_multi",
        help="Public method name (default: rich_joint_multi; see --list-methods).",
    )
    p.add_argument(
        "--decoder",
        default=None,
        choices=["unit", "single", "single_scope", "multi3", "dual_free", "source_split", "top", "head", "tail", "random"],
        help="Override decoder granularity (defaults to method's recommended decoder).",
    )
    p.add_argument("--budget", type=int, default=64, help="Token budget upper bound (default: 64).")
    p.add_argument("--top-k-units", type=int, default=None, help="Optional Top-K cap for unit decoder.")
    p.add_argument("--empty-policy", default="flag", choices=["flag", "abstain", "always"])
    p.add_argument("--threshold", type=float, default=None, help="Optional confidence threshold.")
    p.add_argument("--blend-lambda", type=float, default=None, help="Optional HUM blend weight (human_citation only).")
    p.add_argument("--output", type=Path, default=None, help="Optional output JSONL path (default: stdout).")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.list_methods:
        reg = load_methods_registry(args.configs_dir)
        for name, spec in reg["methods"].items():
            tag = "human-adapted" if spec.get("human_labels_used") else ("training-free" if spec.get("equal_weight") else "auto")
            print(f"{name:18s} [{tag:13s}] dim={spec['feature_dim']:3d}  {spec['purpose']}")
        return 0
    if args.input is None:
        parser.error("the following arguments are required: input")

    engine = AttributionEngine(
        backbone=args.backbone,
        model_dir=args.model_dir,
        device=args.device,
        weights_dir=args.weights_dir,
        configs_dir=args.configs_dir,
    )
    out_stream = args.output.open("w", encoding="utf-8") if args.output else sys.stdout
    try:
        with args.input.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                res = engine.extract(
                    json.loads(line),
                    method=args.method,
                    probe_path=args.probe,
                    decoder=args.decoder,
                    budget=args.budget,
                    top_k_units=args.top_k_units,
                    empty_policy=args.empty_policy,
                    threshold=args.threshold,
                    blend_lambda=args.blend_lambda,
                )
                out_stream.write(json.dumps(res.to_dict(), ensure_ascii=False) + "\n")
                out_stream.flush()
    finally:
        if args.output:
            out_stream.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
