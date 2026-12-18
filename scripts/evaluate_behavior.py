#!/usr/bin/env python3
"""Evaluate span-level behavioral attribution (J, N, D, flip, keep) with paired bootstrap."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from attribution.data.splits import load_jsonl
from attribution.evaluation.attribution import aggregate_behavior_rows
from attribution.evaluation.stats import paired_bootstrap_diff


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows", type=Path, required=True, help="Behavior rows JSONL with method, task, document_id, sample_id, J, N, D.")
    ap.add_argument("--compare", action="append", default=[], help="Paired contrast 'methodA:methodB' (repeatable).")
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args()

    all_rows = load_jsonl(args.rows)
    by_method: dict[str, list[dict]] = {}
    for r in all_rows:
        by_method.setdefault(str(r["method"]), []).append(r)

    table = {m: aggregate_behavior_rows(rs) for m, rs in sorted(by_method.items())}
    contrasts = {}
    for spec in args.compare:
        ma, mb = spec.split(":", 1)
        idx_a = {str(r["sample_id"]): r for r in by_method[ma]}
        idx_b = {str(r["sample_id"]): r for r in by_method[mb]}
        common = sorted(set(idx_a) & set(idx_b))
        meta = [{"source": str(idx_a[s].get("task", "all")), "document_id": str(idx_a[s].get("document_id", s))} for s in common]
        contrasts[f"{ma} - {mb}"] = {
            metric: paired_bootstrap_diff(
                meta,
                [float(idx_a[s][metric]) for s in common],
                [float(idx_b[s][metric]) for s in common],
            )
            for metric in ("J", "N", "D")
        }

    out = {"table": table, "contrasts": contrasts}
    text = json.dumps(out, ensure_ascii=False, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
