#!/usr/bin/env python3
"""Evaluate unit-level attribution (Unit Pearson, Q) and human localization (Hit@1, Recall@5, AUROC).

Supports paired source-stratified, document-clustered bootstrap comparison
between two score JSONL files.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from attribution.data.splits import load_jsonl
from attribution.evaluation.attribution import per_question_pearson, question_q_score
from attribution.evaluation.stats import cluster_bootstrap_mean, paired_bootstrap_diff
from attribution.evaluation.units import METRIC_KEYS, aggregate_unit_metrics, question_metrics


def _score_file(rows: list[dict]) -> dict:
    pearsons, qs, human_rows, sources = [], [], [], []
    per_id = {}
    for r in rows:
        sid = str(r["sample_id"])
        scores = r["unit_scores"]
        p = per_question_pearson(scores, r["drops"]) if "drops" in r and r["drops"] is not None else None
        q = question_q_score(scores, r["drops"]) if "drops" in r and r["drops"] is not None else None
        pearsons.append(p)
        qs.append(q)
        hm = question_metrics(scores, r["marked_units"]) if r.get("marked_units") else None
        if hm is not None:
            human_rows.append(hm)
            sources.append(str(r.get("source", "unknown")))
        per_id[sid] = {"row": r, "pearson": p, "q": q, "human": hm}
    summary = {
        "n_rows": len(rows),
        "unit_pearson": cluster_bootstrap_mean(rows, pearsons),
        "unit_q": cluster_bootstrap_mean(rows, qs),
    }
    if human_rows:
        summary["human_localization"] = aggregate_unit_metrics(human_rows, sources=sources)
    return summary, per_id


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scores", type=Path, required=True, help="JSONL with sample_id, source, document_id, unit_scores, and drops/marked_units.")
    ap.add_argument("--baseline", type=Path, default=None, help="Optional baseline JSONL for paired bootstrap diff.")
    ap.add_argument("--output", type=Path, default=None, help="Optional JSON summary output.")
    args = ap.parse_args()

    summary, per_a = _score_file(load_jsonl(args.scores))
    out = {"primary": summary}
    if args.baseline is not None:
        base_summary, per_b = _score_file(load_jsonl(args.baseline))
        common_ids = [sid for sid in per_a if sid in per_b]
        meta_rows = [per_a[sid]["row"] for sid in common_ids]
        paired = {
            "n_common": len(common_ids),
            "unit_pearson_diff": paired_bootstrap_diff(
                meta_rows,
                [per_a[s]["pearson"] for s in common_ids],
                [per_b[s]["pearson"] for s in common_ids],
            ),
        }
        for mk in METRIC_KEYS:
            paired[f"{mk}_diff"] = paired_bootstrap_diff(
                meta_rows,
                [per_a[s]["human"][mk] if per_a[s]["human"] else None for s in common_ids],
                [per_b[s]["human"][mk] if per_b[s]["human"] else None for s in common_ids],
            )
        out["baseline"] = base_summary
        out["paired_diff"] = paired

    text = json.dumps(out, ensure_ascii=False, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
