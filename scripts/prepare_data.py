#!/usr/bin/env python3
"""Verify or inspect local prepared data splits without redistributing raw texts.

External datasets (Jevidence Data, ContractNLI, Evidence Inference 2.0, ERASER
MultiRC) have distinct licenses and are NOT included in this repository.  This
script validates local JSONL records against the schema expected by the
supervision, training, and evaluation pipelines, and can run document-level
deduplication between custom train/dev/test splits.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from attribution.data.splits import deduplicate_documents, load_jsonl, save_jsonl


def validate_record(rec: dict) -> list[str]:
    errs = []
    for k in ("sample_id", "state", "question", "options"):
        if k not in rec:
            errs.append(f"missing required field {k!r}")
    if "options" in rec and (not isinstance(rec["options"], list) or len(rec["options"]) < 2):
        errs.append("options must be a list with at least 2 entries")
    return errs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, required=True, help="Local JSONL file to validate.")
    ap.add_argument("--dedup-against", type=Path, default=None, help="Higher-priority JSONL to deduplicate against.")
    ap.add_argument("--jaccard", type=float, default=0.85, help="5-gram Jaccard threshold (default: 0.85).")
    ap.add_argument("--output", type=Path, default=None, help="Output JSONL after deduplication.")
    args = ap.parse_args()

    rows = load_jsonl(args.input)
    bad = 0
    for r in rows:
        errs = validate_record(r)
        if errs:
            bad += 1
            if bad <= 5:
                print(f"[invalid] {r.get('sample_id')}: {errs}")
    print(json.dumps({"input": str(args.input), "total": len(rows), "invalid": bad}, ensure_ascii=False))
    if bad:
        return 1

    if args.dedup_against is not None:
        ref = load_jsonl(args.dedup_against)
        kept, excluded = deduplicate_documents(
            [str(r["state"]) for r in ref], rows, jaccard_threshold=args.jaccard
        )
        print(json.dumps({"kept": len(kept), "excluded": len(excluded)}, ensure_ascii=False))
        if args.output is not None:
            save_jsonl(args.output, kept)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
