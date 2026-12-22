#!/usr/bin/env python3
"""Minimal Python API quickstart showing unit, Single64, and Multi3 outputs."""
from __future__ import annotations

import json
from pathlib import Path

from decispan import AttributionEngine


def main() -> None:
    sample_path = Path(__file__).resolve().parent / "sample_requests.jsonl"
    record = json.loads(sample_path.read_text(encoding="utf-8").splitlines()[0])

    # Reads ATTR_MODEL_DIR from the environment (or pass model_dir="/path/to/GS1-9B")
    engine = AttributionEngine(device="cuda:0")

    for label, method, decoder in [
        ("Zero-Shot Rich Attention (Unit)", "zero_shot_rich", "unit"),
        ("Rich Attention + LOO (Unit)", "rich_loo", "unit"),
        ("Default Rich-Joint + Single64", "rich_joint_single", "single"),
        ("Default Rich-Joint + Multi3", "rich_joint_multi", "multi3"),
    ]:
        res = engine.extract(record, method=method, decoder=decoder, budget=64)
        print(f"\n=== {label} ===")
        print(f"predicted={res.predicted} ({res.predicted_option}) p={res.p_final[res.predicted]:.4f} status={res.status}")
        if res.units:
            for u in res.units[:3]:
                print(f"  rank {u.rank} [unit {u.index}, score={u.score:.4f}]: {u.text}")
        for seg in res.segments:
            print(f"  [{seg.source} {seg.span[0]}:{seg.span[1]} tok={seg.tokens}] {seg.text}")


if __name__ == "__main__":
    main()
