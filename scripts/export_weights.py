#!/usr/bin/env python3
"""Verify integrity (SHA256, dimensions, schema) of exported probe manifests in weights/."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from attribution.config import resolve_paths
from attribution.probes.linear import load_probe_manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights-dir", type=Path, default=None)
    args = ap.parse_args()

    wdir = resolve_paths(weights_dir=args.weights_dir).weights_dir
    manifest_path = wdir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    checked = []
    for entry in manifest["weights"]:
        rel = entry["file"]
        p = wdir / rel
        if entry.get("optional") and not p.exists():
            checked.append({"name": entry["name"], "status": "optional_absent"})
            continue
        probe = load_probe_manifest(p, verify_sha256=True)
        assert probe.dim == int(entry["feature_dim"]), f"dim mismatch for {entry['name']}"
        checked.append(
            {
                "name": probe.name,
                "file": rel,
                "dim": probe.dim,
                "feature_mode": probe.feature_mode,
                "human_labels_used": probe.human_labels_used,
                "status": "ok",
            }
        )
    print(json.dumps({"weights_dir": str(wdir), "checked": checked}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
