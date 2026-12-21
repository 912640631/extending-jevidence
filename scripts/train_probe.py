#!/usr/bin/env python3
"""Train an automatic LOO or Joint linear probe from cached NPZ feature bundles and export a manifest.

Zero human evidence labels are used in training or model selection:
  - ``--mode loo``: negative-Pearson LOO training with automatic dev-Q selection.
  - ``--mode joint``: automatic LOO + window + boundary training with dev-S selection.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from attribution.probes.joint_train import train_joint_linear_probe
from attribution.probes.linear import save_probe_manifest
from attribution.probes.loo_fit import fit_loo_linear_probe


def _load_loo_npz(path: Path) -> tuple[list[np.ndarray], list[np.ndarray]]:
    data = np.load(path, allow_pickle=True)
    feats = [np.asarray(x, dtype=np.float32) for x in data["features"]]
    drops = [np.asarray(y, dtype=np.float64) for y in data["drops"]]
    return feats, drops


def _load_joint_npz(path: Path) -> list[dict]:
    data = np.load(path, allow_pickle=True)
    return list(data["items"])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["loo", "joint"], required=True)
    ap.add_argument("--train", type=Path, required=True, help="NPZ bundle of training features & auto targets.")
    ap.add_argument("--dev", type=Path, required=True, help="NPZ bundle of automatic dev features & targets.")
    ap.add_argument("--feature-mode", choices=["two_block", "decision_c512", "rich_ca768"], default="rich_ca768")
    ap.add_argument("--two-block-k", type=int, default=None)
    ap.add_argument("--name", default="custom_probe")
    ap.add_argument("--backbone", default="GS1-9B", help="Backbone identifier recorded in the exported manifest.")
    ap.add_argument("--template", default="xml_decision", help="Prompt template identifier recorded in the manifest.")
    ap.add_argument("--output", type=Path, required=True, help="Output JSON weight manifest path.")
    ap.add_argument("--steps", type=int, default=520)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.mode == "loo":
        tr_x, tr_y = _load_loo_npz(args.train)
        dv_x, dv_y = _load_loo_npz(args.dev)
        res = fit_loo_linear_probe(
            tr_x,
            tr_y,
            dv_x,
            dv_y,
            name=args.name,
            feature_mode=args.feature_mode,
            two_block_k=args.two_block_k,
            steps=args.steps,
            lr=0.05 if args.lr is None else args.lr,
            seed=args.seed,
        )
        save_probe_manifest(
            args.output,
            res.probe,
            backbone=args.backbone,
            template=args.template,
            extra={"fit_history": res.history},
        )
        print(json.dumps({"name": args.name, "mode": "loo", "best_step": res.best_step, "best_dev_q": res.best_dev_q}))
    else:
        tr_items = _load_joint_npz(args.train)
        dv_items = _load_joint_npz(args.dev)
        res = train_joint_linear_probe(
            tr_items,
            dv_items,
            name=args.name,
            feature_mode=args.feature_mode,
            two_block_k=args.two_block_k,
            epochs=args.epochs,
            lr=5e-3 if args.lr is None else args.lr,
            seed=args.seed,
        )
        save_probe_manifest(
            args.output,
            res.probe,
            backbone=args.backbone,
            template=args.template,
            extra={"train_history": res.history},
        )
        print(json.dumps({"name": args.name, "mode": "joint", "best_epoch": res.best_epoch, "best_dev_s": res.best_dev_s}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
