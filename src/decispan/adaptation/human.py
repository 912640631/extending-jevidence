"""Optional Human Adaptation (JL+HUM@lambda) loaded strictly on explicit request.

Pure-automatic inference paths never import or read files under
``weights/optional_human/``.  Removing ``weights/optional_human/`` leaves all
automatic methods (equal_weight_ca, jevidence, rich_attention, joint_single,
joint_multi, both_g_ref) fully functional.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ..probes.linear import LinearProbe


def load_human_adaptation_artifact(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"Optional human adaptation artifact not found at {p}. "
            "Use a pure-automatic method (e.g. 'rich_joint_single', 'rich_joint_multi', 'rich_loo') "
            "or restore weights/optional_human/hum_512.json."
        )
    return json.loads(p.read_text(encoding="utf-8"))


def apply_human_adaptation(
    base_probe: LinearProbe,
    human_artifact_path: str | Path,
    *,
    lam: float = 1.0,
) -> LinearProbe:
    """Blend frozen JL-B raw probe with standardized human-evidence auxiliary weights."""
    art = load_human_adaptation_artifact(human_artifact_path)
    if base_probe.feature_mode != "decision_c512" or base_probe.dim != 512:
        raise ValueError("Human adaptation requires a 512-dim decision_c512 base probe (JL-B).")
    w_hum = np.asarray(art["w_hum"], dtype=np.float64)
    st = art["score_stats"]
    mu_jl, sd_jl = float(st["JL"]["mean"]), float(st["JL"]["std"])
    mu_h, sd_h = float(st["HUM"]["mean"]), float(st["HUM"]["std"])
    w_eff = (base_probe.weights / sd_jl) + float(lam) * (w_hum / sd_h)
    offset = -(mu_jl / sd_jl) - float(lam) * (mu_h / sd_h) + float(base_probe.bias) / sd_jl
    return LinearProbe(
        name=f"JL+HUM@{lam:g}",
        feature_mode="decision_c512",
        weights=w_eff,
        bias=float(offset),
        two_block_k=None,
        supervision="auto_joint_teacher + human_evidence",
        human_labels_used=True,
        metadata={
            "base_probe": base_probe.name,
            "human_sources": art.get("human_sources", ["contractnli", "evidence_inference", "multirc"]),
            "blend_lambda": float(lam),
        },
    )
