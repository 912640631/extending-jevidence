"""Package raw inputs + automatic supervision JSONL into training NPZ bundles.

Bridges ``scripts/generate_supervision.py`` and ``scripts/train_probe.py``:
runs one frozen full-input forward per record to extract attention features,
verifies predicted-candidate alignment with the supervision file, and saves
self-contained ``.npz`` bundles for LOO or Joint probe training.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..data.schema import default_line_units, normalize_request
from ..data.spans import TokenMapping
from ..features.rich import assemble_rich_features
from ..features.two_block import assemble_two_block


def _assemble_features(
    a_arr: np.ndarray,
    c_arr: np.ndarray,
    *,
    feature_mode: str,
    two_block_k: int | None,
) -> np.ndarray:
    if feature_mode == "two_block":
        return assemble_two_block(a_arr, k=int(two_block_k or 11))
    if feature_mode == "decision_c512":
        return np.asarray(c_arr, dtype=np.float32)
    if feature_mode == "rich_ca768":
        return assemble_rich_features(c_arr, a_arr, k=int(two_block_k or 8))
    raise ValueError(f"Unknown feature_mode: {feature_mode!r}")


def _char_span_to_token_span(mapping: TokenMapping, a: int, b: int) -> tuple[int, int] | None:
    """Map half-open character span ``[a, b)`` to inclusive memory token span ``(first, last)``."""
    matched = [
        tok
        for tok, cs, ce in zip(mapping.tokens, mapping.char_starts, mapping.char_ends)
        if ce > a and cs < b
    ]
    if not matched:
        return None
    return int(matched[0]), int(matched[-1])


def build_loo_bundle(
    backbone: Any,
    records: Sequence[dict[str, Any]],
    supervision_rows: Sequence[dict[str, Any]],
    *,
    feature_mode: str = "rich_ca768",
    two_block_k: int | None = None,
) -> dict[str, Any]:
    """Extract unit features paired with LOO probability drops (zero human labels)."""
    sup_by_id = {str(r["sample_id"]): r for r in supervision_rows}
    features_list: list[np.ndarray] = []
    drops_list: list[np.ndarray] = []
    sample_ids: list[str] = []
    skipped_mismatch = 0

    for rec in records:
        sid = str(rec["sample_id"])
        sup = sup_by_id.get(sid)
        if sup is None:
            continue
        req = normalize_request(rec)
        units = [tuple(int(v) for v in u) for u in sup.get("units") or (req.units or default_line_units(req.state))]
        cap = backbone.forward_capture(req, units=units)
        if "predicted" in sup and int(cap.predicted) != int(sup["predicted"]):
            skipped_mismatch += 1
            continue

        if cap.a_unit is not None and cap.c_unit is not None and len(units) == cap.c_unit.shape[0]:
            x_u = _assemble_features(cap.a_unit, cap.c_unit, feature_mode=feature_mode, two_block_k=two_block_k)
        else:
            x_tok = _assemble_features(cap.a_tokens, cap.c_tokens, feature_mode=feature_mode, two_block_k=two_block_k)
            # TokenMapping.aggregate_overlap_sum expects [..., T_mem] -> [..., M]
            x_u = cap.mapping.aggregate_overlap_sum(x_tok.T, units).T.astype(np.float32)

        features_list.append(x_u)
        drops_list.append(np.asarray(sup["drops"], dtype=np.float64))
        sample_ids.append(sid)

    return {
        "features": np.array(features_list, dtype=object),
        "drops": np.array(drops_list, dtype=object),
        "sample_ids": np.array(sample_ids, dtype=object),
        "meta": {
            "mode": "loo",
            "feature_mode": feature_mode,
            "two_block_k": two_block_k,
            "kept": len(sample_ids),
            "skipped_candidate_mismatch": skipped_mismatch,
        },
    }


def build_joint_bundle(
    backbone: Any,
    records: Sequence[dict[str, Any]],
    supervision_rows: Sequence[dict[str, Any]],
    *,
    feature_mode: str = "decision_c512",
    two_block_k: int | None = None,
) -> dict[str, Any]:
    """Extract token features paired with automatic LOO + window + boundary labels."""
    sup_by_id = {str(r["sample_id"]): r for r in supervision_rows}
    items: list[dict[str, Any]] = []
    skipped_mismatch = 0

    for rec in records:
        sid = str(rec["sample_id"])
        sup = sup_by_id.get(sid)
        if sup is None:
            continue
        req = normalize_request(rec)
        cap = backbone.forward_capture(req)
        if "predicted" in sup and int(cap.predicted) != int(sup["predicted"]):
            skipped_mismatch += 1
            continue

        x_tok = _assemble_features(cap.a_tokens, cap.c_tokens, feature_mode=feature_mode, two_block_k=two_block_k)

        unit_spans, unit_targets = [], []
        for (ua, ub), drop in zip(sup.get("units", []), sup.get("unit_drops", [])):
            ts = _char_span_to_token_span(cap.mapping, int(ua), int(ub))
            if ts is not None:
                unit_spans.append(ts)
                unit_targets.append(float(drop))

        window_spans, window_targets = [], []
        for w in sup.get("windows", []):
            wa, wb = w["char_span"]
            ts = _char_span_to_token_span(cap.mapping, int(wa), int(wb))
            if ts is not None:
                window_spans.append(ts)
                window_targets.append(float(w["target"]))

        boundary_pairs = []
        for bp in sup.get("boundary_pairs", []):
            ta = _char_span_to_token_span(cap.mapping, int(bp["span_a"][0]), int(bp["span_a"][1]))
            tb = _char_span_to_token_span(cap.mapping, int(bp["span_b"][0]), int(bp["span_b"][1]))
            if ta is not None and tb is not None:
                boundary_pairs.append((ta, tb, float(bp["delta_target"])))

        items.append(
            {
                "sample_id": sid,
                "x_tokens": x_tok.astype(np.float32),
                "unit_spans": unit_spans,
                "unit_targets": np.asarray(unit_targets, dtype=np.float64),
                "window_spans": window_spans,
                "window_targets": np.asarray(window_targets, dtype=np.float64),
                "boundary_pairs": boundary_pairs,
            }
        )

    return {
        "items": np.array(items, dtype=object),
        "meta": {
            "mode": "joint",
            "feature_mode": feature_mode,
            "two_block_k": two_block_k,
            "kept": len(items),
            "skipped_candidate_mismatch": skipped_mismatch,
        },
    }


def save_bundle(path: str | Path, bundle: dict[str, Any]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    arrays = {k: v for k, v in bundle.items() if k != "meta"}
    np.savez(p, **arrays)
    return p
