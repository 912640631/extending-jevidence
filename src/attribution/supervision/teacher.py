"""Automatic joint teacher generation (unit LOO + window + boundary interventions)."""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from ..data.schema import AttributionRequest, default_line_units, normalize_request
from .interventions import (
    InterventionCache,
    InterventionCost,
    build_delete_retain_texts,
    compute_behavior_metrics,
    intervention_key,
    margin_from_logits,
)


def _predict(backbone: Any, req: AttributionRequest, *, state_override: str | None = None) -> dict[str, Any]:
    fn = getattr(backbone, "predict_logits", None) or backbone.forward_logits
    if state_override is None:
        return fn(req)
    return fn(req, state_override=state_override)


def estimate_margin_scale(
    backbone: Any,
    records: Sequence[AttributionRequest | dict[str, Any]],
    *,
    min_scale: float = 1e-3,
) -> float:
    """Estimate per-backbone ``c_scale`` as median full-input log-odds margin.

    Normalizing window/boundary targets by ``c_scale`` keeps the 1:1:1 joint
    loss balanced across heterogeneous backbones with different logit scales
    or readout temperatures.
    """
    margins: list[float] = []
    for raw in records:
        req = normalize_request(raw)
        full = _predict(backbone, req)
        tp = int(full["predicted_prompt"])
        logits = np.asarray(full["logits"], dtype=np.float64)
        margins.append(abs(margin_from_logits(logits, tp)))
    if not margins:
        return 1.0
    return float(max(min_scale, float(np.median(margins))))


def _run_or_cache(backbone, req, state_text, tp, checkpoint_id, cache, cost):
    cost.logical_requests += 1
    key = intervention_key(checkpoint_id, req.question, req.options, tp, state_text)
    cached = cache.get(key) if cache is not None else None
    if cached is not None:
        cost.cache_hits += 1
        return np.asarray(cached["logits"], dtype=np.float64), np.asarray(cached["probs_prompt"], dtype=np.float64)
    res = _predict(backbone, req, state_override=state_text)
    cost.new_forwards += 1
    cost.estimated_new_tokens += max(1, len(state_text) // 4 + 64)
    logits = np.asarray(res["logits"], dtype=np.float64)
    probs = np.asarray(res["probs_prompt"], dtype=np.float64)
    if cache is not None:
        cache.put(key, {"logits": logits.tolist(), "probs_prompt": probs.tolist()})
    return logits, probs


def generate_joint_teacher_labels(
    backbone: Any,
    records: Sequence[AttributionRequest | dict[str, Any]],
    *,
    window_chars: int = 240,
    n_windows: int = 6,
    c_scale: float = 1.0,
    cache: InterventionCache | None = None,
    checkpoint_id: str = "gs1-9b",
    seed: int = 42,
) -> tuple[list[dict[str, Any]], InterventionCost]:
    """Generate automatic unit LOO, window ``(N-D)/c_scale``, and boundary teacher labels."""
    scale = float(c_scale)
    if scale <= 0.0:
        raise ValueError(f"c_scale must be positive, got {c_scale}")
    rng = np.random.default_rng(int(seed))
    cost = InterventionCost()
    teacher_rows: list[dict[str, Any]] = []

    for raw in records:
        req = normalize_request(raw)
        units = list(req.units) if req.units is not None else default_line_units(req.state)
        full = _predict(backbone, req)
        tp = int(full["predicted_prompt"])
        logits_full = np.asarray(full["logits"], dtype=np.float64)
        p_full_tp = float(full["probs_prompt"][tp])
        cost.logical_requests += 1
        cost.new_forwards += 1

        unit_drops: list[float] = []
        for ua, ub in units:
            del_text, _ = build_delete_retain_texts(req.state, [(ua, ub)])
            _, probs_del = _run_or_cache(backbone, req, del_text, tp, checkpoint_id, cache, cost)
            unit_drops.append(p_full_tp - float(probs_del[tp]))

        n_chars = len(req.state)
        wlen = min(int(window_chars), max(1, n_chars // 2))
        max_start = max(0, n_chars - wlen)
        starts = sorted({int(v) for v in rng.integers(0, max_start + 1, size=max(1, int(n_windows)))})
        windows = []
        for st in starts:
            sp = (st, min(n_chars, st + wlen))
            del_text, ret_text = build_delete_retain_texts(req.state, [sp])
            l_del, _ = _run_or_cache(backbone, req, del_text, tp, checkpoint_id, cache, cost)
            l_ret, _ = _run_or_cache(backbone, req, ret_text, tp, checkpoint_id, cache, cost)
            bm = compute_behavior_metrics(logits_full, l_del, l_ret, tp, c_scale=scale)
            cal_target = float((bm["N"] - bm["D"]) / scale)
            windows.append({"char_span": [sp[0], sp[1]], "N": bm["N"], "D": bm["D"], "target": cal_target})

        boundary_pairs = []
        if windows:
            best_w = max(windows, key=lambda w: w["target"])
            ba, bb = best_w["char_span"]
            shift = max(16, (bb - ba) // 4)
            for sa, sb in [(max(0, ba - shift), bb), (ba, min(n_chars, bb + shift)), (min(bb - 1, ba + shift), bb)]:
                if (sa, sb) == (ba, bb) or sb <= sa:
                    continue
                del_text, ret_text = build_delete_retain_texts(req.state, [(sa, sb)])
                l_del, _ = _run_or_cache(backbone, req, del_text, tp, checkpoint_id, cache, cost)
                l_ret, _ = _run_or_cache(backbone, req, ret_text, tp, checkpoint_id, cache, cost)
                bm = compute_behavior_metrics(logits_full, l_del, l_ret, tp, c_scale=scale)
                cal_t = float((bm["N"] - bm["D"]) / scale)
                boundary_pairs.append(
                    {
                        "span_a": [ba, bb],
                        "span_b": [sa, sb],
                        "delta_target": float(best_w["target"] - cal_t),
                    }
                )

        teacher_rows.append(
            {
                "sample_id": req.sample_id,
                "predicted": int(full["predicted"]),
                "predicted_prompt": tp,
                "c_scale": scale,
                "units": [[int(a), int(b)] for a, b in units],
                "unit_drops": unit_drops,
                "windows": windows,
                "boundary_pairs": boundary_pairs,
            }
        )
    return teacher_rows, cost
