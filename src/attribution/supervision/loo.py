"""Automatic unit-level leave-one-out (LOO) deletion target generation."""
from __future__ import annotations

from typing import Any, Sequence

from ..data.schema import AttributionRequest, default_line_units, normalize_request
from .interventions import InterventionCache, InterventionCost, build_delete_retain_texts, intervention_key


def _predict(backbone: Any, req: AttributionRequest, *, state_override: str | None = None) -> dict[str, Any]:
    fn = getattr(backbone, "predict_logits", None) or backbone.forward_logits
    if state_override is None:
        return fn(req)
    return fn(req, state_override=state_override)


def generate_loo_targets(
    backbone: Any,
    records: Sequence[AttributionRequest | dict[str, Any]],
    *,
    cache: InterventionCache | None = None,
    checkpoint_id: str = "gs1-9b",
) -> tuple[list[dict[str, Any]], InterventionCost]:
    """Generate per-unit LOO probability drops ``dp_j = p_full[pred] - p_del_j[pred]``.

    Uses only the model's own full-input prediction and single-unit deletion
    forwards (zero human evidence labels).
    """
    cost = InterventionCost()
    outputs: list[dict[str, Any]] = []
    for raw in records:
        req = normalize_request(raw)
        units = list(req.units) if req.units is not None else default_line_units(req.state)
        full = _predict(backbone, req)
        tp = int(full["predicted_prompt"])
        p_full_tp = float(full["probs_prompt"][tp])
        cost.logical_requests += 1
        cost.new_forwards += 1

        drops: list[float] = []
        for ua, ub in units:
            del_state, _ = build_delete_retain_texts(req.state, [(ua, ub)])
            cost.logical_requests += 1
            key = intervention_key(checkpoint_id, req.question, req.options, tp, del_state)
            cached = cache.get(key) if cache is not None else None
            if cached is not None:
                cost.cache_hits += 1
                p_del_tp = float(cached["probs_prompt"][tp])
            else:
                res = _predict(backbone, req, state_override=del_state)
                cost.new_forwards += 1
                cost.estimated_new_tokens += max(1, len(del_state) // 4 + 64)
                p_del_tp = float(res["probs_prompt"][tp])
                if cache is not None:
                    cache.put(
                        key,
                        {
                            "probs_prompt": [float(v) for v in res["probs_prompt"]],
                            "logits": [float(v) for v in res["logits"]],
                        },
                    )
            drops.append(p_full_tp - p_del_tp)

        outputs.append(
            {
                "sample_id": req.sample_id,
                "predicted": int(full["predicted"]),
                "predicted_prompt": tp,
                "p_full": [float(v) for v in full["p_final"]],
                "units": [[int(a), int(b)] for a, b in units],
                "drops": drops,
            }
        )
    return outputs, cost
