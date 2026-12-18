"""Unit-level overlap-allocation aggregation and deterministic ranking."""
from __future__ import annotations

from typing import Sequence

import numpy as np

from ..data.schema import UnitScore
from ..data.spans import TokenMapping


def aggregate_token_scores_to_units(
    token_scores: np.ndarray,
    mapping: TokenMapping,
    units: Sequence[tuple[int, int]],
) -> np.ndarray:
    """Aggregate memory-token scores ``[T_mem]`` to unit scores ``[M]`` by overlap ratio."""
    return mapping.aggregate_overlap_sum(np.asarray(token_scores, dtype=np.float64), units)


def rank_units(
    state: str,
    unit_scores: Sequence[float] | np.ndarray,
    units: Sequence[tuple[int, int]],
    *,
    top_k: int | None = None,
) -> list[UnitScore]:
    """Sort units descending by score (stable tie-breaking by unit order)."""
    scores = np.asarray(unit_scores, dtype=np.float64)
    if len(scores) != len(units):
        raise ValueError(f"unit_scores len {len(scores)} != units len {len(units)}")
    order = np.argsort(-scores, kind="stable")
    if top_k is not None:
        order = order[: int(top_k)]
    ranked: list[UnitScore] = []
    for rank_idx, u_idx in enumerate(order.tolist(), start=1):
        a, b = int(units[u_idx][0]), int(units[u_idx][1])
        ranked.append(
            UnitScore(
                index=int(u_idx),
                rank=rank_idx,
                score=float(scores[u_idx]),
                span=(a, b),
                text=state[a:b],
            )
        )
    return ranked
