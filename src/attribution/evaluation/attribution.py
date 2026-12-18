"""Unit attribution Pearson, Q score, and task-equal behavior aggregation."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np


def per_question_pearson(
    scores: Sequence[float] | np.ndarray,
    targets: Sequence[float] | np.ndarray,
    *,
    min_units: int = 4,
    min_target_range: float = 1e-6,
) -> float | None:
    """Return per-question Pearson r, or None if invalid/degenerate."""
    x = np.asarray(scores, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    if x.size != y.size or x.size < int(min_units):
        return None
    if float(np.max(y) - np.min(y)) <= float(min_target_range):
        return None
    sx = float(np.std(x))
    sy = float(np.std(y))
    if sx <= 1e-12 or sy <= 1e-12:
        return None
    r = float(np.corrcoef(x, y)[0, 1])
    return r if np.isfinite(r) else None


def question_q_score(
    scores: Sequence[float] | np.ndarray,
    drops: Sequence[float] | np.ndarray,
    *,
    min_positive_drop: float = 1e-3,
) -> float | None:
    """Normalized top-unit LOO drop quality ``Q = drop[argmax(score)] / max(drop)``."""
    s = np.asarray(scores, dtype=np.float64)
    d = np.asarray(drops, dtype=np.float64)
    if s.size == 0 or s.size != d.size:
        return None
    d_max = float(np.max(d))
    if d_max <= float(min_positive_drop):
        return None
    top_idx = int(np.argmax(s))
    return float(d[top_idx] / d_max)


def aggregate_behavior_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    task_key: str = "task",
    metrics: Sequence[str] = ("J", "N", "D", "flip", "keep", "length", "segments"),
) -> dict[str, Any]:
    """Compute per-task means and task-equal macro averages."""
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row.get(task_key, "all")), []).append(row)
    per_task: dict[str, dict[str, Any]] = {}
    for task in sorted(grouped):
        trs = grouped[task]
        per_task[task] = {
            k: float(np.mean([float(r[k]) for r in trs if k in r and r[k] is not None]))
            for k in metrics
            if any(k in r and r[k] is not None for r in trs)
        }
        per_task[task]["n"] = len(trs)
    macro = {
        k: float(np.mean([per_task[t][k] for t in per_task if k in per_task[t]]))
        for k in metrics
        if any(k in per_task[t] for t in per_task)
    }
    return {"n": len(rows), "tasks": len(per_task), "macro": macro, "per_task": per_task}
