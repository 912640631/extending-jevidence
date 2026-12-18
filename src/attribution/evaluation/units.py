"""Unit-level evidence localization metrics: Hit@1, Recall@5, AUROC."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

METRIC_KEYS = ("hit@1", "recall@5", "auroc")


def ranking(scores: Sequence[float] | np.ndarray) -> np.ndarray:
    return np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable")


def hit_at(scores: Sequence[float] | np.ndarray, marked: Sequence[int], k: int = 1) -> float:
    if k <= 0 or len(marked) == 0:
        return 0.0
    top = ranking(scores)[:k].tolist()
    return float(bool(set(top) & {int(i) for i in marked}))


def recall_at(scores: Sequence[float] | np.ndarray, marked: Sequence[int], k: int = 5) -> float:
    marked_set = {int(i) for i in marked}
    if not marked_set:
        return float("nan")
    if k <= 0:
        return 0.0
    top = set(ranking(scores)[:k].tolist())
    return float(len(top & marked_set) / len(marked_set))


def auroc(scores: Sequence[float] | np.ndarray, marked: Sequence[int]) -> float:
    s = np.asarray(scores, dtype=np.float64)
    is_marked = np.zeros(len(s), dtype=bool)
    for idx in marked:
        idx = int(idx)
        if not 0 <= idx < len(s):
            raise IndexError(f"marked unit index {idx} outside {len(s)} units")
        is_marked[idx] = True
    pos, neg = s[is_marked], s[~is_marked]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    wins = (pos[:, None] > neg[None, :]).sum()
    ties = (pos[:, None] == neg[None, :]).sum()
    return float((wins + 0.5 * ties) / (len(pos) * len(neg)))


def question_metrics(scores: Sequence[float] | np.ndarray, marked: Sequence[int]) -> dict[str, float]:
    return {
        "hit@1": hit_at(scores, marked, 1),
        "recall@5": recall_at(scores, marked, 5),
        "auroc": auroc(scores, marked),
    }


def _mean_defined(vals: Sequence[float]) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(arr.mean()) if arr.size else float("nan")


def aggregate_unit_metrics(
    per_question: Sequence[Mapping[str, float]],
    sources: Sequence[str] | None = None,
    metric_keys: Sequence[str] = METRIC_KEYS,
) -> dict[str, Any]:
    keys = tuple(metric_keys)
    n = len(per_question)

    def summarize(items: Sequence[Mapping[str, float]]) -> dict[str, Any]:
        means, counts = {}, {}
        for key in keys:
            vals = np.asarray([item.get(key, float("nan")) for item in items], dtype=np.float64)
            means[key] = _mean_defined(vals)
            counts[key] = int(np.isfinite(vals).sum())
        return {"n_questions": len(items), **means, "n_defined": counts}

    overall = summarize(per_question)
    per_source: dict[str, dict[str, Any]] = {}
    macro: dict[str, float] = {}
    if sources is not None:
        if len(sources) != n:
            raise ValueError("sources length must match per_question")
        grouped: dict[str, list[Mapping[str, float]]] = {}
        for item, src in zip(per_question, sources):
            grouped.setdefault(str(src), []).append(item)
        per_source = {src: summarize(grouped[src]) for src in sorted(grouped)}
        macro = {key: _mean_defined([per_source[s][key] for s in per_source]) for key in keys}
    return {"n_questions": n, "overall": overall, "per_source": per_source, "macro_source": macro}
