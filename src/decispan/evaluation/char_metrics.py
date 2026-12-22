"""Character-level overlap F1, precision, recall, and full-group coverage."""
from __future__ import annotations

from typing import Sequence


def _merge(spans: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for a, b in sorted((int(x), int(y)) for x, y in spans if int(y) > int(x)):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def _span_len(spans: Sequence[tuple[int, int]]) -> int:
    return sum(b - a for a, b in _merge(spans))


def _intersection_len(a_spans: Sequence[tuple[int, int]], b_spans: Sequence[tuple[int, int]]) -> int:
    a = _merge(a_spans)
    b = _merge(b_spans)
    i = j = total = 0
    while i < len(a) and j < len(b):
        lo = max(a[i][0], b[j][0])
        hi = min(a[i][1], b[j][1])
        if hi > lo:
            total += hi - lo
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total


def char_span_f1(
    pred_spans: Sequence[tuple[int, int]],
    gold_spans: Sequence[tuple[int, int]],
) -> dict[str, float]:
    """Compute character-level precision, recall, and F1 between two span unions."""
    plen = _span_len(pred_spans)
    glen = _span_len(gold_spans)
    if plen == 0 and glen == 0:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    if plen == 0 or glen == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    inter = _intersection_len(pred_spans, gold_spans)
    prec = inter / plen
    rec = inter / glen
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {"precision": float(prec), "recall": float(rec), "f1": float(f1)}


def full_group_coverage(
    pred_spans: Sequence[tuple[int, int]],
    gold_group: Sequence[tuple[int, int]],
    *,
    min_span_recall: float = 0.5,
) -> float:
    """Return 1.0 if every gold span in ``gold_group`` has recall >= ``min_span_recall``."""
    if not gold_group:
        return 1.0
    for ga, gb in gold_group:
        if gb <= ga:
            continue
        inter = _intersection_len(pred_spans, [(ga, gb)])
        if (inter / (gb - ga)) < float(min_span_recall):
            return 0.0
    return 1.0


def evaluate_char_groups(
    pred_spans: Sequence[tuple[int, int]],
    gold_groups: Sequence[Sequence[tuple[int, int]]],
    *,
    min_span_recall: float = 0.5,
) -> dict[str, float]:
    """Best-over-alternative-groups character F1 and full-group coverage."""
    if not gold_groups:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "full_coverage": 0.0}
    best_f1 = {"precision": 0.0, "recall": 0.0, "f1": -1.0}
    best_cov = 0.0
    for grp in gold_groups:
        m = char_span_f1(pred_spans, grp)
        if m["f1"] > best_f1["f1"]:
            best_f1 = m
        cov = full_group_coverage(pred_spans, grp, min_span_recall=min_span_recall)
        if cov > best_cov:
            best_cov = cov
    return {**best_f1, "full_coverage": float(best_cov)}
