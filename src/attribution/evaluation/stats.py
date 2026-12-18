"""Source-stratified, document-clustered paired bootstrap statistics.

Matches the frozen convention across all experiments:
  - Resampling unit = document within each source (source-stratified).
  - Default ``n_boot=5000``, ``seed=42``, 95% percentile CI (``alpha=0.05``).
  - ``estimate`` is always the plug-in observed mean, never the bootstrap mean.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

BOOTSTRAP_N = 5000
BOOTSTRAP_SEED = 42
BOOTSTRAP_ALPHA = 0.05
SOURCE_KEY = "source"
CLUSTER_KEY = "document_id"


def _ci95(samples: np.ndarray, alpha: float = BOOTSTRAP_ALPHA) -> list[float] | None:
    arr = np.asarray(samples, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return None
    return [float(np.quantile(arr, alpha / 2.0)), float(np.quantile(arr, 1.0 - alpha / 2.0))]


def _cluster_doc_tables(
    rows: Sequence[Mapping[str, Any]],
    values: Sequence[float | None],
    *,
    source_key: str = SOURCE_KEY,
    cluster_key: str = CLUSTER_KEY,
) -> dict[str, dict[str, Any]]:
    per: dict[str, dict[str, list[float]]] = {}
    for row, value in zip(rows, values):
        if value is None:
            continue
        v = float(value)
        if not math.isfinite(v):
            continue
        src = str(row.get(source_key, "unknown"))
        doc = str(row.get(cluster_key))
        entry = per.setdefault(src, {}).setdefault(doc, [0.0, 0.0])
        entry[0] += v
        entry[1] += 1.0
    tables: dict[str, dict[str, Any]] = {}
    for src in sorted(per):
        docs = sorted(per[src])
        tables[src] = {
            "docs": docs,
            "sums": np.array([per[src][d][0] for d in docs], dtype=np.float64),
            "counts": np.array([per[src][d][1] for d in docs], dtype=np.float64),
        }
    return tables


def cluster_bootstrap_mean(
    rows: Sequence[Mapping[str, Any]],
    values: Sequence[float | None],
    n_boot: int = BOOTSTRAP_N,
    seed: int = BOOTSTRAP_SEED,
    alpha: float = BOOTSTRAP_ALPHA,
    source_key: str = SOURCE_KEY,
    cluster_key: str = CLUSTER_KEY,
) -> dict[str, Any]:
    rows = list(rows)
    values = list(values)
    if len(rows) != len(values):
        raise ValueError(f"rows ({len(rows)}) and values ({len(values)}) length mismatch")
    tables = _cluster_doc_tables(rows, values, source_key=source_key, cluster_key=cluster_key)
    sources = sorted(tables)
    if not sources:
        return {
            "estimate": None,
            "ci95": None,
            "n_rows": 0,
            "n_docs": 0,
            "n_sources": 0,
            "per_source": {},
            "macro_source": {"estimate": None, "ci95": None},
            "n_boot": int(n_boot),
            "seed": int(seed),
            "alpha": float(alpha),
        }

    per_est: dict[str, float] = {}
    total_sum = 0.0
    total_count = 0.0
    per_counts: dict[str, tuple[int, int]] = {}
    for src in sources:
        t = tables[src]
        s = float(t["sums"].sum())
        c = float(t["counts"].sum())
        per_est[src] = s / c
        total_sum += s
        total_count += c
        per_counts[src] = (int(c), len(t["docs"]))

    rng = np.random.default_rng(int(seed))
    boot_total_sum = np.zeros(int(n_boot), dtype=np.float64)
    boot_total_cnt = np.zeros(int(n_boot), dtype=np.float64)
    boot_per_src: dict[str, np.ndarray] = {}

    for src in sources:
        t = tables[src]
        n_docs = len(t["docs"])
        idx = rng.integers(0, n_docs, size=(int(n_boot), n_docs))
        b_sum = t["sums"][idx].sum(axis=1)
        b_cnt = t["counts"][idx].sum(axis=1)
        boot_per_src[src] = b_sum / b_cnt
        boot_total_sum += b_sum
        boot_total_cnt += b_cnt

    boot_overall = boot_total_sum / boot_total_cnt
    boot_macro = np.mean(np.stack([boot_per_src[s] for s in sources], axis=0), axis=0)
    per_source_out = {
        src: {
            "estimate": float(per_est[src]),
            "ci95": _ci95(boot_per_src[src], alpha=alpha),
            "n_rows": per_counts[src][0],
            "n_docs": per_counts[src][1],
        }
        for src in sources
    }
    return {
        "estimate": float(total_sum / total_count),
        "ci95": _ci95(boot_overall, alpha=alpha),
        "n_rows": int(total_count),
        "n_docs": sum(v[1] for v in per_counts.values()),
        "n_sources": len(sources),
        "per_source": per_source_out,
        "macro_source": {
            "estimate": float(np.mean([per_est[s] for s in sources])),
            "ci95": _ci95(boot_macro, alpha=alpha),
        },
        "n_boot": int(n_boot),
        "seed": int(seed),
        "alpha": float(alpha),
    }


def paired_bootstrap_diff(
    rows: Sequence[Mapping[str, Any]],
    values_a: Sequence[float | None],
    values_b: Sequence[float | None],
    n_boot: int = BOOTSTRAP_N,
    seed: int = BOOTSTRAP_SEED,
    alpha: float = BOOTSTRAP_ALPHA,
    source_key: str = SOURCE_KEY,
    cluster_key: str = CLUSTER_KEY,
) -> dict[str, Any]:
    """Paired bootstrap CI for ``values_a - values_b`` on their common valid set."""
    diffs: list[float | None] = []
    for a, b in zip(values_a, values_b):
        if a is None or b is None:
            diffs.append(None)
            continue
        fa, fb = float(a), float(b)
        diffs.append((fa - fb) if (math.isfinite(fa) and math.isfinite(fb)) else None)
    return cluster_bootstrap_mean(
        rows,
        diffs,
        n_boot=n_boot,
        seed=seed,
        alpha=alpha,
        source_key=source_key,
        cluster_key=cluster_key,
    )
