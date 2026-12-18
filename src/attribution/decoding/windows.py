"""Fixed-budget span decoders: Single64, Multi3 DP, DualFree, SourceSplit, and controls.

Matches the frozen R4 / score_decode algorithms exactly:
- Single64: maximum-sum contiguous window of width K (ties -> earliest start).
- Multi3: exact DP selecting up to 3 segments with total token length K,
  supporting both single-run and multi-run (never crossing allowed boundaries).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from ..data.schema import AllowedRegion, Segment
from ..data.spans import TokenMapping
from .regions import TokenRun, build_token_runs, effective_budget, merge_token_ranges

NEG = -1e18
TOL = 1e-10


def _run_arrays(token_scores: np.ndarray, runs: Sequence[TokenRun]) -> list[np.ndarray]:
    sc = np.asarray(token_scores, dtype=np.float64)
    return [sc[r.tokens] for r in runs]


def _scan_best_window(arrays: Sequence[np.ndarray], width: int) -> tuple[float, int, int, int] | None:
    best = None
    for ri, arr in enumerate(arrays):
        n = int(arr.size)
        if n < width:
            continue
        pref = np.concatenate([[0.0], np.cumsum(arr)])
        sums = pref[width:] - pref[:-width]
        k = int(np.argmax(sums))
        val = float(sums[k])
        if best is None or val > best[0]:
            best = (val, ri, k, k + width - 1)
    return best


def decode_single(
    token_scores: np.ndarray,
    runs: Sequence[TokenRun],
    budget: int,
) -> tuple[list[tuple[int, int, int]], int]:
    """Return ``([(run_idx, local_i, local_j)], K)`` for best single contiguous window."""
    k = effective_budget(runs, budget, require_single_run=True)
    if k < 1:
        return [], 0
    arrays = _run_arrays(token_scores, runs)
    best = _scan_best_window(arrays, k)
    if best is None:
        return [], k
    _, ri, i, j = best
    return [(ri, i, j)], k


def multi3_run_dp(scores_1d: np.ndarray, k: int, max_segments: int = 3) -> dict:
    """Exact DP on one contiguous run for ``s in 1..max_segments`` and length ``j in 0..k``."""
    arr = np.asarray(scores_1d, dtype=np.float64)
    n = int(arr.size)
    m = int(max_segments)
    out = np.full((m + 1, k + 1), NEG, dtype=np.float64)
    out[0, 0] = 0.0
    in_ = np.full((m + 1, k + 1), NEG, dtype=np.float64)
    in_choice = np.zeros((n, m + 1, k + 1), dtype=bool)
    out_choice = np.zeros((n, m + 1, k + 1), dtype=bool)
    for p in range(1, n + 1):
        scv = float(arr[p - 1])
        start = np.full((m + 1, k + 1), NEG, dtype=np.float64)
        cont = np.full((m + 1, k + 1), NEG, dtype=np.float64)
        start[1:, 1:] = out[0:m, :-1]
        cont[1:, 1:] = in_[1:, :-1]
        take_cont = cont >= start
        new_in = np.maximum(start, cont) + scv
        new_in[0, :] = NEG
        in_choice[p - 1] = take_cont
        new_out = np.maximum(out, in_)
        out_choice[p - 1] = in_ > out
        out, in_ = new_out, new_in
    best = np.maximum(out, in_)
    best[0, :] = out[0, :]
    state = (in_ > out).astype(np.int8)
    state[0, :] = 0
    return {
        "best": best,
        "state": state,
        "in_choice": in_choice,
        "out_choice": out_choice,
        "n": n,
        "max_segments": m,
    }


def _multi_backtrack(run_dp: dict, s: int, j: int) -> list[tuple[int, int]]:
    n = run_dp["n"]
    in_choice = run_dp["in_choice"]
    out_choice = run_dp["out_choice"]
    st = int(run_dp["state"][s, j])
    cur_s, cur_j, p = int(s), int(j), int(n)
    selected = np.zeros(n, dtype=bool)
    while p > 0 and (cur_s > 0 or cur_j > 0):
        if st == 0:
            if out_choice[p - 1, cur_s, cur_j]:
                st = 1
            p -= 1
        else:
            selected[p - 1] = True
            j_old = cur_j
            cur_j -= 1
            if in_choice[p - 1, cur_s, j_old]:
                p -= 1
            else:
                cur_s -= 1
                st = 0
                p -= 1
    segs: list[tuple[int, int]] = []
    i = 0
    while i < n:
        if selected[i]:
            j2 = i
            while j2 + 1 < n and selected[j2 + 1]:
                j2 += 1
            segs.append((i, j2))
            i = j2 + 1
        else:
            i += 1
    return segs


def decode_multi3(
    token_scores: np.ndarray,
    runs: Sequence[TokenRun],
    budget: int,
    *,
    max_segments: int = 3,
) -> tuple[list[tuple[int, int, int]], int]:
    """Select up to ``max_segments`` non-overlapping segments totaling ``K`` tokens."""
    k = effective_budget(runs, budget, require_single_run=False)
    if k < 1:
        return [], 0
    if k == 1:
        return decode_single(token_scores, runs, budget)
    m = int(max_segments)
    arrays = _run_arrays(token_scores, runs)
    n_runs = len(runs)
    dps = [multi3_run_dp(arrays[r], k, max_segments=m) for r in range(n_runs)]

    if n_runs == 1:
        dp = dps[0]
        cands = []
        for s in range(1, m + 1):
            val = float(dp["best"][s, k])
            if val <= NEG / 2:
                continue
            segs = _multi_backtrack(dp, s, k)
            if sum(b - a + 1 for a, b in segs) == k:
                cands.append((val, s, segs))
        if not cands:
            return decode_single(token_scores, runs, budget)
        maxv = max(c[0] for c in cands)
        tol = TOL * max(1.0, abs(maxv))
        tied = [c for c in cands if c[0] >= maxv - tol]
        tied.sort(key=lambda c: c[1])
        _, _, segs = tied[0]
        return [(0, a, b) for a, b in segs], k

    glob = np.full((m + 1, k + 1), NEG, dtype=np.float64)
    glob[0, 0] = 0.0
    choices = []
    for r in range(n_runs):
        dp = dps[r]
        new = glob.copy()
        ch = np.zeros((m + 1, k + 1, 2), dtype=np.int64)
        for sr in range(1, m + 1):
            for jr in range(sr, k + 1):
                val = float(dp["best"][sr, jr])
                if val <= NEG / 2:
                    continue
                for s in range(0, m + 1 - sr):
                    for j in range(0, k - jr + 1):
                        base = float(glob[s, j])
                        if base <= NEG / 2:
                            continue
                        tv = base + val
                        if tv > new[s + sr, j + jr]:
                            new[s + sr, j + jr] = tv
                            ch[s + sr, j + jr, 0] = sr
                            ch[s + sr, j + jr, 1] = jr
        choices.append(ch)
        glob = new

    cands = [(float(glob[s, k]), s) for s in range(1, m + 1) if float(glob[s, k]) > NEG / 2]
    if not cands:
        return decode_single(token_scores, runs, budget)
    maxv = max(c[0] for c in cands)
    tol = TOL * max(1.0, abs(maxv))
    cands.sort(key=lambda c: (c[1], -c[0]))
    s_star = next(c[1] for c in cands if c[0] >= maxv - tol)

    allocs = []
    s, j = s_star, k
    for r in range(n_runs - 1, -1, -1):
        sr, jr = int(choices[r][s, j, 0]), int(choices[r][s, j, 1])
        allocs.append((r, sr, jr))
        s -= sr
        j -= jr
    allocs.reverse()

    wins: list[tuple[int, int, int]] = []
    for r, sr, jr in allocs:
        if sr > 0:
            for a, b in _multi_backtrack(dps[r], sr, jr):
                wins.append((r, a, b))
    wins.sort(key=lambda w: (w[0], w[1]))
    return wins, k


def decode_dual_free(
    token_scores: np.ndarray,
    runs: Sequence[TokenRun],
    budget: int,
) -> tuple[list[tuple[int, int, int]], int]:
    """Select up to 2 free-length segments totaling K tokens."""
    return decode_multi3(token_scores, runs, budget, max_segments=2)


def decode_source_split(
    token_scores: np.ndarray,
    runs: Sequence[TokenRun],
    budget: int,
) -> tuple[list[tuple[int, int, int]], int]:
    """Allocate budget across distinct sources (one best contiguous window per source)."""
    k = effective_budget(runs, budget, require_single_run=False)
    if k < 1:
        return [], 0
    by_source: dict[str, list[int]] = {}
    for idx, r in enumerate(runs):
        by_source.setdefault(r.source, []).append(idx)
    sources = list(by_source.keys())
    if len(sources) <= 1:
        return decode_single(token_scores, runs, budget)
    arrays = _run_arrays(token_scores, runs)
    base_w = max(1, k // len(sources))
    rem = k - base_w * len(sources)
    wins: list[tuple[int, int, int]] = []
    for s_idx, src in enumerate(sources):
        w = base_w + (1 if s_idx < rem else 0)
        sub_runs = by_source[src]
        max_len = max(int(runs[ri].tokens.size) for ri in sub_runs)
        w_eff = min(w, max_len)
        best = None
        for ri in sub_runs:
            arr = arrays[ri]
            if arr.size < w_eff:
                continue
            pref = np.concatenate([[0.0], np.cumsum(arr)])
            sums = pref[w_eff:] - pref[:-w_eff]
            pos = int(np.argmax(sums))
            val = float(sums[pos])
            if best is None or val > best[0]:
                best = (val, ri, pos, pos + w_eff - 1)
        if best is not None:
            wins.append((best[1], best[2], best[3]))
    wins.sort(key=lambda w: (w[0], w[1]))
    return wins, k


def decode_top(
    token_scores: np.ndarray,
    runs: Sequence[TokenRun],
    budget: int,
) -> tuple[list[tuple[int, int, int]], int]:
    """Diagnostic discrete Top-K token selection grouped into contiguous runs."""
    k = effective_budget(runs, budget, require_single_run=False)
    if k < 1:
        return [], 0
    arrays = _run_arrays(token_scores, runs)
    entries = []
    for ri, arr in enumerate(arrays):
        for li in range(arr.size):
            entries.append((-float(arr[li]), int(runs[ri].tokens[li]), ri, li))
    entries.sort()
    chosen = entries[:k]
    by_run: dict[int, list[int]] = {}
    for _, _, ri, li in chosen:
        by_run.setdefault(ri, []).append(li)
    wins: list[tuple[int, int, int]] = []
    for ri in sorted(by_run):
        locs = sorted(by_run[ri])
        start = prev = locs[0]
        for x in locs[1:]:
            if x == prev + 1:
                prev = x
            else:
                wins.append((ri, start, prev))
                start = prev = x
        wins.append((ri, start, prev))
    return wins, k


def decode_control(
    runs: Sequence[TokenRun],
    budget: int,
    which: str,
    *,
    seed: int = 42,
) -> tuple[list[tuple[int, int, int]], int]:
    """Same-budget position controls: ``head``, ``tail``, or ``random``."""
    k = effective_budget(runs, budget, require_single_run=True)
    if k < 1:
        return [], 0
    eligible = [(ri, int(r.tokens.size)) for ri, r in enumerate(runs) if r.tokens.size >= k]
    if not eligible:
        return [], k
    if which == "head":
        ri, _ = eligible[0]
        return [(ri, 0, k - 1)], k
    if which == "tail":
        ri, n = eligible[-1]
        return [(ri, n - k, n - 1)], k
    if which == "random":
        starts = [(ri, pos) for ri, n in eligible for pos in range(0, n - k + 1)]
        rng = np.random.default_rng(int(seed))
        ri, pos = starts[int(rng.integers(0, len(starts)))]
        return [(ri, pos, pos + k - 1)], k
    raise ValueError(f"Unknown control decoder: {which!r}")


def _wins_to_segments(
    wins: Sequence[tuple[int, int, int]],
    runs: Sequence[TokenRun],
    mapping: TokenMapping,
    token_scores: np.ndarray,
) -> tuple[list[Segment], int]:
    """Convert run-local windows to non-empty Segments (merging adjacent within same run)."""
    grouped: dict[int, list[tuple[int, int]]] = {}
    for ri, a, b in wins:
        grouped.setdefault(ri, []).append((int(a), int(b)))
    segments: list[Segment] = []
    token_ranges: list[tuple[int, int]] = []
    sc = np.asarray(token_scores, dtype=np.float64)
    for ri in sorted(grouped):
        run = runs[ri]
        merged_local = merge_token_ranges(grouped[ri])
        for la, lb in merged_local:
            t0 = int(run.tokens[la])
            t1 = int(run.tokens[lb])
            token_ranges.append((t0, t1))
            cspan = mapping.char_span(t0, t1)
            if cspan is None:
                continue
            ca, cb = cspan
            ca = max(ca, run.char_bounds[0])
            cb = min(cb, run.char_bounds[1])
            while ca < cb and mapping.state[ca].isspace():
                ca += 1
            while cb > ca and mapping.state[cb - 1].isspace():
                cb -= 1
            if ca >= cb:
                continue
            text = mapping.state[ca:cb]
            seg_score = float(sc[run.tokens[la : lb + 1]].sum())
            segments.append(
                Segment(
                    source=run.source,
                    span=(ca, cb),
                    text=text,
                    tokens=(t0, t1),
                    score=seg_score,
                )
            )
    merged_toks = merge_token_ranges(token_ranges)
    used_len = sum(b - a + 1 for a, b in merged_toks)
    return segments, int(used_len)


def decode_windows(
    token_scores: np.ndarray,
    mapping: TokenMapping,
    allowed: Sequence[AllowedRegion],
    *,
    decoder: str = "single",
    budget: int = 64,
    seed: int = 42,
) -> tuple[list[Segment], int, int]:
    """Decode token scores into original-text ``(segments, K, used_token_length)``."""
    scoped = decoder != "single"
    runs = build_token_runs(mapping, allowed, scoped=scoped)
    if not runs:
        return [], 0, 0
    if decoder in ("single", "single_scope"):
        wins, k = decode_single(token_scores, runs, budget)
    elif decoder == "multi3":
        wins, k = decode_multi3(token_scores, runs, budget, max_segments=3)
    elif decoder == "dual_free":
        wins, k = decode_dual_free(token_scores, runs, budget)
    elif decoder == "source_split":
        wins, k = decode_source_split(token_scores, runs, budget)
    elif decoder == "top":
        wins, k = decode_top(token_scores, runs, budget)
    elif decoder in ("head", "tail", "random"):
        wins, k = decode_control(runs, budget, decoder, seed=seed)
    else:
        raise ValueError(f"Unknown decoder: {decoder!r}")
    segments, used_len = _wins_to_segments(wins, runs, mapping, token_scores)
    return segments, k, used_len
