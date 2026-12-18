"""Allowed citable regions and contiguous valid-token runs."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ..data.schema import AllowedRegion
from ..data.spans import TokenMapping


@dataclass(frozen=True)
class TokenRun:
    source: str
    region_id: str
    char_bounds: tuple[int, int]
    tokens: np.ndarray  # memory token indices (strictly increasing, contiguous)


def is_restricted_scope(allowed: Sequence[AllowedRegion], state_len: int) -> bool:
    if not allowed:
        return False
    if len(allowed) == 1 and allowed[0].span[0] == 0 and allowed[0].span[1] == state_len:
        return False
    return True


def _split_contiguous(indices: Sequence[int]) -> list[np.ndarray]:
    if not indices:
        return []
    arr = np.sort(np.unique(np.asarray(indices, dtype=np.int64)))
    cuts = np.where(np.diff(arr) != 1)[0] + 1
    return [chunk for chunk in np.split(arr, cuts) if chunk.size > 0]


def build_token_runs(
    mapping: TokenMapping,
    allowed: Sequence[AllowedRegion],
    *,
    scoped: bool = True,
) -> list[TokenRun]:
    """Build contiguous valid-token runs.

    When ``scoped=False``, ignores allowed region splits and uses all valid
    tokens (reproducing plain-text full-range ``single``).
    When ``scoped=True``, restricts tokens to allowed regions and never joins
    different regions or sources into one run.
    """
    if not mapping.tokens:
        return []
    if not scoped or not allowed:
        src = allowed[0].source if allowed else "document"
        return [
            TokenRun(source=src, region_id="full", char_bounds=(0, len(mapping.state)), tokens=chunk)
            for chunk in _split_contiguous(mapping.tokens)
        ]

    runs: list[TokenRun] = []
    for reg in allowed:
        ra, rb = reg.span
        reg_toks = [
            tok
            for tok, cs, ce in zip(mapping.tokens, mapping.char_starts, mapping.char_ends)
            if ce > ra and cs < rb and cs >= ra and ce <= rb
        ]
        # Fallback to any-overlap if strict containment is empty for tiny regions
        if not reg_toks:
            reg_toks = [
                tok
                for tok, cs, ce in zip(mapping.tokens, mapping.char_starts, mapping.char_ends)
                if ce > ra and cs < rb
            ]
        for chunk in _split_contiguous(reg_toks):
            runs.append(
                TokenRun(
                    source=reg.source,
                    region_id=reg.region_id or reg.source,
                    char_bounds=(ra, rb),
                    tokens=chunk,
                )
            )
    return runs


def effective_budget(runs: Sequence[TokenRun], budget: int, *, require_single_run: bool = False) -> int:
    total_valid = sum(int(r.tokens.size) for r in runs)
    if total_valid <= 0 or budget <= 0:
        return 0
    cap = min(int(budget), max(1, total_valid // 2))
    if require_single_run:
        longest = max(int(r.tokens.size) for r in runs)
        return min(cap, longest)
    return min(cap, total_valid)


def merge_token_ranges(ranges: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge overlapping or adjacent inclusive ``(first, last)`` token ranges."""
    out: list[tuple[int, int]] = []
    for a, b in sorted((int(x), int(y)) for x, y in ranges):
        if out and a <= out[-1][1] + 1:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out
