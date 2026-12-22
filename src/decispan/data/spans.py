"""Exact character <-> token alignment for XML-escaped GS1 state strings."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from itertools import accumulate
from typing import Any, Mapping, Sequence

import numpy as np


class StateSpans:
    """Map plain-text state character spans ``[start, end)`` to inclusive token spans."""

    def __init__(self, state: str, body_start: int, offsets: Sequence[tuple[int, int]]):
        self.state = state
        widths = {"&": 5, "<": 4, ">": 4}
        edges = list(accumulate((widths.get(c, 1) for c in state), initial=int(body_start)))
        self.starts: list[int] = []
        self.ends: list[int] = []
        self.tokens: list[int] = []
        for i, (left, right) in enumerate(offsets):
            left = max(int(left), int(body_start))
            right = min(int(right), edges[-1])
            if left < right:
                self.starts.append(bisect_right(edges, left) - 1)
                self.ends.append(bisect_left(edges, right))
                self.tokens.append(i)

    def token_span(self, start: int, end: int) -> tuple[int, int]:
        left = bisect_right(self.ends, int(start))
        right = bisect_left(self.starts, int(end)) - 1
        if (
            start >= end
            or left > right
            or self.starts[left] > start
            or self.ends[right] < end
        ):
            raise ValueError(f"Unmapped character span [{start}, {end})")
        return self.tokens[left], self.tokens[right]

    def char_span(self, first: int, last: int) -> tuple[int, int] | None:
        i = bisect_left(self.tokens, int(first))
        j = bisect_left(self.tokens, int(last))
        if (
            first > last
            or j >= len(self.tokens)
            or i >= len(self.tokens)
            or self.tokens[i] != first
            or self.tokens[j] != last
            or (j - i) != (last - first)
        ):
            return None
        a, b = self.starts[i], self.ends[j]
        while a < b and self.state[a].isspace():
            a += 1
        while b > a and self.state[b - 1].isspace():
            b -= 1
        return (a, b) if a < b else None


@dataclass
class TokenMapping:
    """Lightweight, backbone-independent view of GS1 ``StateMapping``."""

    state: str
    memory_length: int
    tokens: tuple[int, ...]
    char_starts: tuple[int, ...]
    char_ends: tuple[int, ...]
    body_start: int = 0
    body_end: int = 0
    memory_start: int = 0

    @classmethod
    def from_obj(cls, obj: Any, state: str) -> "TokenMapping":
        if isinstance(obj, cls):
            return obj
        if isinstance(obj, Mapping):
            return cls(
                state=state,
                memory_length=int(obj["memory_length"]),
                tokens=tuple(int(v) for v in obj["tokens"]),
                char_starts=tuple(int(v) for v in obj["char_starts"]),
                char_ends=tuple(int(v) for v in obj["char_ends"]),
                body_start=int(obj.get("body_start", 0)),
                body_end=int(obj.get("body_end", 0)),
                memory_start=int(obj.get("memory_start", 0)),
            )
        return cls(
            state=state,
            memory_length=int(obj.memory_length),
            tokens=tuple(int(v) for v in obj.tokens),
            char_starts=tuple(int(v) for v in obj.char_starts),
            char_ends=tuple(int(v) for v in obj.char_ends),
            body_start=int(getattr(obj, "body_start", 0)),
            body_end=int(getattr(obj, "body_end", 0)),
            memory_start=int(getattr(obj, "memory_start", 0)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "body_start": self.body_start,
            "body_end": self.body_end,
            "memory_start": self.memory_start,
            "memory_length": self.memory_length,
            "tokens": list(self.tokens),
            "char_starts": list(self.char_starts),
            "char_ends": list(self.char_ends),
        }

    def char_span(self, first_token: int, last_token: int) -> tuple[int, int] | None:
        if first_token > last_token or not self.tokens:
            return None
        i = bisect_left(self.tokens, int(first_token))
        j = bisect_right(self.tokens, int(last_token)) - 1
        if i > j or i >= len(self.tokens) or j < 0:
            return None
        a = self.char_starts[i]
        b = self.char_ends[j]
        while a < b and self.state[a].isspace():
            a += 1
        while b > a and self.state[b - 1].isspace():
            b -= 1
        return (a, b) if a < b else None

    def aggregate_overlap_sum(
        self,
        token_values: np.ndarray,
        units: Sequence[tuple[int, int]],
    ) -> np.ndarray:
        """Allocate token values to character units by overlap ratio (sum-normalized)."""
        arr = np.asarray(token_values, dtype=np.float64)
        out = np.zeros((*arr.shape[:-1], len(units)), dtype=np.float64) if arr.ndim > 1 else np.zeros(len(units), dtype=np.float64)
        if not self.tokens or not units:
            return out
        tok_idx = np.asarray(self.tokens, dtype=np.int64)
        starts = np.asarray(self.char_starts, dtype=np.int64)
        ends = np.asarray(self.char_ends, dtype=np.int64)
        widths = np.maximum(ends - starts, 1).astype(np.float64)
        vals = arr[..., tok_idx]
        for u_idx, (ua, ub) in enumerate(units):
            ua, ub = int(ua), int(ub)
            if ub <= ua:
                continue
            ov = np.minimum(ends, ub) - np.maximum(starts, ua)
            mask = ov > 0
            if not np.any(mask):
                continue
            ratios = ov[mask].astype(np.float64) / widths[mask]
            if arr.ndim == 1:
                out[u_idx] = float(np.dot(vals[mask], ratios))
            else:
                out[..., u_idx] = np.tensordot(vals[..., mask], ratios, axes=([-1], [0]))
        return out
