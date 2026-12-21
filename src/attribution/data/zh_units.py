"""Chinese sentence/paragraph unit splitter for long-text attribution."""
from __future__ import annotations

import re

_PARA_SEP = re.compile(r"(?:\r?\n\s*###\s*\r?\n|\r?\n+)")
_SENT_END = re.compile(r"[。！？；!?]+[”’\"'）)】》」』…]*")
_SUB_SEP = re.compile(r"[，,、：:]+")


def _strip_span(text: str, a: int, b: int) -> tuple[int, int] | None:
    while a < b and text[a].isspace():
        a += 1
    while b > a and text[b - 1].isspace():
        b -= 1
    return (a, b) if b > a else None


def _split_long_span(text: str, a: int, b: int, max_chars: int) -> list[tuple[int, int]]:
    if b - a <= max_chars:
        s = _strip_span(text, a, b)
        return [s] if s else []
    out: list[tuple[int, int]] = []
    cur = a
    while b - cur > max_chars:
        window = text[cur : cur + max_chars]
        cut = None
        for m in _SUB_SEP.finditer(window):
            if m.end() >= max_chars // 2:
                cut = cur + m.end()
        if cut is None or cut <= cur:
            cut = cur + max_chars
        s = _strip_span(text, cur, cut)
        if s:
            out.append(s)
        cur = cut
    s = _strip_span(text, cur, b)
    if s:
        out.append(s)
    return out


def split_zh_units(
    text: str,
    *,
    min_chars: int = 8,
    max_chars: int = 120,
) -> list[tuple[int, int]]:
    """Split Chinese (or mixed CJK/ASCII) text into non-overlapping ``[start, end)`` spans.

    Splits first by paragraph breaks (newlines or ``###`` separators), then by
    sentence-ending punctuation, falling back to clause/character splitting for
    very long unpunctuated runs and merging tiny fragments within the same paragraph.
    """
    if not text or not text.strip():
        return []

    paras: list[tuple[int, int]] = []
    pos = 0
    for m in _PARA_SEP.finditer(text):
        s = _strip_span(text, pos, m.start())
        if s:
            paras.append(s)
        pos = m.end()
    s = _strip_span(text, pos, len(text))
    if s:
        paras.append(s)

    units: list[tuple[int, int]] = []
    for pa, pb in paras:
        raw: list[tuple[int, int]] = []
        cur = pa
        for m in _SENT_END.finditer(text, pa, pb):
            raw.extend(_split_long_span(text, cur, m.end(), max_chars))
            cur = m.end()
        if cur < pb:
            raw.extend(_split_long_span(text, cur, pb, max_chars))

        merged: list[tuple[int, int]] = []
        i = 0
        while i < len(raw):
            a, b = raw[i]
            if b - a < min_chars:
                if merged:
                    prev_a, _ = merged[-1]
                    merged[-1] = (prev_a, b)
                elif i + 1 < len(raw):
                    _, next_b = raw[i + 1]
                    merged.append((a, next_b))
                    i += 2
                    continue
                else:
                    merged.append((a, b))
            else:
                merged.append((a, b))
            i += 1
        units.extend(merged)

    return units
