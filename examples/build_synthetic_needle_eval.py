"""Generic synthetic needle-in-haystack builder for zero-annotation span attribution evaluation.

Constructs held-out long-text evaluation items with exact ``gold_spans`` by embedding
short positive/anomalous snippets into long neutral/normal background documents at
natural paragraph or sentence boundaries (without artificial delimiter tokens).

Supports both:
  1. Single-needle insertion balanced across ``head`` / ``mid`` / ``tail`` position buckets
     to test position invariance and per-category recall.
  2. Multi-needle dispersed insertion (2-3 snippets spaced >= ``min_gap`` chars apart)
     to test multi-segment decoding (``Multi3`` vs ``Single``).

Input JSONL format (one JSON object per line):
    {"id": "doc-1", "text": "...", "label": "normal"}
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import re
from typing import Any, Sequence


def find_insertion_boundaries(text: str) -> list[int]:
    """Return sorted candidate insertion offsets at paragraph or sentence boundaries."""
    pts = {0, len(text)}
    for m in re.finditer(r"\n+", text):
        pts.add(m.end())
    if len(pts) < 6:
        for m in re.finditer(r"[。！？!?\.](?:\s|$)", text):
            pts.add(m.end())
    return sorted(pts)


def insert_single_needle(
    background: str,
    needle: str,
    bucket: str = "mid",
) -> tuple[str, tuple[int, int]]:
    """Insert ``needle`` into ``background`` within ``bucket`` ('head'/'mid'/'tail').

    Returns ``(merged_text, (char_start, char_end))`` where
    ``merged_text[char_start:char_end] == needle.strip()``.
    """
    n = len(background)
    pts = find_insertion_boundaries(background)
    if bucket == "head":
        lo, hi = 0.0, 0.22
    elif bucket == "tail":
        lo, hi = 0.78, 1.0
    elif bucket == "mid":
        lo, hi = 0.25, 0.75
    else:
        raise ValueError(f"Unknown bucket: {bucket!r}")

    cands = [p for p in pts if lo * n <= p <= hi * n]
    pos = cands[len(cands) // 2] if cands else int(((lo + hi) / 2.0) * n)

    left = background[:pos].rstrip("\n")
    right = background[pos:].lstrip("\n")
    fg = needle.strip()
    parts: list[str] = []
    if left:
        parts.append(left)
    start = sum(len(p) + 1 for p in parts)
    parts.append(fg)
    end = start + len(fg)
    if right:
        parts.append(right)
    merged = "\n".join(parts)
    if merged[start:end] != fg:
        raise AssertionError("Inserted span mismatch")
    return merged, (start, end)


def insert_multi_needles(
    background: str,
    needles: Sequence[str],
    rng: random.Random,
    *,
    min_gap: int = 200,
) -> tuple[str, list[tuple[int, int]]] | None:
    """Insert multiple short ``needles`` into dispersed positions of ``background``."""
    k = len(needles)
    if k < 2:
        raise ValueError("insert_multi_needles requires at least 2 needles")
    n = len(background)
    pts = find_insertion_boundaries(background)

    chosen: list[int] = []
    for i in range(k):
        lo = (i + 0.15) / k * n
        hi = (i + 0.85) / k * n
        cands = [p for p in pts if lo <= p <= hi and all(abs(p - c) >= min_gap for c in chosen)]
        if not cands:
            cands = [p for p in pts if all(abs(p - c) >= int(min_gap * 0.85) for c in chosen)]
        if not cands:
            return None
        chosen.append(rng.choice(cands))
    chosen.sort()

    out_parts: list[str] = []
    spans: list[tuple[int, int]] = []
    cur_len = 0
    prev = 0
    for pos, needle in zip(chosen, needles):
        seg = background[prev:pos].strip("\n")
        if seg:
            if out_parts:
                cur_len += 1
            out_parts.append(seg)
            cur_len += len(seg)
        fg = needle.strip()
        if out_parts:
            cur_len += 1
        st = cur_len
        out_parts.append(fg)
        cur_len += len(fg)
        spans.append((st, cur_len))
        prev = pos
    tail = background[prev:].strip("\n")
    if tail:
        out_parts.append(tail)
    merged = "\n".join(out_parts)
    for (st, ed), needle in zip(spans, needles):
        if merged[st:ed] != needle.strip():
            raise AssertionError("Multi-needle span mismatch")
    return merged, spans


def build_synthetic_sets(
    records: Sequence[dict[str, Any]],
    *,
    normal_label: str = "normal",
    exclude_ids: set[str] | None = None,
    bg_min_chars: int = 500,
    bg_max_chars: int = 1500,
    fg_min_chars: int = 15,
    fg_max_chars: int = 150,
    single_per_label: int = 50,
    multi_count: int = 120,
    min_gap: int = 200,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build ``(synth_single, synth_multi)`` lists with disjoint source IDs from ``exclude_ids``."""
    rng = random.Random(seed)
    excluded = set(exclude_ids or ())

    bgs = [
        r for r in records
        if r.get("label") == normal_label
        and r.get("id") not in excluded
        and bg_min_chars <= len(str(r.get("text", ""))) <= bg_max_chars
    ]
    fgs_by_lbl: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        lbl = str(r.get("label", ""))
        txt = str(r.get("text", ""))
        if lbl != normal_label and r.get("id") not in excluded and fg_min_chars <= len(txt) <= fg_max_chars:
            fgs_by_lbl[lbl].append(r)

    rng.shuffle(bgs)
    if not bgs:
        return [], []

    buckets = ("head", "mid", "tail")
    synth_single: list[dict[str, Any]] = []
    bg_cursor = 0
    for lbl in sorted(fgs_by_lbl):
        grp = list(fgs_by_lbl[lbl])
        rng.shuffle(grp)
        for idx, fg in enumerate(grp[:single_per_label]):
            bg = bgs[bg_cursor % len(bgs)]
            bg_cursor += 1
            bkt = buckets[idx % 3]
            merged, span = insert_single_needle(str(bg["text"]), str(fg["text"]), bucket=bkt)
            synth_single.append(
                {
                    "id": f"synth-single-{lbl}-{idx}",
                    "text": merged,
                    "label": lbl,
                    "pos_bucket": bkt,
                    "gold_spans": [list(span)],
                    "bg_id": bg["id"],
                    "fg_ids": [fg["id"]],
                }
            )

    short_fgs = [
        r for grp in fgs_by_lbl.values() for r in grp if len(str(r.get("text", ""))) <= min(60, fg_max_chars)
    ]
    rng.shuffle(short_fgs)
    long_bgs = [r for r in bgs if len(str(r.get("text", ""))) >= max(bg_min_chars, min_gap * 3)]
    synth_multi: list[dict[str, Any]] = []
    ptr = 0
    for idx in range(multi_count):
        k = 2 if idx % 2 == 0 else 3
        if not long_bgs or ptr + k > len(short_fgs):
            break
        bg = long_bgs[idx % len(long_bgs)]
        chosen = short_fgs[ptr : ptr + k]
        ptr += k
        res = insert_multi_needles(str(bg["text"]), [str(x["text"]) for x in chosen], rng, min_gap=min_gap)
        if res is None:
            continue
        merged, spans = res
        synth_multi.append(
            {
                "id": f"synth-multi-{idx}",
                "text": merged,
                "label": chosen[0]["label"],
                "fg_labels": [x["label"] for x in chosen],
                "n_inserts": k,
                "gold_spans": [list(s) for s in spans],
                "bg_id": bg["id"],
                "fg_ids": [x["id"] for x in chosen],
            }
        )

    return synth_single, synth_multi


def main() -> None:
    ap = argparse.ArgumentParser(description="Build synthetic needle-in-haystack evaluation sets.")
    ap.add_argument("--input", required=True, type=Path, help="Input JSONL with id/text/label")
    ap.add_argument("--out-dir", required=True, type=Path, help="Output directory")
    ap.add_argument("--normal-label", default="normal")
    ap.add_argument("--single-per-label", type=int, default=50)
    ap.add_argument("--multi-count", type=int, default=120)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    records = [json.loads(line) for line in args.input.open(encoding="utf-8") if line.strip()]
    single, multi = build_synthetic_sets(
        records,
        normal_label=args.normal_label,
        single_per_label=args.single_per_label,
        multi_count=args.multi_count,
        seed=args.seed,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("synth_single.jsonl", single), ("synth_multi.jsonl", multi)):
        with (args.out_dir / name).open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(single)} single-needle and {len(multi)} multi-needle items to {args.out_dir}")


if __name__ == "__main__":
    main()
