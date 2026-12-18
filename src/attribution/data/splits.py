"""JSONL dataset I/O, split manifest lookup, and document-level deduplication."""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Iterator, Sequence


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    rows: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def save_jsonl(path: str | Path, rows: Sequence[dict[str, Any]]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return p


def load_split_records(data_dir: str | Path, name: str) -> Iterator[dict[str, Any]]:
    """Read a prepared split or ID-manifest subset from a local ``data_dir``."""
    root = Path(data_dir)
    base = "jevidence_eval" if name in ("p0", "loo_test") else name
    for suffix in ("_initial", "_10000", "_pearson_pilot", "_pearson"):
        base = base.removesuffix(suffix)
    prepared_path = root / "prepared" / f"{base}.jsonl"
    if not prepared_path.exists():
        raise FileNotFoundError(
            f"Prepared split not found: {prepared_path}. "
            "Raw/prepared external datasets are not redistributed; see docs/data_and_licensing.md."
        )
    with prepared_path.open("r", encoding="utf-8") as fh:
        if base == name:
            for line in fh:
                if line.strip():
                    yield json.loads(line)
            return
        ids_path = root / "splits" / f"{name}.txt"
        ids = [x.strip() for x in ids_path.read_text(encoding="utf-8").splitlines() if x.strip()]
        keep = set(ids)
        selected = {}
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            sid = rec["sample_id"]
            if sid in keep:
                selected[sid] = rec
        for uid in ids:
            yield selected[uid]


def _normalize_text(text: str) -> str:
    norm = unicodedata.normalize("NFKC", text).lower()
    norm = re.sub(r"[^\w\s]", " ", norm)
    return re.sub(r"\s+", " ", norm).strip()


def _five_gram_set(norm_text: str) -> set[tuple[str, ...]]:
    words = norm_text.split()
    if len(words) < 10:
        return set()
    return {tuple(words[i : i + 5]) for i in range(len(words) - 4)}


def deduplicate_documents(
    higher_priority_docs: Sequence[str],
    candidate_records: Sequence[dict[str, Any]],
    *,
    jaccard_threshold: float = 0.85,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Exclude candidate records whose state duplicates a higher-priority document."""
    ref_hashes: set[str] = set()
    ref_grams: list[set[tuple[str, ...]]] = []
    for text in higher_priority_docs:
        norm = _normalize_text(text)
        ref_hashes.add(hashlib.sha256(norm.encode("utf-8")).hexdigest())
        grams = _five_gram_set(norm)
        if grams:
            ref_grams.append(grams)

    kept, excluded = [], []
    for rec in candidate_records:
        norm = _normalize_text(str(rec.get("state", "")))
        h = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        reason = None
        if h in ref_hashes:
            reason = "exact_sha256"
        else:
            grams = _five_gram_set(norm)
            if grams:
                for rg in ref_grams:
                    inter = len(grams & rg)
                    union = len(grams | rg)
                    if union and (inter / union) >= jaccard_threshold:
                        reason = f"jaccard>={jaccard_threshold}"
                        break
        if reason is None:
            kept.append(rec)
        else:
            excluded.append({"sample_id": rec.get("sample_id"), "reason": reason})
    return kept, excluded
