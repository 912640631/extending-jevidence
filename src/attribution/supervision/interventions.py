"""Deletion/retention text construction, margins (N, D, J), and SQLite cache."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np


def margin_from_logits(logits: Sequence[float] | np.ndarray, target_idx: int) -> float:
    """Compute log-odds margin ``z_i - logsumexp_{k != i}(z_k)`` in float64."""
    z = np.asarray(logits, dtype=np.float64)
    if z.ndim != 1 or z.size < 2:
        raise ValueError(f"Expected 1D logits with >=2 options, got shape {z.shape}")
    i = int(target_idx)
    others = np.delete(z, i)
    m_other = float(np.max(others))
    lse = m_other + float(np.log(np.sum(np.exp(others - m_other))))
    return float(z[i] - lse)


def merge_char_spans(spans: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for a, b in sorted((int(x), int(y)) for x, y in spans if int(y) > int(x)):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def build_delete_retain_texts(
    state: str,
    char_spans: Sequence[tuple[int, int]],
    *,
    join_sep: str = "\n",
) -> tuple[str, str]:
    """Construct deletion (remove selected spans) and retention (keep only selected spans)."""
    merged = merge_char_spans(char_spans)
    if not merged:
        return state, ""
    del_parts: list[str] = []
    ret_parts: list[str] = []
    cursor = 0
    for a, b in merged:
        a = max(0, min(a, len(state)))
        b = max(a, min(b, len(state)))
        if cursor < a:
            del_parts.append(state[cursor:a])
        if a < b:
            ret_parts.append(state[a:b])
        cursor = b
    if cursor < len(state):
        del_parts.append(state[cursor:])
    return "".join(del_parts), join_sep.join(ret_parts)


def compute_behavior_metrics(
    logits_full: np.ndarray,
    logits_delete: np.ndarray,
    logits_retain: np.ndarray,
    target_prompt: int,
    *,
    c_scale: float = 1.0,
) -> dict[str, float]:
    """Compute N (deletion drop), D (retention loss), J, flip, and keep indicators."""
    m_full = margin_from_logits(logits_full, target_prompt)
    m_del = margin_from_logits(logits_delete, target_prompt)
    m_ret = margin_from_logits(logits_retain, target_prompt)
    n_val = m_full - m_del
    d_val = m_full - m_ret
    j_val = 10.0 * (n_val - d_val) / float(c_scale)
    pred_del = int(np.argmax(logits_delete))
    pred_ret = int(np.argmax(logits_retain))
    return {
        "m_full": m_full,
        "m_delete": m_del,
        "m_retain": m_ret,
        "N": float(n_val),
        "D": float(d_val),
        "J": float(j_val),
        "flip": float(pred_del != int(target_prompt)),
        "keep": float(pred_ret == int(target_prompt)),
    }


def intervention_key(
    checkpoint_id: str,
    question: str,
    options: Sequence[str],
    target_prompt: int,
    new_state: str,
) -> str:
    payload = {
        "ck": str(checkpoint_id),
        "q": str(question),
        "opts": list(options),
        "tp": int(target_prompt),
        "state_sha256": hashlib.sha256(new_state.encode("utf-8")).hexdigest(),
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@dataclass
class InterventionCost:
    logical_requests: int = 0
    cache_hits: int = 0
    new_forwards: int = 0
    estimated_new_tokens: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "logical_requests": self.logical_requests,
            "cache_hits": self.cache_hits,
            "new_forwards": self.new_forwards,
            "estimated_new_tokens": self.estimated_new_tokens,
        }


class InterventionCache:
    """Portable SQLite key-value cache for intervention forward logits/probs."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path))
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS forwards (key TEXT PRIMARY KEY, payload TEXT NOT NULL)"
        )
        self.conn.commit()

    def get(self, key: str) -> dict[str, Any] | None:
        row = self.conn.execute("SELECT payload FROM forwards WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key: str, value: dict[str, Any]) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO forwards (key, payload) VALUES (?, ?)",
            (key, json.dumps(value, ensure_ascii=False, separators=(",", ":"))),
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()
