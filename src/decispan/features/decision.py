"""Decision-centric 4-block attention features (4 * H_total dims)."""
from __future__ import annotations

import numpy as np

from .two_block import TOTAL_HEADS

DECISION_COMPONENTS = ("question_row", "candidate_row", "candidate_diff", "decision_row")
DECISION_DIM = 4 * TOTAL_HEADS  # 512 default for H_total=128


def assemble_decision_features(
    q_block: np.ndarray,
    cand_blocks: np.ndarray,
    decision_block: np.ndarray,
    target_candidate: int,
) -> np.ndarray:
    """Assemble ``[N, 4 * H]`` float32 decision features for ``target_candidate``."""
    q = np.asarray(q_block, dtype=np.float32)
    c = np.asarray(cand_blocks, dtype=np.float32)
    d = np.asarray(decision_block, dtype=np.float32)
    if q.ndim != 2 or d.ndim != 2 or c.ndim != 3:
        raise ValueError(f"Expected q [N,H], c [K,N,H], d [N,H], got {q.shape}, {c.shape}, {d.shape}")
    if q.shape != d.shape or c.shape[1:] != q.shape:
        raise ValueError(f"Mismatched feature shapes: q={q.shape}, c={c.shape}, d={d.shape}")
    k_cand = c.shape[0]
    if not 0 <= target_candidate < k_cand:
        raise IndexError(f"target_candidate={target_candidate} out of range for K={k_cand}")
    c_target = c[target_candidate]
    if k_cand == 1:
        c_diff = np.zeros_like(c_target)
    else:
        c_diff = c_target - (c.sum(axis=0) - c_target) / float(k_cand - 1)
    return np.concatenate([q, c_target, c_diff, d], axis=-1).astype(np.float32, copy=False)
