"""Decision-centric 4-block attention features C512 (512-dim)."""
from __future__ import annotations

import numpy as np

from .two_block import TOTAL_HEADS

DECISION_COMPONENTS = ("question_row", "candidate_row", "candidate_diff", "decision_row")
DECISION_DIM = 4 * TOTAL_HEADS  # 512


def assemble_decision_features(
    q_block: np.ndarray,
    cand_blocks: np.ndarray,
    decision_block: np.ndarray,
    target_candidate: int,
) -> np.ndarray:
    """Assemble ``[N, 512]`` float32 C512 features for ``target_candidate``."""
    q = np.asarray(q_block, dtype=np.float32)
    c = np.asarray(cand_blocks, dtype=np.float32)
    d = np.asarray(decision_block, dtype=np.float32)
    if c.ndim != 3:
        raise ValueError(f"Expected cand_blocks [K, N, H], got {c.shape}")
    k_cand = c.shape[0]
    if not 0 <= target_candidate < k_cand:
        raise IndexError(f"target_candidate={target_candidate} out of range for K={k_cand}")
    c_target = c[target_candidate]
    if k_cand == 1:
        c_diff = np.zeros_like(c_target)
    else:
        c_diff = c_target - (c.sum(axis=0) - c_target) / float(k_cand - 1)
    return np.concatenate([q, c_target, c_diff, d], axis=-1).astype(np.float32, copy=False)
