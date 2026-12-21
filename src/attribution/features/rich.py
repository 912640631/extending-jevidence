"""Rich Attention features (6 * H_total dims) and training-free equal-weight baseline."""
from __future__ import annotations

import numpy as np

from .decision import DECISION_DIM
from .two_block import TWO_BLOCK_DIM, assemble_two_block

RICH_DIM = DECISION_DIM + TWO_BLOCK_DIM  # 768 default for H_total=128


def assemble_rich_features(
    decision_c512: np.ndarray,
    attention_rows: np.ndarray | None = None,
    *,
    two_block_features: np.ndarray | None = None,
    k: int = 8,
) -> np.ndarray:
    """Concatenate ``[N, 4H]`` decision features with ``[N, 2H]`` two-block(K) -> ``[N, 6H]``."""
    c_feat = np.asarray(decision_c512, dtype=np.float32)
    if c_feat.ndim != 2 or c_feat.shape[1] == 0 or c_feat.shape[1] % 4 != 0:
        raise ValueError(f"Expected decision features [N, 4*H], got {c_feat.shape}")
    h_total = c_feat.shape[1] // 4
    if two_block_features is None:
        if attention_rows is None:
            raise ValueError("Provide either attention_rows or two_block_features")
        tb = assemble_two_block(attention_rows, k=k)
    else:
        tb = np.asarray(two_block_features, dtype=np.float32)
    expected_tb = (c_feat.shape[0], 2 * h_total)
    if tb.shape != expected_tb:
        raise ValueError(f"Expected two_block shape {expected_tb}, got {tb.shape}")
    return np.concatenate([c_feat, tb], axis=-1).astype(np.float32, copy=False)


def equal_weight_vector(dim: int = RICH_DIM) -> np.ndarray:
    """Return the training-free equal-weight vector ``ones(dim)`` (Step-0 baseline)."""
    return np.ones(int(dim), dtype=np.float64)
