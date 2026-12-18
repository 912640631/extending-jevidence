"""Rich Attention features C_A768 (768-dim) and training-free equal-weight baseline."""
from __future__ import annotations

import numpy as np

from .decision import DECISION_DIM
from .two_block import TWO_BLOCK_DIM, assemble_two_block

RICH_DIM = DECISION_DIM + TWO_BLOCK_DIM  # 768


def assemble_rich_features(
    decision_c512: np.ndarray,
    attention_rows: np.ndarray | None = None,
    *,
    two_block_features: np.ndarray | None = None,
    k: int = 8,
) -> np.ndarray:
    """Concatenate ``[N, 512]`` C512 with ``[N, 256]`` two-block(K) -> ``[N, 768]``."""
    c512 = np.asarray(decision_c512, dtype=np.float32)
    if c512.ndim != 2 or c512.shape[1] != DECISION_DIM:
        raise ValueError(f"Expected C512 shape [N, {DECISION_DIM}], got {c512.shape}")
    if two_block_features is None:
        if attention_rows is None:
            raise ValueError("Provide either attention_rows or two_block_features")
        tb = assemble_two_block(attention_rows, k=k)
    else:
        tb = np.asarray(two_block_features, dtype=np.float32)
    if tb.shape != (c512.shape[0], TWO_BLOCK_DIM):
        raise ValueError(f"Expected two_block shape {(c512.shape[0], TWO_BLOCK_DIM)}, got {tb.shape}")
    return np.concatenate([c512, tb], axis=-1).astype(np.float32, copy=False)


def equal_weight_vector(dim: int = RICH_DIM) -> np.ndarray:
    """Return the training-free equal-weight vector ``ones(dim)`` (Step-0 baseline)."""
    return np.ones(int(dim), dtype=np.float64)
