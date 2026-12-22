"""Upstream Jevidence two-block near-decision attention features (256-dim)."""
from __future__ import annotations

import numpy as np

FULL_LAYERS = (3, 7, 11, 15, 19, 23, 27, 31)
HEADS_PER_LAYER = 16
TOTAL_HEADS = len(FULL_LAYERS) * HEADS_PER_LAYER  # 128
A_POSITIONS = 16
TWO_BLOCK_DIM = 2 * TOTAL_HEADS  # 256


def assemble_two_block(attention_rows: np.ndarray, k: int = 11) -> np.ndarray:
    """Assemble ``[N, 256]`` float32 two-block features from ``[>=K+1, N, 128]``."""
    arr = np.asarray(attention_rows, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D attention array [P, N, H], got shape {arr.shape}")
    k = int(k)
    if k < 1 or arr.shape[0] < k + 1:
        raise ValueError(f"Window K={k} requires at least {k + 1} positions, got {arr.shape[0]}")
    last_row = arr[0]
    near_mean = arr[1 : k + 1].mean(axis=0)
    return np.concatenate([last_row, near_mean], axis=-1).astype(np.float32, copy=False)
