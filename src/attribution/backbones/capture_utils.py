"""Reusable pure torch/numpy helpers for implementing ``BackboneProtocol``."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch

from ..data.spans import TokenMapping

ROW_CHUNK = 48


def probs_rows(
    q: torch.Tensor,
    k: torch.Tensor,
    rows: Sequence[int],
    allowed_mask: torch.Tensor | None,
    scaling: float,
) -> torch.Tensor | None:
    """Compute softmax attention probabilities for selected query rows.

    Parameters
    ----------
    q:
        Query tensor of shape ``[H, T, D]`` (float32).
    k:
        Key tensor of shape ``[H, T, D]`` (float32, after GQA repeat).
    rows:
        Query token indices to compute attention rows for.
    allowed_mask:
        Optional boolean tensor of shape ``[T, T]`` where ``True`` means
        allowed attention. Pass ``None`` for unmasked full bidirectional
        attention on a single unpadded sequence.
    scaling:
        Attention logit scale factor (typically ``head_dim ** -0.5``).
    """
    if not rows:
        return None
    pos = torch.as_tensor(rows, dtype=torch.long, device=q.device)
    qs = q[:, pos, :]
    logits = torch.einsum("hnd,htd->hnt", qs, k) * float(scaling)
    if allowed_mask is not None:
        allowed = allowed_mask[pos, :]
        logits = logits.masked_fill(~allowed[None], float("-inf"))
    return torch.softmax(logits, dim=-1, dtype=torch.float32)


def group_memory(
    q: torch.Tensor,
    k: torch.Tensor,
    rows: Sequence[int],
    allowed_mask: torch.Tensor | None,
    scaling: float,
    mem_start: int,
    mem_end: int,
    *,
    row_chunk: int = ROW_CHUNK,
) -> torch.Tensor:
    """Average attention over memory slice ``[mem_start:mem_end]`` across ``rows``."""
    h = q.shape[0]
    t_mem = int(mem_end - mem_start)
    if not rows:
        return torch.zeros(h, t_mem, dtype=torch.float32, device=q.device)
    acc = None
    for begin in range(0, len(rows), int(row_chunk)):
        chunk = rows[begin : begin + int(row_chunk)]
        probs = probs_rows(q, k, chunk, allowed_mask, scaling)
        memory = probs[..., mem_start:mem_end].sum(dim=1)
        acc = memory if acc is None else acc + memory
    return acc / float(len(rows))


def build_token_mapping_from_offsets(
    state: str,
    offsets: Sequence[tuple[int, int]],
    *,
    state_char_start: int = 0,
    memory_start: int = 0,
    memory_length: int | None = None,
) -> TokenMapping:
    """Build a ``TokenMapping`` from character offsets of memory tokens.

    ``offsets`` are character offsets ``(start, end)`` relative to the text in
    which ``state`` begins at ``state_char_start`` (length ``len(state)``), for
    tokens at memory indices ``0..T_mem-1``.
    """
    s_start = int(state_char_start)
    s_end = s_start + len(state)
    mem_len = len(offsets) if memory_length is None else int(memory_length)
    tokens: list[int] = []
    c_starts: list[int] = []
    c_ends: list[int] = []
    for idx, (a, b) in enumerate(offsets):
        a = max(int(a), s_start)
        b = min(int(b), s_end)
        if a < b:
            tokens.append(idx)
            c_starts.append(a - s_start)
            c_ends.append(b - s_start)
    return TokenMapping(
        state=state,
        memory_length=mem_len,
        tokens=tuple(tokens),
        char_starts=tuple(c_starts),
        char_ends=tuple(c_ends),
        body_start=s_start,
        body_end=s_end,
        memory_start=int(memory_start),
    )


def aggregate_capture_to_units(
    mapping: TokenMapping,
    a_tokens: np.ndarray,
    c_tokens: np.ndarray,
    units: Sequence[tuple[int, int]],
) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate ``[P, T_mem, H]`` and ``[T_mem, 4H]`` to unit arrays via overlap-sum."""
    a_pht = np.transpose(a_tokens, (0, 2, 1))
    a_phu = mapping.aggregate_overlap_sum(a_pht, units)
    a_unit = np.transpose(a_phu, (0, 2, 1)).astype(np.float32)

    c_dt = np.transpose(c_tokens, (1, 0))
    c_du = mapping.aggregate_overlap_sum(c_dt, units)
    c_unit = np.transpose(c_du, (1, 0)).astype(np.float32)
    return a_unit, c_unit
