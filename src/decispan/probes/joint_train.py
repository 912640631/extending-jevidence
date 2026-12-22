"""Standalone automatic joint-supervision (LOO + span + boundary) probe trainer.

Trains a single lightweight linear relevance vector ``w`` over token features
using purely automatic intervention supervision (zero human evidence labels):
  1. Unit LOO correlation loss (matching LOO deletion responses per unit).
  2. Window/span supervision loss (matching deletion-minus-retention margins).
  3. Boundary sensitivity loss (contrast between boundary-included vs shifted
     spans around high-impact windows).

Model selection uses the automatic dev score ``S = (R_u + R_w) / 2`` where
``R_u`` is mean unit-level correlation and ``R_w`` is mean window-level
correlation on the automatic dev set.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch

from ..evaluation.attribution import per_question_pearson
from .linear import LinearProbe


@dataclass
class JointTrainResult:
    probe: LinearProbe
    best_epoch: int
    best_dev_s: float
    history: list[dict[str, float]]


def _corr_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    if pred.numel() < 2:
        return pred.new_zeros(())
    px = pred - pred.mean()
    py = target - target.mean()
    denom = torch.sqrt((px * px).sum() * (py * py).sum() + eps)
    if float(denom.detach().item()) <= eps:
        return pred.new_zeros(())
    return 1.0 - (px * py).sum() / denom


def _eval_joint_dev(
    w_np: np.ndarray,
    dev_items: Sequence[dict[str, Any]],
) -> tuple[float, float, float]:
    ru_vals, rw_vals = [], []
    for item in dev_items:
        x = np.asarray(item["x_tokens"], dtype=np.float64)
        tok_s = x @ w_np
        if item.get("unit_spans") and item.get("unit_targets") is not None:
            u_preds = np.array([tok_s[a : b + 1].sum() for a, b in item["unit_spans"]], dtype=np.float64)
            r = per_question_pearson(u_preds, item["unit_targets"])
            if r is not None and np.isfinite(r):
                ru_vals.append(float(r))
        if item.get("window_spans") and item.get("window_targets") is not None:
            w_preds = np.array([tok_s[a : b + 1].sum() for a, b in item["window_spans"]], dtype=np.float64)
            r = per_question_pearson(w_preds, item["window_targets"])
            if r is not None and np.isfinite(r):
                rw_vals.append(float(r))
    ru = float(np.mean(ru_vals)) if ru_vals else 0.0
    rw = float(np.mean(rw_vals)) if rw_vals else ru
    return 0.5 * (ru + rw), ru, rw


def train_joint_linear_probe(
    train_items: Sequence[dict[str, Any]],
    dev_items: Sequence[dict[str, Any]],
    *,
    name: str = "jl_probe",
    feature_mode: str = "decision_c512",
    two_block_k: int | None = None,
    epochs: int = 4,
    lr: float = 5e-3,
    weight_decay: float = 1e-4,
    loss_weights: tuple[float, float, float] = (1.0, 1.0, 1.0),
    seed: int = 42,
) -> JointTrainResult:
    """Train a linear relevance probe under automatic LOO + span + boundary supervision.

    Each item in ``train_items`` / ``dev_items`` is a dict with:
      - ``x_tokens``: ``[T_mem, D]`` float array
      - ``unit_spans`` (optional): list of inclusive ``(first, last)`` token spans
      - ``unit_targets`` (optional): 1D float targets aligned with ``unit_spans``
      - ``window_spans`` (optional): list of inclusive ``(first, last)`` token spans
      - ``window_targets`` (optional): 1D float targets aligned with ``window_spans``
      - ``boundary_pairs`` (optional): list of ``((a1, b1), (a2, b2), delta_target)``
    """
    if not train_items:
        raise ValueError("train_items must be non-empty")
    rng = np.random.default_rng(int(seed))
    torch.manual_seed(int(seed))
    dim = int(np.asarray(train_items[0]["x_tokens"]).shape[1])

    w = torch.nn.Parameter(torch.full((dim,), 1.0 / np.sqrt(dim), dtype=torch.float32))
    opt = torch.optim.AdamW([w], lr=float(lr), weight_decay=float(weight_decay))
    w_loo, w_span, w_bnd = [float(v) for v in loss_weights]

    best_epoch = 0
    best_w = w.detach().cpu().numpy().astype(np.float64).copy()
    best_s, ru0, rw0 = _eval_joint_dev(best_w, dev_items) if dev_items else (0.0, 0.0, 0.0)
    history = [{"epoch": 0, "train_loss": float("nan"), "dev_s": best_s, "dev_ru": ru0, "dev_rw": rw0}]

    for epoch in range(1, int(epochs) + 1):
        order = rng.permutation(len(train_items))
        ep_losses = []
        for idx in order.tolist():
            item = train_items[idx]
            x = torch.as_tensor(item["x_tokens"], dtype=torch.float32)
            tok_scores = x @ w
            total_loss = tok_scores.new_zeros(())
            active = False

            if w_loo > 0 and item.get("unit_spans") and item.get("unit_targets") is not None:
                u_preds = torch.stack([tok_scores[a : b + 1].sum() for a, b in item["unit_spans"]])
                u_t = torch.as_tensor(item["unit_targets"], dtype=torch.float32)
                if u_preds.numel() >= 4 and float((u_t.max() - u_t.min()).item()) > 1e-6:
                    total_loss = total_loss + w_loo * _corr_loss(u_preds, u_t)
                    active = True

            if w_span > 0 and item.get("window_spans") and item.get("window_targets") is not None:
                s_preds = torch.stack([tok_scores[a : b + 1].sum() for a, b in item["window_spans"]])
                s_t = torch.as_tensor(item["window_targets"], dtype=torch.float32)
                if s_preds.numel() >= 2 and float((s_t.max() - s_t.min()).item()) > 1e-6:
                    total_loss = total_loss + w_span * _corr_loss(s_preds, s_t)
                    active = True

            if w_bnd > 0 and item.get("boundary_pairs"):
                b_diffs, b_tgts = [], []
                for (a1, b1), (a2, b2), dt in item["boundary_pairs"]:
                    b_diffs.append(tok_scores[a1 : b1 + 1].sum() - tok_scores[a2 : b2 + 1].sum())
                    b_tgts.append(float(dt))
                if len(b_diffs) >= 2:
                    bp = torch.stack(b_diffs)
                    bt = torch.as_tensor(b_tgts, dtype=torch.float32)
                    if float((bt.max() - bt.min()).item()) > 1e-6:
                        total_loss = total_loss + w_bnd * _corr_loss(bp, bt)
                        active = True

            if not active:
                continue
            opt.zero_grad(set_to_none=True)
            total_loss.backward()
            opt.step()
            ep_losses.append(float(total_loss.detach().cpu().item()))

        cur_w = w.detach().cpu().numpy().astype(np.float64).copy()
        dev_s, ru, rw = _eval_joint_dev(cur_w, dev_items) if dev_items else (float(epoch), 0.0, 0.0)
        mean_loss = float(np.mean(ep_losses)) if ep_losses else float("nan")
        history.append({"epoch": epoch, "train_loss": mean_loss, "dev_s": dev_s, "dev_ru": ru, "dev_rw": rw})
        if dev_s >= best_s:
            best_s = dev_s
            best_epoch = epoch
            best_w = cur_w

    probe = LinearProbe(
        name=name,
        feature_mode=feature_mode,
        weights=best_w,
        bias=0.0,
        two_block_k=two_block_k,
        supervision="auto_joint_teacher",
        human_labels_used=False,
        metadata={
            "selection": "auto_dev_s",
            "best_epoch": best_epoch,
            "best_dev_s": best_s,
            "epochs": int(epochs),
            "loss_weights": list(loss_weights),
            "n_train": len(train_items),
            "n_dev": len(dev_items),
            "seed": int(seed),
        },
    )
    return JointTrainResult(probe=probe, best_epoch=best_epoch, best_dev_s=best_s, history=history)
