"""Standalone leave-one-out (LOO) negative-Pearson linear probe trainer.

Reproduces the Jevidence linear probe objective without any human evidence
labels:
  - Per-question negative Pearson correlation between predicted unit scores
    ``s = X @ theta`` and LOO probability drops ``dp``.
  - Initialization: equal-weight ``ones(D)`` (Step 0 = training-free baseline).
  - Model selection: automatic dev-set ``Q`` (mean rank-quality / Pearson
    proxy on ``loo_dev``) evaluated every ``eval_every`` steps.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch

from ..evaluation.attribution import per_question_pearson, question_q_score
from .linear import LinearProbe


@dataclass
class LOOFitResult:
    probe: LinearProbe
    best_step: int
    best_dev_q: float
    history: list[dict[str, float]]


def _pearson_loss_torch(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    px = pred - pred.mean()
    py = target - target.mean()
    denom = torch.sqrt((px * px).sum() * (py * py).sum() + eps)
    return 1.0 - (px * py).sum() / denom


def _evaluate_dev_q(
    theta_np: np.ndarray,
    dev_features: Sequence[np.ndarray],
    dev_drops: Sequence[np.ndarray],
) -> tuple[float, float]:
    qs, rs = [], []
    for x, dp in zip(dev_features, dev_drops):
        scores = np.asarray(x, dtype=np.float64) @ theta_np
        r = per_question_pearson(scores, dp)
        if r is not None and np.isfinite(r):
            rs.append(float(r))
        q = question_q_score(scores, dp)
        if q is not None and np.isfinite(q):
            qs.append(float(q))
    mean_q = float(np.mean(qs)) if qs else float("-inf")
    mean_r = float(np.mean(rs)) if rs else float("nan")
    return mean_q, mean_r


def fit_loo_linear_probe(
    train_features: Sequence[np.ndarray],
    train_drops: Sequence[np.ndarray],
    dev_features: Sequence[np.ndarray],
    dev_drops: Sequence[np.ndarray],
    *,
    name: str = "loo_probe",
    feature_mode: str = "rich_ca768",
    two_block_k: int | None = 8,
    steps: int = 520,
    eval_every: int = 20,
    lr: float = 0.05,
    weight_decay: float = 1e-4,
    seed: int = 42,
) -> LOOFitResult:
    """Fit a linear probe by minimizing mean per-question negative Pearson."""
    if not train_features:
        raise ValueError("train_features must be non-empty")
    torch.manual_seed(int(seed))
    dim = int(np.asarray(train_features[0]).shape[1])

    # Pre-convert valid training questions (len >= 4 and non-trivial target range)
    t_x, t_y = [], []
    for x, dp in zip(train_features, train_drops):
        xa = np.asarray(x, dtype=np.float32)
        ya = np.asarray(dp, dtype=np.float32)
        if xa.shape[0] < 4 or float(ya.max() - ya.min()) <= 1e-6:
            continue
        t_x.append(torch.from_numpy(xa))
        t_y.append(torch.from_numpy(ya))
    if not t_x:
        raise ValueError("No valid training questions with >=4 units and non-zero LOO drop range")

    # Initialize at Step 0 equal-weight ones(D)
    theta = torch.nn.Parameter(torch.ones(dim, dtype=torch.float32))
    opt = torch.optim.AdamW([theta], lr=float(lr), weight_decay=float(weight_decay))

    best_step = 0
    best_theta = theta.detach().cpu().numpy().astype(np.float64).copy()
    best_dev_q, best_dev_r = _evaluate_dev_q(best_theta, dev_features, dev_drops)
    history = [{"step": 0, "train_loss": float("nan"), "dev_q": best_dev_q, "dev_pearson": best_dev_r}]

    for step in range(1, int(steps) + 1):
        opt.zero_grad(set_to_none=True)
        losses = [_pearson_loss_torch(x @ theta, y) for x, y in zip(t_x, t_y)]
        loss = torch.stack(losses).mean()
        loss.backward()
        opt.step()
        if step % int(eval_every) == 0 or step == int(steps):
            cur_theta = theta.detach().cpu().numpy().astype(np.float64).copy()
            dev_q, dev_r = _evaluate_dev_q(cur_theta, dev_features, dev_drops)
            history.append(
                {
                    "step": step,
                    "train_loss": float(loss.detach().cpu().item()),
                    "dev_q": dev_q,
                    "dev_pearson": dev_r,
                }
            )
            if dev_q > best_dev_q:
                best_dev_q = dev_q
                best_step = step
                best_theta = cur_theta

    probe = LinearProbe(
        name=name,
        feature_mode=feature_mode,
        weights=best_theta,
        bias=0.0,
        two_block_k=two_block_k,
        supervision="auto_loo",
        human_labels_used=False,
        metadata={
            "selection": "auto_dev_q",
            "best_step": best_step,
            "best_dev_q": best_dev_q,
            "n_train_valid": len(t_x),
            "n_dev": len(dev_features),
            "seed": int(seed),
        },
    )
    return LOOFitResult(probe=probe, best_step=best_step, best_dev_q=best_dev_q, history=history)
