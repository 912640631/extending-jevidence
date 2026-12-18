import numpy as np

from attribution.probes.joint_train import train_joint_linear_probe
from attribution.probes.loo_fit import fit_loo_linear_probe


def test_loo_and_joint_train_smoke():
    rng = np.random.default_rng(7)
    true_w = rng.normal(size=16).astype(np.float32)

    train_x, train_y = [], []
    for _ in range(16):
        x = rng.normal(size=(8, 16)).astype(np.float32)
        y = (x @ true_w + 0.05 * rng.normal(size=8)).astype(np.float64)
        train_x.append(x)
        train_y.append(y)

    res_loo = fit_loo_linear_probe(
        train_x[:12], train_y[:12], train_x[12:], train_y[12:],
        name="smoke_loo", feature_mode="two_block", two_block_k=8, steps=60, eval_every=15,
    )
    assert not res_loo.probe.human_labels_used
    assert res_loo.best_dev_q > 0.5

    items = []
    for _ in range(24):
        x = rng.normal(size=(24, 16)).astype(np.float32)
        tok = x @ true_w
        u_spans = [(i * 4, i * 4 + 3) for i in range(6)]
        u_tgts = np.array([tok[a : b + 1].sum() for a, b in u_spans], dtype=np.float64)
        w_spans = [(0, 5), (6, 11), (12, 17), (18, 23)]
        w_tgts = np.array([tok[a : b + 1].sum() for a, b in w_spans], dtype=np.float64)
        items.append(
            {
                "x_tokens": x,
                "unit_spans": u_spans,
                "unit_targets": u_tgts,
                "window_spans": w_spans,
                "window_targets": w_tgts,
                "boundary_pairs": [
                    ((0, 5), (2, 7), float(tok[0:6].sum() - tok[2:8].sum())),
                    ((6, 11), (8, 13), float(tok[6:12].sum() - tok[8:14].sum())),
                ],
            }
        )
    res_jl = train_joint_linear_probe(
        items[:18], items[18:], name="smoke_jl", feature_mode="decision_c512", epochs=8, lr=0.05
    )
    assert not res_jl.probe.human_labels_used
    assert res_jl.best_dev_s > 0.85
