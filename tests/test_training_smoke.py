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


def test_bundle_extraction_to_npz_roundtrip(tmp_path):
    from attribution.backbones.gs1 import ForwardCapture
    from attribution.data.schema import normalize_request
    from attribution.data.spans import TokenMapping
    from attribution.supervision.bundles import build_joint_bundle, build_loo_bundle, save_bundle

    class _DummyBackbone:
        def forward_capture(self, request, *, units=None):
            req = normalize_request(request)
            n = len(req.state)
            mapping = TokenMapping(
                state=req.state,
                memory_length=n,
                tokens=tuple(range(n)),
                char_starts=tuple(range(n)),
                char_ends=tuple(range(1, n + 1)),
            )
            rng = np.random.default_rng(abs(hash(req.sample_id)) % (2**31))
            a_tok = rng.random((16, n, 128), dtype=np.float32)
            c_tok = rng.random((n, 512), dtype=np.float32)
            return ForwardCapture(
                predicted=0,
                predicted_prompt=0,
                candidate_order=[0, 1],
                option_keys=["0", "1"],
                logits=np.array([1.0, 0.0], dtype=np.float32),
                p_final=np.array([0.73, 0.27]),
                mapping=mapping,
                a_tokens=a_tok,
                c_tokens=c_tok,
            )

    state = "aaaa\nbbbb\ncccc\ndddd"
    units = [[0, 4], [5, 9], [10, 14], [15, 19]]
    rec = {"sample_id": "s1", "state": state, "question": "Q?", "options": ["A", "B"], "units": units}
    loo_sup = [{"sample_id": "s1", "predicted": 0, "units": units, "drops": [0.1, 0.4, 0.05, 0.2]}]
    loo_bundle = build_loo_bundle(_DummyBackbone(), [rec], loo_sup, feature_mode="rich_ca768", two_block_k=8)
    assert loo_bundle["meta"]["kept"] == 1
    out_loo = save_bundle(tmp_path / "loo.npz", loo_bundle)
    loaded_loo = np.load(out_loo, allow_pickle=True)
    assert loaded_loo["features"][0].shape == (4, 768)

    joint_sup = [
        {
            "sample_id": "s1",
            "predicted": 0,
            "units": units,
            "unit_drops": [0.1, 0.4, 0.05, 0.2],
            "windows": [{"char_span": [0, 9], "target": 0.5}, {"char_span": [10, 19], "target": 0.2}],
            "boundary_pairs": [{"span_a": [0, 9], "span_b": [5, 14], "delta_target": 0.1}],
        }
    ]
    j_bundle = build_joint_bundle(_DummyBackbone(), [rec], joint_sup, feature_mode="decision_c512")
    assert j_bundle["meta"]["kept"] == 1
    out_j = save_bundle(tmp_path / "joint.npz", j_bundle)
    loaded_j = np.load(out_j, allow_pickle=True)
    assert loaded_j["items"][0]["x_tokens"].shape == (len(state), 512)
    assert len(loaded_j["items"][0]["window_spans"]) == 2

