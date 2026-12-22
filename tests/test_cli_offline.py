import numpy as np

from decispan.api import AttributionEngine
from decispan.backbones.gs1 import ForwardCapture
from decispan.cli import main as cli_main
from decispan.data.schema import normalize_request
from decispan.data.spans import TokenMapping


class _MockBackbone:
    def forward_capture(self, request, *, units=None):
        req = normalize_request(request)
        n = min(len(req.state), 60)
        mapping = TokenMapping(
            state=req.state,
            memory_length=n,
            tokens=tuple(range(n)),
            char_starts=tuple(range(n)),
            char_ends=tuple(range(1, n + 1)),
        )
        rng = np.random.default_rng(123)
        a_tok = rng.random((16, n, 128), dtype=np.float32) * 0.01
        c_tok = rng.random((n, 512), dtype=np.float32) * 0.01
        return ForwardCapture(
            predicted=0,
            predicted_prompt=0,
            candidate_order=list(range(len(req.options))),
            option_keys=list(req.effective_option_keys),
            logits=np.array([2.0] + [0.0] * (len(req.options) - 1), dtype=np.float32),
            p_final=np.array([0.85] + [0.15 / max(1, len(req.options) - 1)] * (len(req.options) - 1)),
            mapping=mapping,
            a_tokens=a_tok,
            c_tokens=c_tok,
        )


def test_engine_all_public_methods_offline():
    engine = AttributionEngine(backbone=_MockBackbone())
    req = {
        "sample_id": "mock_1",
        "state": "Line one has facts.\nLine two has more facts.\nLine three concludes.",
        "question": "Which conclusion holds?",
        "options": ["Option A", "Option B"],
    }
    for method, dec in [
        ("zero_shot_rich", "unit"),
        ("jevidence_loo", "unit"),
        ("rich_loo", "unit"),
        ("rich_joint_single", "single"),
        ("rich_joint_multi", "multi3"),
        ("human_citation", "single"),
    ]:
        res = engine.extract(req, method=method, decoder=dec, budget=12)
        d = res.to_dict()
        assert d["predicted"] == 0
        if dec == "unit":
            assert len(d["units"]) == 3
        else:
            assert d["n_segments"] >= 1
            for s in d["segments"]:
                a, b = s["span"]
                assert req["state"][a:b] == s["text"]


def test_cli_list_methods(capsys):
    rc = cli_main(["--list-methods"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "rich_joint_single" in out and "rich_joint_multi" in out and "zero_shot_rich" in out
