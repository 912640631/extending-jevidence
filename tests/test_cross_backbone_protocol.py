"""Offline CPU tests for cross-backbone protocol, capture_utils, c_scale, and reference adapters."""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from attribution.api import AttributionEngine
from attribution.backbones import (
    BackboneProtocol,
    ForwardCapture,
    aggregate_capture_to_units,
    build_token_mapping_from_offsets,
    group_memory,
    load_backbone,
    probs_rows,
)
from attribution.data.schema import default_line_units, normalize_request
from attribution.probes.linear import LinearProbe, load_probe_manifest, save_probe_manifest
from attribution.supervision.loo import generate_loo_targets
from attribution.supervision.teacher import estimate_margin_scale, generate_joint_teacher_labels


class MockHeterogeneousBackbone:
    """Custom 64-head backbone implementing BackboneProtocol (predict_logits only)."""

    def __init__(self, model_dir=None, device="cpu"):
        self.model_dir = model_dir
        self.device = device
        self.full_layers = (3, 7, 11, 15)
        self.total_heads = 64

    def identity(self) -> dict:
        return {"model": "mock-64h-backbone", "template": "mock-v1"}

    def predict_logits(self, request, *, state_override=None) -> dict:
        req = normalize_request(request)
        text = req.state if state_override is None else state_override
        score = 3.0 if "pivot" in text.lower() else 0.2
        logits = np.array([score, 0.0], dtype=np.float64)
        e = np.exp(logits - logits.max())
        probs = e / e.sum()
        return {
            "logits": logits,
            "probs_prompt": probs,
            "p_final": probs.copy(),
            "candidate_order": [0, 1],
            "predicted_prompt": int(np.argmax(probs)),
            "predicted": int(np.argmax(probs)),
        }

    def forward_capture(self, request, *, units=None, with_units=False) -> ForwardCapture:
        req = normalize_request(request)
        n = min(len(req.state), 64)
        offsets = [(i, i + 1) for i in range(n)]
        mapping = build_token_mapping_from_offsets(req.state, offsets, state_char_start=0, memory_start=0)
        rng = np.random.default_rng(7)
        a_tok = rng.random((16, n, self.total_heads), dtype=np.float32) * 0.02
        c_tok = rng.random((n, 4 * self.total_heads), dtype=np.float32) * 0.02
        eff_units = list(units) if units is not None else (default_line_units(req.state) if with_units else [])
        a_unit = c_unit = None
        if eff_units:
            a_unit, c_unit = aggregate_capture_to_units(mapping, a_tok, c_tok, eff_units)
        pred = self.predict_logits(req)
        return ForwardCapture(
            predicted=pred["predicted"],
            predicted_prompt=pred["predicted_prompt"],
            candidate_order=pred["candidate_order"],
            option_keys=list(req.effective_option_keys),
            logits=pred["logits"],
            p_final=pred["p_final"],
            mapping=mapping,
            a_tokens=a_tok,
            c_tokens=c_tok,
            a_unit=a_unit,
            c_unit=c_unit,
        )


def test_capture_utils_causal_and_bidirectional():
    torch.manual_seed(0)
    h, t, d = 4, 10, 8
    q = torch.randn(h, t, d)
    k = torch.randn(h, t, d)
    scaling = d ** -0.5

    # Bidirectional (allowed_mask=None)
    p_bi = probs_rows(q, k, [8, 9], None, scaling)
    assert p_bi.shape == (h, 2, t)
    assert torch.allclose(p_bi.sum(dim=-1), torch.ones(h, 2), atol=1e-5)

    # Pure causal mask
    causal = torch.tril(torch.ones((t, t), dtype=torch.bool))
    p_ca = probs_rows(q, k, [2, 5], causal, scaling)
    assert torch.allclose(p_ca[:, 0, 3:], torch.zeros(h, t - 3), atol=1e-6)
    assert torch.allclose(p_ca[:, 1, 6:], torch.zeros(h, t - 6), atol=1e-6)

    gm = group_memory(q, k, [7, 8, 9], None, scaling, 1, 6, row_chunk=2)
    assert gm.shape == (h, 5)
    assert (gm >= 0).all()

    state = "Alpha.\nBeta pivot.\nGamma."
    mapping = build_token_mapping_from_offsets(state, [(i, i + 1) for i in range(len(state))])
    a_tok = np.ones((16, len(state), 8), dtype=np.float32)
    c_tok = np.ones((len(state), 32), dtype=np.float32)
    units = default_line_units(state)
    au, cu = aggregate_capture_to_units(mapping, a_tok, c_tok, units)
    assert au.shape == (16, len(units), 8)
    assert cu.shape == (len(units), 32)


def test_protocol_dynamic_load_and_backbone_manifest(tmp_path: Path):
    bb = MockHeterogeneousBackbone()
    assert isinstance(bb, BackboneProtocol)

    loaded = load_backbone(f"{__name__}:MockHeterogeneousBackbone", device="cpu")
    assert isinstance(loaded, MockHeterogeneousBackbone)
    assert loaded.total_heads == 64

    # Save & load probe manifest with non-GS1 backbone metadata
    w = np.linspace(-0.1, 0.2, 6 * 64, dtype=np.float64)
    probe = LinearProbe(
        name="mock_rich_384",
        feature_mode="rich_ca768",
        weights=w,
        two_block_k=8,
        supervision="auto_joint_teacher",
        human_labels_used=False,
    )
    out = save_probe_manifest(
        tmp_path / "mock_probe.json",
        probe,
        backbone="mock-64h-backbone",
        template="mock-v1",
    )
    reloaded = load_probe_manifest(out, verify_sha256=True, expected_backbone="mock-64h-backbone")
    assert reloaded.backbone == "mock-64h-backbone"
    assert reloaded.template == "mock-v1"
    assert reloaded.dim == 384

    try:
        load_probe_manifest(out, verify_sha256=True, expected_backbone="GS1-9B")
        raise AssertionError("Expected ValueError on backbone mismatch")
    except ValueError as exc:
        assert "Backbone mismatch" in str(exc)

    # Engine with 64-head backbone: equal_weight_ca auto-sizes to 6*64=384 AND custom probe_path works
    engine = AttributionEngine(backbone=bb)
    req = {
        "sample_id": "cb_1",
        "state": "Sentence one.\nSentence two has the pivot fact.\nSentence three.",
        "question": "Does the text contain the pivot?",
        "options": ["Yes", "No"],
    }
    res_ew = engine.extract(req, method="equal_weight_ca", decoder="unit")
    assert len(res_ew.units) == 3

    res_custom = engine.extract(req, probe_path=out, decoder="multi3", budget=16)
    assert res_custom.method == "mock_rich_384"
    assert len(res_custom.segments) >= 1


def test_c_scale_and_protocol_supervision():
    bb = MockHeterogeneousBackbone()
    recs = [
        {
            "sample_id": "s1",
            "state": "First line.\nSecond line with pivot keyword.\nThird line.",
            "question": "Has pivot?",
            "options": ["Yes", "No"],
        }
    ]
    c_scale = estimate_margin_scale(bb, recs)
    assert abs(c_scale - 3.0) < 1e-6

    loo_rows, loo_cost = generate_loo_targets(bb, recs, checkpoint_id="mock")
    assert len(loo_rows) == 1 and loo_cost.new_forwards >= 2
    assert loo_rows[0]["drops"][1] > loo_rows[0]["drops"][0]

    j_rows_1, _ = generate_joint_teacher_labels(bb, recs, c_scale=1.0, window_chars=20, n_windows=3, seed=42)
    j_rows_s, _ = generate_joint_teacher_labels(bb, recs, c_scale=c_scale, window_chars=20, n_windows=3, seed=42)
    assert abs(j_rows_s[0]["c_scale"] - c_scale) < 1e-9
    for w1, ws in zip(j_rows_1[0]["windows"], j_rows_s[0]["windows"]):
        assert abs(ws["target"] * c_scale - w1["target"]) < 1e-9


def test_reference_adapters_lazy_import_and_tables():
    repo_root = Path(__file__).resolve().parent.parent
    examples_dir = repo_root / "examples"
    adapters_dir = examples_dir / "cross_backbone_adapters"
    if str(examples_dir) not in sys.path:
        sys.path.insert(0, str(examples_dir))

    for mod_name, cls_name in [
        ("cross_backbone_adapters.karpo_gemma", "KarpoGemmaBackbone"),
        ("cross_backbone_adapters.startlux", "StartLuxBackbone"),
        ("cross_backbone_adapters.pplx_decider", "PplxDeciderBackbone"),
    ]:
        mod = importlib.import_module(mod_name)
        assert hasattr(mod, cls_name)
        src = (adapters_dir / f"{mod_name.split('.')[-1]}.py").read_text(encoding="utf-8")
        for forbidden in ("/home/", "/data/", "ATTR_ROOT", "sys.path.insert"):
            assert forbidden not in src

    t4 = json.loads((repo_root / "results/tables/table4_cross_backbone.json").read_text(encoding="utf-8"))
    t5 = json.loads((repo_root / "results/tables/table5_pplx_locate_comparison.json").read_text(encoding="utf-8"))
    prov = json.loads((repo_root / "results/provenance.json").read_text(encoding="utf-8"))
    assert t4["protocol"]["probe_weights_redistributed"] is False
    assert set(t4["models"].keys()) == {"karpo-decision-12B", "StartLux-Decision-v1-9B", "pplx-decider-flash-v1.3"}
    assert "fresh_320" in t5["behavior"] and "contractnli_test_pos" in t5["citations"]
    assert prov["cross_backbone_validation"]["weights_redistributed"] is False
