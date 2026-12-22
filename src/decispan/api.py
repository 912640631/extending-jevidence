"""Unified public inference API for unit-level and span-level attribution.

Default behavior is 100% automatic (zero human evidence labels required):
  - ``method="rich_joint_single"``: frozen GS1-9B + JL-B 512-dim probe + Single64
    (switches to ``single_scope`` automatically when ``allowed`` restricts scope).
  - ``method="rich_joint_multi"``: frozen GS1-9B + JL-B 512-dim probe + Multi3.
  - ``method="rich_loo"``: frozen GS1-9B + C_A768 (K=8) + unit/single/multi3.
  - ``method="zero_shot_rich"``: training-free Step-0 equal-weight 6*H baseline.
  - ``method="jevidence_loo"``: upstream J3 (two-block K=11) baseline.
  - ``method="human_citation"``: explicit opt-in JL+HUM@1.0 for citable excerpts.

Any custom backbone satisfying ``BackboneProtocol`` can be passed to
``AttributionEngine(backbone=...)`` together with a refitted ``LinearProbe``
(or ``probe_path``) or the training-free ``zero_shot_rich`` route.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .adaptation.empty_policy import apply_empty_and_confidence_policy
from .backbones.base import ForwardCapture, load_backbone
from .backbones.gs1 import GS1Backbone
from .data.schema import (
    AttributionRequest,
    AttributionResult,
    default_line_units,
    normalize_request,
)
from .decoding.regions import is_restricted_scope
from .decoding.units import aggregate_token_scores_to_units, rank_units
from .decoding.windows import decode_windows
from .probes.linear import LinearProbe, load_method_probe, load_methods_registry, load_probe_manifest


def resolve_decoder(method: str, decoder: str | None, req: AttributionRequest, *, configs_dir: Path | None = None) -> str:
    if decoder is not None:
        return str(decoder)
    reg = load_methods_registry(configs_dir)
    spec = reg["methods"].get(method, {})
    default_dec = spec.get("default_decoder")
    if default_dec is None:
        return "unit" if "unit" in spec.get("recommended_decoders", []) else "single"
    if default_dec == "single" and is_restricted_scope(req.allowed, len(req.state)):
        return "single_scope"
    return str(default_dec)


def extract_from_capture(
    request: AttributionRequest | Mapping[str, Any],
    capture: ForwardCapture,
    probe: LinearProbe,
    *,
    method_name: str | None = None,
    decoder: str = "single",
    budget: int = 64,
    top_k_units: int | None = None,
    empty_policy: str = "flag",
    threshold: float | None = None,
) -> AttributionResult:
    """Pure scoring & decoding from an already-computed ``ForwardCapture``."""
    req = normalize_request(request)
    pred = int(capture.predicted)
    keys = req.effective_option_keys
    pred_option = req.options[pred]
    pred_key = keys[pred]
    p_final = [float(v) for v in capture.p_final]
    confidence = float(p_final[pred]) if 0 <= pred < len(p_final) else 0.0
    m_name = method_name or probe.name

    token_scores = probe.score_tokens(capture.a_tokens, capture.c_tokens)
    valid_mask = np.zeros(token_scores.shape[0], dtype=bool)
    if capture.mapping.tokens:
        valid_mask[np.asarray(capture.mapping.tokens, dtype=np.int64)] = True
    token_scores = np.where(valid_mask, token_scores, 0.0)

    if decoder == "unit":
        units = list(req.units) if req.units is not None else default_line_units(req.state)
        if capture.a_unit is not None and capture.c_unit is not None and len(units) == capture.c_unit.shape[0]:
            u_scores = probe.score_units(capture.a_unit, capture.c_unit)
        else:
            u_scores = aggregate_token_scores_to_units(token_scores, capture.mapping, units)
        ranked = rank_units(req.state, u_scores, units, top_k=top_k_units)
        status = "supported" if ranked else "no_direct_evidence"
        return AttributionResult(
            sample_id=req.sample_id,
            predicted=pred,
            predicted_option=pred_option,
            predicted_key=pred_key,
            p_final=p_final,
            method=m_name,
            decoder="unit",
            budget=int(budget),
            status=status,
            used_token_length=0,
            segments=[],
            units=ranked,
            meta={
                "probe": probe.name,
                "feature_mode": probe.feature_mode,
                "supervision": probe.supervision,
                "human_labels_used": probe.human_labels_used,
                "n_units": len(units),
            },
        )

    eff_decoder = "single_scope" if (decoder == "single" and is_restricted_scope(req.allowed, len(req.state))) else decoder
    segments, eff_k, used_len = decode_windows(
        token_scores,
        capture.mapping,
        req.allowed,
        decoder=eff_decoder,
        budget=int(budget),
    )
    segments, status, is_empty = apply_empty_and_confidence_policy(
        req,
        pred,
        confidence,
        segments,
        empty_policy=empty_policy,
        threshold=threshold,
    )
    return AttributionResult(
        sample_id=req.sample_id,
        predicted=pred,
        predicted_option=pred_option,
        predicted_key=pred_key,
        p_final=p_final,
        method=m_name,
        decoder=eff_decoder,
        budget=int(budget),
        status=status,
        used_token_length=int(used_len if segments else 0),
        segments=segments,
        units=[],
        meta={
            "probe": probe.name,
            "feature_mode": probe.feature_mode,
            "supervision": probe.supervision,
            "human_labels_used": probe.human_labels_used,
            "effective_budget_k": int(eff_k),
            "empty_option": bool(is_empty),
            "empty_policy": empty_policy,
        },
    )


class AttributionEngine:
    """High-level entry point combining a frozen backbone with lightweight probes."""

    def __init__(
        self,
        backbone: Any | None = None,
        *,
        model_dir: str | Path | None = None,
        device: str = "cuda:0",
        weights_dir: str | Path | None = None,
        configs_dir: str | Path | None = None,
    ):
        if backbone is None:
            self.backbone = GS1Backbone(model_dir=model_dir, device=device)
        elif isinstance(backbone, str):
            self.backbone = load_backbone(backbone, model_dir=model_dir, device=device)
        else:
            self.backbone = backbone
        self.weights_dir = Path(weights_dir) if weights_dir is not None else None
        self.configs_dir = Path(configs_dir) if configs_dir is not None else None
        self._probe_cache: dict[tuple[str, float | None, int | None], LinearProbe] = {}
        self._path_probe_cache: dict[Path, LinearProbe] = {}

    def _equal_weight_dim(self) -> int | None:
        total_heads = getattr(self.backbone, "total_heads", None)
        if total_heads is not None and int(total_heads) > 0:
            return 6 * int(total_heads)
        return None

    def get_probe(
        self,
        method: str,
        *,
        blend_lambda: float | None = None,
        probe_path: str | Path | None = None,
    ) -> LinearProbe:
        if probe_path is not None:
            p = Path(probe_path).expanduser().resolve()
            if p not in self._path_probe_cache:
                self._path_probe_cache[p] = load_probe_manifest(p)
            return self._path_probe_cache[p]
        ew_dim = self._equal_weight_dim() if method == "zero_shot_rich" else None
        key = (method, blend_lambda, ew_dim)
        if key not in self._probe_cache:
            self._probe_cache[key] = load_method_probe(
                method,
                weights_dir=self.weights_dir,
                configs_dir=self.configs_dir,
                blend_lambda=blend_lambda,
                feature_dim=ew_dim,
            )
        return self._probe_cache[key]

    def extract(
        self,
        request: AttributionRequest | Mapping[str, Any],
        *,
        method: str = "rich_joint_multi",
        probe: LinearProbe | None = None,
        probe_path: str | Path | None = None,
        decoder: str | None = None,
        budget: int = 64,
        top_k_units: int | None = None,
        empty_policy: str = "flag",
        threshold: float | None = None,
        blend_lambda: float | None = None,
    ) -> AttributionResult:
        req = normalize_request(request)
        active_probe = probe if probe is not None else self.get_probe(
            method, blend_lambda=blend_lambda, probe_path=probe_path
        )
        m_name = active_probe.name if (probe is not None or probe_path is not None) else method
        eff_decoder = resolve_decoder(method, decoder, req, configs_dir=self.configs_dir)
        units = list(req.units) if req.units is not None else (default_line_units(req.state) if eff_decoder == "unit" else None)
        capture = self.backbone.forward_capture(req, units=units)
        return extract_from_capture(
            req,
            capture,
            active_probe,
            method_name=m_name,
            decoder=eff_decoder,
            budget=budget,
            top_k_units=top_k_units,
            empty_policy=empty_policy,
            threshold=threshold,
        )


def extract(
    request: AttributionRequest | Mapping[str, Any],
    engine: AttributionEngine,
    **kwargs: Any,
) -> dict[str, Any]:
    """Convenience function returning a JSON-serializable result dictionary."""
    return engine.extract(request, **kwargs).to_dict()
