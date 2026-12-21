"""Unified lightweight linear probe loading, integrity verification, and scoring."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..config import resolve_paths
from ..features.rich import assemble_rich_features, equal_weight_vector
from ..features.two_block import assemble_two_block


@dataclass(frozen=True)
class LinearProbe:
    name: str
    feature_mode: str  # "two_block" | "decision_c512" | "rich_ca768"
    weights: np.ndarray  # float64 [D]
    bias: float = 0.0
    two_block_k: int | None = None
    supervision: str = "unknown"
    human_labels_used: bool = False
    metadata: dict[str, Any] | None = None
    backbone: str | None = None
    template: str | None = None

    @property
    def dim(self) -> int:
        return int(self.weights.size)

    def score_features(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        if arr.shape[-1] != self.dim:
            raise ValueError(f"Probe {self.name!r} expects dim {self.dim}, got {arr.shape[-1]}")
        return arr @ self.weights + float(self.bias)

    def build_token_features(self, a_tokens: np.ndarray, c_tokens: np.ndarray) -> np.ndarray:
        if self.feature_mode == "two_block":
            return assemble_two_block(a_tokens, k=int(self.two_block_k or 11))
        if self.feature_mode == "decision_c512":
            return np.asarray(c_tokens, dtype=np.float32)
        if self.feature_mode == "rich_ca768":
            return assemble_rich_features(c_tokens, a_tokens, k=int(self.two_block_k or 8))
        raise ValueError(f"Unknown feature_mode: {self.feature_mode!r}")

    def build_unit_features(self, a_unit: np.ndarray, c_unit: np.ndarray) -> np.ndarray:
        return self.build_token_features(a_unit, c_unit)

    def score_tokens(self, a_tokens: np.ndarray, c_tokens: np.ndarray) -> np.ndarray:
        feats = self.build_token_features(a_tokens, c_tokens)
        return self.score_features(feats)

    def score_units(self, a_unit: np.ndarray, c_unit: np.ndarray) -> np.ndarray:
        feats = self.build_unit_features(a_unit, c_unit)
        return self.score_features(feats)


def weight_sha256(weights: np.ndarray, bias: float = 0.0) -> str:
    arr = np.asarray(weights, dtype=np.float64)
    h = hashlib.sha256(arr.tobytes())
    h.update(np.float64(bias).tobytes())
    return h.hexdigest()


def load_probe_manifest(
    path: str | Path,
    *,
    verify_sha256: bool = True,
    expected_backbone: str | None = None,
) -> LinearProbe:
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    w = np.asarray(data["weights"], dtype=np.float64)
    bias = float(data.get("bias", 0.0))
    expected_dim = int(data.get("feature_dim", w.size))
    if w.size != expected_dim:
        raise ValueError(f"Manifest {p} dim mismatch: expected {expected_dim}, got {w.size}")
    if verify_sha256 and data.get("weights_sha256"):
        actual = weight_sha256(w, bias)
        if actual != data["weights_sha256"]:
            raise ValueError(f"SHA256 mismatch for probe {p}: expected {data['weights_sha256']}, got {actual}")
    manifest_backbone = str(data["backbone"]) if data.get("backbone") is not None else None
    manifest_template = str(data["template"]) if data.get("template") is not None else None
    if expected_backbone is not None and manifest_backbone is not None and manifest_backbone != expected_backbone:
        raise ValueError(
            f"Backbone mismatch for probe {p}: expected {expected_backbone!r}, got {manifest_backbone!r}"
        )
    return LinearProbe(
        name=str(data.get("name", p.stem)),
        feature_mode=str(data["feature_mode"]),
        weights=w,
        bias=bias,
        two_block_k=int(data["two_block_k"]) if data.get("two_block_k") is not None else None,
        supervision=str(data.get("supervision", "unknown")),
        human_labels_used=bool(data.get("human_labels_used", False)),
        metadata={k: v for k, v in data.items() if k != "weights"},
        backbone=manifest_backbone,
        template=manifest_template,
    )


def save_probe_manifest(
    path: str | Path,
    probe: LinearProbe,
    *,
    backbone: str | None = None,
    template: str | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    w = np.asarray(probe.weights, dtype=np.float64)
    eff_backbone = backbone or probe.backbone or (extra.get("backbone") if extra else None) or "GS1-9B"
    eff_template = template or probe.template or (extra.get("template") if extra else None) or "xml_decision"
    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "name": probe.name,
        "backbone": str(eff_backbone),
        "template": str(eff_template),
        "feature_mode": probe.feature_mode,
        "feature_dim": int(w.size),
        "two_block_k": probe.two_block_k,
        "supervision": probe.supervision,
        "human_labels_used": bool(probe.human_labels_used),
        "bias": float(probe.bias),
        "weights_sha256": weight_sha256(w, probe.bias),
        "weights": [float(v) for v in w.tolist()],
    }
    if extra:
        payload.update(extra)
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return p


def load_methods_registry(configs_dir: str | Path | None = None) -> dict[str, Any]:
    paths = resolve_paths(configs_dir=configs_dir)
    reg_path = paths.configs_dir / "methods.json"
    return json.loads(reg_path.read_text(encoding="utf-8"))


def load_method_probe(
    method: str,
    *,
    weights_dir: str | Path | None = None,
    configs_dir: str | Path | None = None,
    blend_lambda: float | None = None,
    feature_dim: int | None = None,
    expected_backbone: str | None = None,
) -> LinearProbe:
    """Resolve a public method name to a ``LinearProbe`` without loading HUM unless requested."""
    paths = resolve_paths(weights_dir=weights_dir, configs_dir=configs_dir)
    reg = load_methods_registry(paths.configs_dir)
    methods = reg["methods"]
    if method not in methods:
        raise KeyError(f"Unknown method {method!r}. Available: {sorted(methods)}")
    spec = methods[method]
    if spec.get("equal_weight"):
        dim = int(feature_dim if feature_dim is not None else spec["feature_dim"])
        return LinearProbe(
            name=method,
            feature_mode=str(spec["feature_mode"]),
            weights=equal_weight_vector(dim),
            bias=0.0,
            two_block_k=spec.get("two_block_k"),
            supervision="none",
            human_labels_used=False,
            metadata={"public_name": spec["public_name"], "internal_id": spec["internal_id"]},
            backbone=expected_backbone,
        )

    rel_weight = spec["weight_file"]
    w_path = (
        paths.weights_dir / Path(rel_weight).name
        if not (paths.weights_dir.parent / rel_weight).exists()
        else (paths.weights_dir.parent / rel_weight)
    )
    base_probe = load_probe_manifest(w_path, expected_backbone=expected_backbone)

    if spec.get("human_labels_used"):
        from ..adaptation.human import apply_human_adaptation

        hum_rel = spec["human_weight_file"]
        h_path = paths.weights_dir.parent / hum_rel
        if not h_path.exists():
            h_path = paths.weights_dir / "optional_human" / Path(hum_rel).name
        lam = float(spec.get("blend_lambda", 1.0) if blend_lambda is None else blend_lambda)
        return apply_human_adaptation(base_probe, h_path, lam=lam)

    return base_probe
