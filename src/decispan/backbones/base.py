"""Backbone protocol, shared forward-capture container, and dynamic loader."""
from __future__ import annotations

import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence, runtime_checkable

import numpy as np

from ..data.schema import AttributionRequest
from ..data.spans import TokenMapping


@dataclass
class ForwardCapture:
    predicted: int
    predicted_prompt: int
    candidate_order: list[int]
    option_keys: list[str]
    logits: np.ndarray
    p_final: np.ndarray
    mapping: TokenMapping
    a_tokens: np.ndarray  # [16, T_mem, H_total] float32
    c_tokens: np.ndarray  # [T_mem, 4 * H_total] float32
    a_unit: np.ndarray | None = None
    c_unit: np.ndarray | None = None


@runtime_checkable
class BackboneProtocol(Protocol):
    total_heads: int
    full_layers: tuple[int, ...]

    def identity(self) -> dict[str, Any]:
        ...

    def predict_logits(
        self,
        request: AttributionRequest | dict[str, Any],
        *,
        state_override: str | None = None,
    ) -> dict[str, Any]:
        ...

    def forward_capture(
        self,
        request: AttributionRequest | dict[str, Any],
        *,
        units: Sequence[tuple[int, int]] | None = None,
        with_units: bool = False,
    ) -> ForwardCapture:
        ...


def load_backbone(
    spec: str = "gs1",
    *,
    model_dir: str | Path | None = None,
    device: str = "cuda:0",
    **kwargs: Any,
) -> BackboneProtocol:
    """Instantiate a backbone from ``"gs1"`` or a ``"module.path:ClassName"`` spec."""
    name = str(spec).strip()
    if name.lower() in {"gs1", "gs1-9b"}:
        from .gs1 import GS1Backbone

        return GS1Backbone(model_dir=model_dir, device=device, **kwargs)
    if ":" not in name:
        raise ValueError(
            f"Unknown backbone spec {spec!r}. Use 'gs1' or 'module.path:ClassName' "
            "(see examples/cross_backbone_adapters/ for reference implementations)."
        )
    mod_name, attr_name = name.split(":", 1)
    mod = importlib.import_module(mod_name)
    cls = getattr(mod, attr_name)
    init_kwargs: dict[str, Any] = {"device": device, **kwargs}
    if model_dir is not None:
        init_kwargs["model_dir"] = model_dir
    return cls(**init_kwargs)
