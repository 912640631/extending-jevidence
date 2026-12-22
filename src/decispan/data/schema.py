"""Unified request and result structures for unit and span attribution."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Mapping


@dataclass(frozen=True)
class AllowedRegion:
    source: str
    span: tuple[int, int]
    kind: str = "document"
    region_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "span": [int(self.span[0]), int(self.span[1])],
            "kind": self.kind,
            "region": self.region_id or self.source,
        }


@dataclass(frozen=True)
class AttributionRequest:
    state: str
    question: str
    options: tuple[str, ...]
    sample_id: str = "__inline__"
    option_keys: tuple[str, ...] | None = None
    allowed: tuple[AllowedRegion, ...] = ()
    units: tuple[tuple[int, int], ...] | None = None
    empty_options: tuple[int, ...] | None = None

    @property
    def effective_option_keys(self) -> tuple[str, ...]:
        if self.option_keys is not None:
            return self.option_keys
        return tuple(str(i) for i in range(len(self.options)))


@dataclass(frozen=True)
class Segment:
    source: str
    span: tuple[int, int]
    text: str
    tokens: tuple[int, int]
    score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "span": [int(self.span[0]), int(self.span[1])],
            "text": self.text,
            "tokens": [int(self.tokens[0]), int(self.tokens[1])],
            "score": float(self.score),
        }


@dataclass(frozen=True)
class UnitScore:
    index: int
    rank: int
    score: float
    span: tuple[int, int]
    text: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "unit_index": int(self.index),
            "rank": int(self.rank),
            "score": float(self.score),
            "span": [int(self.span[0]), int(self.span[1])],
            "text": self.text,
        }


@dataclass
class AttributionResult:
    sample_id: str
    predicted: int
    predicted_option: str
    predicted_key: str
    p_final: list[float]
    method: str
    decoder: str
    budget: int
    status: str
    used_token_length: int = 0
    segments: list[Segment] = field(default_factory=list)
    units: list[UnitScore] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "sample_id": self.sample_id,
            "predicted": int(self.predicted),
            "predicted_option": self.predicted_option,
            "predicted_key": self.predicted_key,
            "p_final": [float(v) for v in self.p_final],
            "method": self.method,
            "decoder": self.decoder,
            "budget": int(self.budget),
            "used_token_length": int(self.used_token_length),
            "n_segments": len(self.segments),
            "segments": [s.to_dict() for s in self.segments],
            "status": self.status,
        }
        if self.units:
            out["units"] = [u.to_dict() for u in self.units]
        if len(self.segments) == 1:
            s = self.segments[0]
            out["window"] = [int(s.tokens[0]), int(s.tokens[1])]
            out["span"] = [int(s.span[0]), int(s.span[1])]
            out["evidence"] = s.text
        if self.meta:
            out["meta"] = self.meta
        return out


def default_line_units(state: str) -> list[tuple[int, int]]:
    """Split ``state`` into non-empty line half-open character spans."""
    spans: list[tuple[int, int]] = []
    pos = 0
    for line in state.splitlines(keepends=True):
        raw = line.rstrip("\r\n")
        if raw.strip():
            a = pos + (len(raw) - len(raw.lstrip()))
            b = pos + len(raw.rstrip())
            if a < b:
                spans.append((a, b))
        pos += len(line)
    if not spans and state.strip():
        m = re.search(r"\S", state)
        if m:
            spans.append((m.start(), len(state.rstrip())))
    return spans


def normalize_request(raw: AttributionRequest | Mapping[str, Any]) -> AttributionRequest:
    if isinstance(raw, AttributionRequest):
        return raw
    state = str(raw["state"])
    question = str(raw["question"])
    options = tuple(str(o) for o in raw["options"])
    if not options:
        raise ValueError("Request must contain at least one option")
    option_keys = raw.get("option_keys")
    if option_keys is not None:
        option_keys = tuple(str(k) for k in option_keys)
        if len(option_keys) != len(options):
            raise ValueError("option_keys length must match options length")

    allowed_raw = raw.get("allowed")
    allowed: list[AllowedRegion] = []
    if allowed_raw:
        for idx, reg in enumerate(allowed_raw):
            a, b = int(reg["span"][0]), int(reg["span"][1])
            a = max(0, min(a, len(state)))
            b = max(a, min(b, len(state)))
            if a < b:
                allowed.append(
                    AllowedRegion(
                        source=str(reg.get("source", f"source_{idx}")),
                        span=(a, b),
                        kind=str(reg.get("kind", "document")),
                        region_id=str(reg.get("region", f"r{idx}")),
                    )
                )
    if not allowed and state:
        allowed.append(AllowedRegion(source="document", span=(0, len(state)), kind="document", region_id="r0"))

    units_raw = raw.get("units")
    units: tuple[tuple[int, int], ...] | None = None
    if units_raw is not None:
        parsed = []
        for u in units_raw:
            a, b = int(u[0]), int(u[1])
            a = max(0, min(a, len(state)))
            b = max(a, min(b, len(state)))
            if a < b:
                parsed.append((a, b))
        units = tuple(parsed)

    empty_raw = raw.get("empty_options")
    empty_opts = tuple(int(i) for i in empty_raw) if empty_raw is not None else None

    return AttributionRequest(
        state=state,
        question=question,
        options=options,
        sample_id=str(raw.get("sample_id", "__inline__")),
        option_keys=option_keys,
        allowed=tuple(allowed),
        units=units,
        empty_options=empty_opts,
    )
