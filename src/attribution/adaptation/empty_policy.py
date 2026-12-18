"""Observable no-evidence option detection and confidence flagging policy."""
from __future__ import annotations

from typing import Sequence

from ..data.schema import AttributionRequest, Segment

DEFAULT_NO_EVIDENCE_PATTERNS = (
    "not mentioned",
    "not stated",
    "not specified",
    "no direct evidence",
    "insufficient evidence",
    "cannot be determined",
    "无法从原文",
    "未提及",
    "没有直接证据",
)


def detect_empty_options(
    req: AttributionRequest,
    *,
    patterns: Sequence[str] = DEFAULT_NO_EVIDENCE_PATTERNS,
) -> set[int]:
    if req.empty_options is not None:
        return set(req.empty_options)
    found: set[int] = set()
    keys = req.effective_option_keys
    for i, opt in enumerate(req.options):
        text = f"{keys[i]} {opt}".lower()
        if any(pat in text for pat in patterns):
            found.add(i)
    return found


def apply_empty_and_confidence_policy(
    req: AttributionRequest,
    predicted: int,
    confidence: float,
    segments: list[Segment],
    *,
    empty_policy: str = "flag",
    threshold: float | None = None,
) -> tuple[list[Segment], str, bool]:
    """Return ``(filtered_segments, status, is_empty_option)``."""
    empty_opts = detect_empty_options(req)
    is_empty = predicted in empty_opts
    status = "supported" if segments else "no_direct_evidence"
    if is_empty and empty_policy != "always":
        if empty_policy == "abstain":
            segments = []
            status = "no_direct_evidence"
        elif empty_policy == "flag":
            status = "insufficient_evidence"
        else:
            raise ValueError(f"Unknown empty_policy: {empty_policy!r}")
    if threshold is not None and confidence < float(threshold) and status == "supported":
        status = "insufficient_evidence"
    return segments, status, is_empty
