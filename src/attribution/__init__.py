"""GS1 Attribution: Extending Jevidence from unit attribution to span extraction."""
from .api import AttributionEngine, extract, extract_from_capture
from .data.schema import AllowedRegion, AttributionRequest, AttributionResult, Segment, UnitScore
from .probes.linear import LinearProbe, load_method_probe, load_probe_manifest

__version__ = "0.1.0"

__all__ = [
    "AllowedRegion",
    "AttributionEngine",
    "AttributionRequest",
    "AttributionResult",
    "LinearProbe",
    "Segment",
    "UnitScore",
    "__version__",
    "extract",
    "extract_from_capture",
    "load_method_probe",
    "load_probe_manifest",
]
