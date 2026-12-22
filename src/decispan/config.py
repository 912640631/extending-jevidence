"""Runtime path and environment configuration.

All filesystem roots are configurable via environment variables or explicit
arguments.  No machine-specific paths are hardcoded into the package.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parent.parent


@dataclass(frozen=True)
class RuntimePaths:
    model_dir: Path | None
    weights_dir: Path
    configs_dir: Path
    data_dir: Path
    cache_dir: Path
    output_dir: Path


def default_repo_root() -> Path:
    env_root = os.environ.get("ATTR_REPO_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    return REPO_ROOT


def resolve_paths(
    *,
    model_dir: str | Path | None = None,
    weights_dir: str | Path | None = None,
    configs_dir: str | Path | None = None,
    data_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> RuntimePaths:
    root = default_repo_root()
    m = model_dir or os.environ.get("ATTR_MODEL_DIR")
    w = weights_dir or os.environ.get("ATTR_WEIGHTS_DIR") or (root / "weights")
    c = configs_dir or os.environ.get("ATTR_CONFIGS_DIR") or (root / "configs")
    d = data_dir or os.environ.get("ATTR_DATA_DIR") or (root / "data")
    ca = cache_dir or os.environ.get("ATTR_CACHE_DIR") or (root / "cache")
    o = output_dir or os.environ.get("ATTR_OUTPUT_DIR") or (root / "outputs")
    return RuntimePaths(
        model_dir=Path(m).expanduser() if m else None,
        weights_dir=Path(w).expanduser(),
        configs_dir=Path(c).expanduser(),
        data_dir=Path(d).expanduser(),
        cache_dir=Path(ca).expanduser(),
        output_dir=Path(o).expanduser(),
    )


def require_model_dir(model_dir: str | Path | None = None) -> Path:
    paths = resolve_paths(model_dir=model_dir)
    if paths.model_dir is None:
        raise ValueError(
            "GS1 model directory not specified. Pass model_dir=... / --model-dir "
            "or set the ATTR_MODEL_DIR environment variable."
        )
    if not paths.model_dir.exists():
        raise FileNotFoundError(f"GS1 model directory does not exist: {paths.model_dir}")
    return paths.model_dir
