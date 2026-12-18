import shutil
from pathlib import Path

import numpy as np

from attribution.config import resolve_paths
from attribution.features import (
    DECISION_DIM,
    RICH_DIM,
    TWO_BLOCK_DIM,
    assemble_decision_features,
    assemble_rich_features,
    assemble_two_block,
    equal_weight_vector,
)
from attribution.probes.linear import LinearProbe, load_method_probe, load_probe_manifest, save_probe_manifest


def test_feature_dimensions_and_diff():
    rng = np.random.default_rng(0)
    a_rows = rng.random((16, 10, 128), dtype=np.float32)
    tb = assemble_two_block(a_rows, k=8)
    assert tb.shape == (10, TWO_BLOCK_DIM)
    assert np.allclose(tb[:, :128], a_rows[0])
    assert np.allclose(tb[:, 128:], a_rows[1:9].mean(axis=0))

    q = rng.random((10, 128), dtype=np.float32)
    c = rng.random((3, 10, 128), dtype=np.float32)
    d = rng.random((10, 128), dtype=np.float32)
    c512 = assemble_decision_features(q, c, d, target_candidate=1)
    assert c512.shape == (10, DECISION_DIM)
    expected_diff = c[1] - 0.5 * (c[0] + c[2])
    assert np.allclose(c512[:, 256:384], expected_diff, atol=1e-6)

    rich = assemble_rich_features(c512, a_rows, k=8)
    assert rich.shape == (10, RICH_DIM)
    assert equal_weight_vector().shape == (RICH_DIM,)


def test_all_exported_manifests_and_zero_human_isolation(tmp_path):
    paths = resolve_paths()
    # Copy weights WITHOUT optional_human/ to verify pure-auto isolation
    auto_only = tmp_path / "weights"
    auto_only.mkdir()
    for p in paths.weights_dir.glob("*.json"):
        shutil.copy2(p, auto_only / p.name)
    assert not (auto_only / "optional_human").exists()

    for m in ("equal_weight_ca", "jevidence", "c512_ablation", "rich_attention", "joint_single", "joint_multi", "both_g_ref"):
        probe = load_method_probe(m, weights_dir=auto_only, configs_dir=paths.configs_dir)
        assert not probe.human_labels_used
        assert probe.dim in (256, 512, 768)

    # Human adaptation must succeed when optional_human exists, and raise FileNotFoundError when absent
    hum_probe = load_method_probe("human_adaptation", weights_dir=paths.weights_dir, configs_dir=paths.configs_dir)
    assert hum_probe.human_labels_used and hum_probe.dim == 512

    failed = False
    try:
        load_method_probe("human_adaptation", weights_dir=auto_only, configs_dir=paths.configs_dir)
    except FileNotFoundError:
        failed = True
    assert failed, "Expected FileNotFoundError when optional_human/ is removed"

    # Save/load roundtrip with SHA256 check
    custom = LinearProbe("tmp", "decision_c512", np.arange(512, dtype=np.float64), 0.25, None, "auto_loo", False)
    out = save_probe_manifest(tmp_path / "custom.json", custom)
    loaded = load_probe_manifest(out, verify_sha256=True)
    assert np.allclose(loaded.weights, custom.weights)
    assert loaded.bias == custom.bias
