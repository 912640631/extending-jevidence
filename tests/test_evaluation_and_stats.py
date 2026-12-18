import numpy as np

from attribution.evaluation.attribution import aggregate_behavior_rows, per_question_pearson, question_q_score
from attribution.evaluation.char_metrics import char_span_f1, evaluate_char_groups
from attribution.evaluation.stats import cluster_bootstrap_mean, paired_bootstrap_diff
from attribution.evaluation.units import auroc, hit_at, question_metrics, recall_at
from attribution.supervision.interventions import build_delete_retain_texts, compute_behavior_metrics


def test_unit_and_attribution_metrics():
    scores = [0.1, 0.9, 0.4, 0.2, 0.05]
    marked = [1, 2]
    assert hit_at(scores, marked, 1) == 1.0
    assert recall_at(scores, marked, 5) == 1.0
    assert auroc(scores, marked) == 1.0
    qm = question_metrics(scores, marked)
    assert qm["hit@1"] == 1.0 and qm["auroc"] == 1.0

    r = per_question_pearson([1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0])
    assert abs(r - 1.0) < 1e-12
    assert per_question_pearson([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) is None  # < 4 units
    assert question_q_score([0.1, 0.8, 0.2], [0.05, 0.4, 0.2]) == 1.0


def test_char_metrics_and_interventions():
    m = char_span_f1([(0, 10)], [(5, 15)])
    assert abs(m["f1"] - 0.5) < 1e-12
    g = evaluate_char_groups([(0, 10), (20, 30)], [[(0, 10), (20, 30)], [(50, 60)]])
    assert g["f1"] == 1.0 and g["full_coverage"] == 1.0

    del_t, ret_t = build_delete_retain_texts("AAABBBCCC", [(3, 6)])
    assert del_t == "AAACCC" and ret_t == "BBB"
    bm = compute_behavior_metrics(np.array([3.0, 0.0]), np.array([0.0, 1.0]), np.array([2.5, 0.0]), 0)
    assert bm["N"] > 0 and bm["flip"] == 1.0 and bm["keep"] == 1.0


def test_bootstrap_determinism_and_paired_ci():
    rows = [{"source": f"s{i % 2}", "document_id": f"d{i // 2}"} for i in range(20)]
    va = [0.8 + 0.01 * i for i in range(20)]
    vb = [0.5 + 0.01 * i for i in range(20)]
    r1 = paired_bootstrap_diff(rows, va, vb, n_boot=500, seed=42)
    r2 = paired_bootstrap_diff(rows, va, vb, n_boot=500, seed=42)
    assert r1 == r2
    assert abs(r1["estimate"] - 0.3) < 1e-12
    assert r1["ci95"][0] > 0.0
    m = cluster_bootstrap_mean(rows, va, n_boot=500, seed=42)
    assert m["n_rows"] == 20 and m["n_sources"] == 2
    agg = aggregate_behavior_rows([{"task": "t1", "J": 5.0, "N": 1.0, "D": 0.5}, {"task": "t2", "J": 15.0, "N": 2.0, "D": 0.2}])
    assert abs(agg["macro"]["J"] - 10.0) < 1e-12
