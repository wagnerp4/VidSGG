import numpy as np

from m3sgg2.datasets.action_genome_meta import AG_PREDICATE_TO_IDX as I
from m3sgg2.evaluation.diagnostics import (
    contradiction_rate,
    expected_calibration_error,
    mean_recall_min_support,
)


def test_contradiction_rate_counts_pairs_inside_top_k():
    s = np.zeros((3, 26))
    s[0, I["in_front_of"]], s[0, I["behind"]] = 0.9, 0.8  # pair 0 contradicts itself
    s[1, I["holding"]], s[1, I["looking_at"]] = 0.7, 0.6  # pair 1 is consistent
    s[2, I["above"]], s[2, I["beneath"]] = 0.5, 0.01  # beneath falls outside the top 5
    rate, n = contradiction_rate([s], k=5)
    assert n == 3 and rate == 1 / 3
    rate, n = contradiction_rate([s], k=2)  # only pair 0 makes the top 2
    assert n == 1 and rate == 1.0


def test_not_contacting_conflicts_with_contacts_but_not_other_relationship():
    s = np.zeros((2, 26))
    s[0, I["not_contacting"]], s[0, I["holding"]] = 0.9, 0.8
    s[1, I["not_contacting"]], s[1, I["other_relationship"]] = 0.9, 0.8
    rate, n = contradiction_rate([s], k=4)
    assert n == 2 and rate == 0.5


def test_ece_is_zero_when_calibrated_and_large_when_overconfident():
    rng = np.random.default_rng(0)
    p = rng.uniform(size=200_000)
    assert expected_calibration_error(p, rng.uniform(size=p.size) < p) < 0.01
    assert abs(expected_calibration_error(np.full(1000, 0.9), np.zeros(1000)) - 0.9) < 1e-9


def test_mean_recall_min_support_drops_rare_predicates():
    assert mean_recall_min_support([100.0, 50.0, 0.0], [1, 20, 30], min_support=10) == 25.0
    assert mean_recall_min_support([100.0], [1], min_support=10) == 0.0
