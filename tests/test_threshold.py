"""Tests for the cost-based threshold (src/amex/threshold.py).

Hand-checked example, costs 10 (missed defaulter) : 1 (rejected good customer), each
non-defaulter standing for 20 real customers:

    p      0.9  0.8  0.3  0.1
    y        1    0    1    0      real weight 1 + 20 + 1 + 20 = 42

    flag              missed defaulters  good rejected (real)  cost   per 1,000 = cost / 42 * 1000
    nobody                   2                   0              20      476.19
    p >= 0.9                 1                   0              10      238.10   <- cheapest
    p >= 0.8                 1                  20              30      714.29
    p >= 0.3                 0                  20              20      476.19
    everyone                 0                  40              40      952.38
"""

import numpy as np
import pytest

from amex.threshold import at_threshold, bayes_threshold, best_threshold, cost_curve, to_population_prob

Y = [1, 0, 1, 0]
P = [0.9, 0.8, 0.3, 0.1]


def test_hand_checked_cost_curve():
    cv = cost_curve(Y, P, c_fn=10, c_fp=1)
    assert cv.cost_per_1000.round(2).tolist() == [476.19, 238.10, 714.29, 476.19, 952.38]
    assert cv.recall.tolist() == [0, 0.5, 0.5, 1, 1]
    assert cv.flag_rate.iloc[2] == pytest.approx(21 / 42)
    assert cv.precision.iloc[3] == pytest.approx(2 / 22)          # real-world precision
    assert cv.precision_sample.iloc[3] == pytest.approx(2 / 3)    # on the sample as it is
    b = best_threshold(Y, P, c_fn=10, c_fp=1)
    assert b.threshold == 0.9 and b.cost_per_1000 == pytest.approx(10 / 42 * 1000)


def test_tied_scores_get_the_same_decision():
    cv = cost_curve([1, 0, 1, 0], [0.5, 0.5, 0.5, 0.1], c_fn=10, c_fp=1)
    assert len(cv) == 3  # nobody, the three tied customers, everyone


def test_at_threshold_flags_scores_at_or_above_t():
    row = at_threshold(Y, P, 0.5, c_fn=10, c_fp=1)  # flags 0.9 and 0.8
    assert row["recall"] == 0.5 and row["cost_per_1000"] == pytest.approx(30 / 42 * 1000)


def test_prior_correction():
    assert to_population_prob(0.5) == pytest.approx(1 / 21)
    p = np.array([0.01, 0.2, 0.7, 0.99])
    q = to_population_prob(p)
    assert np.all(np.diff(q) > 0)                                       # ranking unchanged
    assert np.allclose((q / (1 - q)) * 20, p / (1 - p))                 # odds divided by 20


def test_bayes_threshold():
    assert bayes_threshold(10, 1) == pytest.approx(1 / 11)
    assert bayes_threshold(1, 1) == 0.5


def test_cheapest_threshold_matches_bayes_when_calibrated():
    """Simulate a sample in which non-defaulters were kept at 5%; a calibrated model's
    cheapest threshold on the real-world probability should sit near c_fp / (c_fp + c_fn)."""
    rng = np.random.default_rng(0)
    p_sample = rng.beta(0.6, 1.5, 400_000)      # true default probability on the sample
    y = rng.binomial(1, p_sample)
    b = best_threshold(y, to_population_prob(p_sample), c_fn=10, c_fp=1)
    assert b.threshold == pytest.approx(1 / 11, abs=0.01)
