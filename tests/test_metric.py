"""Tests for the Amex metric (src/amex/metric.py).

Hand-checked example: five customers, already in score order.

    score  0.9  0.8  0.7  0.2  0.1
    y        1    0    1    0    0
    weight   1   20    1   20   20     total weight 62

Top 4%: int(0.04 * 62) = 2. Cumulative weight is 1, 21, ... so only the first customer fits.
It is a defaulter, and there are 2 defaulters in total, so D = 1/2.

Gini, in 62nds. Random line = cumulative weight / 62 = 1, 21, 22, 42, 62.
Lorentz (share of the 2 defaulters found) = 1/2, 1/2, 1, 1, 1 = 31, 31, 62, 62, 62.
Sum of weight * (Lorentz - random):
    model:   1*(31-1) + 20*(31-21) + 1*(62-22) + 20*(62-42) + 20*0 = 30+200+40+400 = 670
A perfect ranking puts both defaulters first: cumulative weight 1, 2, 22, 42, 62,
Lorentz 31, 62, 62, 62, 62:
    perfect: 1*(31-1) + 1*(62-2) + 20*(62-22) + 20*(62-42) + 0  = 30+60+800+400 = 1290
G = 670 / 1290 = 67/129, and M = 0.5 * (67/129 + 1/2).
"""

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from amex.metric import amex_components, amex_metric, normalized_gini, top_four_capture

Y = [1, 0, 1, 0, 0]
SCORE = [0.9, 0.8, 0.7, 0.2, 0.1]


def test_hand_checked_example():
    assert top_four_capture(Y, SCORE) == pytest.approx(0.5)
    assert normalized_gini(Y, SCORE) == pytest.approx(67 / 129)
    assert amex_metric(Y, SCORE) == pytest.approx(0.5 * (67 / 129 + 0.5))


def test_input_order_does_not_matter():
    perm = [3, 0, 4, 2, 1]
    assert amex_metric(np.array(Y)[perm], np.array(SCORE)[perm]) == pytest.approx(amex_metric(Y, SCORE))


def test_perfect_ranking_scores_one():
    y = np.array([0] * 70 + [1] * 30)
    assert amex_metric(y, y + 0.01 * np.arange(100) / 100) == pytest.approx(1.0)


def test_reversed_ranking_has_negative_gini_and_no_capture():
    y = np.array([0] * 70 + [1] * 30)
    c = amex_components(y, -y.astype(float))
    # About -1, not exactly: the metric sums discrete steps, which is not symmetric on small
    # samples (-1.027 here).
    assert -1.05 < c["gini"] < -0.95
    assert c["top4"] == 0.0


def _naive_metric(y, s):
    """Row-by-row loop written straight from the definition, as an independent check."""
    rows = sorted(zip(s, y, strict=True), key=lambda r: -r[0])
    weight = [20 if t == 0 else 1 for _, t in rows]
    total_w, total_pos = sum(weight), sum(t for _, t in rows)

    cutoff, seen, captured = int(0.04 * total_w), 0, 0
    for (_, t), w in zip(rows, weight, strict=True):
        seen += w
        if seen > cutoff:
            break
        captured += t

    def gini(labels):
        w_all = [20 if t == 0 else 1 for t in labels]
        cum_w = cum_pos = 0.0
        out = 0.0
        for t, w in zip(labels, w_all, strict=True):
            cum_w += w
            cum_pos += t * w
            out += w * (cum_pos / total_pos - cum_w / total_w)
        return out

    g = gini([t for _, t in rows]) / gini(sorted(y, reverse=True))
    return 0.5 * (g + captured / total_pos)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_matches_naive_loop_on_random_data(seed):
    rng = np.random.default_rng(seed)
    y = rng.binomial(1, 0.26, size=3000)
    s = rng.normal(size=3000) + 1.2 * y  # continuous, so no ties
    assert amex_metric(y, s) == pytest.approx(_naive_metric(y.tolist(), s.tolist()), rel=1e-9)


def test_gini_approaches_weighted_auc_for_large_samples():
    """With many customers, G ~ 2 * AUC - 1 (AUC weighted the same way, which equals the
    unweighted AUC because every customer in a class gets the same weight)."""
    rng = np.random.default_rng(42)
    y = rng.binomial(1, 0.26, size=200_000)
    s = rng.normal(size=y.size) + y
    assert normalized_gini(y, s) == pytest.approx(2 * roc_auc_score(y, s) - 1, abs=0.005)


def test_only_ranking_matters():
    rng = np.random.default_rng(7)
    y = rng.binomial(1, 0.3, size=2000)
    s = rng.uniform(size=2000) + 0.5 * y
    assert amex_metric(y, s) == pytest.approx(amex_metric(y, np.log(s + 1) * 5))


@pytest.mark.parametrize("y, s", [([0, 1, 2], [0.1, 0.2, 0.3]), ([0, 0], [0.1, 0.2]),
                                  ([0, 1], [0.1, np.nan]), ([0, 1], [0.1])])
def test_rejects_bad_input(y, s):
    with pytest.raises(ValueError):
        amex_metric(y, s)
