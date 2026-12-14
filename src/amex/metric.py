"""The American Express competition metric, M = 0.5 * (G + D).

G is the normalised Gini coefficient and D is the default rate captured in the top 4% of
predictions. Both are computed with every non-defaulter weighted 20: Amex kept only 5% of
non-defaulters, so a weight of 20 restores the real population mix.

  G  Sort customers by score, highest first. Walk down the list. The Lorentz curve is the
     share of all defaulters found so far; the random line is the share of all (weighted)
     customers seen so far. G sums the gap between the two, weighted, and divides it by
     the same sum for a perfect ranking, so a perfect model scores 1 and a random one ~0.
  D  Take the highest-scoring customers until they make up 4% of the total weight (about
     4% of the real population). D is the share of all defaulters that are in that group.

This follows the competition's reference implementation, with one change: ties in the
score are broken by a stable sort, so the result does not depend on numpy's sort order.
"""

from __future__ import annotations

import numpy as np

NEGATIVE_WEIGHT = 20  # each non-defaulter stands for 20 real customers
TOP_FRACTION = 0.04


def _as_arrays(y_true, y_score) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y_true).ravel()
    s = np.asarray(y_score, dtype=np.float64).ravel()
    if y.shape != s.shape:
        raise ValueError(f"y_true has {y.size} values but y_score has {s.size}")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("y_true must contain only 0 and 1")
    if y.min() == y.max():
        raise ValueError("y_true needs both defaulters and non-defaulters")
    if np.isnan(s).any():
        raise ValueError("y_score contains NaN")
    return y.astype(np.int8), s


def _weights(y: np.ndarray) -> np.ndarray:
    return np.where(y == 0, NEGATIVE_WEIGHT, 1).astype(np.float64)


def _order_desc(values: np.ndarray) -> np.ndarray:
    """Indices that sort values from highest to lowest; equal values keep input order."""
    return np.argsort(-values, kind="stable")


def top_four_capture(y_true, y_score) -> float:
    """D: share of all defaulters found in the top 4% of the weighted population."""
    y, s = _as_arrays(y_true, y_score)
    y = y[_order_desc(s)]
    w = _weights(y)
    cutoff = int(TOP_FRACTION * w.sum())  # int() truncates, as in the reference code
    in_top = np.cumsum(w) <= cutoff
    return float(y[in_top].sum() / y.sum())


def _weighted_gini(y_sorted: np.ndarray) -> float:
    w = _weights(y_sorted)
    random_line = np.cumsum(w) / w.sum()
    lorentz = np.cumsum(y_sorted * w) / (y_sorted * w).sum()
    return float(np.sum((lorentz - random_line) * w))


def normalized_gini(y_true, y_score) -> float:
    """G: weighted Gini of the model divided by the weighted Gini of a perfect ranking."""
    y, s = _as_arrays(y_true, y_score)
    model = _weighted_gini(y[_order_desc(s)])
    perfect = _weighted_gini(y[_order_desc(y.astype(np.float64))])
    return model / perfect


def amex_metric(y_true, y_score) -> float:
    """M = 0.5 * (normalised Gini + top-4% default capture). Higher is better; max 1."""
    return 0.5 * (normalized_gini(y_true, y_score) + top_four_capture(y_true, y_score))


def amex_components(y_true, y_score) -> dict[str, float]:
    g, d = normalized_gini(y_true, y_score), top_four_capture(y_true, y_score)
    return {"amex": 0.5 * (g + d), "gini": g, "top4": d}
