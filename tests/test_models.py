"""Tests for the Phase 3 helpers: evaluation weights, variant choice, baseline feature selection,
and the split loader."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from amex.dataset import Split
from amex.evaluate import choose_variant, population_weights
from amex.train import select_baseline_features


def test_population_pr_auc_equals_replicating_each_non_defaulter_20_times():
    rng = np.random.default_rng(0)
    y = rng.binomial(1, 0.3, 400)
    s = rng.normal(size=400) + y
    weighted = average_precision_score(y, s, sample_weight=population_weights(y))
    reps = np.where(y == 0, 20, 1)
    replicated = average_precision_score(np.repeat(y, reps), np.repeat(s, reps))
    assert weighted == pytest.approx(replicated)
    assert weighted < average_precision_score(y, s)  # fewer defaulters -> lower precision


def test_choose_variant_keeps_simplest_unless_clearly_better():
    rng = np.random.default_rng(1)
    base = 0.79 + rng.normal(0, 0.002, 200)
    noisy = pd.DataFrame({"lgbm_none": base, "lgbm_balanced": base + rng.normal(0.0005, 0.002, 200)})
    assert choose_variant(noisy)[0] == "lgbm_none"
    clear = pd.DataFrame({"lgbm_none": base, "lgbm_balanced": base + 0.01 + rng.normal(0, 0.001, 200)})
    assert choose_variant(clear)[0] == "lgbm_balanced"


def test_baseline_selection_skips_near_duplicate_features():
    rng = np.random.default_rng(2)
    n = 5000
    y = rng.binomial(1, 0.3, n).astype(np.int8)
    a = y + rng.normal(0, 0.5, n)                # strongest
    a_copy = a + rng.normal(0, 0.01, n)          # just as strong, but a near-duplicate of a
    b = y + rng.normal(0, 1.5, n)                # weaker, independent of a given y
    sparse = np.where(rng.uniform(size=n) < 0.9, np.nan, y)  # perfect but 90% missing
    X = np.column_stack([a, a_copy, b, sparse]).astype(np.float32)
    split = Split(X=X, y=y, customer_ID=np.arange(n).astype(str),
                  columns=["A_1_last", "A_2_last", "B_1_last", "C_1_last"])
    ranking = select_baseline_features(split, {"n_base_features": 2, "max_abs_corr": 0.8, "min_coverage": 0.5})
    chosen = ranking[ranking.chosen].feature.tolist()
    assert len(chosen) == 2 and "B_1" in chosen and "C_1" not in chosen
    assert len({"A_1", "A_2"} & set(chosen)) == 1


@pytest.mark.skipif(
    not __import__("amex.config", fromlist=["path"]).path("features_dir").joinpath(
        "features_asof_2018-03-31_sample10.parquet").exists(), reason="dev feature file not built")
def test_loader_returns_exactly_the_customers_of_each_split():
    from amex.dataset import load_split, splits_table

    splits = splits_table().set_index("customer_ID")
    seen = set()
    for name in ("train", "valid", "test"):
        part = load_split(name, columns=["P_2_last"], sample_pct=10)
        ids = set(part.customer_ID)
        assert not ids & seen
        seen |= ids
        assert (splits.loc[list(ids), "split"] == name).all()
        assert np.array_equal(splits.loc[part.customer_ID, "target"].to_numpy(), part.y)
