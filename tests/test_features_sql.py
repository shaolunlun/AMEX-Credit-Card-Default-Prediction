"""Run the real sql/features/*.sql files on a tiny hand-made table and check every value.

Toy statements (values chosen so each expected number can be worked out by hand):

    customer  S_2         P_2   D_39   D_63 (categorical)
    a         2018-01-05  1.0   10     3
    a         2018-02-05  2.0   NULL   3
    a         2018-03-05  4.0   30     5
    b         2018-03-09  7.0   5      1        <- single statement
    c         2017-11-10  0.5   NULL   NULL     <- gap: no Dec-Feb statements
    c         2018-03-10  0.1   NULL   2
"""

from __future__ import annotations

import math

import duckdb
import pandas as pd
import pytest

from amex.config import path
from amex.features import block_sql, set_feature_source, split_sql

NUMERIC, CATEGORICAL = ["P_2", "D_39"], ["D_63"]


@pytest.fixture
def con() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute("""
        CREATE VIEW statements_clean AS SELECT * FROM (VALUES
            ('a', DATE '2018-01-05', 1.0, 10,   3),
            ('a', DATE '2018-02-05', 2.0, NULL, 3),
            ('a', DATE '2018-03-05', 4.0, 30,   5),
            ('b', DATE '2018-03-09', 7.0, 5,    1),
            ('c', DATE '2017-11-10', 0.5, NULL, NULL),
            ('c', DATE '2018-03-10', 0.1, NULL, 2)
        ) v(customer_ID, S_2, P_2, D_39, D_63)
    """)
    set_feature_source(con, "2018-03-31", 100)
    return con


def run(con: duckdb.DuckDBPyConnection, file: str) -> pd.DataFrame:
    return con.sql(block_sql(file, NUMERIC, CATEGORICAL)).df().set_index("customer_ID").sort_index()


def is_null(x) -> bool:
    return bool(pd.isna(x))  # covers None, pd.NA and NaN of any float width


def test_numeric_aggregates(con):
    df = run(con, "01_numeric_aggregates.sql")
    assert df.loc["a", "P_2_mean"] == pytest.approx(7 / 3)
    assert df.loc["a", "P_2_std"] == pytest.approx(math.sqrt(7 / 3), rel=1e-6)  # sample std of 1, 2, 4
    assert (df.loc["a", "P_2_min"], df.loc["a", "P_2_max"]) == (1.0, 4.0)
    # The NULL in February is skipped, not counted as a value.
    assert df.loc["a", "D_39_mean"] == pytest.approx(20.0)
    assert df.loc["a", "D_39_std"] == pytest.approx(math.sqrt(200), rel=1e-6)
    assert is_null(df.loc["b", "P_2_std"])  # one value has no spread
    assert is_null(df.loc["c", "D_39_mean"])  # all missing stays missing


def test_last_and_diff(con):
    df = run(con, "02_numeric_last_and_diff.sql")
    assert df.loc["a", "P_2_last"] == 4.0
    assert df.loc["a", "P_2_diff"] == pytest.approx(2.0)  # 4.0 - 2.0
    assert df.loc["a", "D_39_last"] == 30
    assert is_null(df.loc["a", "D_39_diff"])  # previous statement's value is missing
    assert is_null(df.loc["b", "P_2_diff"])  # only one statement
    assert df.loc["c", "P_2_diff"] == pytest.approx(-0.4, abs=1e-6)  # previous = Nov, across the gap
    assert is_null(df.loc["c", "D_39_last"])


def test_categorical(con):
    df = run(con, "03_categorical.sql")
    assert df.loc["a", "D_63_last"] == 5
    assert df.loc["a", "D_63_nunique"] == 2
    assert df.loc["c", "D_63_last"] == 2
    assert df.loc["c", "D_63_nunique"] == 1  # NULL is not a category
    assert set(df.columns) == {"D_63_last", "D_63_nunique"}


def test_statement_counts_and_gaps(con):
    df = run(con, "04_statement_counts.sql")
    assert df.loc["a"].tolist() == [3, 3]
    assert df.loc["b"].tolist() == [1, 1]
    assert df.loc["c"].tolist() == [2, 5]  # Nov..Mar spans 5 months: a gap


def test_as_of_filter_hides_later_statements(con):
    set_feature_source(con, "2018-02-28", 100)
    df = run(con, "02_numeric_last_and_diff.sql")
    assert "b" not in df.index  # b's only statement is in March
    assert df.loc["a", "P_2_last"] == 2.0
    assert df.loc["a", "P_2_diff"] == pytest.approx(1.0)
    assert df.loc["c", "P_2_last"] == 0.5


def test_split_is_stratified_disjoint_and_deterministic():
    con = duckdb.connect()
    con.execute("""
        CREATE VIEW labels AS
        SELECT 'cust' || i AS customer_ID, (i % 10 < 3)::TINYINT AS target  -- 30% positives
        FROM range(10000) t(i)
    """)
    first = con.sql(split_sql()).df()
    second = con.sql(split_sql()).df()
    assert first.customer_ID.is_unique and len(first) == 10000  # each customer in exactly one split
    pd.testing.assert_frame_equal(first.sort_values("customer_ID").reset_index(drop=True),
                                  second.sort_values("customer_ID").reset_index(drop=True))
    shares = first.split.value_counts(normalize=True)
    assert shares["train"] == pytest.approx(0.70, abs=0.001)
    rates = first.groupby("split").target.mean()
    assert rates.max() - rates.min() < 0.001  # same default rate in every split


@pytest.mark.skipif(not (path("features_dir") / "splits.parquet").exists(), reason="run amex.features first")
def test_real_split_has_no_customer_in_two_splits():
    df = pd.read_parquet(path("features_dir") / "splits.parquet")
    assert df.customer_ID.is_unique
    assert set(df.split) == {"train", "valid", "test"}
