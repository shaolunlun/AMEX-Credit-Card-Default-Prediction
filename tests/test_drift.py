"""Tests for PSI (src/amex/drift.py) and the SQL binning used for statement months.

Hand-checked example: reference shares (0.5, 0.5), comparison shares (0.7, 0.3).
    PSI = (0.7 - 0.5) ln(0.7/0.5) + (0.3 - 0.5) ln(0.3/0.5)
        = 0.2 x 0.336472 + 0.2 x 0.510826 = 0.169460
"""

import duckdb
import numpy as np
import pytest

from amex.db import read_sql
from amex.drift import band, bin_index, bin_shares, psi, psi_from_shares, quantile_edges


def test_hand_checked_psi():
    assert psi_from_shares([0.5, 0.5], [0.7, 0.3]) == pytest.approx(0.169460, abs=1e-6)


def test_psi_is_zero_for_identical_and_symmetric():
    e, a = np.array([0.2, 0.3, 0.5]), np.array([0.25, 0.25, 0.5])
    assert psi_from_shares(e, e) == 0
    assert psi_from_shares(e, a) == pytest.approx(psi_from_shares(a, e))


def test_empty_bin_is_floored_not_infinite():
    v = psi_from_shares([0.5, 0.5, 0.0], [0.5, 0.4, 0.1])
    assert np.isfinite(v) and v > 0


def test_bin_index_matches_documented_rule():
    edges = np.array([1.0, 2.0, 3.0])
    assert bin_index([0.5, 1.0, 2.5, 3.0, np.nan], edges).tolist() == [0, 1, 2, 3, -1]
    shares = bin_shares([0.5, 1.0, 2.5, 3.0, np.nan], edges)
    assert shares.tolist() == [0.2, 0.2, 0.2, 0.2, 0.2]  # missing bin first


def test_reference_deciles_give_ten_equal_bins():
    rng = np.random.default_rng(0)
    x = rng.normal(size=100_000)
    s = bin_shares(x, quantile_edges(x))
    assert s[0] == 0 and np.allclose(s[1:], 0.1, atol=0.001)


def test_psi_grows_with_the_size_of_a_shift_and_flags_missingness():
    rng = np.random.default_rng(1)
    ref = rng.normal(size=50_000)
    same = psi(ref, rng.normal(size=50_000))
    small = psi(ref, rng.normal(0.2, 1, size=50_000))
    large = psi(ref, rng.normal(0.8, 1, size=50_000))
    assert same < 0.01 < small < 0.1 < large
    assert band(same) == "stable" and band(large) == "significant"
    gone = rng.normal(size=50_000)
    gone[:10_000] = np.nan  # same values, but 20% now missing
    assert psi(ref, gone) > 0.25


def test_sql_binning_matches_numpy():
    """02_statement_month_bins.sql must put every value in the same bin as bin_index()."""
    rng = np.random.default_rng(2)
    vals = np.round(rng.normal(size=500), 1)
    vals[::25] = np.nan
    edges = np.unique(np.round(np.quantile(vals[~np.isnan(vals)], np.arange(1, 10) / 10), 1))
    con = duckdb.connect()
    con.execute("CREATE TABLE statements_clean (S_2 DATE, X DOUBLE)")
    con.executemany("INSERT INTO statements_clean VALUES (DATE '2018-03-05', ?)",
                    [[None if np.isnan(v) else float(v)] for v in vals])
    sql = read_sql("drift/02_statement_month_bins.sql", feature="X",
                   edges="[" + ", ".join(repr(float(e)) for e in edges) + "]")
    got = dict(con.execute(f"SELECT bin, n FROM ({sql.rstrip().rstrip(';')})").fetchall())
    want = dict(zip(*np.unique(bin_index(vals, edges), return_counts=True), strict=True))
    assert got == {int(k): int(v) for k, v in want.items()}
