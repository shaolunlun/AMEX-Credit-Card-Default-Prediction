"""Phase 2: per-customer features in DuckDB SQL, plus the customer-level split.

    uv run python -m amex.features --sample-pct 10      # dev run on 10% of customers
    uv run python -m amex.features                      # full data
    uv run python -m amex.features --as-of 2017-12-31 --split test   # earlier month, test customers (Phase 4)
    uv run python -m amex.features --source kaggle_test --as-of 2019-10-31 --sample-pct 10   # drift (Phase 5)

Each block in sql/features/ is written straight from DuckDB to parquet, then the blocks are
joined on customer_ID into one file: data/features/features_asof_<date>[_sample<pct>].parquet.
The ~1,050-column table never passes through pandas, so peak memory stays near DuckDB's cap.
"""

from __future__ import annotations

import argparse
import re
import shutil
import time
from pathlib import Path

import duckdb
import pandas as pd

from amex.config import load_config, path
from amex.db import connect, fetch_one, read_sql, register_sources
from amex.schema import CATEGORICAL, sql_list

# Output name -> SQL file. Order matters only for the log.
BLOCKS = {
    "counts": "04_statement_counts.sql",
    "last_diff": "02_numeric_last_and_diff.sql",
    "numeric_agg": "01_numeric_aggregates.sql",
    "categorical": "03_categorical.sql",
}


def feature_columns(con: duckdb.DuckDBPyConnection) -> tuple[list[str], list[str]]:
    """Numeric and categorical source columns, after dropping the near-empty ones."""
    cols = [r[0] for r in con.execute("SELECT column_name FROM (DESCRIBE statements_clean)").fetchall()]
    feats = [c for c in cols if re.fullmatch(r"[DSPBR]_\d+", c) and c != "S_2"]
    drop = set(load_config()["features"]["drop_near_empty"])
    categorical = [c for c in feats if c in CATEGORICAL]
    numeric = [c for c in feats if c not in CATEGORICAL and c not in drop]
    return numeric, categorical


def block_sql(file: str, numeric: list[str], categorical: list[str]) -> str:
    return read_sql(f"features/{file}", numeric=sql_list(numeric), categorical=sql_list(categorical))


def set_feature_source(con: duckdb.DuckDBPyConnection, as_of: str, sample_pct: int,
                       only_split: str | None = None) -> None:
    customer_filter = "TRUE"
    if only_split:
        if only_split not in ("train", "valid", "test"):
            raise ValueError(f"unknown split {only_split!r}")
        splits = (path("features_dir") / "splits.parquet").as_posix()
        customer_filter = (f"customer_ID IN (SELECT customer_ID FROM read_parquet('{splits}') "
                           f"WHERE split = '{only_split}')")
    con.execute(read_sql("features/00_feature_source.sql", as_of=as_of, sample_pct=str(int(sample_pct)),
                         customer_filter=customer_filter))


def split_sql() -> str:
    cfg = load_config()
    s = cfg["split"]
    if abs(s["train"] + s["valid"] + s["test"] - 1) > 1e-9:
        raise ValueError("split fractions in config.yaml must sum to 1")
    return read_sql("features/05_split.sql", seed=str(cfg["seed"]),
                    train_frac=str(s["train"]), valid_frac=str(s["valid"]))


def copy_to_parquet(con: duckdb.DuckDBPyConnection, sql: str, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    query = sql.strip().rstrip(";")
    con.execute(f"COPY ({query}) TO '{out.as_posix()}' (FORMAT parquet, COMPRESSION zstd)")


def output_path(as_of: str, sample_pct: int, only_split: str | None = None) -> Path:
    suffix = ("" if sample_pct >= 100 else f"_sample{sample_pct}") + (f"_{only_split}" if only_split else "")
    return path("features_dir") / f"features_asof_{as_of}{suffix}.parquet"


def build_split(con: duckdb.DuckDBPyConnection) -> Path:
    """Customer-level split of all labelled customers (independent of as-of date and sample)."""
    out = path("features_dir") / "splits.parquet"
    copy_to_parquet(con, split_sql(), out)
    summary = con.sql(f"""
        SELECT split, COUNT(*) AS customers, SUM(target) AS defaulters, AVG(target) AS default_rate
        FROM read_parquet('{out.as_posix()}') GROUP BY split
        ORDER BY CASE split WHEN 'train' THEN 1 WHEN 'valid' THEN 2 ELSE 3 END
    """).df()
    summary.to_csv(path("reports_dir") / "split_summary.csv", index=False, float_format="%.6g")
    print(summary.to_string(index=False))
    return out


def _rss_gb() -> str:
    try:
        import psutil

        return f"{psutil.Process().memory_info().rss / 1e9:.2f} GB"
    except ImportError:  # psutil is optional, used only for this log line
        return "n/a"


def kaggle_test_groups(con: duckdb.DuckDBPyConnection, out: Path) -> Path:
    """Stand-in for the split table when the source is Kaggle's unlabelled test.parquet:
    split = 'kaggle_test_<month of last statement>' (two groups: 2019-04 and 2019-10), no target."""
    copy_to_parquet(con, """
        SELECT customer_ID, 'kaggle_test_' || strftime(MAX(S_2), '%Y-%m') AS split, NULL::TINYINT AS target
        FROM feature_source GROUP BY customer_ID""", out)
    return out


def build_features(as_of: str, sample_pct: int, only_split: str | None = None, source: str = "train") -> Path:
    """source='kaggle_test' builds the same features from test.parquet (Phase 5 drift),
    in a throwaway in-memory database so the project's views are untouched."""
    t0 = time.time()
    kaggle = source == "kaggle_test"
    if kaggle and only_split:
        raise ValueError("--split applies to the labelled train source only")
    con = connect(in_memory=kaggle)
    register_sources(con, source)
    if not kaggle:
        splits = build_split(con)
    set_feature_source(con, as_of, sample_pct, only_split)
    numeric, categorical = feature_columns(con)
    print(f"Source columns: {len(numeric)} numeric, {len(categorical)} categorical "
          f"(source {source}, as of {as_of}, {sample_pct}% of customers"
          f"{', ' + only_split + ' split only' if only_split else ''})")

    out = output_path(as_of, sample_pct, "kaggle_test" if kaggle else only_split)
    parts_dir = out.parent / f"_parts_{out.stem}"
    if kaggle:
        splits = kaggle_test_groups(con, parts_dir / "groups.parquet")
    parts = {}
    for key, file in BLOCKS.items():
        t = time.time()
        parts[key] = parts_dir / f"{key}.parquet"
        copy_to_parquet(con, block_sql(file, numeric, categorical), parts[key])
        print(f"  {file}: {time.time() - t:.1f}s, process memory {_rss_gb()}")

    t = time.time()
    assemble = read_sql("features/06_assemble.sql", splits=splits.as_posix(),
                        **{k: p.as_posix() for k, p in parts.items()})
    copy_to_parquet(con, assemble, out)
    print(f"  06_assemble.sql: {time.time() - t:.1f}s")

    # Sanity checks: one row per customer, and every customer with statements is present.
    rows, distinct = fetch_one(con, f"SELECT COUNT(*), COUNT(DISTINCT customer_ID) FROM read_parquet('{out.as_posix()}')")
    (expected,) = fetch_one(con, "SELECT COUNT(DISTINCT customer_ID) FROM feature_source")
    n_cols = len(con.execute(f"DESCRIBE SELECT * FROM read_parquet('{out.as_posix()}')").fetchall())
    con.close()
    shutil.rmtree(parts_dir)
    if not rows == distinct == expected:
        raise RuntimeError(f"row check failed: rows={rows}, distinct={distinct}, expected={expected}")
    print(f"Wrote {out.relative_to(path('features_dir').parent.parent)}: {rows:,} customers x {n_cols} columns, "
          f"{out.stat().st_size / 1e6:.0f} MB, {time.time() - t0:.0f}s total")
    return out


def main() -> None:
    cfg = load_config()["features"]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--as-of", default=cfg["as_of"], help="use statements up to this date (YYYY-MM-DD)")
    parser.add_argument("--sample-pct", type=int, default=100, help="percent of customers to keep (dev runs)")
    parser.add_argument("--split", choices=["train", "valid", "test"], default=None,
                        help="build features only for this split's customers (Phase 4 rescoring)")
    parser.add_argument("--source", choices=["train", "kaggle_test"], default="train",
                        help="kaggle_test = Kaggle's unlabelled later months, for drift (Phase 5)")
    opts = parser.parse_args()
    pd.Timestamp(opts.as_of)  # fail fast on a malformed date
    build_features(opts.as_of, opts.sample_pct, opts.split, opts.source)


if __name__ == "__main__":
    main()
