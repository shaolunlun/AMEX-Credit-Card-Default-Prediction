"""Load one split of the feature table as a float32 matrix, without holding it twice.

The Phase 2 feature file has ~1,044 feature columns. Reading it with pandas would make
float64 copies of the integer columns and briefly hold both an Arrow and a pandas copy.
Instead DuckDB streams the rows of one split in batches, and each batch is copied into a
float32 numpy array allocated once at the final size. Peak memory is about the size of
that array: ~1.3 GB for train (321k customers), ~0.3 GB for validation or test.
"""

from __future__ import annotations

from dataclasses import dataclass

import duckdb
import numpy as np
import pandas as pd

from amex.config import load_config, path
from amex.features import output_path

NON_FEATURES = ("split", "target", "customer_ID")


@dataclass
class Split:
    X: np.ndarray          # float32, shape (customers, features); NaN = missing
    y: np.ndarray          # int8, 1 = default
    customer_ID: np.ndarray
    columns: list[str]

    def frame(self, cols: list[str] | None = None) -> pd.DataFrame:
        cols = cols or self.columns
        idx = [self.columns.index(c) for c in cols]
        return pd.DataFrame(self.X[:, idx], columns=cols)


def features_file(as_of: str | None = None, sample_pct: int | None = None, only_split: str | None = None):
    cfg = load_config()["features"]
    f = output_path(as_of or cfg["as_of"], sample_pct or 100, only_split)
    if not f.exists():
        raise FileNotFoundError(f"{f} not found: run `uv run python -m amex.features` first")
    return f


def feature_names(file=None) -> list[str]:
    file = file or features_file()
    con = duckdb.connect()
    cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM '{file.as_posix()}'").fetchall()]
    return [c for c in cols if c not in NON_FEATURES]


def load_split(split: str, columns: list[str] | None = None, as_of: str | None = None,
               sample_pct: int | None = None, split_file: bool = False, batch_rows: int = 20_000) -> Split:
    """Rows of one split ('train', 'valid' or 'test'), in customer_ID order.

    split_file=True reads a file built for that split only (`amex.features --split test`).
    """
    if split not in ("train", "valid", "test"):
        raise ValueError(f"unknown split {split!r}")
    src = features_file(as_of, sample_pct, split if split_file else None)
    file = src.as_posix()
    columns = columns or feature_names(src)
    cfg = load_config()["duckdb"]
    con = duckdb.connect(config={"memory_limit": cfg["memory_limit"], "threads": cfg["threads"]})

    where = f"FROM '{file}' WHERE split = '{split}'"
    n = con.execute(f"SELECT COUNT(*) {where}").fetchall()[0][0]
    X = np.empty((n, len(columns)), dtype=np.float32)
    y = np.empty(n, dtype=np.int8)
    ids = np.empty(n, dtype=object)

    select = ", ".join(f'CAST("{c}" AS FLOAT)' for c in columns)
    # The file is written ORDER BY customer_ID and DuckDB keeps file order for a plain scan
    # (preserve_insertion_order), so no sort is needed; the order is checked below.
    reader = con.sql(f"SELECT customer_ID, target, {select} {where}").to_arrow_reader(batch_rows)
    i = 0
    for batch in reader:
        k = batch.num_rows
        ids[i:i + k] = batch.column(0).to_numpy(zero_copy_only=False)
        y[i:i + k] = batch.column(1).to_numpy(zero_copy_only=False)
        for j in range(len(columns)):
            X[i:i + k, j] = batch.column(j + 2).to_numpy(zero_copy_only=False)
        i += k
    con.close()
    if i != n:
        raise RuntimeError(f"expected {n} rows for {split}, read {i}")
    if not (ids[:-1] < ids[1:]).all():
        raise RuntimeError("rows are not in customer_ID order")
    return Split(X=X, y=y, customer_ID=ids, columns=list(columns))


def splits_table() -> pd.DataFrame:
    return pd.read_parquet(path("features_dir") / "splits.parquet")
