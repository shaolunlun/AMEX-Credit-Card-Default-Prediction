"""DuckDB connection and SQL-file helpers.

    uv run python -m amex.db     # (re)create the views over the raw files
"""

from __future__ import annotations

from pathlib import Path

import duckdb

from amex.config import ROOT, load_config, path

SQL_DIR = ROOT / "sql"


def connect(read_only: bool = False, in_memory: bool = False) -> duckdb.DuckDBPyConnection:
    """Open the project database with the memory limits from config.yaml.

    in_memory=True uses a throwaway database, so views over test.parquet (Phase 5) never
    replace the project's views over train.parquet.
    """
    cfg = load_config()["duckdb"]
    db_path = path("duckdb")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    temp_dir = ROOT / cfg["temp_dir"]
    temp_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(":memory:" if in_memory else str(db_path), read_only=read_only and not in_memory)
    con.execute(f"SET memory_limit = '{cfg['memory_limit']}'")
    con.execute(f"SET threads = {int(cfg['threads'])}")
    con.execute(f"SET temp_directory = '{temp_dir.as_posix()}'")
    con.execute("SET enable_progress_bar = false")  # keeps logs readable when output goes to a file
    return con


def read_sql(name: str, **params: str) -> str:
    """Read sql/<name>, filling {placeholders} with the given values.

    Only the named placeholders are replaced (not str.format), because SQL itself uses
    braces, e.g. DuckDB struct literals.
    """
    text = (SQL_DIR / name).read_text(encoding="utf-8")
    for key, value in params.items():
        text = text.replace("{" + key + "}", value)
    return text


def run_sql_file(con: duckdb.DuckDBPyConnection, name: str, **params: str) -> None:
    con.execute(read_sql(name, **params))


def register_sources(con: duckdb.DuckDBPyConnection, source: str = "train") -> None:
    """Views over the raw files. source='kaggle_test' reads test.parquet as `statements`."""
    if source not in ("train", "kaggle_test"):
        raise ValueError(f"unknown source {source!r}")
    stmts = "train_parquet" if source == "train" else "test_parquet"
    for key in (stmts, "labels_csv"):
        if not path(key).exists():
            raise FileNotFoundError(f"{path(key)} missing: run `uv run python -m amex.download` first.")
    run_sql_file(
        con,
        "00_register_sources.sql",
        statements_parquet=path(stmts).as_posix(),
        labels_csv=path("labels_csv").as_posix(),
    )
    run_sql_file(con, "01_statements_clean.sql")


def fetch_one(con: duckdb.DuckDBPyConnection, sql: str) -> tuple:
    """First row of a query. DuckDB 2.0 needs results read to the end, hence fetchall()."""
    return con.execute(sql).fetchall()[0]


def main() -> None:
    with connect() as con:
        register_sources(con)
        views = con.sql("SELECT view_name FROM duckdb_views() WHERE NOT internal ORDER BY 1").fetchall()
        print("Registered views:", ", ".join(v[0] for v in views))


if __name__ == "__main__":
    main()
