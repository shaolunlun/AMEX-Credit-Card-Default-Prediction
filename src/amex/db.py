"""DuckDB connection and SQL-file helpers.

    uv run python -m amex.db     # (re)create the views over the raw files
"""

from __future__ import annotations

from pathlib import Path

import duckdb

from amex.config import ROOT, load_config, path

SQL_DIR = ROOT / "sql"


def connect(read_only: bool = False) -> duckdb.DuckDBPyConnection:
    """Open the project database with the memory limits from config.yaml."""
    cfg = load_config()["duckdb"]
    db_path = path("duckdb")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    temp_dir = ROOT / cfg["temp_dir"]
    temp_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db_path), read_only=read_only)
    con.execute(f"SET memory_limit = '{cfg['memory_limit']}'")
    con.execute(f"SET threads = {int(cfg['threads'])}")
    con.execute(f"SET temp_directory = '{temp_dir.as_posix()}'")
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


def register_sources(con: duckdb.DuckDBPyConnection) -> None:
    for key in ("train_parquet", "labels_csv"):
        if not path(key).exists():
            raise FileNotFoundError(f"{path(key)} missing: run `uv run python -m amex.download` first.")
    run_sql_file(
        con,
        "00_register_sources.sql",
        train_parquet=path("train_parquet").as_posix(),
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
