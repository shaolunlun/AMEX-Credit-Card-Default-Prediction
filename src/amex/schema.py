"""Facts about the dataset's columns, shared by Python code and SQL templates."""

from __future__ import annotations

GROUPS = {"D": "Delinquency", "S": "Spend", "P": "Payment", "B": "Balance", "R": "Risk"}

# Declared categorical by the competition's data description. Stored as integer codes:
# their order means nothing, so means, stds and rank-based AUCs are not meaningful.
CATEGORICAL = ["B_30", "B_38", "D_114", "D_116", "D_117", "D_120", "D_126", "D_63", "D_64", "D_66", "D_68"]

ID_COLS = ("customer_ID", "S_2")


def group_of(feature: str) -> str:
    return GROUPS[feature[0]]


def sql_list(names: list[str]) -> str:
    """Render names as a DuckDB list literal, e.g. ['B_30', 'B_38'], for SQL templates."""
    return "[" + ", ".join(f"'{n}'" for n in names) + "]"
