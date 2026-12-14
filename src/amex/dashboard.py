"""Data for the Streamlit dashboard (app/streamlit_app.py), kept free of Streamlit so it can
be tested on its own. The app trains nothing and builds no features: it reads files the
pipeline has already written, and says which command to run if one is missing.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from amex.config import ROOT, load_config, path
from amex.schema import group_of
from amex.threshold import bayes_threshold, cost_curve, to_population_prob

PRED_DIR = ROOT / "data" / "predictions"
SHAP_FILE = ROOT / "data" / "explain" / "top_customers_shap.parquet"

# file -> command that writes it
REQUIRED = {
    PRED_DIR / "test_lgbm.parquet": "uv run python -m amex.evaluate --split test",
    PRED_DIR / "valid_lgbm_none.parquet": "uv run python -m amex.train --model lgbm",
    SHAP_FILE: "uv run python -m amex.explain",
    path("reports_dir") / "threshold.json": "uv run python -m amex.threshold",
    path("reports_dir") / "test_results.csv": "uv run python -m amex.evaluate --split test",
    path("reports_dir") / "drift_statement_months.csv": "uv run python -m amex.drift",
    path("reports_dir") / "drift_customers.csv": "uv run python -m amex.drift",
    path("reports_dir") / "drift_all_inputs.csv": "uv run python -m amex.drift",
    path("reports_dir") / "drift_checks.json": "uv run python -m amex.drift",
}


def missing_files() -> list[tuple[str, str]]:
    return [(p.relative_to(ROOT).as_posix(), cmd) for p, cmd in REQUIRED.items() if not p.exists()]


def default_costs() -> tuple[float, float]:
    c = load_config()["costs"]
    return float(c["approve_defaulter"]), float(c["reject_good"])


def chosen_threshold() -> float:
    return float(json.loads((path("reports_dir") / "threshold.json").read_text())["threshold"])


@dataclass
class Headline:
    amex: float
    amex_ci: tuple[float, float]
    roc_auc: float
    baseline_amex: float
    threshold: float
    recall: float
    precision: float
    cost: float
    cost_approve_all: float


def headline() -> Headline:
    t = pd.read_csv(path("reports_dir") / "test_results.csv", index_col=0)
    s = json.loads((path("reports_dir") / "test_summary.json").read_text())
    g = t.loc["lgbm"]
    return Headline(amex=g.amex, amex_ci=(g.amex_ci_low, g.amex_ci_high), roc_auc=g.roc_auc,
                    baseline_amex=t.loc["logreg", "amex"], threshold=g.threshold, recall=g.recall,
                    precision=g.precision, cost=g.cost_per_1000,
                    cost_approve_all=s["cost_per_1000_approve_everyone"])


# --------------------------------------------------------------------------- customers


def customers() -> pd.DataFrame:
    """One row per explained customer."""
    d = pd.read_parquet(SHAP_FILE)
    c = d.drop_duplicates("customer_ID")[["group", "risk_rank", "customer_ID", "p_default_real", "score", "target"]]
    return c.sort_values("risk_rank", ignore_index=True)


def drivers(customer_id: str) -> tuple[pd.DataFrame, dict[str, float]]:
    """Top SHAP drivers of one customer, and the parts that add up to the model's log-odds."""
    d = pd.read_parquet(SHAP_FILE)
    d = d[d.customer_ID == customer_id].sort_values("driver_rank").reset_index(drop=True)
    if d.empty:
        raise KeyError(customer_id)
    src = d.feature.str.replace(r"_(last|mean|std|min|max|diff|nunique)$", "", regex=True)
    d["group_name"] = [group_of(f) if f[:1] in "DSPBR" and f[1:2] == "_" else "Statement history" for f in src]
    d["direction"] = np.where(d.shap > 0, "towards default", "away from default")
    r = d.iloc[0]
    parts = {"base_value": float(r.base_value), "top_drivers": float(d.shap.sum()),
             "other_features": float(r.other_features_shap)}
    parts["log_odds"] = parts["base_value"] + parts["top_drivers"] + parts["other_features"]
    parts["p_sample"] = float(1 / (1 + np.exp(-parts["log_odds"])))
    parts["p_default_real"] = float(to_population_prob(parts["p_sample"]))
    return d, parts


# --------------------------------------------------------------------------- threshold


def predictions(split: str) -> tuple[np.ndarray, np.ndarray]:
    """Target and real-world default probability of the chosen LightGBM ('test' or 'valid')."""
    f = PRED_DIR / ("test_lgbm.parquet" if split == "test" else "valid_lgbm_none.parquet")
    d = pd.read_parquet(f)
    return d.target.to_numpy(), to_population_prob(d.score.to_numpy())


def threshold_table(y: np.ndarray, p_real: np.ndarray, c_fn: float, c_fp: float) -> pd.DataFrame:
    return cost_curve(y, p_real, c_fn, c_fp)


def at(curve: pd.DataFrame, t: float) -> pd.Series:
    """The row for 'flag everyone with probability >= t'."""
    return curve[curve.threshold >= t].iloc[-1]


def threshold_options(t_chosen: float) -> list[float]:
    """Slider steps, log-spaced from 0.005 to 0.6 (most of the useful range is 0.01-0.2, where
    a linear slider is too coarse), plus the chosen threshold itself, all to 3 significant figures."""
    return sorted({float(f"{v:.3g}") for v in np.geomspace(0.005, 0.6, 160)} | {float(f"{t_chosen:.3g}")})


def threshold_summary(curve: pd.DataFrame, t: float, c_fn: float, c_fp: float) -> dict[str, float]:
    row = at(curve, t)
    best = curve.loc[curve.cost_per_1000.idxmin()]
    return {"threshold": t, "flag_rate": row.flag_rate, "recall": row.recall, "precision": row.precision,
            "precision_sample": row.precision_sample, "cost": row.cost_per_1000,
            "best_threshold": float(best.threshold), "best_cost": float(best.cost_per_1000),
            "bayes_threshold": bayes_threshold(c_fn, c_fp), "cost_approve_all": float(curve.cost_per_1000.iloc[0])}


def curve_for_chart(curve: pd.DataFrame, n: int = 400) -> pd.DataFrame:
    """Thin the ~68k-row curve to n points spread evenly on a log threshold scale, for charts."""
    c = curve[np.isfinite(curve.threshold) & (curve.threshold >= 0.002)].copy()  # the charts' axis starts at 0.002
    grid = np.geomspace(c.threshold.min(), c.threshold.max(), n)
    idx = np.unique(np.clip(np.searchsorted(-c.threshold.to_numpy(), -grid), 0, len(c) - 1))
    return c.iloc[idx]


# --------------------------------------------------------------------------- drift


def drift_tables() -> dict[str, pd.DataFrame | dict]:
    r = path("reports_dir")
    return {"months": pd.read_csv(r / "drift_statement_months.csv"),
            "customers": pd.read_csv(r / "drift_customers.csv"),
            "inputs": pd.read_csv(r / "drift_all_inputs.csv"),
            "checks": json.loads((r / "drift_checks.json").read_text())}


def files_present() -> bool:
    return not missing_files()


def report_link(name: str) -> Path:
    return path("reports_dir") / name
