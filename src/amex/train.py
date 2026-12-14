"""Phase 3: logistic regression baseline, then LightGBM, both scored on validation.

    uv run python -m amex.train --model logreg
    uv run python -m amex.train --model lgbm                # all imbalance variants in config
    uv run python -m amex.train --model lgbm --variant none
    uv run python -m amex.train --model all --sample-pct 10 # quick dev run on 10% of customers

Validation is used for every choice (regularisation strength alpha, number of boosting rounds,
imbalance handling); the test split is not read here. Outputs:
    models/<name>.joblib | .txt                  fitted models (gitignored)
    data/predictions/valid_<name>.parquet        customer_ID, target, score
    reports/training_log.csv                     one row per fitted model
    reports/logreg_features.csv                  the baseline's feature selection
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from amex.config import ROOT, load_config, path
from amex.dataset import Split, feature_names, features_file, load_split
from amex.metric import amex_metric
from amex.schema import CATEGORICAL

MODELS_DIR = ROOT / "models"
PRED_DIR = ROOT / "data" / "predictions"


def _rss() -> str:
    try:
        import psutil

        return f"{psutil.Process().memory_info().rss / 1e9:.2f} GB"
    except ImportError:
        return "n/a"


def save_predictions(name: str, split: Split, score: np.ndarray, sample_pct: int | None) -> None:
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    suffix = f"_sample{sample_pct}" if sample_pct else ""
    pd.DataFrame({"customer_ID": split.customer_ID, "target": split.y, "score": score.astype(np.float64)}
                 ).to_parquet(PRED_DIR / f"valid_{name}{suffix}.parquet", index=False)


def log_run(row: dict) -> None:
    """Add or replace this model's row in reports/training_log.csv (full-data runs only)."""
    if "_sample" in row["model"]:
        return
    out = path("reports_dir") / "training_log.csv"
    rows = [r for r in (pd.read_csv(out).to_dict("records") if out.exists() else [])
            if r["model"] != row["model"]]
    pd.DataFrame(rows + [row]).to_csv(out, index=False)


# --------------------------------------------------------------------------- baseline


def select_baseline_features(tr: Split, cfg: dict) -> pd.DataFrame:
    """Pick a small, not-too-correlated set of source features, using train only.

    Strength = |AUC - 0.5| of each feature's last value (direction does not matter for a
    linear model). Walk down that ranking and keep a feature unless it is missing for most
    customers or its Spearman correlation with an already-kept one exceeds max_abs_corr.
    """
    last_cols = [c for c in tr.columns if c.endswith("_last") and c[:-5] not in CATEGORICAL]
    rows = []
    for c in last_cols:
        x = tr.X[:, tr.columns.index(c)]
        ok = ~np.isnan(x)
        cov = ok.mean()
        auc = roc_auc_score(tr.y[ok], x[ok]) if cov > 0 and len(np.unique(tr.y[ok])) == 2 else 0.5
        rows.append({"feature": c[:-5], "coverage": cov, "auc_last": auc, "strength": abs(auc - 0.5)})
    ranking = pd.DataFrame(rows).sort_values("strength", ascending=False, ignore_index=True)

    candidates = ranking[ranking.coverage >= cfg["min_coverage"]].feature.head(60).tolist()
    ranks = tr.frame([f"{f}_last" for f in candidates]).rank()  # Spearman = Pearson on ranks
    corr = ranks.corr().abs()
    chosen: list[str] = []
    for f in candidates:
        if all(corr.loc[f"{f}_last", f"{g}_last"] <= cfg["max_abs_corr"] for g in chosen):
            chosen.append(f)
        if len(chosen) == cfg["n_base_features"]:
            break
    ranking["chosen"] = ranking.feature.isin(chosen)
    ranking["max_abs_corr_with_chosen"] = [
        max((corr.loc[f"{f}_last", f"{g}_last"] for g in chosen if g != f), default=np.nan)
        if f in candidates else np.nan for f in ranking.feature]
    return ranking


def train_logreg(sample_pct: int | None) -> None:
    cfg = load_config()["model"]["logreg"]
    seed = load_config()["seed"]
    t0 = time.time()
    # The baseline only needs a few dozen columns, so load just the *_last values to choose
    # features, then the chosen columns for train and validation.
    last_cols = [c for c in feature_names(features_file(sample_pct=sample_pct)) if c.endswith("_last")]
    tr = load_split("train", columns=last_cols, sample_pct=sample_pct)
    ranking = select_baseline_features(tr, cfg)
    chosen = ranking[ranking.chosen].feature.tolist()
    if not sample_pct:
        ranking.to_csv(path("reports_dir") / "logreg_features.csv", index=False, float_format="%.6g")
    print(f"[logreg] chosen features ({len(chosen)}): {', '.join(chosen)}")

    cols = ["n_statements"] + [f"{f}_{agg}" for f in chosen for agg in cfg["aggregates"]]
    tr = load_split("train", columns=cols, sample_pct=sample_pct)
    va = load_split("valid", columns=cols, sample_pct=sample_pct)

    results = []
    for alpha in cfg["alpha_grid"]:
        # Median imputation plus a 0/1 "was missing" column per feature (missingness itself
        # predicts default, Phase 1). Imputer and scaler are fitted on train only.
        pipe = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                             LogisticRegression(alpha=alpha, max_iter=2000, random_state=seed))
        pipe.fit(tr.frame(), tr.y)
        score = pipe.predict_proba(va.frame())[:, 1]
        m = amex_metric(va.y, score)
        results.append((m, alpha, pipe, score))
        print(f"[logreg] alpha={alpha:<5} valid Amex {m:.4f}  AUC {roc_auc_score(va.y, score):.4f}")
    m, alpha, pipe, score = max(results, key=lambda r: r[0])

    name = "logreg" + (f"_sample{sample_pct}" if sample_pct else "")
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump({"pipeline": pipe, "columns": cols}, MODELS_DIR / f"{name}.joblib")
    save_predictions("logreg", va, score, sample_pct)
    log_run({"model": name, "valid_amex": round(m, 5), "valid_auc": round(roc_auc_score(va.y, score), 5),
             "n_features": len(cols), "params": json.dumps({"alpha": alpha, "alpha_grid": cfg["alpha_grid"]}),
             "best_iteration": np.nan, "train_customers": len(tr.y), "seconds": round(time.time() - t0, 1)})
    print(f"[logreg] best alpha={alpha}: valid Amex {m:.4f} ({time.time() - t0:.0f}s)")


# --------------------------------------------------------------------------- LightGBM


def scale_pos_weight(variant: str, y: np.ndarray) -> float:
    if variant == "none":
        return 1.0
    if variant == "balanced":
        return float((y == 0).sum() / (y == 1).sum())
    if variant == "population":
        return 1 / 20
    raise ValueError(f"unknown imbalance variant {variant!r}")


def train_lgbm(variants: list[str], sample_pct: int | None) -> None:
    cfg = load_config()["model"]["lgbm"]
    seed = load_config()["seed"]
    t0 = time.time()
    tr = load_split("train", sample_pct=sample_pct)
    cols = tr.columns
    cat = [c for c in cols if c.endswith("_last") and c[:-5] in CATEGORICAL]
    y_tr = tr.y.copy()
    print(f"[lgbm] train {tr.X.shape}, {tr.X.nbytes / 1e9:.2f} GB loaded in {time.time() - t0:.0f}s, rss {_rss()}")

    # Bin the features once and reuse the binned dataset for every variant: only the
    # scale_pos_weight parameter changes between them. Then drop the float matrix.
    dtrain = lgb.Dataset(tr.X, label=tr.y, feature_name=cols, categorical_feature=cat,
                         params={"max_bin": cfg["params"]["max_bin"], "verbose": -1}, free_raw_data=True)
    dtrain.construct()
    del tr
    gc.collect()
    va = load_split("valid", sample_pct=sample_pct)
    # Same feature names and categorical list as train; keep its raw data (0.3 GB), because
    # lgb.train re-links it to the training set before boosting.
    dvalid = lgb.Dataset(va.X, label=va.y, feature_name=va.columns, categorical_feature=cat,
                         reference=dtrain, free_raw_data=False).construct()
    print(f"[lgbm] datasets binned in {time.time() - t0:.0f}s, rss {_rss()}")

    MODELS_DIR.mkdir(exist_ok=True)
    for variant in variants:
        t1 = time.time()
        params = {**cfg["params"], "seed": seed, "scale_pos_weight": scale_pos_weight(variant, y_tr)}
        booster = lgb.train(
            params, dtrain, num_boost_round=cfg["num_boost_round"], valid_sets=[dvalid], valid_names=["valid"],
            callbacks=[lgb.early_stopping(cfg["early_stopping_rounds"], verbose=False), lgb.log_evaluation(250)])
        score = booster.predict(va.X, num_iteration=booster.best_iteration)
        m = amex_metric(va.y, score)
        name = f"lgbm_{variant}" + (f"_sample{sample_pct}" if sample_pct else "")
        booster.save_model(str(MODELS_DIR / f"{name}.txt"), num_iteration=booster.best_iteration)
        save_predictions(f"lgbm_{variant}", va, score, sample_pct)
        if not sample_pct:
            imp = pd.DataFrame({"feature": cols, "gain": booster.feature_importance("gain"),
                                "splits": booster.feature_importance("split")})
            imp.sort_values("gain", ascending=False).to_csv(
                path("reports_dir") / f"importance_{name}.csv", index=False, float_format="%.6g")
        log_run({"model": name, "valid_amex": round(m, 5), "valid_auc": round(roc_auc_score(va.y, score), 5),
                 "n_features": len(cols), "params": json.dumps({k: params[k] for k in (
                     "learning_rate", "num_leaves", "feature_fraction", "scale_pos_weight")}),
                 "best_iteration": booster.best_iteration, "train_customers": len(y_tr),
                 "seconds": round(time.time() - t1, 1)})
        print(f"[lgbm:{variant}] best iteration {booster.best_iteration}, valid Amex {m:.4f}, "
              f"{time.time() - t1:.0f}s, rss {_rss()}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["logreg", "lgbm", "all"], default="all")
    ap.add_argument("--variant", action="append", help="imbalance variant(s); default: all in config")
    ap.add_argument("--sample-pct", type=int, default=None, help="use the dev sample feature file")
    a = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # progress shows up live when output goes to a file
    np.random.seed(load_config()["seed"])
    if a.model in ("logreg", "all"):
        train_logreg(a.sample_pct)
    if a.model in ("lgbm", "all"):
        train_lgbm(a.variant or load_config()["model"]["imbalance_variants"], a.sample_pct)


if __name__ == "__main__":
    main()
