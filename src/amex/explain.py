"""Phase 4: SHAP explanations for the chosen LightGBM model, on the test split.

    uv run python -m amex.explain

SHAP splits each prediction into one contribution per feature, so that
    base value + sum of contributions = the model's raw score (log-odds of default).
A positive contribution pushes the customer towards "default".

The values come from LightGBM's built-in TreeSHAP (`predict(..., pred_contrib=True)`): the
same exact algorithm as `shap.TreeExplainer`, without a copy of the data. The script checks
that the two agree on a few customers before using them.

Log-odds make the prior correction of Phase 4 simple: moving from the sample to the real-world
default rate subtracts ln(20) from the base value only, so every driver stays the same.

Outputs:
  reports/shap_global.csv                       mean |SHAP| per feature (5,000 test customers)
  reports/figures/model_05_shap_global.png      top features + how P_2_last drives risk
  reports/figures/model_06_shap_top_customers.png   drivers for the 3 highest-risk customers
  data/explain/top_customers_shap.parquet       top drivers of the 1,000 highest-risk test customers
                                                and the 500 closest to the decision threshold
                                                (used by the dashboard; gitignored)
"""

from __future__ import annotations

import json
import re

import lightgbm as lgb
import numpy as np
import pandas as pd

from amex.config import ROOT, load_config, path
from amex.dataset import load_split
from amex.threshold import to_population_prob

GLOBAL_SAMPLE = 5_000    # customers for global importance (std error of a mean |SHAP| is small by then)
TOP_CUSTOMERS = 1_000    # highest-risk test customers explained one by one
NEAR_THRESHOLD = 500     # plus the customers whose real-world probability is closest to the threshold
DRIVERS_PER_CUSTOMER = 10


def shap_values(booster: lgb.Booster, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(contributions of shape (n, features), base value per row), in log-odds."""
    contrib = booster.predict(X, pred_contrib=True)
    return contrib[:, :-1], contrib[:, -1]


def check_against_shap_library(booster: lgb.Booster, X: np.ndarray) -> float:
    import shap

    ours, _ = shap_values(booster, X)
    theirs = shap.TreeExplainer(booster).shap_values(X)
    theirs = theirs[1] if isinstance(theirs, list) else theirs
    return float(np.abs(ours - theirs).max())


def source_feature(col: str) -> str:
    return re.sub(r"_(last|mean|std|min|max|diff|nunique)$", "", col)


def main() -> None:
    seed = load_config()["seed"]
    booster = lgb.Booster(model_file=str(ROOT / "models" / "lgbm.txt"))
    cols = booster.feature_name()
    te = load_split("test", columns=cols)
    score = booster.predict(te.X)

    # 1. Sanity checks: SHAP adds up to the raw score, and matches the shap library.
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(te.y), GLOBAL_SAMPLE, replace=False)
    sv, base = shap_values(booster, te.X[idx])
    raw = booster.predict(te.X[idx], raw_score=True)
    additivity = float(np.abs(sv.sum(1) + base - raw).max())
    lib_diff = check_against_shap_library(booster, te.X[idx[:200]])
    print(f"additivity error {additivity:.2e}; max difference vs shap.TreeExplainer {lib_diff:.2e}")
    if additivity > 1e-6 or lib_diff > 1e-4:
        raise RuntimeError("SHAP checks failed")

    # 2. Global importance on a random sample of test customers.
    g = pd.DataFrame({"feature": cols, "mean_abs_shap": np.abs(sv).mean(0), "mean_shap": sv.mean(0)})
    g["source"] = g.feature.map(source_feature)
    g["aggregate"] = g.feature.str.extract(r"_(last|mean|std|min|max|diff|nunique)$")[0].fillna("count")
    g["share"] = g.mean_abs_shap / g.mean_abs_shap.sum()
    g = g.sort_values("mean_abs_shap", ascending=False, ignore_index=True)
    g.to_csv(path("reports_dir") / "shap_global.csv", index=False, float_format="%.6g")
    by_source = g.groupby("source").share.sum().sort_values(ascending=False)
    by_agg = g.groupby("aggregate").share.sum().sort_values(ascending=False)
    print("top 10 features:\n", g.head(10)[["feature", "mean_abs_shap", "share"]].round(4).to_string(index=False))
    print("by source feature (top 8):", by_source.head(8).round(3).to_dict())
    print("by aggregate:", by_agg.round(3).to_dict())

    # 3. Per-customer drivers: the highest-risk test customers, plus the customers closest to
    #    the decision threshold, where drivers pull both ways and the decision is uncertain.

    t = json.loads((path("reports_dir") / "threshold.json").read_text())["threshold"]
    order_all = np.argsort(-score, kind="stable")
    global_rank = np.empty(len(score), dtype=np.int64)
    global_rank[order_all] = np.arange(1, len(score) + 1)
    top = order_all[:TOP_CUSTOMERS]
    rest = order_all[TOP_CUSTOMERS:]
    near = rest[np.argsort(np.abs(to_population_prob(score[rest]) - t), kind="stable")[:NEAR_THRESHOLD]]
    chosen = np.r_[top, near]
    groups = ["highest risk"] * len(top) + ["near threshold"] * len(near)
    sv_c, base_c = shap_values(booster, te.X[chosen])
    rows = []
    for r, (i, grp) in enumerate(zip(chosen, groups, strict=True)):
        order = np.argsort(-np.abs(sv_c[r]))[:DRIVERS_PER_CUSTOMER]
        for k, j in enumerate(order):
            rows.append({"customer_ID": te.customer_ID[i], "group": grp, "risk_rank": int(global_rank[i]),
                         "score": score[i], "p_default_real": float(to_population_prob(score[i])),
                         "target": int(te.y[i]), "base_value": base_c[r], "driver_rank": k + 1, "feature": cols[j],
                         "value": float(te.X[i, j]), "shap": float(sv_c[r, j]),
                         "other_features_shap": float(sv_c[r].sum() - sv_c[r, order].sum())})
    drivers = pd.DataFrame(rows)
    out = ROOT / "data" / "explain"
    out.mkdir(parents=True, exist_ok=True)
    drivers.to_parquet(out / "top_customers_shap.parquet", index=False)
    by_group = drivers.drop_duplicates("customer_ID").groupby("group").target.agg(["size", "mean"])
    print("explained customers (count, share that defaulted):", by_group.round(3).to_dict("index"))

    # Dependence data for the top feature (value vs SHAP), for the figure.
    j = cols.index(g.feature.iloc[0])
    dep = pd.DataFrame({"value": te.X[idx, j], "shap": sv[:, j]})
    print("figures:", plot_global(g, dep, g.feature.iloc[0]),
          plot_customers(drivers[drivers.group == "highest risk"], n=3))


# --------------------------------------------------------------------------- figures


def plot_global(g: pd.DataFrame, dep: pd.DataFrame, top_feature: str) -> str:
    import matplotlib.pyplot as plt

    from amex.plotting import INK_2, SERIES, apply_style, caption, save

    apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.6), gridspec_kw={"width_ratios": [1.1, 1]})
    t = g.head(15).iloc[::-1]
    ax1.barh(t.feature, t.mean_abs_shap, color=SERIES[0], height=0.65)
    for yv, (v, sh) in enumerate(zip(t.mean_abs_shap, t.share, strict=True)):
        ax1.text(v, yv, f"  {sh:.1%}", va="center", fontsize=7.5, color=INK_2)
    ax1.set(title="Top 15 features by mean |SHAP|", xlabel="Mean |SHAP| (log-odds)")
    ax1.grid(axis="y", visible=False)
    ax1.set_xlim(0, t.mean_abs_shap.max() * 1.18)

    d = dep.dropna()
    ax2.scatter(d.value, d.shap, s=4, alpha=0.25, color=SERIES[0], linewidths=0)
    ax2.axhline(0, color="#c2c2c2", lw=1)
    miss = dep[dep.value.isna()]
    if len(miss):
        ax2.text(0.98, 0.95, f"missing for {len(miss)} customers: mean SHAP {miss.shap.mean():+.2f}",
                 transform=ax2.transAxes, ha="right", fontsize=7.5, color=INK_2)
    ax2.set(title=f"How {top_feature} drives risk", xlabel=f"{top_feature} value",
            ylabel="SHAP (log-odds; > 0 = riskier)")
    fig.tight_layout()
    caption(fig, f"SHAP from the chosen LightGBM on {len(dep):,} random test customers. Labels = share of total "
                 "mean |SHAP| across all 1,044 features.\nRight: one dot per customer.")
    return save(fig, "model_05_shap_global.png")


def plot_customers(drivers: pd.DataFrame, n: int = 3, k: int = 8) -> str:
    import matplotlib.pyplot as plt

    from amex.plotting import INK_2, SERIES, apply_style, caption, save

    apply_style()
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 3.9), sharex=True)
    for ax, (_, d) in zip(axes, list(drivers.groupby("risk_rank"))[:n], strict=True):
        d = d.sort_values("driver_rank").head(k).iloc[::-1]
        colors = [SERIES[1] if v > 0 else SERIES[0] for v in d.shap]
        labels = [f"{f} = {v:.3g}" if np.isfinite(v) else f"{f} = missing" for f, v in zip(d.feature, d.value, strict=True)]
        ax.barh(labels, d.shap, color=colors, height=0.65)
        ax.axvline(0, color="#c2c2c2", lw=1)
        ax.grid(axis="y", visible=False)
        r = d.iloc[0]
        ax.set_title(f"Risk rank {int(r.risk_rank)}: {r.customer_ID[:8]}...", fontsize=10)
        ax.text(0.0, -0.2, f"P(default), real-world mix: {r.p_default_real:.3f}; actual: "
                f"{'defaulted' if r.target else 'did not default'}", transform=ax.transAxes, fontsize=7.5, color=INK_2)
        ax.tick_params(axis="y", labelsize=7.5)
    axes[0].set_xlabel("SHAP (log-odds)")
    fig.tight_layout()
    caption(fig, f"Top {k} drivers of each of the 3 highest-scored test customers. Orange pushes towards default, "
                 "blue away from it; value = feature value for that customer.")
    return save(fig, "model_06_shap_top_customers.png")


if __name__ == "__main__":
    main()
