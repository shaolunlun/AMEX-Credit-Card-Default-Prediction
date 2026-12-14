"""Phase 4: how well does the model do when it is given less recent history?

    uv run python -m amex.stability build   # test-customer features as of each month-end
    uv run python -m amex.stability score   # score them with the chosen model and report

Every customer's last statement is in March 2018, and the default label covers the 120 days
after it. So performance "by statement month" is measured by rescoring: rebuild the test
customers' features as of an earlier month-end (only statements up to that date), score them
with the unchanged model, and compare with the true label. As-of December 2017 means
"predict with the data we would have had 3 months before the last statement".

Two things change together as the as-of date moves back, and the report cannot separate them:
the features describe an older, shorter history, and the label lies further in the future.
Customers with no statement by an as-of date are left out of that month.

Outputs: reports/stability_by_month.csv, reports/figures/model_04_stability_by_month.png,
data/predictions/test_asof_<date>.parquet (also used by the Phase 5 drift report).
"""

from __future__ import annotations

import argparse
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from amex.config import ROOT, load_config, path
from amex.dataset import load_split
from amex.features import build_features, output_path
from amex.metric import amex_components
from amex.plotting import INK_2, SERIES, apply_style, caption, save

PRED_DIR = ROOT / "data" / "predictions"


def as_of_dates() -> list[str]:
    cfg = load_config()["stability"]
    return [d.strftime("%Y-%m-%d") for d in pd.date_range(cfg["first_as_of"], cfg["last_as_of"], freq="ME")]


def build() -> None:
    final = load_config()["features"]["as_of"]
    for d in as_of_dates():
        if d == final:
            continue  # the main feature file already has every customer as of the final date
        if output_path(d, 100, "test").exists():
            print(f"{d}: exists, skipped")
            continue
        t = time.time()
        build_features(d, 100, only_split="test")
        print(f"{d}: built in {time.time() - t:.0f}s")


def score() -> pd.DataFrame:
    from sklearn.metrics import roc_auc_score

    booster = lgb.Booster(model_file=str(ROOT / "models" / "lgbm.txt"))
    cols = booster.feature_name()
    final = load_config()["features"]["as_of"]
    rows = []
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    for d in as_of_dates():
        part = load_split("test", columns=cols, as_of=d, split_file=(d != final))
        s = booster.predict(part.X)
        pd.DataFrame({"customer_ID": part.customer_ID, "target": part.y, "score": s}).to_parquet(
            PRED_DIR / f"test_asof_{d}.parquet", index=False)
        nst = part.X[:, cols.index("n_statements")]
        rows.append({"as_of": d, "customers": len(part.y), "default_rate": part.y.mean(),
                     "median_statements": float(np.median(nst)), **amex_components(part.y, s),
                     "roc_auc": roc_auc_score(part.y, s)})
        print(f"{d}: {len(part.y):>6,} customers, Amex {rows[-1]['amex']:.4f}, AUC {rows[-1]['roc_auc']:.4f}")
    df = pd.DataFrame(rows)
    # Same customers every month: those with a statement by the first as-of date (they have
    # one at every later date too). Removes the effect of newer accounts joining over time.
    preds = {d: pd.read_parquet(PRED_DIR / f"test_asof_{d}.parquet") for d in df.as_of}
    common = set(preds[df.as_of.iloc[0]].customer_ID)
    for i, d in enumerate(df.as_of):
        q = preds[d][preds[d].customer_ID.isin(common)]
        df.loc[i, "amex_same_customers"] = amex_components(q.target.to_numpy(), q.score.to_numpy())["amex"]
    df["same_customers_n"] = len(common)
    df["months_before_final"] = range(len(df) - 1, -1, -1)
    df.to_csv(path("reports_dir") / "stability_by_month.csv", index=False, float_format="%.5f")
    print("figure:", plot(df))
    return df


def plot(df: pd.DataFrame) -> str:
    import matplotlib.pyplot as plt

    apply_style()
    fig, ax = plt.subplots(figsize=(8, 3.8))
    x = pd.to_datetime(df.as_of)
    ax.plot(x, df.amex, color=SERIES[0], marker="o", ms=5, label="Amex metric")
    ax.plot(x, df.amex_same_customers, color=SERIES[0], ls="--", lw=1.4, label=f"Amex, same {df.same_customers_n.iloc[0]:,} customers")
    ax.plot(x, df.roc_auc, color=INK_2, marker="o", ms=5, label="ROC-AUC")
    for xi, v in [(x.iloc[-1], df.amex.iloc[-1]), (x.iloc[-1], df.roc_auc.iloc[-1])]:
        ax.annotate(f"{v:.3f}", (xi, v), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8)
    for i in (0, len(df) // 2):
        ax.annotate(f"{df.amex.iloc[i]:.3f}", (x.iloc[i], df.amex.iloc[i]), xytext=(0, -14),
                    textcoords="offset points", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([d.strftime("%b\n%Y") if d.month in (1, 4) or i == 0 else d.strftime("%b")
                        for i, d in enumerate(x)])
    ax.set(title="Test-set performance when scored with history up to each month-end",
           ylabel="Score on test customers", ylim=(min(df.amex.min(), df.roc_auc.min()) - 0.05, 1.0))
    ax.legend(loc="lower right")
    fig.tight_layout()
    caption(fig, f"Same model and test customers each month; features rebuilt from statements up to that date. "
                 f"n = {df.customers.iloc[0]:,} (first) to {df.customers.iloc[-1]:,} (last) customers. "
                 "Earlier dates also mean the label lies further ahead.")
    return save(fig, "model_04_stability_by_month.png")


def main() -> None:
    sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["build", "score"])
    step = ap.parse_args().step
    build() if step == "build" else score()


if __name__ == "__main__":
    main()
