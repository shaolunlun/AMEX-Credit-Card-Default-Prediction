"""Phase 3: compare the fitted models on the validation split.

    uv run python -m amex.evaluate

Reads data/predictions/valid_<model>.parquet (written by amex.train) and reports, per model:
  amex         the competition metric, 0.5 * (gini + top4)
  gini, top4   its two halves
  roc_auc      ranking quality; unaffected by Amex's 5% subsampling of non-defaulters
  pr_auc       average precision on the sample as it is (25.9% defaulters)
  pr_auc_pop   average precision with non-defaulters weighted 20, i.e. at the real-world
               default rate (~1.7%). Much lower, and the honest one for a lender.
Accuracy is not reported: with this class mix it rewards predicting "no default" for all.

Uncertainty comes from a paired bootstrap over validation customers (the same resampled
customers for every model), so the CI of a difference between two models is meaningful.

It also picks the LightGBM imbalance variant: 'none' (the simplest) unless another variant
beats it with a bootstrap 95% CI for the difference that excludes zero.

Outputs: reports/model_comparison.csv, reports/model_selection.json,
reports/figures/model_01_roc_pr_valid.png, and models/lgbm.txt (the chosen variant).
"""

from __future__ import annotations

import json
import shutil

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from amex.config import ROOT, load_config, path
from amex.metric import NEGATIVE_WEIGHT, amex_components, amex_metric
from amex.plotting import INK_2, SERIES, apply_style, caption, save

PRED_DIR = ROOT / "data" / "predictions"
MODELS_DIR = ROOT / "models"
LABELS = {
    "logreg": "Logistic regression",
    "lgbm_none": "LightGBM, no reweighting",
    "lgbm_balanced": "LightGBM, balanced classes",
    "lgbm_population": "LightGBM, population weights",
}


def population_weights(y: np.ndarray) -> np.ndarray:
    return np.where(y == 0, NEGATIVE_WEIGHT, 1.0)


def score_metrics(y: np.ndarray, s: np.ndarray) -> dict[str, float]:
    return {
        **amex_components(y, s),
        "roc_auc": roc_auc_score(y, s),
        "pr_auc": average_precision_score(y, s),
        "pr_auc_pop": average_precision_score(y, s, sample_weight=population_weights(y)),
    }


def load_predictions(split: str = "valid") -> tuple[np.ndarray, pd.DataFrame]:
    """Target and a score column per model, aligned on customer_ID."""
    frames = {}
    for name in LABELS:
        f = PRED_DIR / f"{split}_{name}.parquet"
        if f.exists():
            frames[name] = pd.read_parquet(f)
    if not frames:
        raise FileNotFoundError(f"no predictions in {PRED_DIR}: run `uv run python -m amex.train` first")
    base = next(iter(frames.values()))[["customer_ID", "target"]]
    for name, df in frames.items():
        if not df.customer_ID.equals(base.customer_ID):
            raise ValueError(f"{name} predictions are not aligned with the others")
    scores = pd.DataFrame({name: df.score.to_numpy() for name, df in frames.items()})
    return base.target.to_numpy(), scores


def paired_bootstrap(y: np.ndarray, scores: pd.DataFrame, n_boot: int, seed: int) -> pd.DataFrame:
    """Amex metric of every model on the same n_boot resamples of customers (rows = resamples)."""
    rng = np.random.default_rng(seed)
    out = np.empty((n_boot, scores.shape[1]))
    for b in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        for j, name in enumerate(scores.columns):
            out[b, j] = amex_metric(y[idx], scores[name].to_numpy()[idx])
    return pd.DataFrame(out, columns=scores.columns)


def choose_variant(boot: pd.DataFrame) -> tuple[str, str]:
    variants = [c for c in boot.columns if c.startswith("lgbm_")]
    if "lgbm_none" not in variants:
        return variants[0], "only variant available"
    best = "lgbm_none"
    for v in variants:
        if v == "lgbm_none":
            continue
        lo = np.percentile(boot[v] - boot["lgbm_none"], 2.5)
        if lo > 0 and boot[v].mean() > boot[best].mean():
            best = v
    reason = ("no reweighting is simplest and no variant beat it with a 95% CI excluding zero"
              if best == "lgbm_none" else f"{best} beat no reweighting with a 95% CI excluding zero")
    return best, reason


def plot_roc_pr(y: np.ndarray, scores: pd.DataFrame, chosen: str, table: pd.DataFrame) -> str:
    import matplotlib.pyplot as plt

    apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.9))
    series = [("logreg", INK_2), (chosen, SERIES[0])]
    for name, color in series:
        s = scores[name].to_numpy()
        fpr, tpr, _ = roc_curve(y, s)
        ax1.plot(fpr, tpr, color=color, label=f"{LABELS[name]}  (AUC {table.loc[name, 'roc_auc']:.3f})")
        prec, rec, _ = precision_recall_curve(y, s)
        ax2.plot(rec, prec, color=color, label=f"{LABELS[name]}  (AP {table.loc[name, 'pr_auc']:.3f})")
    ax1.plot([0, 1], [0, 1], color="#c2c2c2", lw=1, ls="--")
    ax2.axhline(y.mean(), color="#c2c2c2", lw=1, ls="--")
    ax2.text(0.02, y.mean() + 0.015, f"no-skill line = default rate {y.mean():.1%}", fontsize=7.5, color=INK_2)
    ax1.set(title="ROC curve, validation", xlabel="False positive rate", ylabel="True positive rate",
            xlim=(0, 1), ylim=(0, 1.01))
    ax2.set(title="Precision-recall curve, validation", xlabel="Recall (share of defaulters caught)",
            ylabel="Precision", xlim=(0, 1), ylim=(0, 1.01))
    for ax in (ax1, ax2):
        ax.legend(loc="lower right" if ax is ax1 else "lower left")
    fig.tight_layout()
    caption(fig, f"n = {len(y):,} validation customers. Precision is on the sample (25.9% defaulters); at the "
                 f"real-world mix (non-defaulters x20) average precision is {table.loc[chosen, 'pr_auc_pop']:.3f} "
                 f"for LightGBM and {table.loc['logreg', 'pr_auc_pop']:.3f} for the baseline.")
    return save(fig, "model_01_roc_pr_valid.png")


def main() -> None:
    cfg = load_config()
    y, scores = load_predictions("valid")
    table = pd.DataFrame({name: score_metrics(y, scores[name].to_numpy()) for name in scores}).T

    n_boot = 200
    boot = paired_bootstrap(y, scores, n_boot=n_boot, seed=cfg["seed"])
    table["amex_ci_low"] = boot.quantile(0.025)
    table["amex_ci_high"] = boot.quantile(0.975)
    if "logreg" in boot:
        diff = boot.sub(boot["logreg"], axis=0)
        table["amex_vs_logreg"] = table["amex"] - table.loc["logreg", "amex"]
        table["vs_logreg_ci_low"] = diff.quantile(0.025)
        table["vs_logreg_ci_high"] = diff.quantile(0.975)
    table.insert(0, "label", [LABELS[n] for n in table.index])
    table.index.name = "model"
    table.to_csv(path("reports_dir") / "model_comparison.csv", float_format="%.5f")

    chosen, reason = choose_variant(boot)
    selection = {"chosen_lgbm": chosen, "reason": reason, "bootstrap_resamples": n_boot,
                 "valid_customers": int(len(y)),
                 "diff_vs_none_ci95": {v: [round(float(np.percentile(boot[v] - boot["lgbm_none"], q)), 5)
                                           for q in (2.5, 97.5)]
                                       for v in boot.columns if v.startswith("lgbm_") and v != "lgbm_none"}}
    (path("reports_dir") / "model_selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    src = MODELS_DIR / f"{chosen}.txt"
    if src.exists():
        shutil.copyfile(src, MODELS_DIR / "lgbm.txt")

    pd.set_option("display.width", 200)
    print(table.drop(columns="label").round(4).to_string())
    print(f"\nchosen LightGBM variant: {chosen} ({reason})")
    if "logreg" in scores:
        print("figure:", plot_roc_pr(y, scores, chosen, table))


if __name__ == "__main__":
    main()
