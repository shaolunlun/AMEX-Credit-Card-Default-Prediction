"""Compare the fitted models on validation (Phase 3) and score the test split once (Phase 4).

    uv run python -m amex.evaluate                 # validation comparison, picks the variant
    uv run python -m amex.evaluate --split test    # final test evaluation (after amex.threshold)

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


def compare_validation() -> None:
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



# --------------------------------------------------------------------------- final test (Phase 4)


def predict_test() -> tuple[np.ndarray, pd.DataFrame]:
    """Score the test split with the baseline and the chosen LightGBM; save the predictions."""
    import joblib
    import lightgbm as lgb

    from amex.dataset import load_split

    booster = lgb.Booster(model_file=str(MODELS_DIR / "lgbm.txt"))
    lr = joblib.load(MODELS_DIR / "logreg.joblib")
    te = load_split("test", columns=booster.feature_name())
    scores = pd.DataFrame({"logreg": lr["pipeline"].predict_proba(te.frame(lr["columns"]))[:, 1],
                           "lgbm": booster.predict(te.X)})
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    for name in scores:
        pd.DataFrame({"customer_ID": te.customer_ID, "target": te.y, "score": scores[name]}).to_parquet(
            PRED_DIR / f"test_{name}.parquet", index=False)
    return te.y, scores


def final_test(n_boot: int = 200) -> None:
    """One evaluation of the test split, with everything fixed on validation beforehand."""
    from amex.threshold import at_threshold, costs, to_population_prob

    cfg = load_config()
    thr = json.loads((path("reports_dir") / "threshold.json").read_text())
    c_fn, c_fp = costs()
    if thr["costs"] != {"approve_defaulter": c_fn, "reject_good": c_fp}:
        raise ValueError("costs in config.yaml changed since amex.threshold ran: rerun it first")
    thresholds = {"logreg": thr["valid"]["logreg"]["threshold"], "lgbm": thr["threshold"]}
    y, scores = predict_test()

    def summary(yy, ss):
        out = {}
        for name in ss:
            s = ss[name].to_numpy()
            at = at_threshold(yy, to_population_prob(s), thresholds[name], c_fn, c_fp)
            out[name] = {**score_metrics(yy, s), **{k: at[k] for k in (
                "threshold", "recall", "precision", "precision_sample", "flag_rate", "cost_per_1000")}}
        return pd.DataFrame(out).T

    table = summary(y, scores)
    rng = np.random.default_rng(cfg["seed"])
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        b = summary(y[idx], scores.iloc[idx].reset_index(drop=True))
        boots.append(b.assign(model=b.index))
    boot = pd.concat(boots, keys=range(n_boot), names=["b", "row"]).reset_index()
    metrics = ["amex", "gini", "top4", "roc_auc", "pr_auc", "pr_auc_pop", "recall", "precision", "cost_per_1000"]
    for m in metrics:
        q = boot.groupby("model")[m].quantile([0.025, 0.975]).unstack()
        table[f"{m}_ci_low"], table[f"{m}_ci_high"] = q[0.025], q[0.975]
    wide = boot.pivot(index="b", columns="model", values=["amex", "cost_per_1000"])
    diff = {m: (wide[m]["lgbm"] - wide[m]["logreg"]).quantile([0.025, 0.975]).tolist() for m in ("amex", "cost_per_1000")}
    approve_all = float(c_fn * y.sum() / (y.sum() + NEGATIVE_WEIGHT * (1 - y).sum()) * 1000)

    table.index.name = "model"
    table.to_csv(path("reports_dir") / "test_results.csv", float_format="%.5f")
    summary_json = {
        "test_customers": int(len(y)), "default_rate_sample": float(y.mean()), "bootstrap_resamples": n_boot,
        "lgbm_minus_logreg": {
            "amex": float(table.loc["lgbm", "amex"] - table.loc["logreg", "amex"]), "amex_ci95": diff["amex"],
            "cost_per_1000": float(table.loc["lgbm", "cost_per_1000"] - table.loc["logreg", "cost_per_1000"]),
            "cost_per_1000_ci95": diff["cost_per_1000"]},
        "cost_per_1000_approve_everyone": approve_all,
        "costs": thr["costs"], "thresholds_from_validation": thresholds,
    }
    (path("reports_dir") / "test_summary.json").write_text(json.dumps(summary_json, indent=2) + "\n")
    pd.set_option("display.width", 220)
    print(table[["amex", "amex_ci_low", "amex_ci_high", "gini", "top4", "roc_auc", "pr_auc", "pr_auc_pop"]].round(4))
    print(table[["threshold", "recall", "precision", "precision_sample", "flag_rate", "cost_per_1000",
                 "cost_per_1000_ci_low", "cost_per_1000_ci_high"]].round(4))
    print(json.dumps(summary_json, indent=2))


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["valid", "test"], default="valid")
    if ap.parse_args().split == "valid":
        compare_validation()
    else:
        final_test()


if __name__ == "__main__":
    main()
