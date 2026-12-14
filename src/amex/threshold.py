"""Phase 4: choose the decision threshold from explicit costs, on the validation split.

    uv run python -m amex.threshold

The decision: flag a customer as high risk (decline, or cut the limit) when their predicted
default probability is at or above a threshold t. Two kinds of mistakes, costs in config.yaml:
    approve a customer who defaults      cost c_fn (missed defaulter)
    reject a customer who would pay      cost c_fp (lost good customer)

Costs must be counted for the real population, not the sample: Amex kept 5% of non-defaulters,
so every non-defaulter here stands for 20 real ones. The model was trained on the sample (25.9%
defaulters), so its probabilities are first converted to the real mix with Bayes' rule
(prior correction): odds_real = odds_sample / 20.

With calibrated real-world probabilities the cheapest rule is known in closed form: flag when
p * c_fn > (1 - p) * c_fp, i.e. t* = c_fp / (c_fp + c_fn) (1/11 = 0.091 for costs 10:1). The
threshold actually used is the one with the lowest cost on validation; t* is reported beside it
as a check on calibration.

Outputs: reports/threshold.json (chosen threshold, used for test), reports/threshold_sensitivity.csv,
reports/figures/model_02_calibration_valid.png, reports/figures/model_03_cost_threshold.png.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from amex.config import load_config, path
from amex.metric import NEGATIVE_WEIGHT


def to_population_prob(p_sample, neg_weight: float = NEGATIVE_WEIGHT) -> np.ndarray:
    """Prior correction: probability on the real mix, from a probability on the sample."""
    p = np.clip(np.asarray(p_sample, dtype=np.float64), 1e-12, 1 - 1e-12)
    return p / (p + neg_weight * (1 - p))


def bayes_threshold(c_fn: float, c_fp: float) -> float:
    return c_fp / (c_fp + c_fn)


def cost_curve(y, p, c_fn: float, c_fp: float, neg_weight: float = NEGATIVE_WEIGHT) -> pd.DataFrame:
    """Every distinct threshold, with real-world rates and expected cost per 1,000 customers.

    Flag rule: p >= threshold. Rows run from "flag nobody" (threshold inf) to "flag everyone".
    """
    y = np.asarray(y).astype(np.int64)
    p = np.asarray(p, dtype=np.float64)
    order = np.argsort(-p, kind="stable")
    ys, ps = y[order], p[order]
    tp = np.r_[0, np.cumsum(ys)].astype(np.float64)              # defaulters flagged
    fp = np.r_[0, np.cumsum(1 - ys)].astype(np.float64) * neg_weight  # good customers flagged (real)
    pos, neg = float(ys.sum()), float((1 - ys).sum() * neg_weight)
    k = np.arange(len(ys) + 1)
    # Cut only between distinct scores: customers with equal scores get the same decision.
    keep = (k == 0) | (k == len(ys)) | np.r_[False, ps[:-1] > ps[1:], False]
    tp, fp, k = tp[keep], fp[keep], k[keep]
    threshold = np.where(k == 0, np.inf, ps[np.maximum(k - 1, 0)])
    fn = pos - tp
    flagged = tp + fp
    with np.errstate(invalid="ignore", divide="ignore"):
        prec_pop = np.where(flagged > 0, tp / flagged, np.nan)
        prec_sample = np.where(flagged > 0, tp / (tp + fp / neg_weight), np.nan)
    return pd.DataFrame({
        "threshold": threshold,
        "flag_rate": flagged / (pos + neg),            # share of real customers flagged
        "recall": tp / pos,                            # share of defaulters caught
        "precision": prec_pop,                         # real-world: share of flagged who default
        "precision_sample": prec_sample,               # same, on the 25.9%-default sample
        "cost_per_1000": (c_fn * fn + c_fp * fp) / (pos + neg) * 1000,
    })


def best_threshold(y, p, c_fn: float, c_fp: float) -> pd.Series:
    curve = cost_curve(y, p, c_fn, c_fp)
    return curve.loc[curve.cost_per_1000.idxmin()]


def at_threshold(y, p, t: float, c_fn: float, c_fp: float) -> dict[str, float]:
    """Rates and cost when flagging p >= t (t chosen elsewhere, e.g. on validation)."""
    curve = cost_curve(y, p, c_fn, c_fp)
    row = curve[curve.threshold >= t].iloc[-1]  # the cut that flags exactly the scores >= t
    return row.to_dict() | {"threshold": float(t)}


def costs() -> tuple[float, float]:
    c = load_config()["costs"]
    return float(c["approve_defaulter"]), float(c["reject_good"])


# --------------------------------------------------------------------------- figures


def plot_calibration(y, scores: dict[str, np.ndarray]) -> str:
    import matplotlib.pyplot as plt

    from amex.plotting import INK_2, SERIES, apply_style, caption, save

    apply_style()
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    colors = {"logreg": INK_2, "lgbm": SERIES[0]}
    labels = {"logreg": "Logistic regression", "lgbm": "LightGBM"}
    for name, s in scores.items():
        bins = pd.qcut(s, 20, duplicates="drop")
        g = pd.DataFrame({"p": s, "y": y}).groupby(bins, observed=True).mean()
        ax.plot(g.p, g.y, color=colors[name], marker="o", ms=4, label=labels[name])
    ax.plot([0, 1], [0, 1], color="#c2c2c2", lw=1, ls="--")
    ax.set(title="Calibration on validation", xlabel="Mean predicted default probability (sample)",
           ylabel="Observed default rate (sample)", xlim=(0, 1), ylim=(0, 1))
    ax.legend(loc="upper left")
    fig.tight_layout()
    caption(fig, "20 equal-size groups of validation customers by predicted probability; on the dashed line = "
                 "calibrated.\nProbabilities are on the sample (25.9% defaulters) before prior correction.")
    return save(fig, "model_02_calibration_valid.png")


def plot_costs(curves: dict[str, pd.DataFrame], chosen: dict[str, float], sens: pd.DataFrame,
               c_fn: float, c_fp: float) -> str:
    import matplotlib.pyplot as plt

    from amex.plotting import INK_2, SERIES, apply_style, caption, save

    apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    colors = {"logreg": INK_2, "lgbm": SERIES[0]}
    labels = {"logreg": "Logistic regression", "lgbm": "LightGBM"}
    for name, cv in curves.items():
        cv = cv[np.isfinite(cv.threshold) & (cv.threshold >= 0.002)]
        ax1.plot(cv.threshold, cv.cost_per_1000, color=colors[name], lw=1.6, label=labels[name])
        b = cv.loc[cv.cost_per_1000.idxmin()]
        ax1.plot(b.threshold, b.cost_per_1000, "o", color=colors[name], ms=7, mec="white", mew=1.5)
        ax1.annotate(f"{b.cost_per_1000:.1f} at t = {b.threshold:.3f}", (b.threshold, b.cost_per_1000),
                     xytext=(8, -14 if name == "lgbm" else 8), textcoords="offset points", fontsize=8)
    approve_all = curves["lgbm"].cost_per_1000.iloc[0]
    ax1.axhline(approve_all, color="#c2c2c2", lw=1, ls="--")
    ax1.text(0.13, approve_all * 1.025, f"approve everyone: {approve_all:.0f}", fontsize=7.5, color=INK_2)
    ax1.axvline(bayes_threshold(c_fn, c_fp), color="#c2c2c2", lw=1, ls=":")
    ax1.set_xscale("log")
    ax1.set(title=f"Expected cost, costs {c_fn:g}:{c_fp:g}", xlabel="Threshold on real-world default probability (log)",
            ylabel="Cost per 1,000 customers", ylim=(0, approve_all * 1.15))
    ax1.legend(loc="lower left")

    ax2.plot(sens.cost_ratio, sens.recall, color=SERIES[1], marker="o", ms=5, label="Defaulters caught (recall)")
    ax2.plot(sens.cost_ratio, sens.flag_rate, color=SERIES[0], marker="o", ms=5, label="Customers flagged")
    ax2.set_xscale("log")
    ax2.set_xticks(sens.cost_ratio)
    ax2.set_xticklabels([f"{r:g}" for r in sens.cost_ratio])
    ax2.minorticks_off()
    ax2.axvline(c_fn / c_fp, color="#c2c2c2", lw=1, ls=":")
    for _, r in sens.iterrows():
        ax2.annotate(f"{r.threshold:.2f}", (r.cost_ratio, r.recall), xytext=(0, 7), textcoords="offset points",
                     ha="center", fontsize=7, color=INK_2)
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax2.set(title="LightGBM as the cost ratio changes", xlabel="Cost of a missed defaulter / cost of a lost good customer",
            ylabel="Share (real-world mix)", ylim=(0, 1.05))
    ax2.legend(loc="center right")
    fig.tight_layout()
    caption(fig, "Validation customers, non-defaulters weighted 20 to restore the real mix (~1.7% defaulters). "
                 "Dotted lines: Bayes threshold c_fp/(c_fp+c_fn) (left) and the chosen ratio (right).\n"
                 "Numbers above the recall line are the cost-minimising thresholds on real-world probability.")
    return save(fig, "model_03_cost_threshold.png")


# --------------------------------------------------------------------------- main


def main() -> None:
    from amex.evaluate import load_predictions

    c_fn, c_fp = costs()
    selection = json.loads((path("reports_dir") / "model_selection.json").read_text())
    y, scores = load_predictions("valid")
    sample = {"logreg": scores["logreg"].to_numpy(), "lgbm": scores[selection["chosen_lgbm"]].to_numpy()}
    real = {k: to_population_prob(v) for k, v in sample.items()}

    curves = {k: cost_curve(y, v, c_fn, c_fp) for k, v in real.items()}
    best = {k: cv.loc[cv.cost_per_1000.idxmin()] for k, cv in curves.items()}
    t_bayes = bayes_threshold(c_fn, c_fp)

    rows = []
    for ratio in load_config()["costs"]["sensitivity_ratios"]:
        b = best_threshold(y, real["lgbm"], ratio * c_fp, c_fp)
        rows.append({"cost_ratio": ratio, "bayes_threshold": bayes_threshold(ratio * c_fp, c_fp), **b.to_dict()})
    sens = pd.DataFrame(rows)
    sens.to_csv(path("reports_dir") / "threshold_sensitivity.csv", index=False, float_format="%.5f")

    approve_all = float(curves["lgbm"].cost_per_1000.iloc[0])
    out = {
        "model": selection["chosen_lgbm"],
        "costs": {"approve_defaulter": c_fn, "reject_good": c_fp},
        "threshold": float(best["lgbm"].threshold),
        "threshold_scale": "real-world default probability (prior-corrected, non-defaulters x20)",
        "bayes_threshold": t_bayes,
        "valid": {k: {m: float(v) for m, v in b.items()} for k, b in best.items()},
        "valid_cost_approve_everyone": approve_all,
    }
    (path("reports_dir") / "threshold.json").write_text(json.dumps(out, indent=2) + "\n")

    for k, b in best.items():
        print(f"{k:7s} best t={b.threshold:.4f}  cost/1000 {b.cost_per_1000:.2f}  recall {b.recall:.3f}  "
              f"precision(real) {b.precision:.3f}  precision(sample) {b.precision_sample:.3f}  flagged {b.flag_rate:.4f}")
    print(f"Bayes threshold {t_bayes:.4f}; approve everyone costs {approve_all:.2f} per 1,000")
    print(sens.round(4).to_string(index=False))
    print("figures:", plot_calibration(y, sample), plot_costs(curves, out, sens, c_fn, c_fp))


if __name__ == "__main__":
    main()
