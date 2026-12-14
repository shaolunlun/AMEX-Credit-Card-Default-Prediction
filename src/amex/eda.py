"""Phase 1 EDA: every aggregate is computed in DuckDB SQL (sql/eda/*.sql); Python only plots.

    uv run python -m amex.eda

Writes aggregate tables to reports/eda/*.csv and charts to reports/figures/*.png.
Memory: queries stream the parquet file; the largest object held in Python is a
458,913 x 188 boolean matrix of missing flags (about 86 MB) for the co-missing heatmap.
"""

from __future__ import annotations

import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform
from scipy.stats import chi2_contingency

from amex.config import path
from amex.db import connect, read_sql, register_sources
from amex.plotting import (
    AXIS,
    DIVERGING_MID,
    GROUP_COLOR,
    INK_2,
    SERIES,
    SUBSAMPLE_NOTE,
    TARGET_COLOR,
    TARGET_LABEL,
    apply_style,
    caption,
    save,
)
from amex.schema import CATEGORICAL, group_of, sql_list

FEATURE_COLS = r"COLUMNS(lambda c: regexp_matches(c, '^[DSPBR]_\d+$') AND c <> 'S_2')"
KEY_GROUPS = ["D", "P", "B"]  # the brief asks for delinquency, payment and balance
N_KEY_PER_GROUP = 2
MIN_COVERAGE = 0.5  # key features must be present for at least half the customers


def wilson_ci(k: np.ndarray, n: np.ndarray, z: float = 1.96) -> tuple[np.ndarray, np.ndarray]:
    """95% Wilson score interval for a binomial proportion (better than p +/- 1.96 se at small n)."""
    p = k / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return centre - half, centre + half


class EDA:
    def __init__(self) -> None:
        self.con = connect()
        register_sources(self.con)
        self.tables = path("reports_dir") / "eda"
        self.tables.mkdir(parents=True, exist_ok=True)
        apply_style()

    def query(self, name: str, **params: str) -> pd.DataFrame:
        t = time.time()
        df = self.con.sql(read_sql(f"eda/{name}.sql", **params)).df()
        print(f"  {name}: {len(df):,} rows in {time.time() - t:.1f}s")
        return df

    def to_csv(self, df: pd.DataFrame, name: str) -> None:
        df.to_csv(self.tables / f"{name}.csv", index=False, float_format="%.6g")

    # ------------------------------------------------------------------ 1
    def default_by_statements(self) -> pd.DataFrame:
        df = self.query("eda_01_default_by_statements")
        lo, hi = wilson_ci(df.defaulters.to_numpy(float), df.customers.to_numpy(float))
        df["ci_low"], df["ci_high"] = lo, hi
        self.to_csv(df, "default_by_statements")
        overall = df.defaulters.sum() / df.customers.sum()

        fig, ax = plt.subplots(figsize=(7.5, 3.8))
        x = df.n_statements.to_numpy()
        ax.bar(x, df.default_rate, width=0.8, color=SERIES[0], edgecolor="white", linewidth=2)
        ax.errorbar(x, df.default_rate, yerr=[df.default_rate - lo, hi - df.default_rate],
                    fmt="none", ecolor=INK_2, elinewidth=1, capsize=2)
        ax.axhline(overall, color=INK_2, linewidth=1)
        ax.text(13.55, overall, f"All\ncustomers\n{overall:.1%}", color=INK_2, fontsize=7.5, va="center")
        ax.set_xlim(0.4, 14.9)
        ax.set_xticks(x)
        ax.set_xlabel("Statements per customer (months of history up to March 2018)")
        ax.set_ylabel("Default rate")
        ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1, decimals=0))
        ax.set_title("Default rate by number of statements (95% Wilson intervals)")
        caption(fig, f"n = {df.customers.sum():,} customers; 84% have all 13 statements. {SUBSAMPLE_NOTE}")
        save(fig, "eda_01_default_rate_by_statements.png")
        return df

    # ------------------------------------------------------------------ 2
    def missing_patterns(self) -> pd.DataFrame:
        long = self.query("eda_02_missing_by_month_target")
        long["group"] = long.feature.map(group_of)
        long["n_missing"] = (long.missing_rate * long.n_rows).round().astype("int64")  # exact counts
        self.to_csv(long, "missing_by_feature_month_target")

        # Group-level missing share = missing cells / all cells in that group.
        by_month = long.groupby(["group", "month"], as_index=False)[["n_missing", "n_rows"]].sum()
        by_month["missing_rate"] = by_month.n_missing / by_month.n_rows
        self.to_csv(by_month, "missing_by_group_month")
        by_target = long.groupby(["group", "target"], as_index=False)[["n_missing", "n_rows"]].sum()
        by_target["missing_rate"] = by_target.n_missing / by_target.n_rows
        self.to_csv(by_target, "missing_by_group_target")

        fig, ax = plt.subplots(figsize=(7.5, 3.8))
        for g, d in by_month.groupby("group"):
            d = d.sort_values("month")
            ax.plot(d.month, d.missing_rate, color=GROUP_COLOR[g])
            ax.text(d.month.iloc[-1] + pd.Timedelta(days=8), d.missing_rate.iloc[-1], g,
                    color=INK_2, fontsize=8, va="center")
        ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1, decimals=0))
        ax.set_ylabel("Share of values missing")
        ax.set_xlabel("Statement month")
        ax.set_xlim(right=by_month.month.max() + pd.Timedelta(days=75))
        ax.set_xticks(sorted(by_month.month.unique())[::2])
        ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%Y-%m"))
        ax.set_title("Missing values by feature group and statement month")
        caption(fig, "Share of all cells in the group that are missing, over every statement row.")
        save(fig, "eda_02_missing_by_group_month.png")

        # Per feature: missing rate among defaulters vs non-defaulters (all months pooled).
        per_feat = long.groupby(["feature", "target"])[["n_missing", "n_rows"]].sum()
        per_feat = (per_feat.n_missing / per_feat.n_rows).unstack("target").rename(columns={0: "nondefault", 1: "default"})
        per_feat["diff"] = per_feat["default"] - per_feat["nondefault"]
        per_feat = per_feat.reset_index()
        self.to_csv(per_feat, "missing_by_feature_target")

        fig, ax = plt.subplots(figsize=(5.2, 5.0))
        ax.plot([0, 1], [0, 1], color=AXIS, linewidth=1)
        ax.scatter(per_feat.nondefault, per_feat["default"], s=22, color=SERIES[0],
                   edgecolor="white", linewidth=1, zorder=3)
        for _, r in per_feat.reindex(per_feat["diff"].abs().sort_values(ascending=False).index).head(6).iterrows():
            ax.annotate(r.feature, (r.nondefault, r["default"]), xytext=(5, -3),
                        textcoords="offset points", fontsize=7.5, color=INK_2)
        fmt = plt.matplotlib.ticker.PercentFormatter(1, decimals=0)
        ax.xaxis.set_major_formatter(fmt)
        ax.yaxis.set_major_formatter(fmt)
        ax.set_xlabel("Missing among non-defaulters")
        ax.set_ylabel("Missing among defaulters")
        ax.set_title("Missing rate per feature, defaulters vs non-defaulters")
        caption(fig, "One dot per feature, all statement rows. On the diagonal = missingness unrelated to default.")
        save(fig, "eda_03_missing_default_vs_nondefault.png")
        return per_feat

    # ------------------------------------------------------------------ 3
    def build_last_statement(self) -> None:
        t = time.time()
        self.con.execute(read_sql("eda/eda_03_last_statement.sql"))
        print(f"  eda_03_last_statement: temp table in {time.time() - t:.1f}s")

    def comissing_heatmap(self) -> pd.DataFrame:
        flags = self.con.sql(f"SELECT {FEATURE_COLS} IS NULL FROM last_statement").df()
        rate = flags.mean()
        keep = rate[(rate > 0.01) & (rate < 0.99)].index  # constant flags have no correlation
        corr = np.corrcoef(flags[keep].to_numpy(dtype=np.float32), rowvar=False)
        corr = np.nan_to_num(corr)
        order = leaves_list(linkage(squareform(1 - np.abs(corr), checks=False), method="average"))
        names = keep[order]
        corr = corr[np.ix_(order, order)]
        out = pd.DataFrame(corr, index=names, columns=names)
        out.to_csv(self.tables / "comissing_corr_last_statement.csv", float_format="%.3f")

        cmap = LinearSegmentedColormap.from_list("div", [SERIES[0], DIVERGING_MID, SERIES[7]])
        fig, ax = plt.subplots(figsize=(8.5, 8))
        im = ax.imshow(corr, cmap=cmap, vmin=-1, vmax=1, interpolation="nearest")
        ax.set_xticks(range(len(names)), names, rotation=90, fontsize=4.5)
        ax.set_yticks(range(len(names)), names, fontsize=4.5)
        ax.grid(False)
        cb = fig.colorbar(im, ax=ax, shrink=0.6)
        cb.ax.tick_params(labelsize=7)
        cb.set_label("Correlation of missing flags", fontsize=8, color=INK_2)
        ax.set_title(f"Which features go missing together ({len(names)} features, last statement)")
        caption(fig, "Features 1-99% missing on the last statement, ordered by hierarchical clustering. "
                     "Red blocks = features that are missing for the same customers.")
        save(fig, "eda_04_comissing_heatmap.png")
        return out

    # ------------------------------------------------------------------ 4
    def univariate_auc(self) -> pd.DataFrame:
        auc = self.query("eda_04_univariate_auc", categorical=sql_list(CATEGORICAL))
        auc["group"] = auc.feature.map(group_of)
        auc["coverage"] = auc.n_present / auc.n_present.max()
        auc["gini_abs"] = (2 * auc.auc - 1).abs()
        auc["direction"] = np.where(auc.auc >= 0.5, "higher = riskier", "lower = riskier")
        self.to_csv(auc, "univariate_auc_last_statement")

        top = auc[auc.coverage >= MIN_COVERAGE].head(20).iloc[::-1]
        fig, ax = plt.subplots(figsize=(7.5, 5.5))
        ax.barh(top.feature, top.gini_abs, color=[GROUP_COLOR[g] for g in top.group],
                height=0.75, edgecolor="white", linewidth=2)
        for y, (_, r) in enumerate(top.iterrows()):
            ax.text(r.gini_abs + 0.01, y, f"AUC {max(r.auc, 1 - r.auc):.3f} ({r.direction})",
                    va="center", fontsize=7, color=INK_2)
        ax.set_xlim(0, 1)
        ax.set_xlabel("|Gini| = |2 x AUC - 1|  (0 = no signal, 1 = perfect ranking)")
        ax.grid(axis="y", visible=False)
        handles = [plt.Rectangle((0, 0), 1, 1, color=GROUP_COLOR[g]) for g in GROUP_COLOR if g in set(top.group)]
        ax.legend(handles, [g for g in GROUP_COLOR if g in set(top.group)],
                  loc="lower left", bbox_to_anchor=(0, 1.0), ncol=len(handles), borderaxespad=0.2)
        ax.set_title("Strongest single features on the last statement", pad=24)
        caption(fig, f"Numeric features present for at least {MIN_COVERAGE:.0%} of customers; "
                     "AUC computed in SQL on non-missing values, checked against scikit-learn.")
        save(fig, "eda_05_univariate_auc_top20.png")
        return auc

    def pick_key_features(self, auc: pd.DataFrame) -> list[str]:
        eligible = auc[(auc.coverage >= MIN_COVERAGE) & auc.feature.str[0].isin(KEY_GROUPS)]
        picks = []
        for g in KEY_GROUPS:
            picks += eligible[eligible.feature.str[0] == g].head(N_KEY_PER_GROUP).feature.tolist()
        return picks

    # ------------------------------------------------------------------ 5
    def key_feature_plots(self, features: list[str], auc: pd.DataFrame) -> None:
        bins = 40
        hists = pd.concat([self.query("eda_05_feature_histogram", feature=f, bins=str(bins)).assign(feature=f)
                           for f in features])
        self.to_csv(hists, "key_feature_histograms")
        auc_of = auc.set_index("feature").auc

        fig, axes = plt.subplots(2, 3, figsize=(10, 5.6))
        for ax, f in zip(axes.flat, features, strict=False):  # grid may have spare axes
            d = hists[hists.feature == f]
            lo, hi = d.lo.iloc[0], d.hi.iloc[0]
            width = (hi - lo) / bins
            for t in (0, 1):
                dt = d[d.target == t].set_index("bin").n.reindex(range(bins), fill_value=0)
                density = dt / dt.sum()
                ax.step(lo + width * (np.arange(bins) + 0.5), density, where="mid",
                        color=TARGET_COLOR[t], linewidth=1.6, label=TARGET_LABEL[t])
            ax.set_title(f"{f}  (AUC {max(auc_of[f], 1 - auc_of[f]):.2f})", fontsize=9)
            ax.tick_params(labelsize=7)
            ax.set_yticks([])
        axes.flat[0].legend(loc="upper right")
        fig.suptitle("Last-statement distribution of key D_, P_ and B_ features, by outcome",
                     x=0.01, ha="left", fontsize=11, fontweight="semibold")
        fig.tight_layout()
        caption(fig, "Each line is normalised within its class (shares sum to 1), so the 5% subsampling "
                     "of non-defaulters does not change the shapes. Axes span the 0.5-99.5th percentile.")
        save(fig, "eda_06_key_feature_distributions.png")

        deciles = pd.concat([self.query("eda_06_default_rate_by_decile", feature=f) for f in features])
        self.to_csv(deciles, "key_feature_default_rate_by_decile")
        overall = float(self.con.execute("SELECT AVG(target) FROM labels").fetchall()[0][0])
        fig, axes = plt.subplots(2, 3, figsize=(10, 5.6), sharey=True)
        for ax, f in zip(axes.flat, features, strict=False):  # grid may have spare axes
            d = deciles[deciles.feature == f]
            present = d[d.decile.notna()]
            ax.plot(present.decile, present.default_rate, color=SERIES[0], marker="o", markersize=4)
            miss = d[d.decile.isna()]
            if len(miss) and miss.customers.iloc[0] >= 100:
                ax.scatter([11.2], miss.default_rate, color=SERIES[0], marker="D", s=24, zorder=3)
                ax.text(11.2, miss.default_rate.iloc[0] + 0.05, "missing", ha="center", fontsize=7, color=INK_2)
            ax.axhline(overall, color=INK_2, linewidth=0.8)
            ax.set_xticks(range(1, 11))
            ax.set_xlim(0.5, 12)
            ax.set_ylim(0, 1)
            ax.set_title(f, fontsize=9)
            ax.tick_params(labelsize=7)
            ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1, decimals=0))
        for ax in axes[1]:
            ax.set_xlabel("Decile of last value (1 = lowest)")
        fig.suptitle("Default rate by decile of key features (grey line = overall rate)",
                     x=0.01, ha="left", fontsize=11, fontweight="semibold")
        fig.tight_layout()
        caption(fig, f"Deciles of customers with the value present; diamond = customers with it missing. {SUBSAMPLE_NOTE}")
        save(fig, "eda_07_key_feature_risk_curves.png")

        traj = self.query("eda_07_feature_trajectory", features=sql_list(features))
        self.to_csv(traj, "key_feature_trajectories")
        fig, axes = plt.subplots(2, 3, figsize=(10, 5.6))
        for ax, f in zip(axes.flat, features, strict=False):  # grid may have spare axes
            for t in (0, 1):
                d = traj[(traj.feature == f) & (traj.target == t)].sort_values("months_before_last")
                ax.plot(-d.months_before_last, d.mean_value, color=TARGET_COLOR[t], label=TARGET_LABEL[t])
            ax.set_title(f, fontsize=9)
            ax.set_xticks([-12, -9, -6, -3, 0])
            ax.tick_params(labelsize=7)
        for ax in axes[1]:
            ax.set_xlabel("Months before last statement")
        axes.flat[0].legend(loc="best")
        fig.suptitle("Monthly average of key features before the last statement, by outcome",
                     x=0.01, ha="left", fontsize=11, fontweight="semibold")
        fig.tight_layout()
        caption(fig, "Mean over customers who have a statement that many months back; "
                     "newer accounts drop out of the left-hand points.")
        save(fig, "eda_08_key_feature_trajectories.png")

    # ------------------------------------------------------------------ 6
    def leakage_checks(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        day = self.query("eda_08_leakage_last_statement_day")
        lo, hi = wilson_ci((day.default_rate * day.customers).to_numpy(float), day.customers.to_numpy(float))
        day["ci_low"], day["ci_high"] = lo, hi
        self.to_csv(day, "leakage_last_statement_day")
        overall = float((day.default_rate * day.customers).sum() / day.customers.sum())

        # Significance vs size: with ~459k customers even a trivial difference is "significant",
        # so report Cramer's V (effect size, 0 = independent, 1 = fully determined) as well.
        pos = (day.default_rate * day.customers).round().to_numpy()
        chi2, p, dof, _ = chi2_contingency(np.vstack([pos, day.customers.to_numpy() - pos]))
        cramers_v = float(np.sqrt(chi2 / day.customers.sum()))
        pd.DataFrame([{"check": "last_statement_day_vs_target", "chi2": chi2, "dof": dof,
                       "p_value": p, "cramers_v": cramers_v}]).to_csv(self.tables / "leakage_tests.csv", index=False)

        fig, ax = plt.subplots(figsize=(7.5, 3.6))
        ax.bar(day.day_of_month, day.default_rate, color=SERIES[0], width=0.8, edgecolor="white", linewidth=2)
        ax.errorbar(day.day_of_month, day.default_rate, yerr=[day.default_rate - lo, hi - day.default_rate],
                    fmt="none", ecolor=INK_2, elinewidth=1, capsize=1.5)
        ax.axhline(overall, color=INK_2, linewidth=1)
        ax.set_xticks(day.day_of_month)
        ax.tick_params(axis="x", labelsize=7)
        ax.set_xlabel("Day of March 2018 on which the customer's last statement was issued")
        ax.set_ylabel("Default rate")
        ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1, decimals=0))
        ax.set_title("Leakage check: default rate by date of last statement")
        caption(fig, f"Grey line = overall rate; 95% Wilson intervals. Chi-square p = {p:.0e} (large n) but "
                     f"Cramer's V = {cramers_v:.3f}: a negligible effect.\n{SUBSAMPLE_NOTE}")
        save(fig, "eda_09_leakage_last_statement_day.png")

        miss = self.query("eda_09_missingness_signal")
        miss["group"] = miss.feature.map(group_of)
        self.to_csv(miss, "missingness_signal_last_statement")
        return day, miss

    def close(self) -> None:
        self.con.close()


def main() -> None:
    t0 = time.time()
    eda = EDA()
    print("Default rate by statements"); eda.default_by_statements()
    print("Missing-value patterns"); eda.missing_patterns()
    print("Last-statement snapshot"); eda.build_last_statement()
    print("Co-missing structure"); eda.comissing_heatmap()
    print("Univariate AUC"); auc = eda.univariate_auc()
    key = eda.pick_key_features(auc)
    print("Key features:", key)
    eda.key_feature_plots(key, auc)
    print("Leakage checks"); eda.leakage_checks()
    eda.close()
    print(f"Done in {time.time() - t0:.0f}s. Tables: reports/eda/, charts: reports/figures/")


if __name__ == "__main__":
    main()
