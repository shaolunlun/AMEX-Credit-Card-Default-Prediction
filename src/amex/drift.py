"""Phase 5: Population Stability Index (PSI) for key features and the model score.

    uv run python -m amex.drift

PSI compares how a variable is distributed in a comparison period with a reference period:
    PSI = sum over bins of (a - e) * ln(a / e)
where e and a are the shares of the reference and comparison populations in each bin. The
bins are the deciles of the reference distribution, fixed once, plus one bin for missing
values. A share of 0 is floored at 1e-4 so the log stays finite. Rule of thumb used here:
< 0.1 stable, 0.1-0.25 moderate shift, > 0.25 significant shift.

Two views:
 1. Statement months (SQL). Raw values of the top SHAP source features on every monthly
    statement, from 2017-03 (first training month) to 2019-10 (last month of Kaggle's
    unlabelled test file), against the reference month 2018-03.
 2. Customers (the model's inputs and output). Reference: training customers as of
    2018-03-31 (the 10% dev sample, 32,303 customers). Compared with: held-out test customers
    at the same date (the noise floor), the same test customers at earlier as-of months
    (Phase 4), and the two groups of Kaggle test customers, last statement 2019-04 and
    2019-10 (10% sample, features built with the same SQL).

Outputs: reports/drift_statement_months.csv, reports/drift_customers.csv,
reports/figures/model_07_psi_statement_months.png, reports/figures/model_08_psi_customers.png,
data/predictions/kaggle_test_sample10.parquet.
"""

from __future__ import annotations

import re

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd

from amex.config import ROOT, load_config, path
from amex.db import connect, read_sql, run_sql_file
from amex.features import output_path
from amex.threshold import to_population_prob

EPS = 1e-4
N_BINS = 10
STABLE, MODERATE = 0.1, 0.25
SOURCE_FEATURES = ["P_2", "D_48", "D_39", "B_4", "B_1"]                      # top SHAP source features
MODEL_FEATURES = ["P_2_last", "P_2_min", "B_1_last", "D_48_last", "P_2_mean"]  # top SHAP model inputs
REF_MONTH = ("2018-03-01", "2018-03-31")
PRED_DIR = ROOT / "data" / "predictions"


# --------------------------------------------------------------------------- PSI


def quantile_edges(ref: np.ndarray, n_bins: int = N_BINS) -> np.ndarray:
    """Inner bin edges: the reference's deciles (values that occur; repeats dropped)."""
    x = np.asarray(ref, dtype=np.float64)
    x = x[~np.isnan(x)]
    qs = np.quantile(x, np.arange(1, n_bins) / n_bins, method="inverted_cdf")
    return np.unique(qs)


def bin_index(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """-1 for missing, else the number of edges <= x (so 0 .. len(edges))."""
    x = np.asarray(x, dtype=np.float64)
    return np.where(np.isnan(x), -1, np.searchsorted(edges, np.nan_to_num(x), side="right"))


def bin_shares(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Share of x in each bin, missing bin first: length len(edges) + 2."""
    counts = np.bincount(bin_index(x, edges) + 1, minlength=len(edges) + 2)
    return counts / counts.sum()


def psi_from_shares(expected: np.ndarray, actual: np.ndarray, eps: float = EPS) -> float:
    e = np.maximum(np.asarray(expected, dtype=np.float64), eps)
    a = np.maximum(np.asarray(actual, dtype=np.float64), eps)
    return float(np.sum((a - e) * np.log(a / e)))


def psi(reference: np.ndarray, comparison: np.ndarray, n_bins: int = N_BINS) -> float:
    edges = quantile_edges(reference, n_bins)
    return psi_from_shares(bin_shares(reference, edges), bin_shares(comparison, edges))


def band(value: float) -> str:
    return "stable" if value < STABLE else "moderate" if value <= MODERATE else "significant"


# --------------------------------------------------------------------------- statement months (SQL)


def statement_month_psi(features: list[str]) -> pd.DataFrame:
    con = connect(in_memory=True)
    run_sql_file(con, "drift/00_all_statements.sql", train_parquet=path("train_parquet").as_posix(),
                 test_parquet=path("test_parquet").as_posix())
    run_sql_file(con, "01_statements_clean.sql")
    rows = []
    for f in features:
        (edges,) = con.execute(read_sql("drift/01_reference_edges.sql", feature=f,
                                        ref_start=REF_MONTH[0], ref_end=REF_MONTH[1])).fetchall()[0]
        edge_sql = "[" + ", ".join(repr(float(e)) for e in edges) + "]"
        counts = con.execute(read_sql("drift/02_statement_month_bins.sql", feature=f, edges=edge_sql)).df()
        table = counts.pivot(index="month", columns="bin", values="n").reindex(
            columns=range(-1, len(edges) + 1)).fillna(0)
        shares = table.div(table.sum(axis=1), axis=0)
        ref = shares.loc[REF_MONTH[0][:7]].to_numpy()
        for month, row in shares.iterrows():
            rows.append({"feature": f, "month": month, "statements": int(table.loc[month].sum()),
                         "missing_share": row[-1], "psi": psi_from_shares(ref, row.to_numpy()),
                         "n_edges": len(edges)})
        print(f"{f}: {len(edges)} edges, max PSI {max(r['psi'] for r in rows if r['feature'] == f):.3f}")
    con.close()
    df = pd.DataFrame(rows)
    df["source"] = np.where(df.month <= "2018-03", "train.parquet", "test.parquet")
    df["band"] = df.psi.map(band)
    return df


# --------------------------------------------------------------------------- customers (model view)


def _features_frame(file, where: str, cols: list[str]) -> pd.DataFrame:
    sel = ", ".join(f'CAST("{c}" AS FLOAT) AS "{c}"' for c in cols)
    con = duckdb.connect(config={"memory_limit": load_config()["duckdb"]["memory_limit"]})
    df = con.sql(f"SELECT customer_ID, split, {sel} FROM '{file.as_posix()}' WHERE {where} ORDER BY customer_ID").df()
    con.close()
    return df


def customer_periods(booster: lgb.Booster) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Each period's model inputs plus the model score, one row per customer.

    Returns (key, full): key has the key inputs and the score for every period; full has all
    1,044 inputs, for the reference and the two Kaggle test groups only (memory).
    """
    cols = booster.feature_name()
    final = load_config()["features"]["as_of"]
    key, full = {}, {}

    def scored(name: str, file, where: str, keep_all: bool = False) -> pd.DataFrame:
        df = _features_frame(file, where, cols)
        df["score"] = booster.predict(df[cols].to_numpy(np.float32))
        key[name] = df[["customer_ID", "split", *MODEL_FEATURES, "score"]]
        if keep_all:
            full[name] = df
        return df

    scored("reference: train customers, 2018-03", output_path(final, 10), "split = 'train'", keep_all=True)
    scored("held-out test customers, 2018-03", output_path(final, 100), "split = 'test'")
    for d in ["2017-04-30", "2017-09-30", "2017-12-31", "2018-02-28"]:
        f = output_path(d, 100, "test")
        if f.exists():
            scored(f"held-out test customers, as of {d[:7]}", f, "TRUE")
    kt = output_path("2019-10-31", 10, "kaggle_test")
    if not kt.exists():
        raise FileNotFoundError(f"{kt} missing: run `uv run python -m amex.features --source kaggle_test "
                                "--as-of 2019-10-31 --sample-pct 10` first")
    for g in ("2019-04", "2019-10"):
        scored(f"Kaggle test, last statement {g}", kt, f"split = 'kaggle_test_{g}'", keep_all=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    pd.concat([key[k].assign(group=k) for k in key if k.startswith("Kaggle")]).drop(columns="split").to_parquet(
        PRED_DIR / "kaggle_test_sample10.parquet", index=False)
    return key, full


def all_inputs_psi(full: dict[str, pd.DataFrame], cols: list[str]) -> pd.DataFrame:
    """PSI of every model input, each Kaggle test group vs the reference."""
    names = list(full)
    ref = full[names[0]]
    out = pd.DataFrame({"feature": cols, "source": [re.sub(r"_(last|mean|std|min|max|diff|nunique)$", "", c)
                                                    for c in cols]})
    for name in names[1:]:
        out[f"psi {name[-7:]}"] = [psi(ref[c].to_numpy(np.float64), full[name][c].to_numpy(np.float64)) for c in cols]
    out["max_psi"] = out.filter(like="psi ").max(axis=1)
    return out.sort_values("max_psi", ascending=False, ignore_index=True)


def b29_what_if(booster: lgb.Booster, full: dict[str, pd.DataFrame]) -> dict[str, float]:
    """Score PSI of the 2019-10 group as it is, and with every B_29 input set back to missing
    (B_29 is missing for ~93% of statements in training but present for all in 2019-10)."""
    cols = booster.feature_name()
    names = list(full)
    ref, grp = full[names[0]], full["Kaggle test, last statement 2019-10"].copy()
    b29 = [c for c in cols if c.startswith("B_29_")]
    before = psi(ref.score.to_numpy(), grp.score.to_numpy())
    grp[b29] = np.nan
    after_scores = booster.predict(grp[cols].to_numpy(np.float32))
    return {"score_psi_as_is": before, "score_psi_b29_missing": psi(ref.score.to_numpy(), after_scores),
            "b29_inputs": len(b29),
            "ref_b29_last_missing_share": float(ref["B_29_last"].isna().mean()),
            "group_b29_last_missing_share": float(full["Kaggle test, last statement 2019-10"]["B_29_last"].isna().mean())}


def r1_noise_splits(booster: lgb.Booster, noise_max: float = 0.01) -> dict[str, int]:
    """How many of the model's splits on R_1 inputs fall inside the noise band (0, 0.01) that
    R_1 has in train.parquet but not in test.parquet, where small values are exactly 0."""
    t = booster.trees_to_dataframe()
    t = t[t.split_feature.fillna("").str.startswith("R_1_")]
    level = t.split_feature.isin(["R_1_last", "R_1_min", "R_1_max", "R_1_mean"])
    return {"splits_on_r1_inputs": int(len(t)),
            "splits_on_r1_level_inputs": int(level.sum()),
            "level_splits_inside_noise_band": int((level & (t.threshold > 0) & (t.threshold < noise_max)).sum())}


def customer_psi(periods: dict[str, pd.DataFrame], threshold: float) -> pd.DataFrame:
    names = list(periods)
    ref = periods[names[0]]
    rows = []
    for name in names:
        cur = periods[name]
        p_real = to_population_prob(cur.score.to_numpy())
        row = {"period": name, "customers": len(cur),
               "mean_score": float(cur.score.mean()),
               "share_flagged": float((p_real >= threshold).mean())}  # unweighted: Kaggle test has no labels
        for v in [*MODEL_FEATURES, "score"]:
            row[f"psi_{v}"] = psi(ref[v].to_numpy(), cur[v].to_numpy())
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- figures


def plot_statement_months(df: pd.DataFrame, key: list[str], flagged: list[str]) -> str:
    import matplotlib.pyplot as plt

    from amex.plotting import INK_2, SERIES, apply_style, caption, save

    apply_style()
    months = sorted(df.month.unique())
    x = {m: i for i, m in enumerate(months)}
    panels = [(key, "Top SHAP source features", SERIES[:len(key)])]
    if flagged:
        panels.append((flagged, "Inputs flagged by the scan of all 1,044 model inputs",
                       SERIES[len(key):len(key) + len(flagged)]))
    fig, axes = plt.subplots(len(panels), 1, figsize=(10, 3.4 * len(panels)), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, (feats, title, colors) in zip(axes, panels, strict=True):
        d_all = df[df.feature.isin(feats)]
        top = max(d_all.psi.max() * 1.15, 0.3)
        ax.axhspan(STABLE, MODERATE, color="#f2f2f2", zorder=0)
        for level, label in ((STABLE, "0.1 moderate"), (MODERATE, "0.25 significant")):
            ax.axhline(level, color="#c2c2c2", lw=1, ls="--")
            if top < 1:
                ax.text(len(months) - 0.6, level + top * 0.01, label, ha="right", va="bottom", fontsize=7.5, color=INK_2)
        for f, color in zip(feats, colors, strict=False):  # colours run out after 8 series
            d = d_all[d_all.feature == f].sort_values("month")
            ax.plot([x[m] for m in d.month], d.psi, color=color, lw=1.8, marker="o", ms=3.5, label=f)
        split_x = x["2018-03"] + 0.5
        ax.axvline(split_x, color=INK_2, lw=1)
        ax.text(split_x - 0.3, top * 0.97, "train.parquet (labelled)", ha="right", va="top", fontsize=8, color=INK_2)
        ax.text(split_x + 0.3, top * 0.97, "test.parquet (no labels)", ha="left", va="top", fontsize=8, color=INK_2)
        ax.set(title=title, ylabel="PSI vs March 2018", ylim=(0, top), xlim=(-0.5, len(months) - 0.5))
        ax.legend(ncol=1, loc="center left", bbox_to_anchor=(1.0, 0.5))
    axes[-1].set_xticks(range(len(months)))
    axes[-1].set_xticklabels([m[2:].replace("-", "/") if i % 2 == 0 else "" for i, m in enumerate(months)], fontsize=7.5)
    axes[-1].set_xlabel("Statement month (yy/mm)")
    fig.suptitle("PSI by statement month, vs the March 2018 statements", x=0.01, ha="left", fontweight="bold", fontsize=12)
    fig.tight_layout()
    caption(fig, "Every monthly statement in both files; bins = deciles of the March 2018 statements, plus a missing bin "
                 "(March 2018 is 0 by definition).\nFrom 2018-10 to 2019-04 the test file holds both of its customer "
                 "groups. Note the different y-scales.")
    return save(fig, "model_07_psi_statement_months.png")


def plot_customers(df: pd.DataFrame) -> str:
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    from amex.plotting import INK, apply_style, caption, save

    apply_style()
    cols = [f"psi_{v}" for v in [*MODEL_FEATURES, "score"]]
    d = df.iloc[1:]  # reference vs itself is 0 by definition
    m = d[cols].to_numpy()
    fig, ax = plt.subplots(figsize=(9.5, 0.5 * len(d) + 1.6))
    cmap = LinearSegmentedColormap.from_list("blue", ["#f4f8fd", "#b6d3f5", "#257de0", "#0d3f7a"])
    ax.imshow(np.minimum(m, 0.5), cmap=cmap, vmin=0, vmax=0.5, aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v = m[i, j]
            ax.text(j, i, f"{v:.3f}" + (" *" if v > MODERATE else ""), ha="center", va="center", fontsize=8,
                    color="white" if v > 0.2 else INK)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([c[4:].replace("score", "model score") for c in cols], fontsize=8)
    ax.set_yticks(range(len(d)))
    ax.set_yticklabels([f"{p}  (n={n:,})" for p, n in zip(d.period, d.customers, strict=True)], fontsize=8)
    ax.xaxis.tick_top()
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("PSI vs training customers as of March 2018", pad=24)
    fig.tight_layout()
    caption(fig, "Darker = larger shift; * = above 0.25 (significant). Reference: 32,303 training customers (10% sample). "
                 "Kaggle test groups: 10% sample of each.")
    return save(fig, "model_08_psi_customers.png")


def main() -> None:
    import json

    booster = lgb.Booster(model_file=str(ROOT / "models" / "lgbm.txt"))
    threshold = json.loads((path("reports_dir") / "threshold.json").read_text())["threshold"]
    key, full = customer_periods(booster)
    cust = customer_psi(key, threshold)
    cust.to_csv(path("reports_dir") / "drift_customers.csv", index=False, float_format="%.5f")

    scan = all_inputs_psi(full, booster.feature_name())
    scan.to_csv(path("reports_dir") / "drift_all_inputs.csv", index=False, float_format="%.5f")
    flagged_sources = scan[scan.max_psi > MODERATE].source.drop_duplicates().head(3).tolist()
    checks = {"b29_what_if": b29_what_if(booster, full), "r1_noise_splits": r1_noise_splits(booster),
              "inputs_above_0.25": {c: int((scan[c] > MODERATE).sum()) for c in scan.filter(like="psi ")},
              "inputs_0.1_to_0.25": {c: int(scan[c].between(STABLE, MODERATE).sum()) for c in scan.filter(like="psi ")},
              "flagged_sources": flagged_sources}
    (path("reports_dir") / "drift_checks.json").write_text(json.dumps(checks, indent=2) + "\n")

    sm = statement_month_psi(SOURCE_FEATURES + [f for f in flagged_sources if f not in SOURCE_FEATURES])
    sm.to_csv(path("reports_dir") / "drift_statement_months.csv", index=False, float_format="%.5f")

    pd.set_option("display.width", 220)
    print(cust.round(4).to_string(index=False))
    print(scan.head(15).round(3).to_string(index=False))
    print(json.dumps(checks, indent=2))
    print(sm.pivot(index="month", columns="feature", values="psi").round(3).to_string())
    print("figures:", plot_statement_months(sm, SOURCE_FEATURES, flagged_sources), plot_customers(cust))


if __name__ == "__main__":
    main()
