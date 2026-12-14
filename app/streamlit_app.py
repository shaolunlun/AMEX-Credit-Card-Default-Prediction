"""Credit default risk dashboard (Phase 6).

    uv run streamlit run app/streamlit_app.py

Reads only files the pipeline has written (predictions, SHAP drivers, drift reports); it
trains nothing. Four tabs: highest-risk customers and their SHAP drivers, the decision
threshold and its cost, drift (PSI), and notes on the data.
"""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from amex import dashboard as dash
from amex.plotting import INK, INK_2, SERIES

POS, NEG = SERIES[1], SERIES[0]  # towards default = orange (as "defaulter" everywhere), away = blue
GRID = "#e7e7e7"

st.set_page_config(page_title="Credit default risk", layout="wide")


def chart(c: alt.Chart) -> alt.Chart:
    return (c.configure_axis(gridColor=GRID, domainColor="#c2c2c2", labelColor=INK_2, titleColor=INK_2,
                             labelFontSize=11, titleFontSize=11)
             .configure_view(strokeWidth=0)
             .configure_legend(labelColor=INK, titleColor=INK_2, orient="bottom"))


# --------------------------------------------------------------------------- data (cached)


@st.cache_data
def load_customers() -> pd.DataFrame:
    return dash.customers()


@st.cache_data
def load_drivers(customer_id: str):
    return dash.drivers(customer_id)


@st.cache_data
def load_curve(split: str, c_fn: float, c_fp: float) -> pd.DataFrame:
    y, p = dash.predictions(split)
    return dash.threshold_table(y, p, c_fn, c_fp)


@st.cache_data
def load_drift():
    return dash.drift_tables()


@st.cache_data
def load_headline():
    return dash.headline()


# --------------------------------------------------------------------------- page


st.title("Credit card default risk")
st.caption("LightGBM on American Express statement data (Kaggle). Scores are for held-out test customers "
           "the model never saw in training.")

missing = dash.missing_files()
if missing:
    st.error("Some pipeline outputs are missing, so the dashboard cannot start. Run these first:")
    st.code("\n".join(sorted({cmd for _, cmd in missing})), language="bash")
    st.write("Missing files: " + ", ".join(f"`{f}`" for f, _ in missing))
    st.stop()

h = load_headline()
c_fn_default, c_fp_default = dash.default_costs()
k = st.columns(4)
k[0].metric("Amex metric (test)", f"{h.amex:.3f}", f"{h.amex - h.baseline_amex:+.3f} vs logistic regression",
            help=f"95% CI {h.amex_ci[0]:.3f}–{h.amex_ci[1]:.3f}. Mean of normalised Gini and default capture in the top 4%.")
k[1].metric("ROC-AUC (test)", f"{h.roc_auc:.3f}")
k[2].metric("Defaulters caught at the chosen threshold", f"{h.recall:.1%}",
            help=f"Flag when real-world default probability ≥ {h.threshold:.3f} (chosen on validation, costs 10:1).")
k[3].metric(f"Cost per 1,000 customers (at {c_fn_default:g}:{c_fp_default:g})", f"{h.cost:.1f}", f"{h.cost - h.cost_approve_all:+.1f} vs approving everyone",
            delta_color="inverse")

with st.sidebar:
    st.header("Cost assumptions")
    st.caption("Relative cost of each wrong decision. Defaults come from config.yaml.")
    c_fn = st.number_input("Approve a customer who defaults", min_value=0.1, value=c_fn_default, step=1.0)
    c_fp = st.number_input("Reject a customer who would have paid", min_value=0.1, value=c_fp_default, step=0.5)
    st.caption(f"Ratio {c_fn / c_fp:g} : 1. Cheapest rule for calibrated probabilities: flag when "
               f"P(default) ≥ {c_fp / (c_fp + c_fn):.3f}.")

tab_cust, tab_thr, tab_drift, tab_about = st.tabs(
    ["Highest-risk customers", "Threshold and cost", "Drift (PSI)", "About the data"])

# --------------------------------------------------------------------------- customers

with tab_cust:
    cust = load_customers()
    left, right = st.columns([1, 1.25], gap="large")
    with left:
        group = st.radio("Customers", ["highest risk", "near threshold"], horizontal=True,
                         format_func=lambda g: {"highest risk": "1,000 highest risk",
                                                "near threshold": "500 closest to the threshold"}[g])
        view = cust[cust.group == group].reset_index(drop=True)
        table = pd.DataFrame({
            "Risk rank": view.risk_rank,
            "Customer": view.customer_ID.str[:10] + "…",
            "P(default)": view.p_default_real,
            "Actually defaulted": np.where(view.target == 1, "yes", "no"),
        })
        st.caption(f"Ranked among all {68_837:,} test customers. Real-world probability = after undoing Amex's 5% "
                   f"sample of non-defaulters. {view.target.mean():.1%} of these customers actually defaulted.")
        sel = st.dataframe(table, hide_index=True, height=430, on_select="rerun", selection_mode="single-row",
                           column_config={
                               "Risk rank": st.column_config.NumberColumn(width="small"),
                               "Customer": st.column_config.TextColumn(width="small"),
                               "P(default)": st.column_config.ProgressColumn(
                                   format="%.3f", min_value=0.0, max_value=1.0, width="small",
                                   help="Default probability at the real-world mix of customers"),
                               "Actually defaulted": st.column_config.TextColumn("Defaulted", width="small")})
        rows = sel.selection.rows if sel and sel.selection else []
        pick = view.iloc[rows[0]] if rows else view.iloc[0]

    with right:
        d, parts = load_drivers(pick.customer_ID)
        st.subheader(f"Why customer {pick.customer_ID[:12]}… scores {pick.p_default_real:.3f}")
        st.caption("Select a row on the left. Bars are SHAP values in log-odds: how much each input moved this "
                   "customer's score from the average customer's. Orange pushes towards default, blue away from it.")
        d = d.assign(label=[f"{f} = {'missing' if not np.isfinite(v) else f'{v:.3g}'}" for f, v in zip(d.feature, d.value, strict=True)])
        bars = alt.Chart(d).mark_bar(cornerRadiusEnd=3, height=18).encode(
            x=alt.X("shap:Q", title="SHAP (log-odds)"),
            y=alt.Y("label:N", sort=None, title=None),
            color=alt.Color("direction:N", scale=alt.Scale(domain=["towards default", "away from default"],
                                                           range=[POS, NEG]), title=None),
            tooltip=[alt.Tooltip("feature:N", title="Input"), alt.Tooltip("group_name:N", title="Group"),
                     alt.Tooltip("value:Q", title="Value", format=".4g"), alt.Tooltip("shap:Q", title="SHAP", format="+.3f")])
        zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#c2c2c2").encode(x="x:Q")
        st.altair_chart(chart(alt.layer(bars, zero).properties(height=330)), use_container_width=True)
        st.markdown(
            f"Average customer **{parts['base_value']:+.2f}** · top 10 inputs **{parts['top_drivers']:+.2f}** · "
            f"other 1,034 inputs **{parts['other_features']:+.2f}** = log-odds **{parts['log_odds']:+.2f}** → "
            f"probability {parts['p_sample']:.3f} on the sample, **{parts['p_default_real']:.3f}** at the real-world "
            f"default rate. Actually defaulted: **{'yes' if pick.target else 'no'}**.")
        st.caption("Feature names are anonymised by Amex: D = delinquency, S = spend, P = payment, B = balance, "
                   "R = risk. Suffix = summary over the customer's statements (last, mean, min, max, std, diff = "
                   "last minus previous).")

# --------------------------------------------------------------------------- threshold

with tab_thr:
    split = st.radio("Customers", ["test", "valid"], horizontal=True,
                     format_func=lambda s: {"test": "Test (held out)", "valid": "Validation (used to choose)"}[s])
    curve = load_curve(split, float(c_fn), float(c_fp))
    t_chosen = dash.chosen_threshold()
    options = dash.threshold_options(t_chosen)
    t = st.select_slider("Flag customers whose real-world default probability is at least", options=options,
                         value=float(f"{t_chosen:.3g}"), format_func=lambda v: f"{v:.3f}")
    s = dash.threshold_summary(curve, t, float(c_fn), float(c_fp))
    m = st.columns(5)
    m[0].metric("Customers flagged", f"{s['flag_rate']:.1%}", help="Share of real-world customers (non-defaulters x20).")
    m[1].metric("Recall", f"{s['recall']:.1%}", help="Share of all defaulters that are flagged.")
    m[2].metric("Precision", f"{s['precision']:.1%}",
                help=f"Share of flagged customers who default, at the real-world mix. On the sample it is "
                     f"{s['precision_sample']:.1%}.")
    m[3].metric("Expected cost per 1,000", f"{s['cost']:.1f}", f"{s['cost'] - s['best_cost']:+.1f} vs cheapest",
                delta_color="inverse")
    m[4].metric("Approving everyone costs", f"{s['cost_approve_all']:.1f}")
    st.caption(f"With costs {c_fn:g} : {c_fp:g}, the cheapest threshold on these customers is "
               f"{s['best_threshold']:.3f} (Bayes rule for calibrated probabilities: {s['bayes_threshold']:.3f}). "
               f"The dashed line marks {t_chosen:.3f}, chosen on validation with costs 10 : 1.")

    c = dash.curve_for_chart(curve)
    base = alt.Chart(c).encode(x=alt.X("threshold:Q", scale=alt.Scale(type="log", domain=[0.002, 1]),
                                       title="Threshold on real-world default probability (log scale)"))
    cost_line = base.mark_line(color=SERIES[0], strokeWidth=2).encode(
        y=alt.Y("cost_per_1000:Q", title="Expected cost per 1,000 customers"),
        tooltip=[alt.Tooltip("threshold:Q", format=".3f"), alt.Tooltip("cost_per_1000:Q", title="Cost", format=".1f"),
                 alt.Tooltip("recall:Q", format=".1%"), alt.Tooltip("precision:Q", format=".1%")])
    rules = alt.Chart(pd.DataFrame({"x": [t], "kind": ["slider"]})).mark_rule(color=INK, strokeWidth=1.5).encode(x="x:Q")
    chosen_rule = alt.Chart(pd.DataFrame({"x": [t_chosen]})).mark_rule(color=INK_2, strokeDash=[4, 4]).encode(x="x:Q")
    best_pt = alt.Chart(pd.DataFrame({"threshold": [s["best_threshold"]], "cost_per_1000": [s["best_cost"]]})).mark_point(
        filled=True, size=90, color=SERIES[0], stroke="white", strokeWidth=1.5).encode(
        x="threshold:Q", y="cost_per_1000:Q", tooltip=[alt.Tooltip("threshold:Q", title="Cheapest threshold", format=".3f")])

    long = c.melt(id_vars="threshold", value_vars=["recall", "precision", "flag_rate"], var_name="measure")
    long["measure"] = long.measure.map({"recall": "Recall", "precision": "Precision (real mix)",
                                        "flag_rate": "Customers flagged"})
    rates = alt.Chart(long).mark_line(strokeWidth=2).encode(
        x=alt.X("threshold:Q", scale=alt.Scale(type="log", domain=[0.002, 1]),
                title="Threshold on real-world default probability (log scale)"),
        y=alt.Y("value:Q", axis=alt.Axis(format="%"), title="Share"),
        color=alt.Color("measure:N", scale=alt.Scale(domain=["Recall", "Precision (real mix)", "Customers flagged"],
                                                     range=[SERIES[1], SERIES[2], SERIES[0]]),
                        title=None, legend=alt.Legend(columns=3, labelLimit=200)),
        tooltip=[alt.Tooltip("threshold:Q", format=".3f"), "measure:N", alt.Tooltip("value:Q", format=".1%")])
    left, right = st.columns(2, gap="large")
    left.altair_chart(chart(alt.layer(cost_line, chosen_rule, rules, best_pt).properties(
        height=320, title="Expected cost")), use_container_width=True)
    right.altair_chart(chart(alt.layer(rates, chosen_rule, rules).properties(
        height=320, title="What the threshold trades off")), use_container_width=True)

# --------------------------------------------------------------------------- drift

with tab_drift:
    dr = load_drift()
    months = dr["months"]
    st.markdown("**Population Stability Index (PSI)** compares a distribution with a reference: below 0.1 is "
                "stable, 0.1–0.25 a moderate shift, above 0.25 significant. Months up to 2018-03 come from the "
                "labelled training file, later months from Kaggle's unlabelled test file.")
    feats = sorted(months.feature.unique(), key=lambda f: list(months.feature.unique()).index(f))
    chosen = st.multiselect("Source features", feats, default=[f for f in feats if f in ("P_2", "D_48", "D_39", "B_4", "B_1")])
    log_y = st.toggle("Log scale (B_29 and R_1 reach PSI 6–11)", value=False)
    sub = months[months.feature.isin(chosen)].assign(month=lambda x: pd.to_datetime(x.month))
    order = [f for f in feats if f in chosen]
    y_scale = alt.Scale(type="symlog", constant=0.01) if log_y else alt.Scale(zero=True)
    lines = alt.Chart(sub).mark_line(point=alt.OverlayMarkDef(size=25), strokeWidth=2).encode(
        x=alt.X("month:T", title="Statement month"),
        y=alt.Y("psi:Q", title="PSI vs March 2018", scale=y_scale,
                axis=alt.Axis(values=[0, 0.01, 0.05, 0.1, 0.25, 1, 5, 10]) if log_y else alt.Axis()),
        # Colour follows the feature (fixed across selections); the legend lists only what is shown.
        color=alt.Color("feature:N", scale=alt.Scale(domain=feats, range=SERIES[:len(feats)]), title=None,
                        legend=alt.Legend(values=order)),
        tooltip=[alt.Tooltip("month:T", format="%Y-%m"), "feature:N", alt.Tooltip("psi:Q", format=".3f"),
                 alt.Tooltip("missing_share:Q", title="Missing", format=".1%"), alt.Tooltip("statements:Q", format=",")])
    bands = alt.Chart(pd.DataFrame({"y": [0.1, 0.25]})).mark_rule(color="#c2c2c2", strokeDash=[4, 4]).encode(y="y:Q")
    boundary = alt.Chart(pd.DataFrame({"x": [pd.Timestamp("2018-03-16")]})).mark_rule(color=INK_2).encode(x="x:T")
    st.altair_chart(chart(alt.layer(lines, bands, boundary).properties(height=340)), use_container_width=True)

    st.subheader("Model inputs and score, by customer group")
    cg = dr["customers"].iloc[1:].copy()
    show = cg[["period", "customers", "psi_score", "psi_P_2_last", "psi_P_2_min", "psi_B_1_last", "psi_D_48_last",
               "psi_P_2_mean"]].rename(columns=lambda c: c.replace("psi_", "PSI ").replace("PSI score", "PSI model score"))
    st.dataframe(show.style.format({c: "{:.3f}" for c in show.columns if c.startswith("PSI")} | {"customers": "{:,}"})
                 .background_gradient(cmap="Blues", vmin=0, vmax=0.3, subset=[c for c in show.columns if c.startswith("PSI")]),
                 hide_index=True, use_container_width=True)
    chk = dr["checks"]["b29_what_if"]
    st.caption(f"Reference: training customers as of March 2018. The October 2019 group's score PSI of "
               f"{chk['score_psi_as_is']:.3f} is explained by B_29, which is filled in for every customer from June 2019 "
               f"but missing for {chk['ref_b29_last_missing_share']:.0%} in training: with B_29 set back to missing it is "
               f"{chk['score_psi_b29_missing']:.3f}.")

    st.subheader("Largest shifts among all 1,044 model inputs")
    top = dr["inputs"].head(15)[["feature", "psi 2019-04", "psi 2019-10"]].rename(
        columns={"psi 2019-04": "PSI, last statement 2019-04", "psi 2019-10": "PSI, last statement 2019-10"})
    st.dataframe(top.style.format({c: "{:.2f}" for c in top.columns[1:]}), hide_index=True, use_container_width=True)
    st.caption("These come from changes in how the data was produced, not in customers: B_29 filled in from June 2019, "
               "R_1's small noise removed in the test file, and month-to-month noise of D_121-type features. "
               "Details: reports/drift.md.")

# --------------------------------------------------------------------------- about

with tab_about:
    st.markdown("""
**Data.** American Express *Default Prediction* (Kaggle): monthly card statements, 188 anonymised features,
458,913 labelled customers. The label is whether a customer defaulted within 120 days of their last statement.
Amex kept only 5% of non-defaulters, so the data has 25.9% defaulters against about 1.7% in reality; every
non-defaulter counts 20 times in the real-world numbers on this page.

**Model.** LightGBM on 1,044 per-customer features computed in DuckDB SQL (last value, mean, std, min, max,
last minus previous, statement counts). Customers were split 70/15/15 so none appears in two splits. The threshold
was chosen on validation; the test numbers here were computed once, afterwards.

**Limits.** Costs are assumptions you can change in the sidebar. Labels exist only up to March 2018, so drift in
later months can be measured but not accuracy. SHAP explains what the model does, not what causes default.

The raw data cannot be redistributed, so this app reads files the pipeline writes locally (see README).
""")
