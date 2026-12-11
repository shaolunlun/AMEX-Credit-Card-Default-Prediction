# Phase 1: exploratory data analysis

Every number here is computed in DuckDB SQL (`sql/eda/*.sql`); Python only draws the charts.
Reproduce with `uv run python -m amex.eda` (about 90 s). Aggregate tables are in `reports/eda/`.

Scope: all 458,913 labelled customers, before any train/validation/test split. The decisions
taken from it are coarse (which aggregates to build, which near-empty columns to drop). Anything
learned from the data in a finer way, such as feature selection or encodings, will be fitted on
the training split only.

**Default rates below are in-sample.** Amex kept only 5% of non-defaulters, so the 25.9% rate
is far above a real portfolio's. Comparisons *between* groups are still valid. Absolute rates are not.

## 1. Default rate by length of history

![Default rate by number of statements](figures/eda_01_default_rate_by_statements.png)

- Customers with all 13 statements (84%) default at **23.2%**; those with fewer default at **40.3%**.
- The relationship is not monotone: it peaks at 8–11 statements (about 45%) and is lower for 1–3.
- **12,943 customers (2.8%) skipped at least one month**, including half of the 12-statement
  group. So "fewer statements" means a newer account *or* a gap, never a customer who left
  (every last statement is in March 2018).

*For Phase 2:* the number of statements is a feature in its own right. The split will be
stratified by target so each part keeps the same default rate.

## 2. Missing values

![Missing values by group and month](figures/eda_02_missing_by_group_month.png)

| Group | Missing (non-defaulters) | Missing (defaulters) |
|---|---|---|
| Delinquency | 23.6% | 23.1% |
| Balance | 9.0% | 8.1% |
| Risk | 6.9% | 5.9% |
| Spend | 5.9% | 4.4% |
| Payment | 1.6% | 3.5% |

- Missingness is **stable across the 13 months** (Delinquency 22.8–24.2%). Missingness is not
  drifting over time.
- On the last statement, 79 features are always present and **7 are at least 99% missing**
  (B_39, D_108, D_110, D_111, D_73, D_87, D_88). Those 7 carry almost no information.

![Co-missing heatmap](figures/eda_04_comissing_heatmap.png)

Missing values come in **blocks**: groups of features that are missing for exactly the same
customers. Each block probably comes from one data source or product.
D_113–D_125 with D_69, D_83, D_64 and D_68; D_134–D_138 (identical); D_49, D_106 and D_132;
S_3 and S_7 with S_9 and S_27.

![Missing rate defaulters vs non-defaulters](figures/eda_03_missing_default_vs_nondefault.png)

**Missingness is itself predictive.** On the last statement:

| Feature(s) | Missing for | Default rate if missing | Default rate if present |
|---|---|---|---|
| R_9 | 94% | 23.7% | 61.1% |
| R_26 | 89% | 21.8% | 58.9% |
| D_134–D_138 | 96% | 24.6% | 60.2% |
| D_106, D_132 | 89% | 21.9% | 57.1% |
| B_17 | 53% | 9.4% | 44.7% |

These fields look like they are only filled in after something happens (for example, a
delinquency record). *For Phase 2:* keep NULLs as NULLs. LightGBM learns a direction for
missing values, while mean imputation would erase this signal. Logistic regression needs
missing-value indicators instead.

## 3. How key features differ between defaulters and non-defaulters

To pick the "key" features objectively, I computed the **univariate ROC-AUC** of all 177
numeric features on the last statement in SQL. This uses the Mann-Whitney rank-sum formula,
checked against scikit-learn to six decimal places.

![Top single features](figures/eda_05_univariate_auc_top20.png)

- 24 of 177 features reach AUC ≥ 0.80 on their own; 68 are below 0.55 (weak on their own,
  though they may still help in combination).
- Balance features are the most consistently useful (median AUC 0.736). Delinquency has
  the second-strongest feature (D_48, 0.878) but a long weak tail (median 0.577).
- **P_2 is the strongest single feature (AUC 0.917, lower = riskier).**

The six key features are the top two per group in D_, P_ and B_ (present for ≥ 50% of
customers): D_48, D_61, P_2, P_3, B_18, B_7.

![Distributions](figures/eda_06_key_feature_distributions.png)

![Risk curves](figures/eda_07_key_feature_risk_curves.png)

| Feature | Default rate, lowest decile | Default rate, highest decile |
|---|---|---|
| P_2 | 86.9% | 0.3% |
| D_48 | 1.4% | 79.4% |
| B_18 | 62.0% | 2.0% |
| B_7 | 2.7% | 66.7% |
| P_3 | 70.1% | 18.0% (U-shaped: lowest around decile 6–7) |

P_3's U shape suits a tree model. A logistic regression can only fit it as a straight line
unless the feature is binned.

![Trajectories](figures/eda_08_key_feature_trajectories.png)

**Defaulters deteriorate; non-defaulters stay flat.** Over the 12 months before the last
statement, defaulters' average P_2 falls from 0.439 to 0.334 and their D_48 rises from 0.634
to 0.744. Non-defaulters barely move (P_2: 0.743 to 0.741; D_48: 0.272 to 0.277).
*For Phase 2:* the change features (last minus previous, plus mean vs last) carry real
information. Defaulters already look different 12 months before the last statement, so the
as-of-month rescoring in Phase 4 should keep useful signal for earlier months.

## 4. Leakage checks

| Check | Result | Verdict |
|---|---|---|
| Any feature that is almost the label? | Highest single-feature AUC is 0.917 (P_2); none near 1.0 | No sign of target leakage. P_2 is strong but plausible, probably an internal risk score. |
| Does the statement *date* predict default? | Day-of-month default rate ranges 23.0–28.3%; chi-square p = 9e-57, **Cramér's V = 0.028** | Statistically significant only because n is huge; the effect is negligible. S_2 is used only for ordering and as-of cut-offs, never as a feature. |
| Missingness that tracks the outcome | R_9, R_26, D_134–D_138, D_106, D_132, B_17 (table above) | A real signal, recorded before the label window, so not leakage. Watched for drift in Phase 5. |
| Duplicates or unlabelled customers | None (Phase 0) | Clean. |

![Date leakage check](figures/eda_09_leakage_last_statement_day.png)

**The biggest leakage risk is in our own pipeline, not in the columns:**
1. Each customer has about 12 statement rows. A row-level random split would put the same
   customer in train and test, so the split is **by customer_ID**.
2. Anything learned from data is fitted on train only: imputation, scaling, encodings,
   feature selection, the decision threshold and PSI bin edges.
3. Kaggle's unlabelled `test.parquet` is used only for drift monitoring, never for training.
