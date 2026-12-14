# Phase 4: threshold, final test results, stability and SHAP

Produced by `amex.threshold`, `amex.evaluate --split test`, `amex.stability` and
`amex.explain`. Chosen model: LightGBM without reweighting (Phase 3,
[models.md](models.md)). Everything below the threshold section uses the **test split**:
68,837 customers that played no part in training or in any choice. It was scored once,
after the model, the threshold and the costs were fixed.

## 1. Decision threshold from costs

**Cost assumption** (`config.yaml`, `costs:`):
- Approving a customer who then defaults costs **10**.
- Rejecting a customer who would have paid costs **1**.

This is an assumption, not something the data can tell us. A charged-off card loses roughly
its balance; a rejected good customer loses roughly a year of fees and interest margin. Change
the two numbers and rerun `amex.threshold`; the sensitivity table below shows the effect.

**Costs are counted for the real population, not the sample.** Amex kept only 5% of
non-defaulters, so each one here stands for 20 real customers, and the real default rate is
about 1.7% rather than 25.9%. Two adjustments follow:
- **Probabilities:** the model was trained on the sample, so its probabilities are converted
  with Bayes' rule: real odds = sample odds / 20.
- **Costs:** every rejected good customer counts 20 times.

**Is the model calibrated?** On validation, predicted probabilities match observed default
rates closely across 20 groups ([figure](figures/model_02_calibration_valid.png)). With
calibrated probabilities the cheapest rule is known in closed form: flag a customer when
p × 10 > (1 − p) × 1, i.e. p ≥ 1/11 = 0.091. The cheapest threshold found by scanning
validation is **0.097**, close to that. The two agree at every cost ratio tried (table
below), which confirms the probability conversion.

**Chosen threshold: flag when the real-world default probability is at least 0.097**
(found on validation).

![Expected cost and sensitivity](figures/model_03_cost_threshold.png)

How the cost-minimising threshold moves with the cost ratio (LightGBM, validation; full
table in [threshold_sensitivity.csv](threshold_sensitivity.csv)):

| Missed defaulter : rejected good customer | Bayes threshold | Chosen threshold | Customers flagged | Defaulters caught | Precision (real mix) |
|---:|---:|---:|---:|---:|---:|
| 1 : 1 | 0.500 | 0.458 | 0.7% | 28.2% | 71.4% |
| 3 : 1 | 0.250 | 0.284 | 1.4% | 41.7% | 52.5% |
| 5 : 1 | 0.167 | 0.173 | 2.6% | 55.3% | 37.2% |
| **10 : 1** | **0.091** | **0.097** | **4.5%** | **69.1%** | **26.4%** |
| 20 : 1 | 0.048 | 0.046 | 7.8% | 82.0% | 18.1% |
| 50 : 1 | 0.020 | 0.018 | 13.2% | 91.7% | 12.0% |

The more a missed defaulter costs, the lower the threshold: more customers are flagged,
more defaulters are caught, and a smaller share of the flagged customers actually default.

## 2. Final results on the test split

95% CIs from 200 bootstrap resamples of test customers.

| Model | Amex metric | Gini | Top-4% capture | ROC-AUC | PR-AUC (sample) | PR-AUC (real mix) |
|---|---|---:|---:|---:|---:|---:|
| Logistic regression | 0.7085 (0.7019–0.7152) | 0.8803 | 0.5367 | 0.9402 | 0.8401 | 0.3079 |
| **LightGBM** | **0.7891** (0.7832–0.7956) | 0.9217 | 0.6566 | 0.9608 | 0.8968 | 0.4721 |

**At the cost-based threshold** (each model uses its own threshold, chosen on validation):

| Model | Threshold | Customers flagged (real mix) | Recall (defaulters caught) | Precision (real mix) | Precision (sample) | Cost per 1,000 customers |
|---|---:|---:|---:|---:|---:|---|
| Approve everyone | – | 0% | 0% | – | – | 171.7 |
| Logistic regression | 0.080 | 5.8% | 63.6% | 18.8% | 82.2% | 109.7 (107.5–112.5) |
| **LightGBM** | 0.097 | 4.4% | **68.6%** | **26.5%** | 87.8% | **86.6** (84.7–88.8) |

- **Generalisation:** the test results are close to validation (Amex 0.7891 vs 0.7929), so
  tuning on validation did not overfit it noticeably.
- **Against the baseline:** LightGBM is better by **0.081 Amex points** (95% CI 0.075–0.087).
  At the chosen costs it saves **23.1 cost units per 1,000 customers** (95% CI 21.3–25.6),
  while flagging fewer customers and catching more defaulters.
- **Against approving everyone:** the model halves the expected cost of bad decisions,
  from 171.7 to 86.6 per 1,000.
- **Two precision numbers:** among flagged customers, 87.8% default in the sample but 26.5% in
  the real population. Both describe the same decisions; the real-population figure is what a
  lender would see.

## 3. Stability: performance as history is cut off earlier

Every customer's last statement is March 2018, and the label covers the 120 days after it.
To see how performance depends on how recent the data is, the test customers' features were
rebuilt as of each month-end from April 2017 to February 2018. Each rebuild used only the
statements up to that date. The unchanged model then scored them.

![Stability by month](figures/model_04_stability_by_month.png)

| History up to | Months before final | Customers | Median statements | Amex | Amex, same 60,315 customers | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| 2018-03-31 | 0 | 68,837 | 13 | 0.7891 | 0.8117 | 0.9608 |
| 2018-02-28 | 1 | 68,062 | 12 | 0.7662 | 0.7896 | 0.9557 |
| 2017-12-31 | 3 | 66,344 | 10 | 0.7308 | 0.7509 | 0.9473 |
| 2017-09-30 | 6 | 64,202 | 7 | 0.6905 | 0.7057 | 0.9376 |
| 2017-04-30 | 11 | 60,315 | 2 | 0.6362 | 0.6362 | 0.9196 |

All 12 months: [stability_by_month.csv](stability_by_month.csv).

- **Gradual decline:** performance falls by about 0.014 Amex points a month on average, with no sudden
  drop. Most of the loss is in the top-4% capture (0.657 → 0.433); the Gini falls less
  (0.922 → 0.839), and ROC-AUC stays at or above 0.92.
- **Not caused by newer accounts:** restricted to the same 60,315 customers every month, the
  trend is the same.
- **Recency matters most:** losing the single most recent month costs 0.023 Amex points.
  This fits the SHAP results below, where the last statement dominates.
- **Causes are mixed together:** an earlier date means three things at once. The history is
  shorter, the label lies further ahead, and the model sees feature values (for example 2
  statements instead of 13) unlike those it was trained on. This analysis cannot separate
  the three. A model retrained at each as-of date would isolate the first two.

## 4. SHAP explanations

SHAP values from LightGBM's built-in TreeSHAP. Two checks passed: contributions add up to
the raw score (maximum error 1e-13), and they are identical to `shap.TreeExplainer` on 200
customers.

![Global SHAP](figures/model_05_shap_global.png)

On 5,000 random test customers (full list: [shap_global.csv](shap_global.csv)):
- **P_2_last is the strongest single feature**, with 7.2% of total mean |SHAP|. All of P_2's
  aggregates together reach 12.9%.
- **Its effect is monotonic.** A last P_2 near zero or below adds about +1.2 to +1.5 to the
  log-odds of default. The effect falls steadily as P_2 rises and crosses zero near 0.65.
  Above about 0.83 it is flat at about −0.7. That
  matches the EDA: lower P_2 is riskier, AUC 0.917.
- **Importance is spread out.** After P_2, the next source features are D_48 (2.9%), D_39
  (2.6%), B_4 (2.5%) and B_1 (2.3%).
- **By aggregate:** the last value carries 39% of SHAP, mean 17%, min 12%, max 11%, std 11%,
  and last-minus-previous 9%. Gain importance gave the last value 52%. SHAP credits history
  features more, because they shift many predictions by small amounts.

**Highest-risk customers.** Of the 1,000 test customers with the highest scores, 99.8%
actually defaulted. The figure shows the drivers for the top three. All three are driven mainly by a
high D_39 (a delinquency feature: 94, 93 and 63) and a P_2 at or below zero. The top 10 drivers of each of the 1,000 are saved in
`data/explain/top_customers_shap.parquet` for the dashboard.

![Top customers](figures/model_06_shap_top_customers.png)

## Limitations

- **The costs are assumptions.** The sensitivity table shows how decisions change with them,
  but not which ratio is right for a real lender.
- **One period only.** All labels come from one period, ending in March 2018, so the
  stability analysis shows sensitivity to data age, not performance on future customers.
  Phase 5 measures input drift on the unlabelled later-period file.
- **SHAP explains the model, not causes.** A high D_39 is associated with default in this
  model; that does not mean changing D_39 would change a customer's risk.
