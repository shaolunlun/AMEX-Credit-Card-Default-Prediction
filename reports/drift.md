# Phase 5: drift monitoring with PSI

Produced by `uv run python -m amex.drift`. Tables: [drift_statement_months.csv](drift_statement_months.csv),
[drift_customers.csv](drift_customers.csv), [drift_all_inputs.csv](drift_all_inputs.csv),
[drift_checks.json](drift_checks.json).

## Method

**Population Stability Index:** PSI = Σ (a − e) · ln(a / e) over bins.
- **e and a:** the reference and comparison shares of each bin.
- **Bins:** the deciles of the reference distribution, fixed once and reused for every
  comparison, plus one bin for missing values, so a change in missingness counts as drift.
- **Empty bins:** shares are floored at 0.0001.
- **Rule of thumb:** below 0.1 is stable, 0.1–0.25 is a moderate shift, above 0.25 is a
  significant shift.
- **Tests:** PSI and the binning are unit-tested against a hand-checked example, and the SQL
  binning is checked against the Python binning (`tests/test_drift.py`).

**Data.** The labelled data ends in March 2018. Kaggle's **test.parquet** continues from
April 2018 to October 2019, without labels, so it can show drift but not accuracy. It holds
two groups of customers whose last statement is in April 2019 (467,966) or October 2019
(456,655). Each group has about 13 months of history, like the training data. Features for
a 10% sample of them (91,938 customers) were built with the same SQL as for training.

The comparison is made at two levels:
1. **Statement months.** Raw values of features on every monthly statement, March 2017 to
   October 2019, against the March 2018 statements. These are the last statements that the
   model's `*_last` inputs come from. Computed in DuckDB (`sql/drift/`).
2. **Customers.** The model's inputs and its score, against **training customers as of
   March 2018**: the 32,303 in the 10% sample, i.e. what the model learned from.

## Results

### Statement months: no drift in the features that matter most

The five source features with the largest SHAP importance (P_2, D_48, D_39, B_4 and B_1) stay
**below 0.1 in every month** of both files. The largest value is 0.084 (D_39, March 2017).

![PSI by statement month](figures/model_07_psi_statement_months.png)

The pattern repeats rather than grows. PSI is highest at the start of each group's 13-month
window (2017-03, 2018-04, 2019-05) and falls to about 0 at each group's final month (2018-03,
2019-04, 2019-10). This follows where a statement sits in the window, not the calendar.
Amex picked customers by their last statement, and defaulters deteriorate towards it
(Phase 1: defaulters' mean P_2 falls from 0.439 to 0.334), so earlier months look healthier.
Measured at the same point in the window, October 2019 looks like March 2018: P_2 has PSI
0.005.

### Customers: the score is stable, with one explained exception

![PSI by customer group](figures/model_08_psi_customers.png)

| Compared with training customers, March 2018 | Customers | PSI of score | Largest PSI of the 5 key inputs | Mean score |
|---|---:|---:|---:|---:|
| Held-out test customers, March 2018 (noise floor) | 68,837 | 0.001 | 0.001 | 0.258 |
| Held-out test customers, history up to Feb 2018 | 68,062 | 0.004 | 0.002 | 0.252 |
| Held-out test customers, history up to Dec 2017 | 66,344 | 0.023 | 0.011 | 0.235 |
| Held-out test customers, history up to Sep 2017 | 64,202 | 0.068 | 0.036 | 0.209 |
| Held-out test customers, history up to Apr 2017 | 60,315 | **0.211** | 0.152 (P_2_min) | 0.174 |
| Kaggle test, last statement April 2019 | 46,700 | 0.003 | 0.003 | 0.249 |
| Kaggle test, last statement October 2019 | 45,238 | **0.066** | 0.006 | 0.249 |

(The reference's own mean score is 0.258.)

- **Noise floor:** held-out customers at the same date show PSI of 0.001 or less. That is how
  much PSI moves from sampling alone.
- **Shorter histories:** scoring with older, shorter histories shifts the score more and
  more, up to a moderate **0.211** with history up to April 2017. Most of that is P_2_min: the
  minimum over 2 statements is higher than over 13. This is the input side of the Phase 4
  stability decline.
- **April 2019 group:** no drift at all in the score (0.003), 13 months after training.
- **October 2019 group:** the five key inputs are still stable (≤ 0.006), but the score has
  PSI **0.066**. That is still under 0.1, but 20 times the other group. The scan below
  explains it.

### Scan of all 1,044 model inputs: three data-pipeline changes

Checking only the top features would have missed this. Across all 1,044 inputs,
**35 (April 2019 group) and 46 (October 2019 group) have PSI above 0.25**. They come from only
14 and 16 source features, and most are `diff` and `std` inputs, which measure month-to-month
movement. The causes:

| Source | Largest PSI | What changed | Effect on the model |
|---|---:|---|---|
| **B_29** | 11.3 | Missing on 92–94% of statements in every month up to May 2019; **present on every statement from June 2019** | Explains the October group's score shift. With the 6 B_29 inputs set back to missing, the score PSI falls from **0.066 to 0.005**. B_29 carries 0.5% of SHAP importance |
| **R_1** | 7.7 | Changes exactly at the file boundary, April 2018. In training, small values carry noise of 0.0006–0.009; in test.parquet they are **exactly 0**. Large values are unchanged (95th percentile ~0.50 in both) | **187 of the model's 352 splits** on R_1's last, min, max and mean inputs fall inside that 0–0.01 band, i.e. they split on noise. Yet the score PSI of the April 2019 group is only 0.003, so the overall effect is small. R_1 carries 2.1% of SHAP importance |
| **D_121** (and D_115, D_118, D_119) | 1.9 | Values are unchanged (median 0.595 vs 0.602), but the **month-to-month noise is larger** in the test file. The std across statements has median 0.0068 in training vs 0.0083 | Only the `std` and `diff` inputs move. D_121 carries 0.8% of SHAP importance |

The same file-level difference shows up in the column types. D_59 is stored as an 8-bit
integer in train.parquet but a 16-bit integer in test.parquet, with values up to 968 against a
maximum of 108 in training. D_86 contains −1 (missing) only in test.parquet; it is now treated
as missing like every other −1.

## What this means

- **For this model,** the population it scores in 2019 looks like the one it was trained on,
  in the features and the score. The October 2019 group's moderate score shift has one
  identified cause, B_29, with a measured size.
- **For monitoring in production:**
  - **Scan every input, not just the important ones.** The biggest shifts were in inputs with
    small importance.
  - **Go from a large PSI to the raw data.** Here the large values were changes in how data
    was produced (filled-in fields, removed noise, changed types). Real changes in customers
    would look different. A data contract on the feature pipeline would catch these before
    the model sees them.
  - **Make the model robust to them.** Rounding R_1 (and similar noisy features) before
    training would stop the model splitting on noise.
- **Limits:**
  - Without labels for the later months, PSI shows that the inputs moved, not whether
    accuracy fell.
  - The October 2019 group's 0.066 is below the usual alert level, so a monitor using only the
    rule of thumb would not have flagged it.
  - Both Kaggle groups are 10% samples (about 46,000 customers each), and the reference is a
    10% sample of training customers. At these sizes sampling noise in PSI is about 0.001.
