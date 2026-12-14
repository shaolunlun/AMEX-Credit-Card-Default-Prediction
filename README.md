# Credit card default prediction (American Express data)

An end-to-end default-risk model built on 5.5 million monthly credit card statements from
Kaggle's *American Express - Default Prediction* competition. It covers SQL feature
engineering in DuckDB, a logistic-regression baseline, a LightGBM model, a decision
threshold chosen from business costs, SHAP explanations, drift monitoring with PSI, and a
Streamlit dashboard. Every number below comes from a held-out test set of 68,837 customers
that played no part in training or tuning.

**Headline (test set):** LightGBM scores **0.789** on the competition's Amex metric, against
**0.709** for the logistic-regression baseline (difference +0.081, 95% CI 0.075–0.087). At a
threshold set from a 10:1 cost ratio, it flags **4.4%** of customers and catches **68.6%** of
defaulters. That cuts expected cost per 1,000 customers from 171.7 when everyone is approved,
and from 109.7 with the baseline, to **86.6**.

## The problem

Each month a card issuer must decide which customers are likely to stop paying. A customer
"defaults" if they have not paid their balance within 120 days of their latest statement.
There are two ways to get it wrong, and they cost different amounts. Approving a customer
who then defaults loses money. Rejecting a customer who would have paid loses their business.
So the model needs two things: a good **ranking** of customers by risk, and a **cut-off**
on that ranking that minimises the total cost of mistakes.

## Data

| | |
|---|---|
| Statements (customer × month) | 5,531,451, March 2017 to March 2018 |
| Customers | 458,913, about 12 statements each |
| Raw columns | 188 anonymised fields in five groups: delinquency, spend, payment, balance, risk |
| Default rate in the file | 25.9%. Amex kept only 5% of non-defaulters, so the real-world rate is about 1.7% |

The raw data is not in this repository, because Kaggle's rules forbid redistributing it.
`amex.download` fetches it with your own Kaggle token: the competition's labels, and a
community parquet version of the statements (raddar's integer-typed conversion).

## Approach

1. **Features in SQL.** DuckDB turns each customer's statement history into one row of
   1,044 inputs: for each field, the last value, mean, standard deviation, minimum, maximum,
   last minus previous, and the number of statements. There is one `.sql` file per step,
   using window functions, and it runs in about 8 minutes on a laptop with a 4 GB memory cap.
2. **Split by customer.** The data is split 70/15/15 into train, validation and test
   (321,240 / 68,836 / 68,837 customers), stratified by default. No customer appears in more
   than one split. Everything learned from data, from imputation to the threshold to the PSI
   bins, is fitted on train or validation only.
3. **Baseline, then LightGBM.**
   - The baseline is a logistic regression on 25 inputs built from 12 fields chosen on train.
   - LightGBM uses all 1,044 inputs, with early stopping on validation.
   - Three ways of handling the class imbalance were compared with paired bootstrap CIs.
     None beat plain training by a margin the CIs could support, so the model uses no
     reweighting.
4. **Threshold from costs.** Costs live in `config.yaml`. The default assumes approving a
   defaulter costs 10 times as much as rejecting a good customer. Scores are first corrected
   back to the real-world default rate. The threshold that minimises cost on validation
   (0.097) matches decision theory's prediction for a calibrated model (1/11 = 0.091), and
   a sensitivity table shows how it moves as the cost ratio changes.
5. **Explain and monitor.**
   - SHAP values give global feature importance, plus each high-risk customer's top drivers.
   - PSI tracks input and score drift by statement month and by customer group, including
     Kaggle's unlabelled later months (to October 2019).

## Results

Test set: 68,837 customers, evaluated once, after every choice was made on validation.
95% bootstrap CIs are in brackets.

| Metric | Logistic regression | LightGBM |
|---|---|---|
| **Amex metric** (competition score) | 0.709 [0.702–0.715] | **0.789** [0.783–0.796] |
| Normalised Gini | 0.880 | 0.922 |
| Defaulters captured in the riskiest 4% | 53.7% | 65.7% |
| ROC-AUC | 0.940 | 0.961 |
| PR-AUC at the real-world default rate | 0.308 | 0.472 |
| Threshold (real-world default probability) | 0.080 | 0.097 |
| Customers flagged | 5.8% | 4.4% |
| Recall: defaulters caught | 63.6% | 68.6% |
| Precision at the real-world default rate | 18.8% | 26.5% |
| **Expected cost per 1,000 customers** (approve everyone: 171.7) | 109.7 [107.5–112.5] | **86.6** [84.7–88.8] |

- **LightGBM is better on every metric.** On the Amex metric it gains +0.081 (95% CI
  0.075–0.087). It lowers expected cost by 23.1 per 1,000 customers (95% CI 21.3–25.6), which
  is 21% less than the baseline and half the cost of approving everyone. Accuracy is not
  reported, because a model that approves everyone would score 98% in the real world.
- **Precision reads low because defaults are rare.** In the real population, 26.5% of
  flagged customers default, against 1.7% overall: 15 times the base rate. On Kaggle's
  sample, which has fewer non-defaulters, the same rule gives 87.8% precision.
- **Performance depends on history length.** With statements only up to April 2017 (a median
  of 2 per customer), the same test customers score 0.636. With the full year they score 0.789.
- **What drives the score.** The P_2 field (probably an internal risk score) accounts for
  12.9% of total SHAP importance, followed by balance and delinquency fields. Of the 1,000
  highest-scored test customers, 99.8% defaulted.
- **Drift.** The five most important fields stay below PSI 0.1 (stable) in every month from
  March 2017 to October 2019. The score's PSI is 0.003 for customers whose last statement is
  in April 2019 and 0.066 for October 2019. That October shift traces to one field, B_29: it
  was missing on over 90% of statements until May 2019, then present on all of them. Setting
  it back to missing brings the score PSI to 0.005.

![Expected cost by threshold](reports/figures/model_03_cost_threshold.png)

![Global SHAP importance](reports/figures/model_05_shap_global.png)

Full write-ups:
- [Model comparison on validation](reports/models.md)
- [Threshold, test results, stability and SHAP](reports/final_evaluation.md)
- [Drift monitoring](reports/drift.md)
- [EDA and leakage checks](reports/eda.md)
- [Data dictionary](reports/data_dictionary.md)
- [Decision log with reasons and alternatives](docs/decisions.md)

## Dashboard

`uv run streamlit run app/streamlit_app.py` opens a local dashboard with four tabs:

- **Highest-risk customers.** The 1,000 riskiest test customers, or the 500 closest to the
  threshold. Each has a SHAP chart of what drove their score, adding up to the probability.
- **Threshold and cost.** A threshold slider showing recall, precision, share flagged and
  expected cost. The two costs can be edited to see where the cheapest threshold moves.
- **Drift (PSI).** PSI by statement month for any field, and by customer group for the
  model's inputs and score.
- **About the data.**

![Dashboard: headline metrics, the highest-risk test customers, and the SHAP drivers behind one customer's score](reports/figures/dashboard.png)

## Limitations

- **The costs are assumptions.** The 10:1 ratio is illustrative. The sensitivity table and
  the dashboard show how the decision changes with it, but a real lender would set it from
  loss and margin data.
- **One labelled period.** All labels come from customers observed up to March 2018. The
  test set measures performance on unseen *customers* from the same period, not on future
  months. For later months PSI can show that inputs moved, but not whether accuracy fell.
- **This test split is not the Kaggle leaderboard.** The numbers come from a held-out
  15% of the labelled training file, so they are not comparable with leaderboard scores.
- **Anonymised features.** Field meanings are unknown beyond their group, so the
  explanations show *which* fields matter, not *why* in business terms.
- **SHAP explains the model, not causes.** A field that pushes the score up is associated
  with default in this model; changing it would not necessarily change a customer's risk.
- **Not production-ready.** Before credit officers used it, it would need versioned
  models, alerting on drift, an audit trail, and reason codes that meet adverse-action rules.

## How to run

Requires Python 3.12, [uv](https://docs.astral.sh/uv/), a Kaggle API token in
`~/.kaggle/access_token`, and the competition rules accepted on Kaggle. The full pipeline
fits in about 4 GB of free memory. Seeds are fixed in `config.yaml`, and each stage is one
command that reads the previous stage's outputs:

```bash
uv sync                                  # create .venv from uv.lock
uv run python -m amex.download           # train.parquet (1.6 GB) + train_labels.csv
uv run python -m amex.db                 # register DuckDB views over the raw files
uv run python -m amex.data_dictionary    # reports/data_dictionary.md
uv run python -m amex.eda                # reports/eda.md tables + reports/figures/eda_*.png
uv run python -m amex.features           # all customers: 458,913 x 1,047 columns (~8 min)
uv run python -m amex.train --model logreg                # baseline (~1 min)
uv run python -m amex.train --model lgbm                  # 3 imbalance variants (~10 min)
uv run python -m amex.evaluate           # validation comparison, bootstrap CIs, chosen model
uv run python -m amex.threshold          # cost-based threshold on validation (costs in config.yaml)
uv run python -m amex.evaluate --split test   # final test evaluation, run once
uv run python -m amex.stability build    # test-customer features as of 11 earlier month-ends (~8 min)
uv run python -m amex.stability score    # performance by as-of month
uv run python -m amex.explain            # SHAP: global importance + per-customer drivers
uv run python -m amex.download --with-test   # Kaggle's unlabelled later months (3.3 GB), for drift
uv run python -m amex.features --source kaggle_test --as-of 2019-10-31 --sample-pct 10   # ~4 min
uv run python -m amex.drift              # PSI by statement month, by customer group, all inputs
uv run streamlit run app/streamlit_app.py   # dashboard at http://localhost:8501
uv run pytest                            # 40 tests
```

For a quick development run on 10% of customers, add `--sample-pct 10` to
`amex.features` and `amex.train`.

**Tests** (`tests/`, 40 in total) cover:
- the Amex metric against a hand-checked example and a naive reimplementation;
- the feature SQL on small hand-made tables;
- the cost curve against a hand-computed table;
- PSI against a hand-computed value, and SQL binning against NumPy binning;
- the model helpers;
- the dashboard's numbers against the saved test results.

## Repository layout

```
config.yaml        seeds, paths, model settings, costs
sql/               one DuckDB query per file: cleaning, EDA, features, drift
src/amex/          pipeline stages (download, features, train, evaluate, threshold, explain, drift)
app/               Streamlit dashboard
tests/             pytest suite
reports/           write-ups, figures and result tables produced by the pipeline
docs/decisions.md  every decision, the reason, and what it looks like in the data
```
