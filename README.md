# Amex credit card default prediction

End-to-end default-risk model on the Kaggle *American Express - Default Prediction* data:
SQL feature engineering in DuckDB, a logistic-regression baseline and LightGBM, cost-based
thresholds, SHAP explanations, PSI drift monitoring and a Streamlit dashboard.

Work in progress. The full write-up (results, limitations) is added once the model is built.

## Setup

Requires Python 3.12, [uv](https://docs.astral.sh/uv/), a Kaggle API token in
`~/.kaggle/access_token`, and the competition rules accepted on Kaggle.

```bash
uv sync                                  # create .venv from uv.lock
uv run python -m amex.download           # train.parquet (1.6 GB) + train_labels.csv
uv run python -m amex.db                 # register DuckDB views over the raw files
uv run python -m amex.data_dictionary    # reports/data_dictionary.md
uv run python -m amex.eda                # reports/eda.md tables + reports/figures/eda_*.png
uv run python -m amex.features --sample-pct 10   # dev run: features for 10% of customers
uv run python -m amex.features           # all customers: 458,913 x 1,047 columns (~8 min)
uv run python -m amex.train --model all --sample-pct 10   # dev run of both models
uv run python -m amex.train --model logreg                # baseline (~1 min)
uv run python -m amex.train --model lgbm                  # 3 imbalance variants
uv run python -m amex.evaluate           # validation comparison, bootstrap CIs, chosen model
uv run python -m amex.threshold          # cost-based threshold on validation (costs in config.yaml)
uv run python -m amex.evaluate --split test   # final test evaluation, run once
uv run python -m amex.stability build    # test-customer features as of 11 earlier month-ends (~8 min)
uv run python -m amex.stability score    # performance by as-of month
uv run python -m amex.explain            # SHAP: global importance + highest-risk customers
uv run python -m amex.download --with-test   # Kaggle's unlabelled later months (3.3 GB), for drift
uv run python -m amex.features --source kaggle_test --as-of 2019-10-31 --sample-pct 10   # ~4 min
uv run python -m amex.drift              # PSI by statement month, by customer group, all inputs
uv run streamlit run app/streamlit_app.py   # dashboard at http://localhost:8501
uv run pytest                            # SQL logic, Amex metric, threshold and model helpers
```

Findings so far: [data dictionary](reports/data_dictionary.md), [EDA](reports/eda.md),
[model comparison](reports/models.md), [threshold, test results, stability and SHAP](reports/final_evaluation.md),
[drift monitoring](reports/drift.md), the dashboard (`app/streamlit_app.py`),
[decision log](docs/decisions.md).

The raw data is never committed (Kaggle's rules forbid redistribution); `data/` is gitignored.
