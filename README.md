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
```

Findings so far: [data dictionary](reports/data_dictionary.md), [EDA](reports/eda.md).

The raw data is never committed (Kaggle's rules forbid redistribution); `data/` is gitignored.
