-- Register the raw files as DuckDB views. A view stores only the query, not the data:
-- DuckDB streams the parquet file on demand, reading just the columns and row groups a
-- query needs. That is what keeps a 5.5M-row x 190-column table usable on a laptop.
-- {statements_parquet} and {labels_csv} are filled in by amex.db. The statements file is
-- train.parquet, or Kaggle's unlabelled test.parquet when building drift features (Phase 5).

-- One row per customer per monthly statement.
CREATE OR REPLACE VIEW statements AS
SELECT *
FROM read_parquet('{statements_parquet}');

-- One row per customer: target = 1 if the customer defaulted within 120 days of
-- their last statement.
CREATE OR REPLACE VIEW labels AS
SELECT customer_ID, CAST(target AS TINYINT) AS target
FROM read_csv('{labels_csv}', header = true,
              columns = {'customer_ID': 'VARCHAR', 'target': 'TINYINT'});
