-- The statements that feature queries are allowed to see. Every file in sql/features/
-- reads `feature_source`, never statements_clean directly, so two settings apply everywhere:
--   {as_of}       only statements on or before this date. 2018-03-31 = all history.
--                 Earlier dates rebuild features "as of" that month, for Phase 4's
--                 as-of-month rescoring.
--   {sample_pct}  keep a deterministic {sample_pct}% of customers (100 = everyone). md5 of
--                 the ID is stable across runs and DuckDB versions, unlike hash().
--   {customer_filter}  TRUE, or a filter to one split's customers (Phase 4 rescores only
--                 the test customers at earlier months, ~6x less work than everyone).

CREATE OR REPLACE TEMP VIEW feature_source AS
SELECT *
FROM statements_clean
WHERE S_2 <= DATE '{as_of}'
  AND md5_number(customer_ID) % 100 < {sample_pct}
  AND {customer_filter};
