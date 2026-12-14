-- Phase 5 drift: one view over BOTH statement files, so a single query can follow a
-- feature from the first training month (2017-03) to the last test month (2019-10).
-- union_by_name widens types that differ between the files (D_59 is TINYINT in train but
-- SMALLINT in test, with values up to 968 vs 108 in train: itself a sign of an encoding change).
-- Same columns in both files (checked in Phase 5). amex.drift then runs
-- 01_statements_clean.sql on top of this view, so -1 becomes NULL exactly as in training.
-- Runs in a throwaway in-memory database: the project's `statements` view is untouched.

CREATE OR REPLACE VIEW statements AS
SELECT * FROM read_parquet(['{train_parquet}', '{test_parquet}'], union_by_name = true);
