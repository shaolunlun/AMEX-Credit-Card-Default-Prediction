-- History length. EDA: customers with fewer than 13 statements default far more often
-- (40.3% vs 23.2%), and 2.8% of customers skipped a month.
--   n_statements    statements up to the as-of date
--   months_spanned  calendar months from first to last statement; > n_statements = a gap

SELECT customer_ID,
       COUNT(*)::SMALLINT                                       AS n_statements,
       (date_diff('month', MIN(S_2), MAX(S_2)) + 1)::SMALLINT   AS months_spanned
FROM feature_source
GROUP BY customer_ID;
