-- Default rate by number of statements per customer.
-- Every customer's last statement is in March 2018, so fewer statements means a shorter
-- history (a newer account) or a gap (a skipped month), never a customer who left early.
-- months_spanned > n_statements flags a gap.

WITH per_customer AS (
    SELECT customer_ID,
           COUNT(*)                                     AS n_statements,
           date_diff('month', MIN(S_2), MAX(S_2)) + 1   AS months_spanned
    FROM statements_clean
    GROUP BY customer_ID
)
SELECT p.n_statements,
       COUNT(*)                                         AS customers,
       SUM(l.target)                                    AS defaulters,
       AVG(l.target)                                    AS default_rate,
       SUM((p.months_spanned > p.n_statements)::INT)    AS customers_with_gaps
FROM per_customer AS p
JOIN labels AS l USING (customer_ID)
GROUP BY p.n_statements
ORDER BY p.n_statements;
