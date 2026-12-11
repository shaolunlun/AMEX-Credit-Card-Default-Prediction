-- Customer-level train / validation / test split, stratified by target.
-- Split by customer, never by statement row: each customer has ~12 rows, and a row-level
-- split would put the same person in train and test (leakage).
-- Stratified: within each target class, customers are put in a pseudo-random but fixed
-- order (md5 of ID + {seed}), then the first {train_frac} go to train, the next
-- {valid_frac} to validation, the rest to test. Every split gets the same default rate,
-- and the assignment is identical on every run and machine.

WITH ordered AS (
    SELECT customer_ID,
           target,
           ROW_NUMBER() OVER (PARTITION BY target ORDER BY md5(customer_ID || '{seed}')) AS rn,
           COUNT(*)     OVER (PARTITION BY target)                                       AS n_class
    FROM labels
)
SELECT customer_ID,
       target,
       CASE
           WHEN rn <= ROUND(n_class * {train_frac})                  THEN 'train'
           WHEN rn <= ROUND(n_class * ({train_frac} + {valid_frac})) THEN 'valid'
           ELSE 'test'
       END AS split
FROM ordered;
