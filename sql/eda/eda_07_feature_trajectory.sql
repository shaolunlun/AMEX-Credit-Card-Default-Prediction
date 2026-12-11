-- Average of selected features by months before the last statement, defaulters vs not.
-- Shows whether defaulters drift away from non-defaulters gradually or suddenly.
-- ROW_NUMBER() over each customer's statements, newest first, gives 0 = last statement,
-- 1 = the one before, ... ; {features} is a list literal such as ['P_2', 'D_48'].

WITH numbered AS (
    SELECT customer_ID,
           COLUMNS({features}),
           ROW_NUMBER() OVER (PARTITION BY customer_ID ORDER BY S_2 DESC) - 1 AS months_before_last
    FROM statements_clean
),
wide AS (
    SELECT l.target,
           n.months_before_last,
           COUNT(*) AS n_rows,
           AVG(COLUMNS({features}))
    FROM numbered AS n
    JOIN labels AS l USING (customer_ID)
    GROUP BY ALL
)
UNPIVOT wide
ON COLUMNS(* EXCLUDE (target, months_before_last, n_rows))
INTO NAME feature VALUE mean_value
ORDER BY feature, target, months_before_last;
