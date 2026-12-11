-- Categorical features ({categorical}: integer codes whose order means nothing).
-- Mean/std/min/max of a code is meaningless, so instead:
--   <col>_last     the category on the last statement (NULL if missing there)
--   <col>_nunique  how many different categories the customer has had (a change of
--                  category, e.g. of product or status, may itself be a signal)

WITH last_row AS (
    SELECT customer_ID,
           COLUMNS({categorical}) AS '\0_last'
    FROM feature_source
    QUALIFY ROW_NUMBER() OVER (PARTITION BY customer_ID ORDER BY S_2 DESC) = 1
),
n_unique AS (
    SELECT customer_ID,
           COUNT(DISTINCT COLUMNS({categorical}))::SMALLINT AS '\0_nunique'
    FROM feature_source
    GROUP BY customer_ID
)
SELECT *
FROM last_row
JOIN n_unique USING (customer_ID);
