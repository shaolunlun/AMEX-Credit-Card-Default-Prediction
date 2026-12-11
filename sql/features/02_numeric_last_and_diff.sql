-- Value on the last statement, and the change since the statement before it.
-- One window, w = each customer's statements newest-first:
--   ROW_NUMBER() OVER w = 1     -> the last statement (QUALIFY keeps only that row)
--   LEAD(x) OVER w              -> the next row in newest-first order, i.e. the previous
--                                  statement, so x - LEAD(x) = last minus previous.
-- Using one ordering for both avoids sorting 5.5M rows twice.
-- The diff is NULL when the customer has one statement, or when either of the two values
-- is missing (strictly "the difference between the last two statements").
-- "last" keeps NULL if the last statement is missing that value: missingness is a signal.

SELECT customer_ID,
       COLUMNS({numeric})::FLOAT                                              AS '\0_last',
       (COLUMNS({numeric})::FLOAT - LEAD(COLUMNS({numeric})::FLOAT) OVER w)  AS '\0_diff'
FROM feature_source
WINDOW w AS (PARTITION BY customer_ID ORDER BY S_2 DESC)
QUALIFY ROW_NUMBER() OVER w = 1;
