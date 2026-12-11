-- Share of missing values per feature, by statement month and by target.
-- One pass over the table: COLUMNS(lambda ...) expands to one AVG(x IS NULL) per feature
-- column (names like D_39, B_1; S_2 is the date, not a feature), then UNPIVOT turns the
-- wide result (one column per feature) into a long table (one row per feature).

WITH wide AS (
    SELECT date_trunc('month', s.S_2)  AS month,
           l.target,
           COUNT(*)                     AS n_rows,
           AVG((COLUMNS(lambda c: regexp_matches(c, '^[DSPBR]_\d+$') AND c <> 'S_2') IS NULL)::DOUBLE)
    FROM statements_clean AS s
    JOIN labels AS l USING (customer_ID)
    GROUP BY ALL
)
UNPIVOT wide
ON COLUMNS(* EXCLUDE (month, target, n_rows))
INTO NAME feature VALUE missing_rate
ORDER BY feature, month, target;
