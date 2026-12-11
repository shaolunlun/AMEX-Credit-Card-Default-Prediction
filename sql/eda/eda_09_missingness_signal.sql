-- Is *being missing* informative? For each feature on the last statement: missing rate,
-- and the default rate among customers where it is missing vs present.
-- A feature that is almost only missing for defaulters (or non-defaulters) is a proxy
-- worth understanding before it is trusted, and tells us not to impute it blindly.

WITH long AS (
    UNPIVOT (
        SELECT target,
               COLUMNS(lambda c: regexp_matches(c, '^[DSPBR]_\d+$') AND c <> 'S_2') IS NULL
        FROM last_statement
    )
    ON COLUMNS(* EXCLUDE (target))
    INTO NAME feature VALUE is_missing
)
SELECT feature,
       AVG(is_missing::DOUBLE)                        AS missing_rate,
       SUM(is_missing::INT)                           AS n_missing,
       AVG(target) FILTER (WHERE is_missing)          AS default_rate_if_missing,
       AVG(target) FILTER (WHERE NOT is_missing)      AS default_rate_if_present
FROM long
GROUP BY feature
ORDER BY feature;
