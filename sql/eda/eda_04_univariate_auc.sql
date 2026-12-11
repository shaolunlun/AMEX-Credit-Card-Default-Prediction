-- Univariate ROC-AUC of every numeric feature on the last statement: how well does the
-- feature alone rank defaulters above non-defaulters? 0.5 = no signal; below 0.5 means
-- *lower* values go with default (the feature is protective when high).
--
-- AUC = P(random defaulter's value > random non-defaulter's value) + 0.5 * P(tie),
-- i.e. the Mann-Whitney U statistic scaled to [0, 1]. Computed without sorting rows:
--   1. count defaulters (pos) and non-defaulters (neg) at each distinct value,
--   2. a running SUM window gives the non-defaulters strictly below each value,
--   3. AUC = sum(pos * (neg_below + 0.5 * neg_at_value)) / (total_pos * total_neg).
-- UNPIVOT drops NULLs, so each AUC is on the customers where that feature is present.
-- Class subsampling does not bias AUC: it compares the two classes' distributions.
-- {categorical} (a list literal) is excluded: integer category codes have no order.

WITH long AS (
    UNPIVOT (
        SELECT target,
               COLUMNS(lambda c: regexp_matches(c, '^[DSPBR]_\d+$')
                                 AND c <> 'S_2'
                                 AND NOT list_contains({categorical}, c))::DOUBLE
        FROM last_statement
    )
    ON COLUMNS(* EXCLUDE (target))
    INTO NAME feature VALUE x
),
counts AS (
    SELECT feature, x,
           SUM(target)::DOUBLE              AS pos,
           (COUNT(*) - SUM(target))::DOUBLE AS neg
    FROM long
    GROUP BY feature, x
),
running AS (
    SELECT *,
           COALESCE(SUM(neg) OVER (PARTITION BY feature ORDER BY x
                                   ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING), 0) AS neg_below
    FROM counts
)
SELECT feature,
       SUM(pos + neg)                                         AS n_present,
       SUM(pos)                                               AS n_pos,
       SUM(neg)                                               AS n_neg,
       SUM(pos * (neg_below + 0.5 * neg)) / (SUM(pos) * SUM(neg)) AS auc
FROM running
GROUP BY feature
ORDER BY ABS(auc - 0.5) DESC;
