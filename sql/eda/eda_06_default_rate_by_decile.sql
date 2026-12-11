-- Default rate by decile of one feature's last-statement value (the "risk curve").
-- NTILE(10) splits the customers with a value present into 10 equal-sized groups, low to
-- high. Customers with the value missing form their own row (decile NULL): missingness
-- can carry signal of its own.

WITH ranked AS (
    SELECT target,
           {feature}::DOUBLE AS x,
           CASE WHEN {feature} IS NOT NULL
                THEN NTILE(10) OVER (PARTITION BY {feature} IS NULL ORDER BY {feature})
           END AS decile
    FROM last_statement
)
SELECT '{feature}'  AS feature,
       decile,
       COUNT(*)     AS customers,
       MIN(x)       AS x_min,
       MAX(x)       AS x_max,
       AVG(target)  AS default_rate
FROM ranked
GROUP BY decile
ORDER BY decile NULLS LAST;
