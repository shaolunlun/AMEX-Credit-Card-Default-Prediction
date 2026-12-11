-- Histogram of one feature's last-statement value, split by target.
-- {feature}: column name; {bins}: number of equal-width bins.
-- Bin edges span the 0.5th to 99.5th percentile so a few extreme values do not squash
-- the plot; values outside are clipped into the first/last bin rather than dropped.

WITH v AS (
    SELECT target, {feature}::DOUBLE AS x
    FROM last_statement
    WHERE {feature} IS NOT NULL
),
bounds AS (
    SELECT quantile_cont(x, 0.005) AS lo, quantile_cont(x, 0.995) AS hi FROM v
)
SELECT v.target,
       LEAST(GREATEST(FLOOR((v.x - b.lo) / NULLIF(b.hi - b.lo, 0) * {bins}), 0), {bins} - 1)::INT AS bin,
       ANY_VALUE(b.lo) AS lo,
       ANY_VALUE(b.hi) AS hi,
       COUNT(*)        AS n
FROM v CROSS JOIN bounds AS b
GROUP BY ALL
ORDER BY ALL;
