-- Leakage check: does the *date* of the last statement predict default?
-- All last statements fall in March 2018, so the day of the month is the only date
-- information left (and it also fixes the weekday). If the default rate swung strongly
-- with it, the date would be acting as a proxy for how the sample was assembled rather
-- than for customer behaviour, and S_2 must not be used as a raw feature.

WITH last AS (
    SELECT customer_ID, MAX(S_2) AS last_s2
    FROM statements_clean
    GROUP BY customer_ID
)
SELECT day(last_s2)       AS day_of_month,
       dayname(last_s2)   AS weekday,
       COUNT(*)           AS customers,
       AVG(l.target)      AS default_rate
FROM last
JOIN labels AS l USING (customer_ID)
GROUP BY ALL
ORDER BY day_of_month;
