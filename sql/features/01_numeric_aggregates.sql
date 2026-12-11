-- Per-customer summary of each numeric feature over all its statements:
-- mean, standard deviation, min and max. {numeric} is a list literal of column names.
-- COLUMNS({numeric}) expands to one expression per column; AS '\0_mean' names each output
-- after its source column (\0 = the original name), e.g. P_2 -> P_2_mean.
-- Aggregates skip NULLs, so a missing month does not count as a value. STDDEV_SAMP is NULL
-- for a customer with a single non-missing value (one value has no spread).
-- Cast to FLOAT (4 bytes) to halve the size of the ~700 resulting columns.

SELECT customer_ID,
       AVG(COLUMNS({numeric}))::FLOAT          AS '\0_mean',
       STDDEV_SAMP(COLUMNS({numeric}))::FLOAT  AS '\0_std',
       MIN(COLUMNS({numeric}))::FLOAT          AS '\0_min',
       MAX(COLUMNS({numeric}))::FLOAT          AS '\0_max'
FROM feature_source
GROUP BY customer_ID;
