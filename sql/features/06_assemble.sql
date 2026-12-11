-- One row per customer: split, target and every feature block, joined on customer_ID.
-- The blocks were written to parquet first ({counts}, {numeric_agg}, ...), so this join
-- streams from disk instead of holding ~1,000 columns of intermediate results in memory.
-- INNER JOIN on the split table: every customer in the blocks has a label (checked in Phase 0).

SELECT sp.split,
       sp.target,
       c.*,
       la.* EXCLUDE (customer_ID),
       ag.* EXCLUDE (customer_ID),
       ca.* EXCLUDE (customer_ID)
FROM read_parquet('{counts}')      AS c
JOIN read_parquet('{last_diff}')   AS la USING (customer_ID)
JOIN read_parquet('{numeric_agg}') AS ag USING (customer_ID)
JOIN read_parquet('{categorical}') AS ca USING (customer_ID)
JOIN read_parquet('{splits}')      AS sp USING (customer_ID)
ORDER BY c.customer_ID;
