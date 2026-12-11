-- Each customer's most recent statement, with their label. Most EDA comparisons use this
-- snapshot: it is the information closest to the 120-day default window.
-- ROW_NUMBER() numbers each customer's statements newest-first; QUALIFY keeps row 1.

CREATE OR REPLACE TEMP TABLE last_statement AS
SELECT s.*, l.target
FROM statements_clean AS s
JOIN labels AS l USING (customer_ID)
QUALIFY ROW_NUMBER() OVER (PARTITION BY s.customer_ID ORDER BY s.S_2 DESC) = 1;
