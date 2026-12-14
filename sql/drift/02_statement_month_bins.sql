-- How many statements of each month fall into each bin of {feature}.
-- bin = number of edges <= value (0 .. number of edges), so bin k holds edges[k-1] <= x < edges[k];
-- the same rule as numpy.searchsorted(edges, x, side='right') in amex.drift.
-- Missing values get their own bin, -1: a change in how often a feature is missing is drift too.

SELECT strftime(S_2, '%Y-%m') AS month,
       CASE WHEN {feature} IS NULL THEN -1
            ELSE len(list_filter({edges}, lambda e: e <= {feature})) END AS bin,
       COUNT(*) AS n
FROM statements_clean
GROUP BY ALL
ORDER BY ALL;
