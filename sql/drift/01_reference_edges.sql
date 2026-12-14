-- Bin edges for {feature}: its deciles on the reference month's statements, March 2018,
-- the month every training customer's last statement (the *_last features) comes from.
-- quantile_disc returns values that actually occur, so integer-coded features keep integer
-- edges; repeated edges (a feature with many equal values) are dropped by list_distinct.

SELECT list_sort(list_distinct(
           quantile_disc({feature}, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]))) AS edges
FROM statements_clean
WHERE S_2 BETWEEN DATE '{ref_start}' AND DATE '{ref_end}';
