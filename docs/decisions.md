# Decision log

Every significant choice in this project: what was decided, why, what else was considered,
and an example of what it looks like. Each phase ends with interview questions and short
model answers. Updated at the end of every phase.

Examples use real *aggregate* numbers from `reports/`. Where an example would need raw rows,
a small **toy** example is used instead: Kaggle's rules forbid redistributing the data.

**Contents:** [Phase 0: setup and data](#phase-0-setup-and-data) ·
[Phase 1: EDA in SQL](#phase-1-eda-in-sql) ·
[Phase 2: feature engineering and split](#phase-2-feature-engineering-and-split) ·
[Phase 3: metric, baseline and LightGBM](#phase-3-metric-baseline-and-lightgbm) ·
[Phase 4: threshold, test results, stability and SHAP](#phase-4-threshold-test-results-stability-and-shap) ·
[Phase 5: drift monitoring with PSI](#phase-5-drift-monitoring-with-psi) ·
[Phase 6: Streamlit dashboard](#phase-6-streamlit-dashboard) ·
[Phase 7: README, cleanup and resume bullets](#phase-7-readme-cleanup-and-resume-bullets) ·
[Possible next steps](#possible-next-steps)

**How to study it.** Each phase reads on its own. For a first pass, read each phase's
headline paragraph and its interview questions, then come back to the numbered decisions
for the reasons. The "Problems hit" tables make good answers to "tell me about a challenge".
Numbers in brackets such as (2.10) point to the decision where a fact was first established.

**The numbers to know by heart** (test set, 68,837 customers, unless stated):

| Topic | Number |
|---|---|
| Data | 5,531,451 statements, 458,913 customers, 188 raw fields → 1,044 model inputs |
| Default rate | 25.9% in Kaggle's file; about 1.7% in the real world (non-defaulters sampled at 5%) |
| Split | 70/15/15 by customer: 321,240 / 68,836 / 68,837 |
| Amex metric | LightGBM 0.789 [0.783–0.796] vs logistic regression 0.709; difference +0.081 [0.075–0.087] |
| ROC-AUC | 0.961 vs 0.940 |
| Threshold | 0.097 real-world probability, chosen on validation at costs 10 : 1 (Bayes rule: 1/11 = 0.091) |
| At the threshold | 4.4% flagged, recall 68.6%, precision 26.5% at the real-world mix (87.8% on Kaggle's sample) |
| Cost per 1,000 | 86.6 vs 109.7 for the baseline and 171.7 for approving everyone |
| Stability | Amex 0.636 with history only to April 2017 → 0.789 with the full year |
| SHAP | P_2 carries 12.9% of total importance; 99.8% of the 1,000 highest-scored customers defaulted |
| Drift | Score PSI 0.003 (April 2019 group) and 0.066 (October 2019, traced to B_29; 0.005 without it) |

---

## Phase 0: setup and data

### 0.1 Package manager: uv with a lockfile

- **Decision:** a uv project (Python 3.12) with every dependency pinned in `uv.lock`; code is an
  installable package in `src/amex/`.
- **Why:** anyone, including a reviewer or a future me, gets the exact same library versions
  with one command, so results reproduce. The `src/` layout means imports work the same in
  scripts, tests and the Streamlit app.
- **Alternatives:** plain `venv` + `requirements.txt` (works, but pins only top-level packages
  unless you remember `pip freeze`); conda (heavier, slower).
- **Example:**
  ```bash
  uv sync                          # recreates .venv exactly from uv.lock
  uv run python -m amex.download   # runs inside that environment
  ```

### 0.2 One command per stage: `python -m amex.<stage>`, not a Makefile

- **Decision:** each stage is a module with a `main()`, run as `uv run python -m amex.<stage>`.
- **Why:** `make` is not installed on this Windows machine and would be an extra install for
  any Windows reviewer. `python -m` works the same on every OS.
- **Example:** `amex.download` → `amex.db` → `amex.data_dictionary` → `amex.eda`.

### 0.3 Data source: community parquet, not the raw 16 GB CSV

- **Decision:** features from `raddar/amex-data-integer-dtypes-parquet-format` (`train.parquet`,
  1.6 GB); labels from the competition's own `train_labels.csv`.
- **Why:** the raw `train_data.csv` is 16.4 GB of text. Parquet is columnar and compressed: a
  query that needs 3 columns reads only those 3. The community version also reversed the small
  random noise Amex added to anonymise the data, so 95 features fit in 1–2-byte integers.
- **Trade-off:** we depend on a third party's preprocessing. Mitigation: row and customer
  counts were checked against the official labels (458,913 customers, every one labelled,
  no duplicates).
- **Example:**

  | File | Size |
  |---|---|
  | `train_data.csv` (raw, not used) | 16,393 MB |
  | `train.parquet` (used) | 1,638 MB |

### 0.4 Kaggle's test set: not for modelling, only for drift *(your decision)*

- **Decision:** model on the labelled `train.parquet` only, with our own customer-level
  train/validation/test split. Kaggle's `test.parquet` (3.3 GB, no labels, later months) is
  downloaded with `--with-test` and used **only** for drift monitoring (PSI) in Phase 5.
- **Why:** without labels it cannot measure accuracy, but it is genuinely later data, a far
  stronger drift test than comparing months inside the training period.
- **Example:** `uv run python -m amex.download --with-test`.

### 0.5 DuckDB over the parquet file, never the whole table in pandas

- **Decision:** register the files as DuckDB **views** (a stored query, no copied data) with a
  4 GB memory cap, letting DuckDB spill to disk beyond that (`config.yaml`).
- **Why:** the table is 5.5M rows x 190 columns (about 3–4 GB in memory) and only 2.4 GB of RAM
  was free. DuckDB streams the file and reads only the columns a query uses.
- **Alternatives:** pandas with column subsets and chunks (more code, still memory-bound);
  Spark (overkill on one laptop).
- **Example** (`sql/00_register_sources.sql`):
  ```sql
  CREATE OR REPLACE VIEW statements AS
  SELECT * FROM read_parquet('data/raw/parquet/train.parquet');
  ```
  A full scan of all 188 feature columns took about 27 s.

### 0.6 Integer `-1` means missing → convert to NULL once, in one view

- **Decision:** `sql/01_statements_clean.sql` turns `-1` into NULL in the 55 integer columns that
  use it, and parses `S_2` (statement date) from text to DATE. Every later query reads
  `statements_clean`, never the raw view.
- **Why:** integer columns cannot store NaN, so the community file stores missing as `-1`.
  Checked: none of the 95 integer columns contains NULL; exactly 55 contain `-1`. Left as
  `-1`, every mean, min and std would treat "missing" as the number -1. As NULL, SQL
  aggregates skip it.
- **Evidence:** D_66 has `-1` in 4,908,097 of 5,531,451 rows (88.7%) and zero NULLs.
- **Example (toy):** one customer's D_66 over three months:

  | Month | Stored | After cleaning |
  |---|---|---|
  | 1 | 1 | 1 |
  | 2 | -1 | NULL |
  | 3 | 1 | 1 |
  | **AVG** | **0.33** (wrong) | **1.0** (right) |

  ```sql
  SELECT * REPLACE (CAST(S_2 AS DATE) AS S_2, NULLIF(D_66, -1) AS D_66, ...)
  FROM statements;
  ```

### 0.7 Raw data never committed; aggregate reports are

- **Decision:** `data/` is gitignored; `amex.download` re-fetches it. `reports/` (counts, rates,
  charts) is committed.
- **Why:** Kaggle's rules forbid redistributing the data, but aggregate statistics are not
  the data.

### 0.8 Stability over time: "as-of-month rescoring" *(your decision)*

- **Finding that forced it:** every customer's **last** statement is in March 2018, so all
  labels are measured from the same date. "Performance by statement month" in the naive sense
  gives one group.
- **Decision:** for each month M (e.g. Oct 2017 to Mar 2018), rebuild features using only
  statements up to M, rescore the held-out customers, and compare with the same label.
- **Why:** it shows how quickly performance decays as the information gets staler, which is
  the practical question for a lender scoring customers monthly. It also gives one score
  distribution per month, which feeds PSI.
- **Alternative rejected:** grouping by tenure cohort (when the history starts). That is simple,
  but 86% of customers fall into the March 2017 cohort.
- **Example:** the data dictionary's check returns a single last-statement month, `2018-03`.
  At most one statement per customer per month.

### 0.9 Smaller choices

- **SQL templates** use explicit `{placeholder}` replacement, not Python's `str.format`, because
  SQL itself uses braces (DuckDB struct literals made `str.format` crash).
- **Git identity** is set per repository (`git config --local`) with a GitHub noreply address,
  so a public repo does not expose a personal email.

### Problems hit in Phase 0 (useful "tell me about a challenge" stories)

| Problem | Cause | Fix |
|---|---|---|
| Kaggle CLI crashed on start | kaggle 2.2.5 imports `six` but does not declare it | Added `six` to our dependencies, with a comment saying why |
| `fetchone()` error | DuckDB 2.0 removed it from relation objects, and requires results to be read to the end | `fetch_one()` helper using `con.execute(...).fetchall()[0]` |
| SQL file crashed when loaded | `str.format` read the SQL's `{...}` as placeholders | Replace only named placeholders |

### Interview questions: Phase 0

1. **"Why is the default rate 26% when real card default rates are a few percent?"**
   Amex kept only 5% of non-defaulters. The competition metric gives each non-defaulter a
   weight of 20 to undo this, and any precision or expected-cost figure must be reweighted the
   same way before it means anything for a real portfolio.

2. **"How did you handle missing values in the raw data?"**
   I first checked *how* missing values were stored. In the integer columns it was `-1`, never
   NULL, and I verified that column by column. Then I converted `-1` to NULL in a single SQL
   view, so every downstream aggregate skips missing values. I didn't impute: LightGBM handles
   NULLs natively, and Phase 1 showed missingness carries signal.

3. **"Why DuckDB instead of pandas?"**
   The table didn't fit comfortably in free memory. DuckDB queries parquet in place, reads only
   the needed columns, and spills to disk instead of crashing. Per-customer feature engineering
   is naturally SQL: GROUP BY customer plus window functions ordered by statement date.

4. **"Why parquet rather than CSV?"**
   Parquet stores data by column, compressed and with types. A query touching 3 of 190
   columns reads about 3/190 of the file. The same data is 16.4 GB as CSV and 1.6 GB as parquet.

5. **"All your labels share one date. How can you talk about stability over time?"**
   I rescore held-out customers as if it were an earlier month, using only statements up to
   that month, against the same outcome. That measures how performance decays with older
   information. For drift without labels, I use Kaggle's later, unlabelled test months.

6. **"How would someone reproduce your results?"**
   Clone, `uv sync` (exact versions from the lockfile), put a Kaggle token in place, then run
   one command per stage. Seeds and paths live in `config.yaml`.

---

## Phase 1: EDA in SQL

### 1.1 Every number from SQL; Python only draws

- **Decision:** nine queries in `sql/eda/`, run by `amex.eda`; Python receives small aggregate
  tables and plots them. Results are saved to `reports/eda/*.csv`, charts to `reports/figures/`.
- **Why:** this meets the "SQL wherever reasonable" requirement and keeps memory small: the
  largest object in Python is an 86 MB matrix of missing-value flags (458,913 x 188). The CSVs also act as a
  table version of every chart.
- **Example:** `uv run python -m amex.eda` reruns everything in about 90 s.

### 1.2 EDA on all labelled customers, before the split

- **Decision:** explore all 458,913 customers; restrict data-driven *fitting* to the training
  split later.
- **Why:** the decisions taken from EDA are coarse (which aggregates to build, which near-empty
  columns to drop), so the risk of tuning to the test set is small. Fine-grained choices
  (feature selection, encodings, thresholds) will use the training split only.
- **Honest caveat:** a strict purist would split first. Saying this unprompted in an interview
  scores points.

### 1.3 Compare customers on their **last** statement

- **Decision:** a temp table `last_statement`, one row per customer, built with a window function.
- **Why:** it's the information closest to the 120-day default window, and it gives one row
  per customer, so customers with 13 statements don't count 13 times.
- **Example** (`sql/eda/eda_03_last_statement.sql`):
  ```sql
  SELECT s.*, l.target
  FROM statements_clean AS s JOIN labels AS l USING (customer_ID)
  QUALIFY ROW_NUMBER() OVER (PARTITION BY s.customer_ID ORDER BY s.S_2 DESC) = 1;
  ```
  `ROW_NUMBER()` numbers each customer's statements newest-first; `QUALIFY` filters on it
  (like `HAVING`, but for window functions).

### 1.4 Pick "key features" by univariate AUC, computed in SQL

- **Decision:** rank all 177 numeric features by single-feature ROC-AUC on the last statement;
  the key features are the top 2 in each of D_, P_ and B_ among features present for at least
  50% of customers: **D_48, D_61, P_2, P_3, B_18, B_7**. The 11 categorical features are
  excluded, because their integer codes have no order.
- **Why AUC:** it depends only on the ordering of values, so it handles skew and curved
  relationships, and it is **unchanged by class subsampling** (it compares the two classes'
  distributions). Correlation assumes a straight line.
- **How (Mann-Whitney U):** AUC = P(a random defaulter's value > a random non-defaulter's) +
  ½ P(tie). In SQL: count defaulters and non-defaulters at each distinct value, use a running
  `SUM` window for "non-defaulters below this value", then add up.
- **Example (toy):** defaulters have values {3, 5}, non-defaulters {1, 3, 4}. There are 2 x 3 = 6
  pairs: 3>1 win, 3=3 tie (½), 3<4 loss, 5>1, 5>3, 5>4 wins. AUC = 4.5 / 6 = **0.75**.

  | value | defaulters | non-defaulters | non-defaulters below | contribution |
  |---|---|---|---|---|
  | 1 | 0 | 1 | 0 | 0 |
  | 3 | 1 | 1 | 1 | 1 x (1 + ½·1) = 1.5 |
  | 4 | 0 | 1 | 2 | 0 |
  | 5 | 1 | 0 | 3 | 1 x 3 = 3 |
  | | | | **total** | 4.5 / (2 x 3) = **0.75** |
- **Verification:** matched scikit-learn's `roc_auc_score` to 6 decimals on 5 features
  (e.g. D_48: 0.877511 both).
- **Real result (top 3):**

  | Feature | AUC | Direction |
  |---|---|---|
  | P_2 | 0.917 | lower = riskier |
  | D_48 | 0.878 | higher = riskier |
  | D_61 | 0.851 | higher = riskier |

  The chart shows |Gini| = |2 x AUC − 1|: the Gini scale used by the Amex metric, which averages
  a (weighted, normalised) Gini with the default rate captured in the top 4%.

### 1.5 Confidence intervals: Wilson, not "p ± 1.96 SE"

- **Decision:** default rates by group get 95% Wilson score intervals.
- **Why:** the textbook normal interval misbehaves for small n or rates near 0% or 100%, and
  can even go below 0. Wilson stays inside [0, 1] and has better coverage.
- **Example:** 1 statement: 1,719 / 5,120 = 33.6% (32.3–34.9%). 13 statements: 23.2% (23.0–23.3%).
  The narrow second interval reflects n = 386,034.

### 1.6 Leakage: judge by effect size, not p-value

- **Decision:** for "does the statement date predict default?", report chi-square **and**
  Cramér's V.
- **Why:** with 459k customers almost any difference is "significant". The question is whether
  it's big enough to matter.
- **Example:** default rate by day of March 2018 ranges 23.0–28.3%. Chi-square p = 9e-57, but
  **Cramér's V = 0.028** (V = √(χ²/n) for a 2-row table; 0 = independent, 1 = determined). Used
  as a score, the date reaches an in-sample AUC of only 0.518, so it is negligible. S_2 is used
  only for ordering and as-of cut-offs, never as a feature.
- **Other checks:** no feature is near-perfect (max single AUC 0.917); no duplicates. The real
  leakage risks are in our pipeline: a row-level split (a customer in both train and test),
  fitting anything on test data, or training on Kaggle's test file.

### 1.7 Keep NULLs: missingness is a signal

- **Decision:** no blanket imputation. LightGBM gets NULLs as-is; logistic regression will get
  missing-value indicator columns.
- **Why:** for several features, *whether* a value exists predicts default:

  | Feature | Missing for | Default rate if missing | if present |
  |---|---|---|---|
  | R_9 | 94% | 23.7% | 61.1% |
  | B_17 | 53% | 9.4% | 44.7% |

  Mean imputation would make these customers look identical. These fields look event-driven
  (filled in only after something happens). They are recorded before the label window, so
  they're legitimate, but they'll be watched for drift.
- **Also:** missing values come in **blocks** (e.g. D_113–D_125 are missing for almost exactly
  the same customers: missing-flag correlation close to 1), probably one data source each. 7 features are ≥ 99% missing on the last
  statement (B_39, D_108, D_110, D_111, D_73, D_87, D_88) and will be dropped in Phase 2.

### 1.8 Things the EDA showed that change the model plan

| Finding | Number | Consequence |
|---|---|---|
| Shorter history = riskier | 13 statements: 23.2%; fewer: 40.3% | Number of statements is a feature; stratify the split by target |
| Gaps exist | 12,943 customers (2.8%) skipped a month | "Statements" ≠ "tenure"; keep both ideas in mind |
| Defaulters deteriorate | P_2 for defaulters 0.439 → 0.334 over 12 months; non-defaulters 0.743 → 0.741 | Build change features (last − previous, last vs mean) |
| Non-monotone risk | P_3 default rate 70.1% (lowest decile), about 13% (deciles 6–7), 18.0% (top) | Trees handle it; logistic regression needs binning |
| Signal 12 months back | Defaulters already differ a year before | As-of-month rescoring should keep useful signal |

### 1.9 Chart conventions

- Fixed, colourblind-validated palette; **non-defaulter = blue, defaulter = orange** in every chart.
- Caveats printed **on** the chart (e.g. "default rates are in-sample"), so they travel with
  the image.
- Distributions are normalised within each class, so subsampling doesn't distort their shapes.

### Problems hit in Phase 1

| Problem | Fix |
|---|---|
| DuckDB 2.0 deprecated `x -> ...` lambdas | New syntax `lambda c: ...` |
| CSV export rounded missing-value *counts* to 6 significant figures (93,904,400 instead of 93,904,368) | Store counts as integers; caught by re-checking report numbers against the CSVs |
| Chart labels collided; caption overlapped axis label | Caption placed automatically below everything drawn; each chart re-inspected |

### Interview questions: Phase 1

1. **"Why did you use single-feature AUC rather than correlation to choose features?"**
   AUC is rank-based, so it doesn't care about skew or curved shapes, and it doesn't change
   when one class is subsampled, which matters here. I computed it in SQL with the Mann-Whitney
   rank-sum formula and checked it against scikit-learn.

2. **"Your chi-square p-value was 9e-57, yet you said there's no leakage. Explain."**
   With 459k customers, tiny differences are significant. Effect size is what matters:
   Cramér's V was 0.028, and the date as a score gave AUC 0.518. So it's not useful, and the
   date isn't a feature anyway.

3. **"Why not fill missing values with the mean?"**
   Missingness carries information. For R_9, a present value goes with a 61% default rate and a
   missing one with 24%. Mean imputation erases that. LightGBM learns a direction for missing
   values at each split; for logistic regression I add indicator columns.

4. **"You did EDA on the full dataset before splitting. Isn't that leakage?"**
   Strictly, some information flows. But I only made coarse decisions from it: which aggregates
   to build, and dropping columns that are 99% empty. Anything fitted to data, such as feature
   selection, encodings or the threshold, uses the training split only. I'd split first in a
   production setting.

5. **"How did you check for leakage?"**
   Three ways. (1) No single feature is suspiciously perfect: the best single-feature AUC is
   0.917, not about 1.0. (2) The date and the way the data was assembled don't predict the
   outcome: negligible effect size. (3) The pipeline: split by customer, never by row, since each
   customer has about 12 rows; fit everything on train only; never train on Kaggle's test file.

6. **"What's a Wilson interval and why use it?"**
   A confidence interval for a proportion that, unlike p ± 1.96·SE, stays within [0, 1] and has
   better coverage at small n or extreme rates. I used it on default rates by group.

7. **"P_3's relationship with default is U-shaped. What does that mean for your models?"**
   A logistic regression fits one slope per feature, so it would miss the U unless I bin the
   feature or add terms. Gradient-boosted trees split the range into pieces and capture it
   automatically. That's one reason to expect LightGBM to beat the baseline.

8. **"What's the single most important feature, and does that worry you?"**
   P_2 (AUC 0.917 alone; default rate 86.9% in its lowest decile vs 0.3% in its highest). It
   behaves like an existing risk score. It doesn't look like leakage, but heavy reliance on
   one feature is a robustness risk, so it gets its own drift check in Phase 5 and shows up in
   the SHAP analysis.

---

## Phase 2: feature engineering and split

### 2.1 Feature scope: all 170 usable numeric features

- **Decision:** build the full set of summaries (2.2) for every numeric feature except the 7
  that are ≥ 99% missing on the last statement (1.7): 177 − 7 = **170** features. The drop list
  lives in `config.yaml` (`features.drop_near_empty`).
- **Why:** LightGBM chooses useful columns by itself, so a broad set mainly costs time and disk.
  The 7 dropped columns are empty for almost every customer, so they can carry almost no signal.
- **How it was agreed:** proposed at the end of Phase 1 (first open question). You said to
  continue without objecting, so it was taken as accepted. Changing it is a one-line edit in
  `config.yaml`.
- **Alternative:** only the top features by single-feature AUC. Smaller and faster, but AUC
  looks at one feature at a time and misses features that help only in combination.
- **Example:**
  ```yaml
  features:
    drop_near_empty: [B_39, D_108, D_110, D_111, D_73, D_87, D_88]
  ```
  188 feature columns − 11 categorical − 7 near-empty = 170 numeric.

### 2.2 Six summaries per numeric feature, stored as float32

- **Decision:** for each numeric feature, over all of a customer's statements: **mean, std,
  min, max** (`sql/features/01_numeric_aggregates.sql`), plus the value on the **last**
  statement and the **diff** = last minus previous statement
  (`02_numeric_last_and_diff.sql`). 170 x 6 = **1,020 columns**, all cast to `FLOAT`
  (4-byte float32).
- **Why:** each summary answers a different question. Mean: the usual level. Std: how much it
  moves around. Min and max: the worst and best month. Last: where the customer is now. Diff:
  which way they are heading. Phase 1 showed defaulters get worse over time (P_2 0.439 → 0.334),
  which is what diff is meant to catch. float32 takes half the space of the default 8-byte
  double, and its ~7 significant digits are plenty for these features.
- **Detail:** std is the *sample* standard deviation (`STDDEV_SAMP`, divides by n − 1).
- **Example (toy, customer a with P_2 = 1.0, 2.0, 4.0, oldest first):**

  | P_2_mean | P_2_std | P_2_min | P_2_max | P_2_last | P_2_diff |
  |---|---|---|---|---|---|
  | 2.333 | 1.528 | 1.0 | 4.0 | 4.0 | 2.0 (= 4.0 − 2.0) |

  Std by hand: the mean is 7/3; deviations are −4/3, −1/3, 5/3; their squares add to 42/9;
  divide by n − 1 = 2 to get 7/3; √(7/3) = 1.528.

### 2.3 NULL rules: skip them in summaries, keep them in "last"

- **Decision:**
  - mean, std, min and max **skip NULLs**: a missing month is not a value. std is NULL when
    there is only one value (one number has no spread).
  - diff is **NULL** if the customer has only one statement, or if either of the last two
    values is missing. It is strictly "the difference between the last two statements"; it
    does not reach back to an older value.
  - last **keeps NULL** when the last statement is missing that value.
- **Why:** Phase 1 (1.7) showed that missingness itself predicts default. Filling "last" from
  an earlier month would hide that. The strict diff means the column has one definition for
  everyone.
- **Honest caveat:** gaps are not treated specially, so for customer c below the diff covers
  four months, not one. Only 2.8% of customers have a gap, and `months_spanned` (2.7) lets the
  model see it.
- **Example (toy table from `tests/test_features_sql.py`):**

  | customer | S_2 | P_2 | D_39 |
  |---|---|---|---|
  | a | 2018-01-05 | 1.0 | 10 |
  | a | 2018-02-05 | 2.0 | NULL |
  | a | 2018-03-05 | 4.0 | 30 |
  | b | 2018-03-09 | 7.0 | 5 |
  | c | 2017-11-10 | 0.5 | NULL |
  | c | 2018-03-10 | 0.1 | NULL |

  | Feature | Result | Why |
  |---|---|---|
  | a: D_39_mean | 20 | (10 + 30) / 2; February's NULL is skipped |
  | a: D_39_last | 30 | value on the March statement |
  | a: D_39_diff | NULL | the previous (February) value is missing |
  | b: P_2_std, P_2_diff | NULL | only one statement |
  | c: D_39_mean, D_39_last | NULL | all missing stays missing |
  | c: P_2_diff | −0.4 | 0.1 − 0.5, worked out across the Dec–Feb gap |

### 2.4 One window, newest-first, for both "last" and "diff"

- **Decision:** one window `w` that orders each customer's statements newest first.
  `ROW_NUMBER() OVER w = 1` picks the last statement; `x - LEAD(x) OVER w` gives last minus
  previous.
- **Why:** the textbook version uses two orderings: `LAG` in date order for the diff, and
  `ROW_NUMBER` newest-first for the last row. That means sorting 5.5M rows twice. With one
  newest-first ordering, `LEAD` ("the next row") is the previous statement, so one sort does
  both. The names are confusing, so the SQL file explains it in a comment.
- **Example** (`02_numeric_last_and_diff.sql`, simplified to one column):
  ```sql
  SELECT customer_ID,
         P_2                        AS P_2_last,
         P_2 - LEAD(P_2) OVER w     AS P_2_diff
  FROM feature_source
  WINDOW w AS (PARTITION BY customer_ID ORDER BY S_2 DESC)
  QUALIFY ROW_NUMBER() OVER w = 1;
  ```
  Toy customer a, as the window sees it:

  | S_2 | P_2 | ROW_NUMBER | LEAD(P_2) | P_2 − LEAD(P_2) |
  |---|---|---|---|---|
  | 2018-03-05 | 4.0 | 1 | 2.0 | **2.0** ← the row kept |
  | 2018-02-05 | 2.0 | 2 | 1.0 | 1.0 |
  | 2018-01-05 | 1.0 | 3 | NULL | NULL |

### 2.5 About 1,000 expressions generated with `COLUMNS(...)`, not written by hand

- **Decision:** DuckDB's `COLUMNS([...])` applies one expression to every column in a list, and
  `AS '\0_mean'` names each result after its source column (`\0` = the original name). Python
  builds the list from the table's schema, minus the categorical and drop lists
  (`feature_columns()` in `src/amex/features.py`), and pastes it into the `{numeric}` placeholder.
- **Why:** 1,020 hand-written expressions would be unreadable, and a typo in one of them would
  go unnoticed. Because the list comes from the schema, changing the drop list in
  `config.yaml` changes the features without touching any SQL.
- **Trade-off:** this syntax is DuckDB-only. On another database, Python would have to write
  out the full SQL instead.
- **Example** (`01_numeric_aggregates.sql`):
  ```sql
  SELECT customer_ID,
         AVG(COLUMNS({numeric}))::FLOAT          AS '\0_mean',
         STDDEV_SAMP(COLUMNS({numeric}))::FLOAT  AS '\0_std',
         MIN(COLUMNS({numeric}))::FLOAT          AS '\0_min',
         MAX(COLUMNS({numeric}))::FLOAT          AS '\0_max'
  FROM feature_source
  GROUP BY customer_ID;
  ```
  With `{numeric}` = `['P_2', 'D_39']` this returns P_2_mean, D_39_mean, P_2_std, D_39_std, and
  so on: 8 columns from 4 lines.

### 2.6 Categorical features: last value and number of distinct categories

- **Decision:** for the 11 categorical features (B_30, B_38, D_114, D_116, D_117, D_120, D_126,
  D_63, D_64, D_66, D_68): `<col>_last` and `<col>_nunique` (how many different categories the
  customer has had; NULL is not counted). 11 x 2 = **22 columns** (`03_categorical.sql`). This
  settles the second Phase 2 open question.
- **Why:** the codes are labels, not amounts. The mean of codes 1 and 5 is 3, which is just
  another, unrelated category. The last value says what the customer's category is now;
  nunique says whether it changed (for example a product or status switch), which may be a
  signal in itself.
- **Example (toy D_63):** customer a has 3, 3, 5 → last 5, nunique 2. Customer c has NULL, 2
  → last 2, nunique 1 (NULL is not a category).

### 2.7 History length: `n_statements` and `months_spanned`

- **Decision:** two features (`04_statement_counts.sql`): `n_statements` (statements up to the
  as-of date) and `months_spanned` (calendar months from first to last statement, counting
  both ends). `months_spanned` > `n_statements` means at least one skipped month.
- **Why:** Phase 1 found customers with fewer than 13 statements default far more often
  (40.3% vs 23.2%), and 2.8% of customers have a gap. Two numbers tell "short history" apart
  from "long history with holes in it".
- **Example:**
  ```sql
  COUNT(*)                                     AS n_statements,
  date_diff('month', MIN(S_2), MAX(S_2)) + 1   AS months_spanned
  ```

  | Toy customer | n_statements | months_spanned | Meaning |
  |---|---|---|---|
  | a | 3 | 3 | Jan–Mar, no gap |
  | b | 1 | 1 | one statement |
  | c | 2 | 5 | Nov–Mar, but only 2 statements: a gap |

### 2.8 One input view with two settings: `as_of` and `sample_pct`

- **Decision:** every feature query reads one view, `feature_source`
  (`00_feature_source.sql`), never `statements_clean` directly. It has two settings:
  - `as_of`: keep only statements on or before this date. The default, 2018-03-31, means all
    history.
  - `sample_pct`: keep a fixed sample of customers, `md5_number(customer_ID) % 100 < pct`.
- **Why:** with the filter in one place, no query can accidentally see later statements.
  Phase 4's as-of-month rescoring (0.8) then needs no new code, only
  `uv run python -m amex.features --as-of 2017-12-31`. md5 is a fixed, published algorithm, so
  the same customers land in the sample on every run and every DuckDB version. DuckDB's own
  `hash()` makes no such promise.
- **Example:**
  ```sql
  CREATE OR REPLACE TEMP VIEW feature_source AS
  SELECT * FROM statements_clean
  WHERE S_2 <= DATE '{as_of}'
    AND md5_number(customer_ID) % 100 < {sample_pct};
  ```
  Toy check with as_of = 2018-02-28: the March statements disappear, so customer a's last P_2
  becomes 2.0 and its diff 1.0 (2.0 − 1.0), and customer b drops out (its only statement is in
  March).

### 2.9 Memory: DuckDB writes each block to parquet; pandas never sees the wide table

- **Decision:** the features are built in four blocks (history counts, last/diff, aggregates,
  categorical). DuckDB writes each one straight to a parquet file
  (`COPY (...) TO '...' (FORMAT parquet, COMPRESSION zstd)`). Then `06_assemble.sql` joins
  the four files and the split on `customer_ID` into one file. This settles the third Phase 2
  open question.
- **Why:** the final table has about 1,050 columns. Building it in pandas would hold all of it
  in memory at once, on a machine with only a few GB free. DuckDB streams the data and spills
  to disk beyond its 4 GB cap. Process memory, logged after each block, stayed at or below
  **0.34 GB** in both the sample and the full run.
- **Trade-off:** the 1.6 GB source file is read 4 times, once per block. One big query would
  read it once, but would have to hold every block's results at the same time.
- **Example (flow):**
  ```
  feature_source ─┬─ 04 history counts → counts.parquet
                  ├─ 02 last + diff    → last_diff.parquet
                  ├─ 01 aggregates     → numeric_agg.parquet
                  └─ 03 categorical    → categorical.parquet
  labels ───────── 05 split           → splits.parquet
  all five ─────── 06 assemble (JOIN USING customer_ID) → features_asof_2018-03-31.parquet
  ```

### 2.10 A 10% sample first, then the full data

- **Decision:** run on a 10% sample (`--sample-pct 10`), check the output, then run on
  everyone.
- **Why:** to catch logic mistakes cheaply before a full run.
- **Trade-off (honest finding):** the sample was **not** 10x faster: 209 s vs 502 s. Most of
  the time goes on reading the file, and the sample filter is applied only after rows have
  been read. So the sample's value was catching mistakes early, not speed.
- **Example:**

  | Run | Customers | Columns | File size | Time |
  |---|---|---|---|---|
  | 10% sample | 46,268 | 1,047 | 77 MB | 209 s |
  | Full | 458,913 | 1,047 | 766 MB | 502 s |

  Full run by block: history counts 40 s, last/diff 92 s, aggregates 159 s, categorical 90 s,
  assemble 84 s; the rest is the split and setup.
  Columns: customer_ID + split + target + 2 history + 1,020 numeric + 22 categorical = 1,047.

### 2.11 Split: by customer, stratified by target, 70/15/15

- **Decision:** `05_split.sql` puts every labelled customer in train, validation or test
  (70/15/15, from `config.yaml`). Within each target class, customers are put in a fixed
  shuffled order by `md5(customer_ID || seed)` with seed 42, then cut with `ROW_NUMBER`: the
  first 70% go to train, the next 15% to validation, the rest to test.
- **Why:**
  - **By customer, never by row.** Each customer has about 12 statement rows. A row split
    would put the same person in train and test, and the test score would be too optimistic
    (leakage, 1.6).
  - **Stratified.** Every split gets the same default rate, so validation and test scores
    aren't moved by a lucky or unlucky mix.
  - **The same for every as-of date and sample.** The split is computed from all labelled
    customers, not from `feature_source`, so a customer stays in the same split when features
    are rebuilt as of an earlier month. Phase 4 needs this: rescored test customers must never
    have been in training.
  - **md5 order.** Same result on every run, machine and library version.
- **Alternative:** scikit-learn's `train_test_split(..., stratify=y, random_state=42)` would
  also work. SQL keeps the split next to the data and doesn't depend on a library's random
  number generator staying the same between versions.
- **Example** (`reports/split_summary.csv`):

  | Split | Customers | Defaulters | Default rate |
  |---|---|---|---|
  | train | 321,240 | 83,180 | 25.893% |
  | valid | 68,836 | 17,824 | 25.893% |
  | test | 68,837 | 17,824 | 25.893% |
  | **total** | **458,913** | **118,828** | |

### 2.12 Verification: hand-checked tests, an independent recomputation, a known number

- **Decision:** three separate checks.
  1. **Tests on toy data** (`tests/test_features_sql.py`): pytest runs the **real** SQL files on
     the 3-customer toy table (2.3) and compares with values worked out by hand: aggregates,
     last/diff, categorical, counts and gaps, and the as-of filter. The split is tested on
     10,000 toy customers: each in exactly one split, identical on a rerun, train share 0.70,
     and the same default rate in every split. One more test checks the real split file: no
     customer is in two splits.
  2. **Independent recomputation:** for 200 random customers x 45 features, the features were
     recomputed in pandas straight from the raw statements, a completely different code path.
     0 mismatches; the largest relative difference was 5e-8 (float32 rounding).
  3. **A known number:** P_2_last's AUC on the 10% sample is 0.9169, vs 0.9168 from Phase 1 on
     all customers.
- **Why:** the tests check the logic on cases small enough to do by hand; the recomputation
  checks the real data at scale with different code; the AUC ties Phase 2 back to Phase 1.
- **Example:**
  ```python
  assert df.loc["c", "P_2_diff"] == pytest.approx(-0.4, abs=1e-6)  # previous = Nov, across the gap
  assert is_null(df.loc["a", "D_39_diff"])  # previous statement's value is missing
  ```

### Problems hit in Phase 2

| Problem | Cause | Fix |
|---|---|---|
| A test said a missing value was not missing | The test helper used `isinstance(x, float)` to spot NaN. The columns are float32, and numpy's float32 NaN is not a Python `float` | Use `pd.isna`, which handles every float width. The SQL was right; the test was wrong |
| The 10% sample took 209 s, not about a tenth of the full run's 502 s | Reading the file dominates, and the sample filter runs after rows are read | Kept the sample run for what it is good at: catching mistakes before the full run |

### Interview questions: Phase 2

1. **"Why did you split by customer rather than by row?"**
   Each customer has about 12 monthly statements. A row split would put some of a person's
   months in train and others in test, so the model would be tested on people it has already
   seen. I assign whole customers, stratified by target, and a test checks that no customer
   is in two splits.

2. **"How do your features handle missing values?"**
   Mean, std, min and max skip missing values. The last value stays missing if the last
   statement is missing it, because in Phase 1 missingness itself predicted default. The
   diff is missing unless both of the last two statements have a value, so it always means
   exactly the same thing.

3. **"You have over 1,000 features. Isn't that too many?"**
   Not for LightGBM with 321k training customers: trees pick the useful columns and ignore
   the rest. Many columns are correlated, like mean and last of the same feature, which
   matters more for logistic regression, so the baseline will use a small set. I'll check
   feature importance in Phase 3 and can drop columns through the config.

4. **"Why build features in SQL instead of pandas?"**
   The data is 5.5M rows, and the final table has about 1,050 columns for 459k customers.
   DuckDB streams the parquet file, spills to disk if needed, and writes each block straight
   to parquet, so the Python process stayed at or below 0.34 GB. Per-customer features are
   naturally SQL: GROUP BY customer, plus window functions ordered by statement date.

5. **"How did you know your feature code was correct?"**
   Three ways. Unit tests run the real SQL on a three-customer toy table where I worked out
   every expected value by hand. I recomputed 45 features for 200 random customers in pandas
   from the raw data and got zero mismatches beyond float32 rounding. And P_2_last's AUC
   matched the Phase 1 number, 0.9169 vs 0.9168.

6. **"How do you make sure a feature never uses information from the future?"**
   Every feature query reads one view that keeps only statements up to an as-of date, so
   there's exactly one place where the cut-off is applied, and a test checks that later
   statements disappear. All statements come before the label window anyway. The as-of date
   also lets me rebuild features as of earlier months for the stability analysis.

7. **"Why stratify the split, and why not just use train_test_split?"**
   Stratifying gives every split the same default rate, 25.893%, so differences between
   validation and test scores aren't due to a different mix. I did it in SQL by ordering
   customers within each class by an md5 hash with a fixed seed. It's deterministic on any
   machine or library version and doesn't depend on the as-of date, so customers never move
   between splits.

8. **"Your 10% sample run wasn't 10 times faster. Why, and was it still worth it?"**
   Most of the time was reading the 1.6 GB file, and the sample filter only applies after the
   rows are read, so 10% of customers took 209 s against 502 s for everyone. It was still
   worth it: it let me check the output and catch mistakes before starting the full run.

---

## Phase 3: metric, baseline and LightGBM

Headline (validation split, 68,836 customers): logistic regression **0.7176**, LightGBM
**0.7929** on the Amex metric. Full write-up in `reports/models.md`.

### 3.1 The competition metric, written ourselves and tested by hand

- **Decision:** `src/amex/metric.py` implements M = 0.5 x (G + D):
  - **G**, the normalised Gini: sort customers by score, highest first; sum, weighted, the gap
    between the share of defaulters found so far (the Lorentz curve) and the share of all
    customers seen so far (the random line); divide by the same sum for a perfect ranking.
  - **D**, the top-4% capture: take the highest-scoring customers until they make up 4% of
    the total weight; D is the share of all defaulters in that group.
  - **Every non-defaulter has weight 20**, which undoes Amex's 5% subsample (0.4 below
    shows why).
  - The **4% cut-off is truncated with `int()`**, as in the competition's reference code.
  - **Ties are broken by a stable sort** (`np.argsort(-score, kind="stable")`), so equal
    scores keep their input order and the result does not depend on numpy's choice of sort
    algorithm. This is the one deliberate change from the reference code.
- **Why write it:** it is the number every model choice is judged on, so it has to be right.
  scikit-learn has no such metric. Writing it also forces you to understand it, which an
  interviewer will test.
- **Verification:** 13 tests in `tests/test_metric.py`:
  1. a **hand-checked example** (below);
  2. a **naive row-by-row loop** written straight from the definition, a completely different
     code path, agrees to a relative 1e-9 on three random datasets of 3,000 customers;
  3. properties: a perfect ranking scores 1; shuffling the input changes nothing; any
     order-preserving transform of the scores (e.g. `log(s + 1) * 5`) changes nothing; G is
     within 0.005 of 2 x AUC − 1 on 200,000 customers; bad input (labels other than 0/1, one
     class only, NaN scores, mismatched lengths) raises an error.
- **Example (hand-checked, 5 customers already in score order):**

  | score | 0.9 | 0.8 | 0.7 | 0.2 | 0.1 |
  |---|---|---|---|---|---|
  | y | 1 | 0 | 1 | 0 | 0 |
  | weight | 1 | 20 | 1 | 20 | 20 |
  | cumulative weight (random line, in 62nds) | 1 | 21 | 22 | 42 | 62 |
  | Lorentz (share of the 2 defaulters, in 62nds) | 31 | 31 | 62 | 62 | 62 |

  - **D:** total weight 62, cut-off int(0.04 x 62) = int(2.48) = 2. Only the first customer
    (cumulative weight 1) fits. It is one of the 2 defaulters, so D = 1/2.
  - **G:** model sum of weight x (Lorentz − random) = 1(31−1) + 20(31−21) + 1(62−22) +
    20(62−42) + 20(0) = 30 + 200 + 40 + 400 = **670**. A perfect ranking puts both defaulters
    first: 30 + 60 + 800 + 400 = **1290**. G = 670/1290 = **67/129**.
  - **M** = 0.5 x (67/129 + 0.5).
- **A test assumption that was wrong:** a reversed ranking (all defaulters last) does **not**
  give G = −1 exactly; the test case (70 non-defaulters, 30 defaulters) gives **−1.027**.
  The sum is taken at the *end* of each step, not over a smooth curve. That adds a term
  (here −9.3) that depends only on the weights, not on the order, so it is the same for
  every ranking. The perfect ranking's sum is 700 − 9.3 = 690.7 and the reversed one's is
  −700 − 9.3 = −709.3, so G = −709.3 / 690.7 = −1.027. With large samples the term is
  negligible, which is why G ≈ 2 x AUC − 1 holds closely on real data.

### 3.2 Memory: stream each split into one preallocated float32 matrix

- **Decision:** `load_split()` in `src/amex/dataset.py` counts the split's rows, allocates
  one float32 numpy array of the final size, then has DuckDB stream the rows in batches of
  20,000 and copies each batch into place. Only the split being used is read; the test split
  is never loaded in Phase 3. This settles the first Phase 3 open question.
- **Why:** the train split is 321,240 customers x 1,044 features = 1.34 GB as float32, and
  free RAM during Phase 2 was 3.4–4.6 GB. `pd.read_parquet` would turn the integer columns
  into float64 and briefly hold both an Arrow copy and a pandas copy. Here peak memory is
  about the size of the final array.
- **Check:** rows come back in `customer_ID` order (the file is written that way); the loader
  checks this and the row count, and a test checks that each split returns exactly its own
  customers.
- **Example:**
  ```python
  X = np.empty((n, len(columns)), dtype=np.float32)        # allocated once
  reader = con.sql(f"SELECT customer_ID, target, {select} {where}").to_arrow_reader(20_000)
  for batch in reader:
      for j in range(len(columns)):
          X[i:i + k, j] = batch.column(j + 2).to_numpy(zero_copy_only=False)
  ```
  Measured process memory (RSS): **1.59 GB** peak while loading train, then **1.0 GB** once
  LightGBM had binned it and the float copy was freed (3.5). The baseline loads only the
  `_last` columns to choose features, then just its 25 columns.

### 3.3 Baseline features: 12 chosen on the training split only

- **Decision:** a deliberately small baseline. Rank every numeric feature by the univariate
  ROC-AUC of its **last** value on **train only**, using strength = |AUC − 0.5| (a linear
  model can use either direction). Walk down the ranking and keep a feature unless:
  - its coverage (share of customers with a value) is below **0.5**, or
  - its **Spearman** correlation with an already-chosen feature is above **0.8** in absolute
    value (computed as Pearson correlation on ranks).

  Stop at **12** features. The model gets `n_statements` plus the **last** and **mean** of
  each: 1 + 12 x 2 = **25 columns**. All four settings are in `config.yaml` (`model.logreg`).
  This settles the second Phase 3 open question.
- **Why:**
  - **Train only:** feature selection is fitting. Choosing features by how well they separate
    the classes in validation or test would leak those customers' labels into the model (1.2).
  - **Spearman, not Pearson:** like AUC it only uses the order of values, so skewed features
    and curved relationships do not distort it.
  - **Correlation cut-off:** many features are near-duplicates. Two copies of one signal add
    little and make logistic regression coefficients unstable.
  - **Coverage:** a feature that is mostly missing would be mostly imputed values.
- **Chosen:** P_2, D_48, D_77, B_18, B_2, B_3, B_1, B_9, B_40, B_19, S_3, B_28.
- **Example** (top of `reports/logreg_features.csv`):

  | Rank | Feature | Coverage | AUC of last value | Result |
  |---|---|---|---|---|
  | 1 | P_2 | 99.3% | 0.083 (lower = riskier; 1 − 0.083 = 0.917, as in Phase 1) | chosen |
  | 2 | D_48 | 87.4% | 0.878 | chosen |
  | 3 | D_61 | 89.5% | 0.850 | skipped: Spearman 0.878 with the chosen set |
  | 4 | D_77 | 53.4% | 0.151 | chosen (just above 50% coverage) |
  | 5 | B_18 | 100% | 0.151 | chosen |
  | 6 | B_42 | 1.4% | 0.153 | skipped: missing for almost everyone |
  | 7 | B_7 | 100% | 0.847 | skipped: Spearman 0.832 |

  D_44 and D_75 were also strong but skipped as near-duplicates. A test on toy data checks the
  rule: of a feature and its near-copy only one is kept, and a perfect but 90%-missing
  feature is skipped.

### 3.4 Baseline pipeline: impute, flag, scale, L2 logistic regression

- **Decision:** a scikit-learn `Pipeline`, so every step is fitted on train and only applied
  to validation:
  1. `SimpleImputer(strategy="median", add_indicator=True)`: fill missing values with the
     training median **and** add a 0/1 "was missing" column per feature that had gaps;
  2. `StandardScaler()`: each column to mean 0, standard deviation 1 (train statistics);
  3. `LogisticRegression(alpha=...)` with an L2 penalty, `max_iter=2000`.

  The penalty strength is picked from **alpha in {1, 10, 100}** on the validation Amex metric.
- **Why:**
  - **Median, not mean:** many features are skewed; the median is not pulled by outliers.
  - **Missing flags:** Phase 1 (1.7) showed missingness predicts default (R_9, B_17). The
    imputed value alone would hide that; the flag gives the model its own coefficient for it.
  - **Scaling:** the L2 penalty shrinks every coefficient by the same rule, which is only fair
    when the columns are on the same scale. It also helps the solver converge.
  - **Pipeline:** fitting the imputer and scaler on all data would leak validation statistics
    into training. The pipeline makes that mistake impossible.
- **About alpha:** scikit-learn 1.10 deprecated `C` in favour of `alpha` = 1/C, so a larger
  alpha means *more* regularisation (alpha = 1 is the old default C = 1).
- **Result: it barely mattered.**

  | alpha | 1 | 10 | 100 |
  |---|---|---|---|
  | Validation Amex | 0.7176 | 0.7175 | 0.7175 |

  With 321,240 customers and 25 columns there is very little overfitting to regularise away.
  alpha = 1 was kept. The whole baseline run (feature selection, loading, three fits) took
  20.8 s.

### 3.5 LightGBM: settings, and binning once for all variants

- **Decision:** all 1,044 features, with these settings (`config.yaml`, `model.lgbm`):

  | Setting | Value | Why |
  |---|---|---|
  | `learning_rate` | 0.05 | small steps; early stopping (3.6) picks the number of rounds |
  | `num_leaves` | 63 | trees deep enough to capture interactions |
  | `min_child_samples` | 100 | no leaf built on a handful of customers |
  | `feature_fraction` | 0.3 | each tree sees 30% of features: many are near-duplicates (mean/last/min of the same source), so this stops a few from dominating every tree, and it is faster |
  | `bagging_fraction`, `bagging_freq` | 0.8, 1 | each tree sees 80% of customers: less overfitting |
  | `lambda_l2` | 2.0 | mild shrinkage of leaf values |
  | `max_bin` | 255 | default histogram resolution |
  | `num_threads`, `deterministic`, `force_col_wise` | 8, true, true | the same model on every rerun |
  | `num_boost_round`, `early_stopping_rounds` | 5000, 200 | an upper limit; stopping decides |

  The 11 categorical features' `_last` columns are declared categorical, so LightGBM splits
  them into groups of codes instead of treating the codes as numbers (2.6). Missing values
  are passed as NaN; LightGBM learns which side of each split they go to.
- **Binning once:** LightGBM first turns every feature into at most 255 bins (the
  `Dataset`). That is done **once**, and the three imbalance variants (3.7) reuse it, since
  only `scale_pos_weight` changes between them. The float32 matrix is then freed
  (`free_raw_data=True`), which is why memory fell from 1.59 to 1.0 GB.
- **Why these values and not tuned ones:** they are common, sensible starting values for a
  dataset of this size. A large search on validation would make the validation numbers more
  optimistic (3.10) for a gain the bootstrap CIs (3.8) probably could not distinguish.
- **Example (per variant):**

  | Variant | Best round | Training time |
  |---|---|---|
  | No reweighting | 691 | 155 s |
  | Balanced classes | 475 | 121 s |
  | Population weights | 1,383 | 279 s |

### 3.6 Early stopping on validation ROC-AUC

- **Decision:** after each round LightGBM scores validation; training stops when validation
  **ROC-AUC** has not improved for **200 rounds**, and the model from the best round is kept.
- **Why AUC, not the alternatives:**
  - **Not log-loss** (LightGBM's default for binary): log-loss judges the probabilities
    themselves. The reweighted variants (3.7) shift every probability on purpose, so
    log-loss would penalise them for a calibration shift that has nothing to do with how
    well they rank, and would stop them at a different point for that reason.
  - **Not the Amex metric itself:** its top-4% half depends on a few thousand customers at
    the very top, so it jumps around from round to round; stopping on it would react to noise.
    AUC is smooth and closely tracks the Gini half (G ≈ 2 x AUC − 1, 3.1).
- **Cost:** the number of rounds is chosen on validation, so validation scores are slightly
  optimistic (3.10).

### 3.7 Class imbalance: three variants, and a rule fixed before looking

- **Decision:** train three LightGBM variants that differ only in `scale_pos_weight` (the
  weight on each defaulter), compare them on validation, and choose with a rule written
  **before** the results were seen: keep **`none`** (the simplest) unless another variant
  beats it with a paired bootstrap 95% CI for the difference that **excludes zero**
  (`choose_variant()` in `evaluate.py`). This settles the third Phase 3 open question.

  | Variant | `scale_pos_weight` | Idea |
  |---|---|---|
  | `none` | 1 | train on the sample as it is (25.9% defaulters) |
  | `balanced` | 2.86 (= non-defaulters / defaulters in train) | upweight defaulters to a 50/50 mix |
  | `population` | 0.05 (= 1/20) | undo Amex's 5% subsample: each non-defaulter counts 20 |
- **Why a pre-set rule:** with three variants and a noisy metric, the highest point estimate
  will often win by luck. Fixing the rule in advance stops "pick whichever looks best", and
  defaulting to the simplest model means a more complex choice has to earn its place.
- **No resampling** (over- or under-sampling): reweighting does the same job without
  duplicating or throwing away customers.
- **Outcome: tied.**

  | Variant | Validation Amex (95% CI) | Difference vs `none` (95% CI) |
  |---|---|---|
  | `none` | 0.7929 (0.7852–0.7988) | |
  | `balanced` | 0.7924 (0.7858–0.7992) | −0.0041 to +0.0026 |
  | `population` | 0.7947 (0.7874–0.8005) | −0.0014 to +0.0052 |

  `population` has the highest point estimate, but its CI includes zero, so the rule keeps
  **`none`**, saved as `models/lgbm.txt`.
- **Why they tie:** reweighting mainly moves all predicted probabilities up (`balanced`) or
  down (`population`); the order of customers, which is all the Amex metric looks at, barely
  changes. The probabilities do differ, which matters for the Phase 4 threshold: there the
  `none` model's scores are converted to real-world probabilities (4.2).

### 3.8 Uncertainty: paired bootstrap, 200 resamples

- **Decision:** draw 200 resamples of validation customers (with replacement, seed 42) and
  compute every model's Amex metric on the **same** resample. 95% CIs are the 2.5th and
  97.5th percentiles, both for each model and for each difference between two models.
- **Why paired:** some resamples happen to contain easier customers and every model scores
  higher on them. Taking the difference on the same customers cancels that shared noise, so
  the CI of a difference is much narrower than the two separate CIs suggest. For example
  `population`'s own CI is 0.013 wide, but its difference from `none` is only 0.0066 wide.
  Comparing two separate CIs for overlap would be far too conservative.
- **Why 200:** enough for stable 2.5%/97.5% percentiles, and the Amex metric needs a sort of
  68,836 customers per model per resample.
- **Example:** LightGBM vs the baseline: **+0.075** (95% CI 0.070 to 0.081). Clearly real.

### 3.9 What is reported, and what is not

- **Decision:** per model, on validation: the Amex metric and its two halves (Gini, top-4%
  capture), ROC-AUC, and PR-AUC (average precision) **twice**: on the sample as it is, and at
  the real-world mix (each non-defaulter weighted 20). **Accuracy is never reported.**
- **Results** (`reports/model_comparison.csv`):

  | Model | Features | Amex (95% CI) | Gini | Top-4% | ROC-AUC | PR-AUC sample | PR-AUC real mix |
  |---|---:|---|---:|---:|---:|---:|---:|
  | Logistic regression | 25 | 0.7176 (0.7099–0.7245) | 0.8862 | 0.5491 | 0.9431 | 0.8475 | 0.3319 |
  | **LightGBM, `none`** | 1,044 | **0.7929** (0.7852–0.7988) | 0.9247 | 0.6610 | 0.9624 | 0.8997 | 0.4817 |

  The biggest gain is in the top 4%: LightGBM catches 66.1% of all defaulters there, the
  baseline 54.9%.
- **Why PR-AUC twice:** precision depends on how common defaulters are; ROC-AUC does not.
  On the sample (25.9% defaulters) LightGBM's PR-AUC is **0.900**. Weighting each
  non-defaulter 20 (about 1.7% defaulters, close to a real card portfolio) gives **0.482**.
  Same model, same ranking: there are just 20 times as many good customers to mistake for
  bad ones. The weighted version is the honest one for a lender. A test checks that the
  weighted PR-AUC equals the PR-AUC with each non-defaulter literally copied 20 times.
- **Why no accuracy:** predicting "no default" for everyone scores 74% on the sample and
  about 98% in the real population, while catching no one.
- **Check:** ROC-AUC 0.9624 gives 2 x 0.9624 − 1 = 0.9248, against Gini 0.9247; for the
  baseline 0.8862 both. The metric behaves as 3.1 predicts.

### 3.10 Validation for every choice; test untouched

- **Decision:** validation decided alpha, the number of boosting rounds and the imbalance
  variant. The test split (68,837 customers) is not read by `amex.train` or `amex.evaluate`
  and will be scored **once**, in Phase 4.
- **Why:** every choice made on validation fits it a little, so validation numbers are
  slightly **optimistic**. Only a split that played no part in any choice gives an unbiased
  estimate. The bias here should be small (few choices, 68,836 customers), and test will
  show it.
- **Related caveat:** on the 10% dev sample (about 6,900 validation customers) the baseline
  scored 0.7297, against 0.7176 on the full validation split. A CI about √10 ≈ 3 times wider
  covers a gap of that size: small samples move the top-4% half a lot.

### 3.11 What LightGBM uses: gain importance

- **Decision:** save each feature's **gain** (total improvement in the training loss from
  splits on it) and split count; SHAP follows in Phase 4.
- **Findings** (`reports/importance_lgbm_none.csv`):
  - **P_2 dominates:** P_2_last, P_2_min and P_2_mean are the top three. The next two are
    D_48_last and B_1_last.
  - **By summary type:** last value 52% of total gain, mean 19%, min 13%, max 8%, std 5%,
    last-minus-previous 4%. "Where the customer is now" matters most, but the history adds
    a lot.
  - **Concentration:** the top 20 features carry 66% of the gain; 136 of the 1,044 are never
    used in a split.
- **Caveat:** gain is measured on training data and is spread unpredictably between
  near-duplicate features (with `feature_fraction` 0.3, whichever copy a tree sees gets the
  credit). It says what the model uses, not what causes default.

### Problems hit in Phase 3

| Problem | Cause | Fix |
|---|---|---|
| `fetch_record_batch` not found | DuckDB 2.0 has no `fetch_record_batch` on connections; `con.execute(...).to_arrow_reader()` works but warns about an extra copy | `con.sql(query).to_arrow_reader(batch_rows)` |
| The loader could not find the full feature file | `output_path()` treats `sample_pct >= 100` as "full data" (no suffix); the loader first passed 0 for "no sample", so it looked for a `_sample0` file | Pass `sample_pct or 100` |
| Deprecation warning from `LogisticRegression(C=...)` | scikit-learn 1.10 deprecated `C` in favour of `alpha` = 1/C | Use `alpha`; the grid is written as alpha in `config.yaml` |
| LightGBM: "Cannot set categorical feature after freed raw data" | `lgb.train` re-links the validation `Dataset` to the training one before boosting. The validation set had been built without train's `feature_name` and `categorical_feature` list, and had freed its raw data, so the categorical settings could not be applied | Give validation the same names and categorical list, and `free_raw_data=False` for validation only (0.3 GB); train still frees its raw data |
| The log of a background training run stayed empty | Python block-buffers stdout when it is redirected to a file, so prints sit in a buffer | `sys.stdout.reconfigure(line_buffering=True)` in `main()` |
| A metric test failed: reversed ranking gave G = −1.027, not −1 | The test assumed the discrete weighted sum is symmetric; it is not on small samples (3.1) | The test now asserts −1.05 < G < −0.95 and explains why. The metric was right; the test was wrong |

### Interview questions: Phase 3

1. **"Why the Amex metric and not accuracy?"**
   Accuracy rewards doing nothing: predicting "no default" for everyone scores 74% on the
   sample and about 98% in the real population. The Amex metric matches what a lender does:
   rank everyone (the Gini half) and act on the riskiest few percent (the top-4% half), with
   non-defaulters weighted 20 so it reflects the real population.

2. **"Your Gini is almost exactly 2 x AUC − 1. Why?"**
   Gini and AUC both measure how well the scores rank defaulters above non-defaulters. The
   weights are the same for everyone in a class, so the weighted AUC equals the ordinary AUC.
   The metric's discrete sum adds a small error on tiny samples (−1.027 instead of −1 in a
   100-customer test), but with 68,836 customers it vanishes: 0.9247 against 0.9248.

3. **"Your three class-imbalance variants scored the same. Does reweighting do nothing?"**
   It changes the probabilities, not the order. Upweighting defaulters pushes every predicted
   probability up; downweighting pushes them down. Ranking metrics only see the order, so
   they tie: the CIs for the differences include zero. The probabilities matter later, for a
   cost-based threshold, and there I correct them to the real-world default rate instead.

4. **"`population` had the highest score. Why didn't you pick it?"**
   The rule was fixed before seeing results: keep the simplest variant unless another beats
   it with a paired bootstrap 95% CI excluding zero. Its difference was −0.0014 to +0.0052,
   so it could easily be luck. Picking the best point estimate out of three noisy ones is a
   small form of overfitting to validation.

5. **"PR-AUC dropped from 0.900 to 0.482. Is the model worse than you said?"**
   No, same model and same ranking. Precision depends on the base rate. The sample has 25.9%
   defaulters because Amex kept only 5% of non-defaulters; weighting them back by 20 gives
   about 1.7%, so each flagged group contains far more good customers. 0.482 is the number a
   lender would see; ROC-AUC and the Amex metric are unaffected by this.

6. **"Why choose the baseline's features on the training split only?"**
   Choosing features by how well they separate the classes is fitting a model. Doing it on
   validation or test would use those customers' labels, and the scores there would be
   optimistic. Same reason the imputer and scaler are inside a pipeline fitted on train.

7. **"Why does LightGBM beat logistic regression by 0.075?"**
   Four reasons. It uses all 1,044 features, not 25. Trees capture non-linear shapes such as
   P_3's U-shape without manual binning. They capture interactions between features, which a
   linear model only gets if you build them by hand. And they handle missing values
   natively, learning a direction at each split, instead of a median plus a flag. The paired
   bootstrap CI for the gain is 0.070 to 0.081, so it is not noise.

8. **"You used validation for early stopping. What does that do to your validation numbers?"**
   It makes them slightly optimistic: the number of rounds was chosen because it scored best
   on validation. The same goes for alpha and the imbalance variant. The effect should be
   small, with a few choices on 68,836 customers, but that's why test is untouched and will be
   scored once in Phase 4 for the unbiased number.

---

## Phase 4: threshold, test results, stability and SHAP

Headline (test split, 68,837 customers, scored once): LightGBM **0.7891** on the Amex metric,
logistic regression **0.7085**. At a 10:1 cost ratio LightGBM's threshold flags 4.4% of
customers, catches **68.6%** of defaulters and cuts the expected cost from 171.7 to **86.6**
per 1,000 customers. Full write-up in `reports/final_evaluation.md`.

### 4.1 Costs: an explicit assumption, 10:1, in `config.yaml`

- **Decision:** two costs, in one money unit:
  - approving a customer who then defaults (a **missed defaulter**, false negative): **10**;
  - rejecting a customer who would have paid (a **lost good customer**, false positive): **1**.

  They live in `config.yaml` (`costs:`), with the list of ratios for the sensitivity table
  (4.4). This settles the first Phase 4 open question.
- **Why an assumption, and why say so:** the data contains no money. A charged-off card loses
  roughly its balance; a rejected good customer loses roughly a year of fees and interest
  margin. 10:1 is a deliberately round ratio in that spirit, not an estimate. Writing it down
  as a named setting makes three things possible: a reviewer can see it and disagree, a lender
  can put in its own numbers and rerun one command, and the sensitivity table shows how much
  the decision depends on it.
- **Alternative rejected:** a "standard" threshold of 0.5, or one that maximises F1. Both
  hide a cost ratio inside them (0.5 on real-world probabilities means the two mistakes cost
  the same) instead of stating it.
- **Example** (`config.yaml`):
  ```yaml
  costs:
    approve_defaulter: 10   # false negative: model says "low risk", customer defaults
    reject_good: 1          # false positive: model says "high risk", customer would have paid
    sensitivity_ratios: [1, 2, 3, 5, 7, 10, 15, 20, 30, 50]
  ```

### 4.2 Costs counted at the real-world mix; probabilities converted first

- **Decision:** two adjustments, both because Amex kept only 5% of non-defaulters (0.4):
  1. **Counts:** in the cost calculation every non-defaulter counts **20 times**
     (`cost_curve()` in `src/amex/threshold.py`), so the cost is for the real population
     (about 1.7% defaulters), not the sample (25.9%).
  2. **Probabilities:** the chosen model was trained on the sample without reweighting (3.7),
     so its probabilities describe a world with 25.9% defaulters. They are converted with the
     **prior correction** p_pop = p / (p + 20(1 − p)) (`to_population_prob()`).
- **Why the formula:** Bayes' rule in odds form. Removing 95% of non-defaulters multiplied the
  odds of default by 20, and nothing else changed (assuming the 5% kept were drawn at random
  from the non-defaulters). So real odds = sample odds / 20, and p / (p + 20(1 − p)) is the same
  statement written as a probability. Dividing every customer's odds by the same number keeps
  their order, so the ranking metrics of Phase 3 are unchanged.
- **Example:** a sample probability of 0.5 (odds 1) becomes odds 1/20, i.e. p_pop = **1/21**
  (a test checks this). Toy cost table from `tests/test_threshold.py`, costs 10 : 1:

  | p | 0.9 | 0.8 | 0.3 | 0.1 |
  |---|---|---|---|---|
  | y | 1 | 0 | 1 | 0 |
  | real weight | 1 | 20 | 1 | 20 |

  | Flag | Missed defaulters | Good customers rejected (real) | Cost | Per 1,000 (cost / 42 x 1000) |
  |---|---|---|---|---|
  | nobody | 2 | 0 | 20 | 476.19 |
  | p ≥ 0.9 | 1 | 0 | 10 | **238.10** ← cheapest |
  | p ≥ 0.8 | 1 | 20 | 30 | 714.29 |
  | p ≥ 0.3 | 0 | 20 | 20 | 476.19 |
  | everyone | 0 | 40 | 40 | 952.38 |

  Without the weight of 20, flagging p ≥ 0.8 would cost 10 + 1 = 11 and look nearly as cheap
  as the best option.

### 4.3 Threshold: the cheapest on validation, with the Bayes threshold as a check

- **Decision:** flag a customer when their real-world default probability is at least
  **t = 0.097**: the threshold with the lowest cost per 1,000 customers on validation
  (`best_threshold()`; saved in `reports/threshold.json`). The cost curve tries every distinct
  score as a cut, and customers with equal scores always get the same decision (tested).
- **The theory it is checked against:** with **calibrated** probabilities the cheapest rule is
  known in closed form. Flag when the expected cost of approving is higher than that of
  rejecting: p x c_fn > (1 − p) x c_fp, i.e. **t\* = c_fp / (c_fp + c_fn) = 1/11 = 0.091**.
- **Calibration first:** `reports/figures/model_02_calibration_valid.png` puts validation
  customers into 20 equal-size groups by predicted probability; observed default rates match
  the predictions closely. That is why t\* is a meaningful benchmark at all.
- **Why use the empirical threshold and not t\*:** t\* is only right if the probabilities are
  exactly calibrated. The empirical minimum uses the actual outcomes, so it absorbs small
  calibration errors. Reporting both is the check: if the conversion (4.2) or calibration
  were wrong, the two would disagree. They agree at 10:1 (0.097 vs 0.091) and at every ratio
  in 4.4.
- **A simulation test:** `test_cheapest_threshold_matches_bayes_when_calibrated` draws 400,000
  customers with known probabilities, keeps non-defaulters at 5%, and checks that the
  cheapest threshold lands within 0.01 of 1/11.
- **Example** (validation, LightGBM, `reports/threshold.json`):

  | | Threshold | Flagged (real mix) | Recall | Precision (real mix) | Cost per 1,000 |
  |---|---:|---:|---:|---:|---:|
  | Approve everyone | – | 0% | 0% | – | 171.7 |
  | **Chosen** | **0.097** | 4.5% | 69.1% | 26.4% | **86.2** |

### 4.4 Sensitivity: how the threshold moves with the cost ratio

- **Decision:** rerun the threshold search for cost ratios 1 to 50 (LightGBM, validation),
  saved in `reports/threshold_sensitivity.csv` and the right panel of
  `reports/figures/model_03_cost_threshold.png`.
- **Why:** the ratio is an assumption (4.1), so the honest output is not one threshold but a
  table a lender can read off for its own ratio. It doubles as the calibration check of 4.3.
- **Example:**

  | Missed defaulter : lost good customer | Bayes t\* | Chosen t | Flagged | Defaulters caught | Precision (real mix) |
  |---:|---:|---:|---:|---:|---:|
  | 1 : 1 | 0.500 | 0.458 | 0.7% | 28.2% | 71.4% |
  | 3 : 1 | 0.250 | 0.284 | 1.4% | 41.7% | 52.5% |
  | 5 : 1 | 0.167 | 0.173 | 2.6% | 55.3% | 37.2% |
  | **10 : 1** | **0.091** | **0.097** | **4.5%** | **69.1%** | **26.4%** |
  | 20 : 1 | 0.048 | 0.046 | 7.8% | 82.0% | 18.1% |
  | 50 : 1 | 0.020 | 0.018 | 13.2% | 91.7% | 12.0% |

  The more a missed defaulter costs, the lower the threshold: more customers flagged, more
  defaulters caught, and a smaller share of the flagged actually default. The biggest gaps
  between t and t\* are at the low ratios (e.g. 0.284 vs 0.250 at 3 : 1), where the cut sits
  among the top 0.7–1.4% of customers and the minimum rests on few of them.

### 4.5 Threshold fixed on validation, applied unchanged to test

- **Decision:** `amex.threshold` reads only validation predictions. `amex.evaluate --split test`
  reads the thresholds from `reports/threshold.json` and applies them to test as they are.
  **Each model uses its own validation threshold:** 0.097 for LightGBM, **0.080** for logistic
  regression.
- **Why validation:** the threshold is fitted to data, just like the number of boosting
  rounds. Choosing it on test would make the test cost look better than it would be on new
  customers.
- **Why one threshold per model:** the two models' probabilities are calibrated differently, so
  the same number does not mean the same thing for both. Giving each its own cheapest
  threshold compares the best each can do.
- **A guard:** the test run checks that the costs in `config.yaml` are the ones saved in
  `threshold.json`, and refuses to run otherwise. Without it, editing the costs and running only
  the test step would report a cost under one assumption with a threshold chosen under another.
  ```python
  if thr["costs"] != {"approve_defaulter": c_fn, "reject_good": c_fp}:
      raise ValueError("costs in config.yaml changed since amex.threshold ran: rerun it first")
  ```
- **Example:** the threshold transfers well. LightGBM on validation vs test: recall 69.1% vs
  68.6%, real-world precision 26.4% vs 26.5%, cost 86.2 vs 86.6 per 1,000.

### 4.6 One test evaluation, with bootstrap CIs

- **Decision:** `final_test()` in `src/amex/evaluate.py` scores the test split **once**, after the
  model, threshold and costs were fixed, with both models. It reports the Phase 3 metrics (3.9)
  plus the threshold results, with 95% CIs from 200 bootstrap resamples of test customers.
  Both models are scored on the same resamples, so the difference between them gets a paired
  CI (3.8). Results: `reports/test_results.csv`, `reports/test_summary.json`. This settles the
  second Phase 4 open question.
- **Why once:** a split only gives an unbiased estimate if no choice was made by looking at
  it (3.10). Looking at test, changing something, and looking again would turn it into a
  second validation set. The stability analysis (4.7) and SHAP (4.9) read test afterwards, but
  only to describe the fixed model; nothing was changed as a result.
- **Results:**

  | Model | Amex (95% CI) | Gini | Top-4% | ROC-AUC | PR-AUC sample | PR-AUC real mix |
  |---|---|---:|---:|---:|---:|---:|
  | Logistic regression | 0.7085 (0.7019–0.7152) | 0.8803 | 0.5367 | 0.9402 | 0.8401 | 0.3079 |
  | **LightGBM** | **0.7891** (0.7832–0.7956) | 0.9217 | 0.6566 | 0.9608 | 0.8968 | 0.4721 |

  | Model | Threshold | Flagged (real mix) | Recall (95% CI) | Precision real mix (95% CI) | Precision sample | Cost per 1,000 (95% CI) |
  |---|---:|---:|---|---|---:|---|
  | Approve everyone | – | 0% | 0% | – | – | 171.7 |
  | Logistic regression | 0.080 | 5.8% | 63.6% (63.0–64.4%) | 18.8% (18.1–19.4%) | 82.2% | 109.7 (107.5–112.5) |
  | **LightGBM** | 0.097 | 4.4% | **68.6%** (67.9–69.3%) | **26.5%** (25.6–27.4%) | 87.8% | **86.6** (84.7–88.8) |

  - **Generalisation:** test is close to validation (Amex 0.7891 vs 0.7929; baseline 0.7085 vs
    0.7176), so the choices made on validation did not overfit it noticeably.
  - **LightGBM vs baseline:** +0.081 Amex (95% CI 0.075 to 0.087), and **23.1 fewer cost units
    per 1,000 customers** (95% CI 21.3 to 25.6), while flagging fewer customers and catching
    more defaulters.
  - **vs approving everyone:** the expected cost of wrong decisions halves, 171.7 → 86.6.

### 4.7 Stability: rescore test customers as of each earlier month-end

- **Decision:** the as-of-month rescoring planned in 0.8. For each month-end from April 2017 to
  February 2018 (`config.yaml`, `stability:`), rebuild the **test** customers' features from
  statements up to that date, score them with the unchanged model, and compare with the same
  labels (`src/amex/stability.py`). March 2018 reuses the main feature file. Customers with no
  statement yet by a date are left out of that month. This settles the third Phase 4 open
  question.
- **Only test customers, via a new `--split` filter:** `amex.features --split test` adds a
  third setting to `feature_source` (2.8), `{customer_filter}`, which keeps only that split's
  customers. Test is 15% of customers, so each rebuild does about 6x less work than a full one.
  Each of the 11 rebuilds took 23–60 s, against 502 s for the full Phase 2 run (2.10).
- **Why test only:** these customers played no part in training, and they keep their split at
  every as-of date because the split never depends on the date (2.11). Rescoring training
  customers would measure how well the model remembers them.
- **Example:**
  ```bash
  uv run python -m amex.features --as-of 2017-12-31 --split test
  #   -> data/features/features_asof_2017-12-31_test.parquet
  uv run python -m amex.stability build   # all 11 earlier month-ends
  uv run python -m amex.stability score   # metrics per month + reports/stability_by_month.csv
  ```
  ```sql
  WHERE S_2 <= DATE '{as_of}'
    AND md5_number(customer_ID) % 100 < {sample_pct}
    AND {customer_filter};   -- TRUE, or customer_ID IN (... WHERE split = 'test')
  ```
- **Check:** the March 2018 row reproduces the test result of 4.6 (Amex 0.7891, ROC-AUC 0.9608).
  Scores per month are saved in `data/predictions/test_asof_<date>.parquet` for Phase 5.

### 4.8 Stability results, and what the decline mixes together

- **Result** (`reports/stability_by_month.csv`; all 12 months in the file):

  | History up to | Months before final | Customers | Default rate | Median statements | Amex | Amex, same 60,315 customers | ROC-AUC |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | 2018-03-31 | 0 | 68,837 | 25.9% | 13 | 0.7891 | 0.8117 | 0.9608 |
  | 2018-02-28 | 1 | 68,062 | 25.8% | 12 | 0.7662 | 0.7896 | 0.9557 |
  | 2017-12-31 | 3 | 66,344 | 25.6% | 10 | 0.7308 | 0.7509 | 0.9473 |
  | 2017-09-30 | 6 | 64,202 | 25.1% | 7 | 0.6905 | 0.7057 | 0.9376 |
  | 2017-04-30 | 11 | 60,315 | 23.6% | 2 | 0.6362 | 0.6362 | 0.9196 |

  - **Gradual decline,** about 0.014 Amex points a month on average, no sudden drop.
  - **Mostly in the top 4%:** top-4% capture falls 0.657 → 0.433, the Gini 0.922 → 0.839.
    ROC-AUC stays at about 0.92 or above. The model still ranks reasonably; it is the very
    top of the list that gets less sure.
  - **Recency matters most:** losing just the latest month costs 0.023 Amex points.
- **The same-customers check:** the customer count grows from 60,315 to 68,837 as newer accounts
  get their first statement, so the curve could partly reflect a changing mix. The dashed series
  in `reports/figures/model_04_stability_by_month.png` keeps only the 60,315 customers who already
  have a statement in April 2017 (and so in every later month). It falls just as steadily
  (0.8117 → 0.6362), so the decline is not caused by newer accounts.
- **What the decline confounds:** an earlier as-of date changes three things at once:
  1. **shorter history:** median 2 statements in April 2017 instead of 13;
  2. **longer label horizon:** the label still covers the 120 days after March 2018, so it now
     lies up to a year further ahead, and the future is harder to predict;
  3. **out-of-distribution features:** the model was trained on 13-month histories; a
     2-statement customer has `n_statements` = 2, a std from two values and min/max close to
     the mean, values it rarely saw in training.
- **What would separate them:** retraining a model at each as-of date (training customers'
  features rebuilt the same way) removes the third cause, leaving the first two. The horizon
  cannot be separated from history length with this data: every label is measured from the
  same date (0.8). So the curve shows how sensitive this model is to the age of its data, not
  how it would perform on future customers.

### 4.9 SHAP from LightGBM's own TreeSHAP, checked against the `shap` library

- **Decision:** SHAP values from `booster.predict(X, pred_contrib=True)` (`src/amex/explain.py`).
  Each prediction is split into one contribution per feature, in **log-odds**, so that
  base value + sum of contributions = the model's raw score. Positive = pushes towards default.
  This settles the fourth Phase 4 open question.
- **Why LightGBM's built-in version:** it is the same exact TreeSHAP algorithm as
  `shap.TreeExplainer`, computed inside LightGBM without a copy of the data.
- **How we know the values are right:** two checks, and the script stops if either fails:
  1. **additivity** on 5,000 random test customers: contributions + base value = raw score,
     maximum error **1e-13** (allowed: 1e-6);
  2. **an independent implementation:** on 200 of them, the values equal `shap.TreeExplainer`'s,
     maximum difference **0** (allowed: 1e-4).

  A third, informal check: the direction for P_2_last matches the EDA (lower P_2 = riskier, 1.4).
- **Why log-odds make the prior correction easy:** the prior correction divides the odds by
  20 (4.2), which subtracts ln(20) from the log-odds of **every** customer. In the SHAP sum
  only the base value is the same for everyone, so the correction changes the base value only;
  every feature's contribution, and so every explanation, is the same on the sample and the
  real-world scale. On the probability scale this would not hold.
- **Example** (the dependence panel of `reports/figures/model_05_shap_global.png`): a last P_2
  near zero or below adds about +1.2 to +1.5 to the log-odds of default; the effect falls
  steadily as P_2 rises, crosses zero near 0.65, and is flat at about −0.7 above about 0.83.

### 4.10 Global SHAP importance, and why it differs from gain

- **Decision:** global importance = mean |SHAP| per feature over 5,000 random test customers,
  as a share of the total (`reports/shap_global.csv`), also summed by source feature and by
  summary type.
- **Findings:**
  - **Top 5 features:** P_2_last (7.2% of the total), P_2_min (3.3%), B_1_last (2.0%),
    D_48_last (1.9%), P_2_mean (1.6%). All of P_2's summaries together: 12.9%.
  - **Spread out after P_2:** the next source features are D_48 (2.9%), D_39 (2.6%),
    B_4 (2.5%) and B_1 (2.3%).
- **Compared with gain importance (3.11):**

  | Summary type | last | mean | min | max | std | last − previous |
  |---|---:|---:|---:|---:|---:|---:|
  | Share of **gain** (training) | 52% | 19% | 13% | 8% | 5% | 4% |
  | Share of mean **\|SHAP\|** (test) | 39% | 17% | 12% | 11% | 11% | 9% |

  The top of the ranking is similar (gain: P_2_last, P_2_min, P_2_mean, D_48_last, B_1_last),
  but SHAP gives the history summaries (std, max, diff) 1.5 to 2.2 times the share of gain (std 5% → 11%, max 8% → 11%, diff 4% → 9%).
- **Why they differ:** they measure different things.
  - **Gain** is the total drop in **training** loss from splits on a feature. A split's gain
    grows roughly with the **square** of how far it separates the groups, so a few big splits
    near the top of the trees, mostly on last values like P_2_last, dominate the total.
  - **Mean |SHAP|** is how far a feature moves the predictions, in log-odds, **averaged over
    customers**. It is linear, so a feature that moves many customers' scores a little adds up
    to a sizeable share. History summaries tend to work that way: small adjustments after the
    last value has done the main split.
  - Gain is measured on training data, SHAP here on test customers.
- **Caveat (as in 3.11):** both describe the model, not causes, and both share credit
  unpredictably between near-duplicate features.

### 4.11 Drivers for the 1,000 highest-risk customers, saved for the dashboard

- **Decision:** for the 1,000 test customers with the highest scores, save each one's top 10
  drivers (feature, its value, its SHAP value), plus the score, the real-world probability,
  the actual outcome, the base value and the summed SHAP of all other features, to
  `data/explain/top_customers_shap.parquet` (gitignored: it holds customer-level rows).
- **Why:** the dashboard needs "why is this customer flagged?" for individual customers, and
  computing SHAP inside the app would mean loading the model and features there. The
  "other features" column makes each customer's bars add up to the full score.
- **Example:** 99.8% of these 1,000 customers actually defaulted. The top three
  (`reports/figures/model_06_shap_top_customers.png`) are each driven mainly by a high D_39
  (a delinquency feature: 94, 93 and 63) and a P_2 at or below zero.

### Problems hit in Phase 4

| Problem | Cause | Fix |
|---|---|---|
| In the cost chart (`model_03_cost_threshold.png`) the "approve everyone" label overlapped the logistic regression curve | The label sat where the baseline's cost curve passes close to the dashed "approve everyone" line | Moved the label; found by re-inspecting the chart, as for every chart (1.9) |
| The top customers' probabilities printed as 1.00 | Their probabilities are close to 1, and two decimals rounded them up | Print 3 decimals |
| Worry that the stability decline was a **composition effect** | The customer count grows from 60,315 to 68,837 as newer accounts appear, and the default rate rises with it (23.6% → 25.9%) | Added the same-customers series (60,315 customers every month); it falls just as steadily (4.8) |
| The `shap` library warned that its output for LightGBM binary models changed to a list | Depending on the version, `TreeExplainer.shap_values` returns either one array or a list with one array per class | The check takes `theirs[1]` if it gets a list and the array otherwise, so it works on both |

### Interview questions: Phase 4

1. **"How did you choose the decision threshold?"**
   From explicit costs, not 0.5. I assumed a missed defaulter costs 10 times a rejected good
   customer, converted the scores to real-world probabilities, counted costs with each
   non-defaulter weighted 20, and took the cheapest threshold on validation: 0.097. Theory
   says a calibrated model's best threshold is 1/11 = 0.091, so the two agreeing is also a
   check that the probabilities are right. The ratio is a stated assumption, and I show how
   the threshold moves for ratios 1 to 50.

2. **"Why convert the probabilities before applying the costs?"**
   The model learned on a sample where 25.9% default, because Amex kept only 5% of
   non-defaulters. Its 0.5 means 1/21 in the real population: the odds are 20 times too high.
   The cost trade-off has to use real probabilities, so I divide the odds by 20. It doesn't
   change the ranking, only where the cut falls.

3. **"What happens to the threshold if a missed default costs 20 times as much?"**
   It drops to 1/21 in theory; on validation the cheapest is 0.046. The model then flags 7.8%
   of customers instead of 4.5% and catches 82.0% of defaulters instead of 69.1%, but only
   18.1% of those flagged actually default, against 26.4%. A lender's own ratio picks a row of
   the sensitivity table.

4. **"Precision is 87.8% on your data but 26.5% in reality. Which is right?"**
   Both describe the same decisions. In the sample, non-defaulters were kept at 5%, so each
   flagged non-defaulter stands for 20 real ones. Out of every 1,000 flagged sample customers,
   878 default and 122 don't; in reality those 122 are 2,440, so 878 / 3,318 = 26.5%. The
   real-world figure is what a lender would see. Recall doesn't change, because defaulters
   weren't subsampled.

5. **"Why did you only touch the test set once?"**
   Every choice I made on validation (rounds, variant, threshold) fitted it a little. Test is
   only unbiased if nothing was chosen by looking at it. So everything was fixed first, the
   test run refuses to start if the costs changed since the threshold was set, and I scored it
   once. It came out close to validation, 0.7891 vs 0.7929, so the tuning didn't overfit much.

6. **"What does your stability curve show, and what doesn't it show?"**
   I rebuilt the test customers' features as of each earlier month-end and rescored them
   against the same labels. The Amex metric falls steadily from 0.789 to 0.636 over 11 months,
   mostly in the top 4%; the most recent month alone is worth 0.023. It's not a mix effect:
   the same 60,315 customers show the same trend. But it mixes three causes: shorter history,
   a label further ahead, and feature values unlike training. It shows sensitivity to data
   age, not performance on future customers; that needs later labelled data.

7. **"What is SHAP, and how do you know your values are right?"**
   It splits each prediction into one contribution per feature so they add up exactly to the
   model's score, using a fair-sharing rule from game theory (Shapley values); for trees it can
   be computed exactly. I checked that the contributions add up to the raw score (error 1e-13)
   and that LightGBM's built-in values equal the `shap` library's (difference 0). And the
   direction for P_2 matches the EDA: lower is riskier.

8. **"Why do SHAP and gain importance rank the summary types differently?"**
   Gain is the drop in training loss, which grows roughly with the square of a split's effect,
   so a few big early splits on last values dominate: 52% of gain. Mean |SHAP| is linear and
   averaged over customers, so features that nudge many predictions a little, like std and
   diff, add up: the last value gets 39%, std 11% instead of 5%. Neither says what causes
   default; they describe what this model uses.

---

## Phase 5: drift monitoring with PSI

Headline: against the training customers, the model's score has PSI **0.003** for Kaggle's
customers whose last statement is in April 2019 and **0.066** for those whose last statement
is in October 2019, both under the 0.1 alert level. The five most important source features
stay below 0.1 in every month up to October 2019. A scan of all 1,044 inputs found three
changes in how the data was produced; one of them (B_29 filled in from June 2019) explains the
October 2019 shift. Full write-up in `reports/drift.md`.

### 5.1 PSI: decile bins of the reference, a missing bin, a floor of 1e-4

- **Decision:** PSI = Σ (a_i − e_i) x ln(a_i / e_i) over bins (`src/amex/drift.py`), where e_i is
  the reference's share of bin i and a_i the comparison's share.
  - **Bins:** the **deciles of the reference**, computed once and reused for every comparison,
    so the reference has about 10% in each bin.
  - **One extra bin for missing values.**
  - **Floor:** a share of 0 is replaced by **1e-4** (`EPS`), so the log stays finite.
  - **Bands** (`band()`): below **0.1** stable, **0.1–0.25** moderate shift, above **0.25**
    significant shift.

  This settles the first and fifth Phase 5 open questions (PSI definition, alert thresholds).
- **Why:**
  - **The formula:** in every bin, a − e and ln(a/e) have the same sign, so every term is
    positive or zero. PSI is 0 only when the two distributions are identical, and it is
    symmetric: swapping reference and comparison gives the same value. (It is the
    Kullback–Leibler divergence taken in both directions and added.)
  - **Deciles of the reference:** every bin then holds enough reference customers for a stable
    share, and no bin has a tiny e that blows up ln(a/e). **Fixed once:** if each period got
    its own bins, the PSI values of different months would not be measured on the same scale.
  - **Missing bin:** missingness predicts default (1.7), and a feature that goes from mostly
    missing to always present is a real change. If missing values were dropped, the
    comparison would only see the shape of the present values and miss it (B_29 in 5.9 is
    exactly this case).
  - **Floor:** a bin that is empty in one period would give ln(a/0) = infinity. 1e-4 is a
    thousandth of a 10% bin, so it only matters when a bin is (nearly) empty.
  - **Bands:** a rule of thumb from credit scoring, not a statistical test. How much PSI moves
    by chance depends on sample size, so it was measured here (5.5).
- **Example:** the hand-checked case in `tests/test_drift.py`, two bins:
  reference (0.5, 0.5), comparison (0.7, 0.3):

  PSI = (0.7 − 0.5) ln(0.7/0.5) + (0.3 − 0.5) ln(0.3/0.5) = 0.2 x 0.336472 + 0.2 x 0.510826
  = **0.169460**, a moderate shift.

  Other tests: identical distributions give exactly 0; swapping the two gives the same value;
  an empty bin gives a finite PSI; on normal data a shift of 0.2 standard deviations lands
  between 0.01 and 0.1 and a shift of 0.8 above 0.25; the same values with 20% newly missing
  give more than 0.25.

### 5.2 Bin edges are values that occur; repeated edges are dropped

- **Decision:** the edges are the reference's deciles from **`quantile_disc`** in SQL and
  `np.quantile(..., method="inverted_cdf")` in Python. Both return the smallest value whose
  cumulative share reaches the decile, so every edge is a value that actually occurs. Repeated
  edges are dropped (`list_distinct` in SQL, `np.unique` in Python). A value goes in bin
  "number of edges ≤ value"; missing goes in bin −1.
- **Why:**
  - **Integer features keep real edges.** Many features are integer codes or pile up on one
    value such as 0. The usual interpolated quantile could put an edge at 0.5, between two
    values that can occur, and different tools interpolate differently, so SQL and Python
    could disagree. The discrete definition gives the same edges in both.
  - **Repeated edges dropped.** If 60% of values equal 0, six deciles are all 0. Keeping the
    duplicates would create bins that are empty by construction. Dropping them leaves fewer,
    unequal bins: P_2 keeps all 9 edges (10 bins), D_39 only 5.
- **Example (toy):** reference values 0, 0, 0, 0, 0, 0, 1, 1, 2, 5. Deciles 0.1–0.6 are 0,
  0.7–0.8 are 1, 0.9 is 2, so the edges are [0, 1, 2]:

  | Bin | missing | below 0 | [0, 1) | [1, 2) | 2 and above |
  |---|---|---|---|---|---|
  | Reference share | 0% | 0% | 60% | 20% | 20% |

  `test_sql_binning_matches_numpy` runs the real SQL file on 500 random values (every 25th
  missing) and checks that every bin has the same count as the Python binning.

### 5.3 Statement months: one SQL view over both files, in a throwaway database

- **Decision:** the first view follows the **raw value on every monthly statement**, from
  2017-03 (the first training month) to 2019-10 (the last month of Kaggle's test file),
  against the **March 2018** statements. All of it runs in DuckDB (`sql/drift/`):
  1. `00_all_statements.sql` defines `statements` as one view over `train.parquet` **and**
     `test.parquet`, with `union_by_name = true`;
  2. the usual `01_statements_clean.sql` runs on top, so −1 becomes NULL exactly as in training;
  3. `01_reference_edges.sql` computes the edges on the March 2018 statements (5.2);
  4. `02_statement_month_bins.sql` counts statements per month and bin in one `GROUP BY`.

  Python only turns the counts into shares and applies the PSI formula. The connection is an
  **in-memory database** (`connect(in_memory=True)`), so the project database's `statements`
  view, which points at `train.parquet`, is never replaced.
- **Why:**
  - **March 2018 as reference:** every training customer's last statement is in that month
    (0.8), so it is where the model's `*_last` inputs come from.
  - **Raw values by calendar month:** this view does not depend on the feature pipeline, and
    it shows **when** a change starts (R_1 in April 2018, B_29 in June 2019; 5.9).
  - **SQL:** both files together are far too large for pandas; DuckDB reads only the date and
    the one feature column a query needs.
  - **`union_by_name`:** it matches columns by name and widens a column whose type differs
    between the files (D_59; problems table).
- **Example:**
  ```sql
  CREATE OR REPLACE VIEW statements AS
  SELECT * FROM read_parquet(['{train_parquet}', '{test_parquet}'], union_by_name = true);

  SELECT strftime(S_2, '%Y-%m') AS month,
         CASE WHEN {feature} IS NULL THEN -1
              ELSE len(list_filter({edges}, lambda e: e <= {feature})) END AS bin,
         COUNT(*) AS n
  FROM statements_clean
  GROUP BY ALL;
  ```

### 5.4 Statement-month result: stable, with a sawtooth that follows the window, not the calendar

- **Result** (`reports/drift_statement_months.csv`, `reports/figures/model_07_psi_statement_months.png`):
  the five source features with the largest SHAP importance, **P_2, D_48, D_39, B_4 and B_1**,
  stay **below 0.1 in every month** of both files. The largest value is **0.084** (D_39,
  March 2017).
- **The pattern repeats instead of growing.** P_2, as an example:

  | Month | 2017-03 | 2018-03 | 2018-04 | 2018-10 | 2019-04 | 2019-05 | 2019-10 |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | PSI of P_2 | 0.052 | 0 (reference) | 0.039 | 0.027 | 0.004 | 0.017 | 0.005 |

  PSI falls to about 0 in each group's final month (2018-03 for training, 2019-04 and 2019-10
  for the two test groups) and jumps up when the mix of statements moves away from those final
  months: in April 2018 (start of the April 2019 group's window), in October 2018 (the October
  2019 group's statements start; the monthly count roughly doubles, 436,207 → 851,138), and in
  May 2019 (the April 2019 group has ended, so only the October group's earlier months remain).
- **Why it follows position in the window, not time:** Amex picked customers by their **last**
  statement, and the label is measured from it. Defaulters deteriorate towards that statement
  (Phase 1: their mean P_2 falls from 0.439 to 0.334), so months further from it look
  healthier, whatever the calendar date. The training months show the same decline towards 0,
  and the model was trained on them, so it cannot be drift. Compared at the **same position**,
  October 2019 against March 2018, P_2 has PSI **0.005**.
- **Lesson:** a calendar-month PSI series on this data mixes "where in the customer's history"
  with "when". Like must be compared with like, which is what the customer view (5.5–5.7) does.

### 5.5 Customer view: training customers as reference, and the noise floor

- **Decision:** the second view compares what the model actually sees, its inputs and its
  score, one row per customer. The **reference is the training customers as of 2018-03-31**,
  taken from the 10% dev feature file (`features_asof_2018-03-31_sample10.parquet`, split =
  train): **32,303 customers**. This settles the second Phase 5 open question.
- **Why:**
  - **Training customers:** that is the population the model learned from, and the standard
    choice. The alternative, the test customers' earliest as-of month, is a population with
    shorter histories (4.8), not a natural baseline.
  - **10% sample:** for the reference and the two Kaggle groups all 1,044 inputs are held in
    pandas for the scan (5.8), and memory is limited. 32,303 customers leave over 3,000 in
    each decile.
- **Noise floor:** how much PSI moves from sampling alone. The **held-out test customers at the
  same date** (68,837) come from the same population as the training customers, so any PSI
  between them is noise. Their score PSI is **0.0007** and every key input is at about **0.001 or
  below**. A value near 0.001 means nothing at these sample sizes.

### 5.6 Kaggle's test customers: two groups, features from the same SQL

- **Decision:** `uv run python -m amex.features --source kaggle_test --as-of 2019-10-31 --sample-pct 10`.
  - `register_sources(con, "kaggle_test")` points the `statements` view at `test.parquet`;
    everything after it (`statements_clean`, `feature_source`, the four feature blocks,
    assemble) is the same SQL as in Phase 2.
  - There are no labels, so instead of the split table `kaggle_test_groups()` writes split =
    `'kaggle_test_'` + the month of the customer's last statement, and target = NULL. That
    gives two groups: **2019-04** and **2019-10**.
  - It runs in an in-memory database (as in 5.3), and `--split` is refused with this source.
  - `amex.drift` saves their scores to `data/predictions/kaggle_test_sample10.parquet`.

  This settles the third Phase 5 open question: both comparison periods are used, the
  as-of months of Phase 4 (5.7) and Kaggle's later months.
- **Why:**
  - **The same SQL:** the model must see inputs built exactly as in training. A separate
    pipeline for new data would create differences of its own, which would show up as drift.
  - **Two groups, by last statement:** `test.parquet` holds 467,966 customers whose last
    statement is in April 2019 and 456,655 whose last statement is in October 2019, each with
    about 13 months of history, like the training data. Comparing each group separately
    compares customers at the same position in their window as the reference (5.4).
  - **10% sample:** the same md5 sample rule as 2.8, enough for PSI (5.5).
- **Example:**

  | Run | Customers | Output | Time |
  |---|---:|---|---:|
  | Kaggle test, 10% sample | 91,938 (46,700 April + 45,238 October) | `data/features/features_asof_2019-10-31_sample10_kaggle_test.parquet` | 246 s |

### 5.7 Customer result: the score is stable, with one exception to explain

- **Result** (`reports/drift_customers.csv`, `reports/figures/model_08_psi_customers.png`):

  | Compared with training customers, March 2018 | Customers | PSI of score | Largest PSI of the 5 key inputs | Mean score |
  |---|---:|---:|---:|---:|
  | Held-out test customers, March 2018 (noise floor) | 68,837 | 0.001 | 0.001 | 0.258 |
  | Held-out test customers, history up to Feb 2018 | 68,062 | 0.004 | 0.002 | 0.252 |
  | Held-out test customers, history up to Dec 2017 | 66,344 | 0.023 | 0.011 | 0.235 |
  | Held-out test customers, history up to Sep 2017 | 64,202 | 0.068 | 0.036 | 0.209 |
  | Held-out test customers, history up to Apr 2017 | 60,315 | **0.211** | 0.152 (P_2_min) | 0.174 |
  | Kaggle test, last statement April 2019 | 46,700 | 0.003 | 0.003 | 0.249 |
  | Kaggle test, last statement October 2019 | 45,238 | **0.066** | 0.006 | 0.249 |

  The reference's own mean score is 0.258. The five key inputs are the top SHAP inputs:
  P_2_last, P_2_min, B_1_last, D_48_last, P_2_mean (4.10).
- **Shorter histories:** scoring with older, shorter histories moves the score more and more,
  up to a moderate **0.211** with history up to April 2017. Most of that is **P_2_min**
  (0.152): the minimum over 2 statements is higher than the minimum over 13, because there are
  fewer months in which to hit a low value. This is the input side of the Phase 4 stability
  decline (4.8), and it confirms that cause 3 there (inputs unlike training) is real.
- **April 2019 group:** no drift in the score (0.003), 13 months after the training data ends.
- **October 2019 group:** the five key inputs are stable (≤ 0.006) and the mean score is the
  same as the April group's (0.249), yet the score's PSI is **0.066**: under 0.1, but about 20
  times the April group's. Something outside the top five features changed the shape of the
  score distribution. 5.8 finds it.

### 5.8 Scan of all 1,044 model inputs

- **Decision:** compute the PSI of **every** model input for each Kaggle group against the
  reference (`all_inputs_psi()`, `reports/drift_all_inputs.csv`, sorted by the larger of the
  two values). The three source features with the largest PSI (B_29, R_1, D_121) are then added
  to the statement-month view (5.3), to see when each change began. This settles the fourth
  Phase 5 open question: the proposed list (top SHAP features plus the score) is kept, but it
  was not enough on its own.
- **Why it was added:** the top features were stable, yet the October group's score moved.
  Watching only the important features assumes that a change in a less important one cannot
  move the score. Here that assumption was wrong.
- **Result:**

  | | April 2019 group | October 2019 group |
  |---|---:|---:|
  | Inputs with PSI above 0.25 | 35 | 46 |
  | Inputs with PSI 0.1–0.25 | 16 | 20 |
  | Source features they come from (above 0.25) | 14 | 16 |

  Most are `diff` and `std` inputs, which measure month-to-month movement. The top of the list:

  | Input | PSI, April 2019 group | PSI, October 2019 group |
  |---|---:|---:|
  | B_29_last | 0.003 | 11.27 |
  | R_1_min | 7.69 | 7.69 |
  | R_1_last | 6.46 | 6.45 |
  | D_121_std | 1.86 | 1.45 |
  | D_59_mean | 1.64 | 1.52 |

  B_29 moves in the October group only, which makes it the candidate for the October score
  shift; R_1 moves in both groups equally.

### 5.9 Three data-pipeline changes, and how each was confirmed

- **Decision:** for each flagged source, go back to the raw statements and measure what
  changed and how much it affects the model, rather than just reporting a large PSI
  (`reports/drift_checks.json`).
- **B_29: filled in from June 2019.**
  - **What:** missing on **92–94%** of statements in every month up to May 2019, present on
    **every** statement from June 2019 (missing on 0.03% in June 2019). Statement-month PSI
    jumps from 0.001 (May 2019) to **10.22** (June 2019). The April 2019 group's window ends
    before June 2019, which is why only the October group is affected.
  - **Why PSI is so large:** mostly the missing bin. The reference has 94.1% of customers with
    B_29_last missing, the October group 0.004% (floored to 0.01%). That bin alone contributes
    (0.0001 − 0.941) x ln(0.0001/0.941) ≈ 8.6 of B_29_last's 11.27.
  - **How it was proved to cause the score shift (`b29_what_if()`):** set the 6 B_29 inputs
    of the October group back to missing, as they would have been before June 2019, and rescore
    with the unchanged model. The score PSI falls from **0.066 to 0.005**, close to the April
    group's 0.003. Changing one thing and watching the effect disappear is stronger evidence
    than a correlation between two PSI values.
  - **Why a feature with 0.5% of SHAP importance can do this:** the model learned what a
    present B_29 means from the roughly 6% of training customers who had one. In October 2019
    every customer goes down that branch of the trees.
- **R_1: noise removed at the file boundary.**
  - **What:** the change happens exactly where `train.parquet` ends: statement-month PSI is at
    most 0.035 in the training months and **6.68** in April 2018, the first month of the test
    file. In training, small values carry noise of **0.0006–0.009**; in the test file they are
    **exactly 0**. Large values are unchanged (95th percentile about 0.50 in both). This is a
    difference in how the two files were produced, not in the customers.
  - **Effect on the model (`r1_noise_splits()`):** **187 of the model's 352 splits** on R_1's
    last, min, max and mean inputs have a threshold inside the band (0, 0.01). More than half
    of those splits separate customers by noise. Yet the April 2019 group's score PSI is only
    **0.003**, so the overall effect on the score distribution is small. R_1 carries 2.1% of
    SHAP importance.
- **D_121 (and D_115, D_118, D_119): more month-to-month noise.**
  - **What:** the values are unchanged (median 0.595 in training vs 0.602 in the test file),
    but the month-to-month variation is larger: the std across a customer's statements has
    median **0.0068** in training vs **0.0083**. Only the `std` and `diff` inputs move.
    D_121 carries 0.8% of SHAP importance.
- **Two more file-level differences:**
  - **D_59** is stored as an 8-bit integer (TINYINT) in `train.parquet` and a 16-bit integer
    (SMALLINT) in `test.parquet`, with a maximum of **968** in the test file against **108** in
    training: an encoding change, also visible in the scan (D_59_mean 1.64).
  - **D_86** contains −1 (missing) only in `test.parquet` (1,067 rows). It is now in the
    `NULLIF` list of `01_statements_clean.sql`, like the other 55 columns. Training features do
    not change, because train has no −1 in D_86.
- **Example (what to tell a data team):**

  | Source | Largest PSI | What changed | Effect on the score |
  |---|---:|---|---|
  | B_29 | 11.3 | missing → always present, from June 2019 | October group 0.066 → 0.005 without it |
  | R_1 | 7.7 | small values: noise → exactly 0, from April 2018 | 187 of 352 level splits sit in the removed band; score PSI 0.003 |
  | D_121 | 1.9 | larger month-to-month noise | only std and diff inputs |

### 5.10 What this means for production monitoring, and the limits

- **For this model:** the population it scores in 2019 looks like the one it was trained on,
  in the important features and in the score. The October 2019 group's shift has one
  identified cause with a measured size.
- **What a production monitor should do, based on this:**
  1. **PSI on the score and on every input**, each scoring run, against a fixed training
     reference whose bin edges are stored, not recomputed.
  2. **Measure the noise floor** with a held-out sample from the reference period, so an
     alert level means something at the actual sample size. 0.066 is far above a floor of
     0.001 and worth a look, even though it is under 0.1.
  3. **Go from a large PSI to the raw data,** month by month, to find when and where the change
     started. Here every large value was a change in how data was produced (a field filled
     in, noise removed, a type changed), not a change in customers.
  4. **Check the data before the model sees it:** types, missing shares, allowed values and
     precision per column (a data contract with the team that produces it). That would have
     caught D_59, D_86, B_29 and R_1 before scoring.
  5. **Make the model robust to such changes:** rounding R_1 and similar noisy features before
     training would stop the model splitting on noise.
  6. **Track real performance once labels arrive** (120 days after the statement).
- **Limits:**
  - **No labels** for the later months: PSI shows that the inputs moved, not whether accuracy
    fell. A stable PSI does not prove accuracy held either: the link between features and
    default could change while the inputs look the same (concept drift).
  - **0.066 is below the usual alert level,** so a monitor using only the rule of thumb would
    not have flagged the October group.
  - **Sample sizes:** both Kaggle groups are 10% samples (about 46,000 customers each) and the
    reference is a 10% sample of training customers (32,303). Sampling noise in PSI at these
    sizes is about 0.001.
  - **One variable at a time:** PSI compares each input's own distribution. A change in how
    inputs move together would not show up.

### Problems hit in Phase 5

| Problem | Cause | Fix |
|---|---|---|
| The view over both statement files failed to build | D_59 is TINYINT in `train.parquet` but SMALLINT in `test.parquet`, and the value 376 could not be cast to TINYINT | `union_by_name = true`, which matches columns by name and widens the type; the type difference itself was reported as a finding (5.9) |
| D_86 has −1 values in the test file | −1 means missing, but D_86 never contains −1 in `train.parquet`, so it was not in the Phase 0 `NULLIF` list | Added D_86 to the list; training features are unchanged |
| Background run logs were flooded with progress bars | DuckDB draws a progress bar for long queries, and redirected to a file every redraw becomes text | `SET enable_progress_bar = false` in `connect()` |
| The first draft of the customer table reported the mean real-world probability | That mean was taken over an unweighted sample. A population rate needs each non-defaulter weighted 20, which needs labels, and Kaggle's test file has none, so the number was neither the sample nor the population rate | Report the mean score on the sample scale instead: every group is scored the same way, so it is comparable across groups |
| The report first gave D_59's maxima as 960 vs 100 | They came from two single months, not from the whole files | Corrected to the whole-file maxima, 968 (test) vs 108 (train), found by re-checking report numbers against the data |

### Interview questions: Phase 5

1. **"What is PSI, and why use the deciles of the reference for the bins?"**
   It compares two distributions bin by bin: the sum of (actual share − expected share) x
   ln(actual / expected). It is 0 for identical distributions and grows with the shift. Deciles
   of the reference give every bin about 10% of the reference, so no share is tiny enough to
   blow up the log, and fixing the edges once means every later period is measured on the
   same scale. Rule of thumb: under 0.1 stable, over 0.25 significant.

2. **"Why a separate bin for missing values?"**
   In this data missingness predicts default, and a field that stops being missing is a real
   change to what the model sees. With missing values dropped, B_29 going from 94% missing to
   always present would have been almost invisible; with its own bin it gives a PSI of 11.

3. **"Your five most important features were stable, yet the score moved. How?"**
   The score depends on all 1,044 inputs. In the October 2019 group the top five stayed under
   0.006, but B_29, which has only 0.5% of SHAP importance, went from mostly missing to always
   present, so every customer went down a branch of the trees that only about 6% of training
   customers took. That is why I scan every input, not only the important ones.

4. **"How did you prove B_29 caused the shift, rather than just coinciding with it?"**
   A what-if: I set the October group's 6 B_29 inputs back to missing, as before June 2019,
   and rescored with the same model. The score PSI fell from 0.066 to 0.005, about the April
   group's 0.003. Changing one thing and seeing the effect disappear is much stronger than
   noticing two PSI values are both high.

5. **"R_1 has a PSI of 7.7. If the score PSI is only 0.003, is it a problem?"**
   Not for the score distribution as a whole, but it is a warning. R_1's small values carry
   noise in the training file and are exactly 0 in the later file, and 187 of the model's 352
   splits on R_1's level inputs sit inside that noise band, so the model learned noise. A
   stable distribution can still hide individual customers whose scores moved. I'd round R_1
   before training and add a precision check on incoming data.

6. **"Why does PSI rise when you score customers with shorter histories?"**
   The inputs summarise the history, and a shorter history changes them: the minimum P_2 over
   2 statements is higher than over 13, because there are fewer chances to hit a low value. So
   with history up to April 2017 P_2_min has PSI 0.152 and the score 0.211. The model is seeing
   inputs unlike its training data, which is part of why performance declines in Phase 4.

7. **"What would you set up to monitor this model in production?"**
   PSI on the score and every input each run, against a fixed training reference with stored
   bin edges; alert levels checked against a measured noise floor, since 0.066 was 20 times
   the other group but under 0.1; schema and data checks before scoring (types, missing
   shares, allowed values, precision); a drill-down by month to find where a change starts;
   and real performance tracking once labels arrive after 120 days.

8. **"What can't PSI tell you?"**
   Whether accuracy changed: it needs no labels, so it can only say the inputs moved. A stable
   PSI also doesn't prove the model still works, because the relationship between features and
   default can change while the inputs look the same. It looks at one variable at a time, so it
   misses changes in how features move together. And its value depends on the bins and the
   sample size, so a fixed threshold like 0.1 is only a rule of thumb.

---

## Phase 6: Streamlit dashboard

Headline: `uv run streamlit run app/streamlit_app.py` opens a four-tab dashboard on files the
pipeline has already written: individual customers with SHAP drivers that add up to their
score, a threshold slider with editable costs, the PSI drift results, and notes on the data.
It trains nothing and builds no features. A test checks that its threshold numbers equal the
Phase 4 test results, and a headless run of the whole app is part of the test suite
(40 tests pass).

### 6.1 The app reads only pipeline outputs, and names the command for any missing file

- **Decision:** the app reads ten files: the test and validation predictions, the SHAP
  drivers (`data/explain/top_customers_shap.parquet`), `threshold.json`, `test_results.csv`,
  `test_summary.json` and the four drift outputs (`test_summary.json` was added to the list in
  Phase 7, after the decision-log review found the headline read it unchecked). Each file is listed in `REQUIRED` in `src/amex/dashboard.py`
  next to the command that writes it. Before drawing anything, the app calls
  `missing_files()`; if any file is missing it shows an error, the commands to run (each one
  once, sorted), the missing file names, and stops (`st.stop()`). This settles the first and
  sixth Phase 6 open questions.
- **Why:**
  - **No training or feature building in the app:** the full feature run alone took 502 s
    (2.10), and loading the training matrix peaked at 1.59 GB of memory (3.2). Reading saved
    outputs also means the app shows the same numbers as the reports, because they come from
    the same files.
  - **A clear message instead of a crash:** the raw data cannot be redistributed (0.7), so on
    a fresh clone every one of these files is missing. A `FileNotFoundError` traceback tells a
    reviewer nothing; the exact command tells them what to do.
- **Example** (`src/amex/dashboard.py`, shortened):
  ```python
  REQUIRED = {
      PRED_DIR / "test_lgbm.parquet": "uv run python -m amex.evaluate --split test",
      SHAP_FILE: "uv run python -m amex.explain",
      path("reports_dir") / "drift_customers.csv": "uv run python -m amex.drift",
      ...
  }
  ```
  With only the drift step not yet run, the page shows one command,
  `uv run python -m amex.drift`, and lists the four drift files it will write.

### 6.2 A Streamlit-free data layer that reuses Phase 4's `cost_curve()`

- **Decision:** all loading and calculation lives in `src/amex/dashboard.py`, which does not
  import Streamlit. `app/streamlit_app.py` only lays out widgets, tables and charts. The
  threshold numbers come from `threshold_table()`, which is simply `cost_curve()` from
  `src/amex/threshold.py` (4.2), with `to_population_prob()` and `bayes_threshold()` from the
  same module.
- **Why:**
  - **Testable:** plain pytest can call the data functions without starting a server or a
    browser.
  - **One implementation of the cost:** if the app had its own cost formula, the two could
    drift apart and the dashboard would quietly disagree with the report. Reusing the function
    makes agreement the default, and a test checks it.
- **Example** (`tests/test_dashboard.py`): at the chosen threshold with costs 10 : 1 on test,
  the dashboard's recall must equal `reports/test_results.csv` within 1e-5 and its cost per
  1,000 within 1e-3. Both hold: recall **68.6%**, cost **86.6**.
  ```python
  curve = dash.threshold_table(y, p, 10, 1)
  s = dash.threshold_summary(curve, dash.chosen_threshold(), 10, 1)
  assert s["recall"] == pytest.approx(phase4.recall, abs=1e-5)
  assert s["cost"] == pytest.approx(phase4.cost_per_1000, abs=1e-3)
  ```

### 6.3 Every load cached with `st.cache_data`

- **Decision:** five small wrappers in the app, each decorated with `@st.cache_data`:
  `load_customers()`, `load_drivers(customer_id)`, `load_curve(split, c_fn, c_fp)`,
  `load_drift()` and `load_headline()`. This settles the fifth Phase 6 open question.
- **Why:** Streamlit reruns the whole script from the top after every click. Without a cache,
  every move of the slider would reread the parquet files and recompute the cost curve over
  68,837 customers. `st.cache_data` stores the result per set of arguments, so a cost curve
  is computed once per (split, costs) combination, and moving the slider only looks up one row
  in it. It also hands back a copy of the cached data each time, so code further down the
  script cannot change the cached table by accident.
- **Example:**

  | User action | What runs again |
  |---|---|
  | Moves the threshold slider | only the lookup of that threshold's row (`threshold_summary()`) |
  | Changes the missed-defaulter cost from 10 to 20 | one new `cost_curve()` for that split, then cached |
  | Picks another customer | that customer's drivers, once |

### 6.4 Layout: four headline tiles, a cost sidebar and four tabs

- **Decision:**
  - **Tiles** (from `test_results.csv` and `test_summary.json`): Amex metric on test 0.789
    (+0.081 vs logistic regression), ROC-AUC 0.961, defaulters caught at the chosen threshold
    68.6%, cost per 1,000 customers (at 10:1) 86.6 (−85.1 vs approving everyone).
  - **Sidebar:** the two costs (6.8).
  - **Tabs:**

    | Tab | Shows | Reads |
    |---|---|---|
    | Highest-risk customers | two customer lists; one customer's SHAP drivers (6.5, 6.6) | `top_customers_shap.parquet` |
    | Threshold and cost | slider, five numbers, cost and trade-off charts (6.7) | test or validation predictions, `threshold.json` |
    | Drift (PSI) | statement-month chart, customer-group table, largest input shifts (6.9) | the four drift outputs |
    | About the data | the 5% sample, the model, the limits | nothing (text) |
- **Why:** each tab answers one question a user would ask: who is risky and why, where to draw
  the line and what it costs, whether the data still looks like the training data, and what
  the numbers can and cannot be trusted for. The tiles give the answer in one line before any
  of that.

### 6.5 Two customer lists: the 1,000 highest-risk, and the 500 closest to the threshold

- **Decision:** `amex.explain` now saves SHAP drivers for two groups of test customers (the
  `group` column): the **1,000 highest-risk** (as in 4.11) and the **500 whose real-world
  probability is closest to the 0.097 threshold**, chosen from everyone outside the top 1,000.
  `risk_rank` is now each customer's rank among all 68,837 test customers. A radio button
  switches between the lists. This changes the second Phase 6 open question, which proposed
  the highest-risk list only.
- **Why the second list:** the 1,000 highest-risk customers are not instructive. They all
  score near 1 (real-world probability 0.931–0.998), 99.8% of them defaulted, and their
  explanations look alike (high D_39, P_2 at or below zero; 4.11). Nobody needs a model to
  reject them. The decisions that matter, and the ones a credit officer would review, are at
  the threshold, where a small change in an input flips the decision.
- **A calibration check for free:** the near-threshold customers have real-world probability
  0.092–0.101, which is **0.670–0.693 on the sample scale** (the odds are 20 times higher;
  4.2). Converting the threshold itself: real odds 0.097 / 0.903 = 0.107, x 20 = 2.15 sample
  odds, 2.15 / 3.15 = **0.68**. If the model is calibrated, about 68% of these customers
  should have defaulted in the sample. **67.4%** did.
- **Example** (`data/explain/top_customers_shap.parquet`):

  | List | Customers | Rank among 68,837 | Real-world probability | Sample probability | Actually defaulted (sample) |
  |---|---:|---:|---:|---:|---:|
  | Highest risk | 1,000 | 1–1,000 | 0.931–0.998 | 0.996–1.000 | 99.8% |
  | Near threshold | 500 | 13,682–14,181 | 0.092–0.101 | 0.670–0.693 | 67.4% |

  At the real-world mix (each of the 163 non-defaulters counted 20 times), the near-threshold
  group's default rate is 337 / (337 + 3,260) = 9.4%, inside its predicted range.

### 6.6 SHAP bars that add up to the score

- **Decision:** for the selected customer, a bar chart of the top 10 drivers in log-odds,
  labelled "feature = value" (or "missing"), orange for "towards default" and blue for "away
  from default", the same colours as defaulter and non-defaulter everywhere else (1.9). Under
  the chart, one line adds it up:

  **average customer (base value) + top 10 inputs + other 1,034 inputs = log-odds →
  probability on the sample → probability at the real-world default rate.**
- **Why:**
  - **A top-10 chart alone does not add up.** The other 1,034 inputs together can move the
    score a lot; without that term a user cannot tell how much of the score the bars explain.
    The "other" column was saved for this reason in 4.11.
  - **Log-odds is the scale where SHAP adds.** Probabilities do not add; log-odds do. So the
    sum is done in log-odds and converted only at the end: sigmoid for the sample probability,
    then the prior correction for the real-world one.
  - **The bars are the same on both scales.** The prior correction subtracts ln(20) from every
    customer's log-odds, which only moves the base value (4.9). So the bars need no
    conversion; only the final number does.
- **Check:** `test_drivers_add_up_to_the_customers_probability` takes one customer from each
  list, adds the parts, converts, and compares with the probability saved by `amex.explain`
  (relative tolerance 1e-6). It also checks there are exactly 10 drivers.
- **Example** (a typical near-threshold customer, using the median of each part over the 500):
  base value **−2.88** + top 10 **+2.38** + other 1,034 **+1.27** = **+0.77** log-odds →
  sample probability 1 / (1 + e^−0.77) = 0.68 → real-world about 0.097, right at the threshold.

### 6.7 Threshold slider: log-spaced, on the real-world probability

- **Decision:** a `select_slider` whose options come from `dashboard.threshold_options()`:
  160 values spaced evenly on a log scale from 0.005 to 0.6, rounded to 3 significant figures,
  plus the chosen threshold (161 in all). It starts at the chosen threshold, 0.0968 to 3 significant figures (displayed as 0.097). A radio button picks
  test or validation customers. Five numbers update with it:
  1. **customers flagged**, at the real-world mix (non-defaulters x 20);
  2. **recall**, the share of all defaulters flagged;
  3. **precision at the real-world mix**, with the sample precision in the tooltip (4.6);
  4. **expected cost per 1,000**, with its gap to the cheapest threshold on these customers;
  5. **the cost of approving everyone**, the do-nothing comparison.

  Two charts on a log threshold axis from 0.002 to 1: the cost curve with its cheapest point
  marked, and recall, precision and share flagged. A solid line marks the slider, a dashed one
  the chosen 0.097. This settles the third Phase 6 open question.
- **Why:**
  - **Log spacing:** the cheapest thresholds for cost ratios from 5 : 1 to 50 : 1 lie between
    0.018 and 0.173 (4.4). Most of the useful range is 0.01–0.2, a small corner of [0, 1]. A
    linear slider in steps of 0.01 would jump straight from 0.09 to 0.10. With log spacing each
    step is about 3% larger than the one before, so there are about 100 positions between 0.01
    and 0.2.
  - **The options live in `dashboard.py`,** not in the app: a `select_slider` only accepts
    values from its list, so the app test reads the same list to pick a valid value.
  - **Real-world probability, real-world counts:** precision and share flagged are what a
    lender would see, not the 25.9%-default sample (4.2).
- **Example** (test, costs 10 : 1):

  | | Threshold | Flagged | Recall | Precision real mix (sample) | Cost per 1,000 |
  |---|---:|---:|---:|---:|---:|
  | Approve everyone | – | 0% | 0% | – | 171.7 |
  | Slider at the chosen value | 0.0968 (shown as 0.097) | 4.4% | 68.6% | 26.5% (87.8%) | 86.6 (+0.3 vs cheapest) |
  | Cheapest on test | 0.087 | | | | 86.3 |

  The chosen threshold, fixed on validation, costs only 0.3 per 1,000 more than the best
  threshold found by looking at test, which confirms again that it transfers (4.5).

### 6.8 Costs editable in the sidebar, with the Bayes threshold shown

- **Decision:** two number inputs, "approve a customer who defaults" and "reject a customer
  who would have paid", starting from `config.yaml` (10 and 1). The sidebar shows the ratio
  and the Bayes threshold c_fp / (c_fp + c_fn) (4.3). The threshold tab recomputes the cost
  curve with these costs and prints the cheapest threshold on the chosen customers next to the
  Bayes threshold. The dashed line stays at 0.097, chosen at 10 : 1.
- **Why:** the 10 : 1 ratio is our assumption (4.1). A lender has its own numbers; the useful
  thing is to let them type them in and see the threshold and cost move, instead of asking
  them to trust ours. Showing the empirical cheapest threshold next to the Bayes threshold is
  the calibration check of 4.3, live: if the two disagree badly at some ratio, the
  probabilities are not to be trusted there.
- **Example** (test, costs 20 : 1): cheapest threshold **0.047**, Bayes **0.048**. Leaving the
  slider at 0.0968 (shown as 0.097) now costs 140.5 per 1,000 against 126.8 at the cheapest threshold, and
  approving everyone costs 343.4. The headline tile still shows the cost at 10 : 1 and says so
  in its label (problems table).

### 6.9 Drift tab: features to choose, a log option, fixed colours

- **Decision:**
  - **Statement-month chart** (`drift_statement_months.csv`): a multiselect of the eight
    source features in the file (P_2, D_48, D_39, B_4, B_1, B_29, R_1, D_121); the five key
    features are selected at the start. Dashed lines at 0.1 and 0.25, and a vertical line
    where the training file ends (March 2018).
  - **Optional log scale:** a toggle switches the y axis to a symmetric log scale
    (`symlog`, roughly linear below 0.01), with ticks at 0, 0.01, 0.05, 0.1, 0.25, 1, 5 and 10.
  - **Fixed colours:** the colour scale's domain is all eight features in file order, so P_2
    keeps its colour whatever else is selected; the legend lists only the selected features.
  - **Customer-group table** (`drift_customers.csv`): the seven comparison groups with their
    score PSI and the PSI of the five key inputs, shaded from white to blue between 0 and 0.3.
  - **The B_29 what-if** as a caption, read from `drift_checks.json`: the October 2019 group's
    score PSI of 0.066 falls to 0.005 with B_29 set back to missing (5.9).
  - **Largest shifts:** the top 15 of the 1,044-input scan (`drift_all_inputs.csv`).

  This settles the fourth Phase 6 open question, adding the input scan and the what-if.
- **Why:**
  - **Log option:** B_29 and R_1 reach PSI 6–11, while the key features stay under 0.1. On a
    linear axis the key features are flat lines along the bottom. A plain log axis cannot show
    the reference month, whose PSI is exactly 0; symlog is linear near 0 and logarithmic
    above, so both fit. It is optional because a linear axis is easier to read for most users.
  - **Fixed colours:** by default Altair hands out colours in the order of the features
    present, so removing one feature would recolour the others and a user comparing two
    selections would be misled.
  - **The what-if caption:** a large PSI on its own invites the wrong conclusion ("the
    customers changed"). The caption gives the explanation and its evidence in one sentence.
- **Example:** with only P_2 and B_29 selected, P_2 keeps the first colour of the palette and
  B_29 the sixth, and the legend shows just those two.

### 6.10 Light theme pinned, and a headless test of the whole app

- **Decision:** `.streamlit/config.toml` sets `base = "light"`. `test_app_runs_without_errors`
  runs the real app with Streamlit's `AppTest` (no browser): it checks there is no exception
  and that there are 4 tabs, then moves the threshold slider to another option, switches to
  validation customers, reruns, and checks again that there is no exception and that the
  "Customers flagged" number is shown.
- **Why:**
  - **Light theme:** Streamlit follows the viewer's system theme by default. The chart text
    colours and palette (from `amex.plotting`, as in every report figure) are chosen for a
    white background and were hard to read on the dark one.
  - **Headless test:** the data-layer tests cannot catch an error in the app script itself,
    such as a wrong column name in a table. `AppTest` executes the script as Streamlit would,
    including widget changes.
- **Example:** the three dashboard tests are skipped, not failed, when the pipeline outputs are
  missing (`pytest.mark.skipif(bool(dash.missing_files()), ...)`), so the suite still runs on
  a fresh clone without data.

### Problems hit in Phase 6

| Problem | Cause | Fix |
|---|---|---|
| `AppTest` could not find the app | `AppTest.from_file` resolves a relative path against the **test file's** folder, not the folder pytest was started from | Build the path from the project root: `ROOT / "app" / "streamlit_app.py"` |
| The running app raised `AttributeError` for a new function in `amex.dashboard` | On a code change Streamlit reruns the app script, but it does not reload package modules that were already imported | Restart the server after changing `amex` code. Tests were unaffected, because each pytest run starts a new process |
| The browser pane showed Streamlit's dark theme, with chart text hard to read | Streamlit follows the system theme; the chart colours assume a light background | Pinned `base = "light"` in `.streamlit/config.toml` |
| The threshold slider was too coarse where it matters | A linear slider over [0, 1] has only a few steps between 0.01 and 0.2 | A log-spaced `select_slider`; its options live in `dashboard.threshold_options()` so the test can use them (6.7) |
| Chart curves started to the left of the plot | The cost curve includes thresholds near 0, below the log axis's lower limit of 0.002 | The thinned curve for charts (`curve_for_chart()`) now starts at 0.002 |
| Table columns and a chart legend were cut off | The default column widths, long labels and a one-row legend did not fit the two-column layout | Set column widths, shortened labels ("Defaulted"), and a 3-column legend |
| The drift legend listed all eight features even when fewer were shown | The legend follows the colour scale's domain, which is fixed to all eight features (6.9) | Kept the fixed domain for the colours, but set the legend's values to the selected features |
| The headline cost tile stayed the same when the sidebar costs changed | It reads the Phase 4 test result, computed at 10 : 1 | Its label now says "(at 10:1)"; the threshold tab shows the cost at the sidebar's costs |
| The near-threshold customers' top drivers almost all point towards default, which looked like a bug | Expected: the base value is −2.88 log-odds (sample probability about 0.05), and reaching the threshold, about +0.76, takes several pushes towards default. On average 9.2 of the 10 bars are orange | No fix needed; the explanation is in 6.6 and the bars add up (tested) |

### Interview questions: Phase 6

1. **"How do you know the dashboard shows the same numbers as your report?"**
   It doesn't compute them separately. The app's data layer calls the same `cost_curve()`
   function that produced the Phase 4 results, on the same saved predictions, and a test
   checks that at the chosen threshold the dashboard's recall and cost per 1,000 equal the
   values in `reports/test_results.csv`: 68.6% and 86.6.

2. **"Why did you separate the data layer from the Streamlit code?"**
   So it can be tested with plain pytest, without a server. All loading and calculation is in
   a module that doesn't import Streamlit; the app only draws. It also keeps one copy of the
   business logic, so the app can't drift away from the pipeline. On top of that, one headless
   `AppTest` runs the whole script, including moving the slider, to catch errors in the layout
   code.

3. **"Why show customers near the threshold rather than only the riskiest?"**
   The 1,000 riskiest all score near 1 and 99.8% of them defaulted, so their explanations
   teach nothing and nobody needs a model to reject them. The near-threshold customers are
   where a small change flips the decision, which is what a credit officer would review. They
   also gave a calibration check: 0.097 at the real-world mix is about 0.68 on the sample
   scale, and 67.4% of them defaulted.

4. **"What do the SHAP bars mean, and why do they add up?"**
   Each bar is how much one input moved this customer's log-odds of default away from the
   average customer's. SHAP values are additive by construction: base value plus all
   contributions equals the model's raw score. I show the top 10 plus one term for the other
   1,034 inputs, so the line adds up exactly, then convert to a probability on the sample
   and at the real-world default rate. A test checks the sum against the saved probability.

5. **"How should a business user use the cost inputs?"**
   Put in what a missed defaulter and a wrongly rejected good customer actually cost them, for
   example 20 and 1. The tab then shows the cheapest threshold for those costs, here 0.047 on
   test, next to the theoretical one, 0.048, and what any other threshold would cost compared
   with it. They should pick a threshold on validation customers and only confirm it on test,
   as I did, and remember the ratio is a judgement, so it's worth looking at a range.

6. **"What would you add before putting this in front of real credit officers?"**
   Authentication and role-based access, since it shows individual customers. An audit log of
   who looked at what and which decisions were made. The model version and data date on every
   page. Monitoring with alerts rather than a tab someone has to open: PSI on the score and
   inputs each scoring run. And reason codes that meet adverse-action rules: SHAP values on
   anonymised features aren't an explanation you can send a customer, so they'd need mapping
   to approved, plain-language reasons and a legal review.

---

## Phase 7: README, cleanup and resume bullets

Headline: `README.md` is rewritten for a reader with two minutes. It opens with the test-set
result (Amex metric 0.789 against 0.709 for the baseline; 68.6% of defaulters caught; cost
per 1,000 customers 86.6 against 109.7 and 171.7), then the problem, data, approach, a
results table with bootstrap CIs, findings, limitations, how to run and the repository layout.
The code passes `ruff check` on rules F, E9 and B, two unused helpers are gone, the dashboard
now checks for `test_summary.json` at startup like every other file it reads, and 40 tests
pass. A full run from a fresh clone was
**not** done in this phase (7.8).

### 7.1 README order and audience: headline numbers first

- **Decision:** the README is written for a recruiter or hiring manager first and a person
  who will run the code second. Order:
  1. one paragraph on what the project is, then a **headline** paragraph of test numbers;
  2. the problem (default = balance unpaid within 120 days of the latest statement; two
     kinds of mistake with different costs);
  3. the data (statements, customers, fields, the 25.9% sample rate against about 1.7% in
     the real world);
  4. the approach in five numbered steps (SQL features, split, baseline then LightGBM,
     threshold from costs, explain and monitor);
  5. the results table, with the findings as bullets under it, and two figures;
  6. the dashboard, limitations, how to run, and the repository layout.

  Details stay in `reports/` and in this log, linked under "Full write-ups". This settles the
  first Phase 7 open question.
- **Why:** a reader who stops after the first screen should still know what was built and
  how well it works. "Does it work, and by how much?" is answered by numbers, so they come
  first. The run commands matter only to someone who has already decided to clone the
  repository, so they go near the end. Every model-performance number in the README is from
  the test set, so the headline and the table cannot disagree.
- **Example** (the headline paragraph): LightGBM **0.789** on the Amex metric against
  **0.709** (difference +0.081, 95% CI 0.075–0.087); at the 10:1 threshold it flags **4.4%**
  of customers and catches **68.6%** of defaulters; expected cost per 1,000 customers falls
  from 171.7 (approve everyone) and 109.7 (baseline) to **86.6**.

### 7.2 Results table: test set only, both models, CIs on the Amex metric and cost

- **Decision:**
  - **Test set only:** 68,837 customers, evaluated once after every choice was made on
    validation (4.6). The validation comparison, including the three imbalance variants,
    stays in `reports/models.md` and is linked, not copied. This changes the proposal, which
    put validation and test Amex in the same table.
  - **Both models side by side,** ten rows from `reports/test_results.csv`: Amex metric,
    Gini, top-4% capture, ROC-AUC, PR-AUC at the real-world rate, threshold, share flagged,
    recall, real-world precision, and cost per 1,000.
  - **95% bootstrap CIs (200 resamples) on two rows only:** the Amex metric and cost per
    1,000. The CIs of the *differences* (+0.081 Amex; −23.1 cost) are in the text below.
  - **No accuracy.**
- **Why:**
  - **Test, not validation:** validation chose the number of boosting rounds, the imbalance
    variant and the threshold, so its numbers are slightly optimistic (LightGBM Amex 0.7929
    on validation, 0.7891 on test). Two sets of numbers in one table invite the reader to
    quote the better one.
  - **CIs on two rows:** the claims rest on two things, the ranking (Amex metric) and the
    business result (cost). `test_results.csv` has CIs for every row, but ten pairs of
    brackets would make the table hard to read.
  - **No accuracy:** at the real-world default rate of about 1.7%, approving everyone is
    right for about 98% of customers (74% on the sample; `reports/models.md`). A metric that
    gives doing nothing a high score says nothing about the model.
- **Example** (four of the ten rows):

  | Metric | Logistic regression | LightGBM |
  |---|---|---|
  | Amex metric | 0.709 [0.702–0.715] | **0.789** [0.783–0.796] |
  | ROC-AUC | 0.940 | 0.961 |
  | Recall: defaulters caught | 63.6% | 68.6% |
  | Expected cost per 1,000 (approve everyone: 171.7) | 109.7 [107.5–112.5] | **86.6** [84.7–88.8] |

### 7.3 Precision: the real-world figure, the sample figure, and the multiple of the base rate

- **Decision:** the table shows precision at the real-world default rate, **26.5%** (18.8%
  for the baseline). A bullet under the table explains it: 26.5% of flagged customers
  default against 1.7% of all customers, **15 times the base rate**, and on Kaggle's sample
  the same rule gives **87.8%**.
- **Why:**
  - **26.5% on its own looks bad.** It reads as "three in four flagged customers would have
    paid". But defaults are rare: in a real portfolio every flagged good customer counts 20
    times as much as in the sample (4.2). The real-world figure is what a lender would see, so
    it goes in the table.
  - **The sample figure** explains why other write-ups on this competition quote much higher
    precision: they measure it on the sample, where non-defaulters were cut to 5%.
  - **The multiple** says what the number means: a flagged customer is about 15 times as
    likely to default as a customer picked at random.
- **Example** (per 1,000 real-world customers, from the rounded table values): about 17
  defaulters in all. The model flags 4.4%, i.e. 44 customers, of whom 26.5%, about 12, are
  defaulters; that is 68.6% of the 17. The cost adds up: about 5.4 missed defaulters x 10 +
  about 32.7 wrongly flagged x 1 = **86.6**.

### 7.4 Limitations: six, each saying what the numbers cannot be used for

- **Decision:** the README lists:
  1. **The costs are assumptions.** 10:1 is illustrative; the sensitivity table (4.4) and the
     dashboard show how the decision moves with it.
  2. **One labelled period.** All labels are for customers observed up to March 2018; the test
     set measures new *customers* from the same period, not future months. For later months
     PSI shows that inputs moved, not whether accuracy fell.
  3. **This test split is not the Kaggle leaderboard.** It is a held-out 15% of the labelled
     training file, so 0.789 cannot be compared with leaderboard scores.
  4. **Anonymised features.** The explanations show *which* fields matter, not *why* in
     business terms.
  5. **SHAP explains the model, not causes.**
  6. **Not production-ready:** no versioned models, drift alerts, audit trail, or reason codes
     that meet adverse-action rules.

  This changes the proposal: "drift only on 10% samples" was dropped from the README (it stays
  in `reports/drift.md`), and 3, 4 and 6 were added.
- **Why:**
  - **Name them before a reviewer does.** Each of these is something an interviewer could
    raise as a criticism. Stated up front, with what it means for the numbers, it shows the
    limits are understood.
  - **The 10% sample was not a real limit.** At about 46,000 customers per group, sampling
    noise in PSI is about 0.001 (`reports/drift.md`), far below every value the conclusions rest on.
  - **The leaderboard point prevents a wrong comparison.** Someone who knows the competition
    will compare 0.789 with the leaderboard. The numbers are on different customers, and
    `test.parquet` has no labels, so they cannot be compared.
- **Example:** limitation 2 and the stability result go together. The 0.789 is for customers
  with a full year of history at the same date as training; with statements only up to April
  2017 the same customers score 0.636 (4.8). Neither number says how the model does on 2019
  customers.

### 7.5 Lint with ruff: rules F, E9 and B only

- **Decision:** run `ruff check` with three rule sets, and fix everything it finds:
  - **F** (Pyflakes): unused imports, undefined names;
  - **E9**: syntax errors and files that cannot be read;
  - **B** (flake8-bugbear): patterns that are often bugs, such as `zip()` without `strict`
    (B905) and a loop variable that is never used (B007).

  Ruff is not added to the project's dependencies; it was a one-off check. Changes:

  | Change | Where | Found by |
  |---|---|---|
  | Unused import `Path` removed | `db.py` | F401 |
  | Unused import `GROUPS` removed | `eda.py` | F401 |
  | Unused helpers `files_present()` and `report_link()` removed | `dashboard.py` | Phase 6 review (ruff does not flag unused functions) |
  | Import `Path` removed, unused once `report_link()` was gone | `dashboard.py` | F401 |
  | `zip(..., strict=True)` or `strict=False` with a comment (7.6) | app, `drift.py`, `eda.py`, `explain.py`, two test files | B905 |
  | Unused loop variable `cid` renamed `_` | `explain.plot_customers()` | B007 |
  | `import json` moved from inside `main()` to the top of the module | `explain.py` | Phase 6 review |
- **Why these rules and not style rules:** F, E9 and B find code that is wrong or likely to
  be wrong. Style rules such as line length would flag 555 lines in `src/`, `app/` and
  `tests/` that are longer than 88 characters (the longest is 157). Rewrapping them would be a
  large change that alters no behaviour and hides the few changes that matter.
- **Ruff's import wrapping was reverted** (problems table): it rewrapped import lists to 88
  characters, which did not match the rest of the code.
- **Example** (`src/amex/explain.py`): `groupby` yields (key, table) pairs and only the table
  is used, so the key is named `_` to say so:
  ```python
  for ax, (_, d) in zip(axes, list(drivers.groupby("risk_rank"))[:n], strict=True):
  ```

### 7.6 `zip(strict=True)` where lengths must match; `strict=False` with a comment where they may not

- **Decision:**
  - **`strict=True`** wherever two sequences describe the same items, for example the
    1,500 chosen customers and their group labels in `explain.py`, feature names and their
    values for chart labels, and the scores and labels in the naive metric in
    `tests/test_metric.py`.
  - **`strict=False` plus a comment** where a shorter sequence is intended: the 2 x 3 subplot
    grids in `eda.py` (`# grid may have spare axes`) and the colour list in
    `drift.plot_statement_months()` (`# colours run out after 8 series`).
- **Why:** plain `zip()` stops at the shorter input without a word. If the customer list and
  the group list ever differed in length, the SHAP file would quietly lose customers at the
  end. `strict=True` turns that into a `ValueError` at the point of the mistake. Where a
  shorter input is expected, `strict=False` with a comment tells the next reader (and ruff)
  that it is deliberate.
- **Example:**
  ```python
  for r, (i, grp) in enumerate(zip(chosen, groups, strict=True)):   # must match
  for ax, f in zip(axes.flat, features, strict=False):  # grid may have spare axes
  ```
  The palette limit has a cost worth knowing: a panel with more features than colours would
  silently drop the extra lines. With the eight features in the statement-month file, every
  line gets a colour.

### 7.7 The dashboard checks every file it reads; no data or customer IDs in git

- **Decision:**
  - `reports/test_summary.json` is added to `REQUIRED` in `dashboard.py`, next to the command
    that writes it, `uv run python -m amex.evaluate --split test` (6.1).
  - Tracked files were checked for data. Nothing under `data/` or `models/` is tracked, and no
    `.parquet` file. Customer IDs are 64-character hexadecimal strings, so every tracked file
    was searched for one: the only matches are package hashes in `uv.lock`. The tracked CSVs
    in `reports/` are aggregates.
- **Why:**
  - **`REQUIRED`:** `headline()` reads `test_summary.json` for the tiles. Without it in the
    list, a missing file would crash the app with a `FileNotFoundError` instead of showing the
    command to run, which is what 6.1 was built to prevent. The gap was found by the Phase 6
    decision-log review.
  - **No data:** Kaggle's rules forbid redistributing the data (0.7), and a customer ID is a
    row of that data. The dashboard shows IDs, but reads them from `data/`, which
    `.gitignore` excludes.
- **Example:**
  ```python
  path("reports_dir") / "test_summary.json": "uv run python -m amex.evaluate --split test",
  ```

### 7.8 Fresh-clone check: not rerun end to end

- **Decision:** the proposal was to run every stage in README order from a fresh clone. That
  was **not done in Phase 7**. Instead:
  1. every file the dashboard reads is listed in `REQUIRED` with the command that produces it
     (7.7), so on a fresh clone the app names what to run instead of crashing;
  2. all 40 tests pass, and the dashboard tests skip, not fail, when the outputs are missing
     (6.10);
  3. the README lists the stages in dependency order, each reading the outputs of earlier
     ones. For example `amex.threshold` writes `threshold.json`, which
     `amex.evaluate --split test` and `amex.explain` read, so it comes before both.
- **Why:** a full run means downloading about 5 GB (`train.parquet` 1.6 GB, Kaggle's later
  months 3.3 GB) and hours of compute. Every stage was run on this machine during Phases 0–6,
  and the saved outputs the dashboard and tests use come from those runs.
- **What this does not rule out:** a dependency that exists only on this machine, such as a
  file left over from an earlier run that no stage in the README produces any more. A fresh
  run would catch that; it is the first item in the next steps.

### 7.9 Two resume bullets, every number traced to a file

- **Decision:** the bullets, verbatim:
  1. "Built an end-to-end credit default model on 5.5M American Express card statements
     (458,913 customers): engineered 1,044 per-customer features in DuckDB SQL with window
     functions and trained LightGBM, which beat a logistic-regression baseline on customers
     held out from training (Amex metric 0.789 vs 0.709, ROC-AUC 0.961 vs 0.940)."
  2. "Set the decision threshold from a 10:1 misclassification-cost ratio, flagging 4.4% of
     customers to catch 68.6% of defaulters and cutting expected cost per 1,000 customers by
     21% vs the baseline (86.6 vs 109.7); explained scores with SHAP, monitored drift with PSI
     through Oct 2019, and shipped both in a Streamlit dashboard."

  Where each number comes from:

  | Number | File | Value there |
  |---|---|---|
  | 5.5M statements | `reports/data_dictionary.md` | 5,531,451 |
  | 458,913 customers | `reports/split_summary.csv` | 321,240 + 68,836 + 68,837 |
  | 1,044 features | `reports/models.md` | 1,044 |
  | Amex 0.789 vs 0.709 | `reports/test_results.csv`, `amex` | 0.78913 vs 0.70850 |
  | ROC-AUC 0.961 vs 0.940 | `reports/test_results.csv`, `roc_auc` | 0.96084 vs 0.94016 |
  | 10:1 | `reports/test_summary.json`, `costs` (from `config.yaml`) | 10.0 and 1.0 |
  | 4.4% flagged | `reports/test_results.csv`, `flag_rate` (LightGBM) | 0.04445 |
  | 68.6% of defaulters | `reports/test_results.csv`, `recall` (LightGBM) | 0.68582 |
  | 21% | `reports/test_summary.json`, `lgbm_minus_logreg.cost_per_1000`, over the baseline's cost | 23.12 / 109.74 = 0.211 |
  | 86.6 vs 109.7 | `reports/test_results.csv`, `cost_per_1000` | 86.62112 vs 109.74064 |
  | Oct 2019 | `reports/drift.md` | Kaggle test group with last statement October 2019 |

  This replaces the proposed bullets.
- **Why:**
  - **Against the baseline, not against approving everyone.** The proposal said the model
    "halves" cost against approving everyone (86.6 vs 171.7). Any sensible model beats doing
    nothing; the 21% against a reasonable baseline is what LightGBM itself adds, and its CI
    (difference 21.3 to 25.6 per 1,000) excludes zero.
  - **ROC-AUC next to the Amex metric:** a screener knows ROC-AUC; the Amex metric is specific
    to this competition.
  - **"Customers held out from training"** instead of "test set", so the bullet says what kind
    of hold-out it is. It is a split by customer, not by time (7.4).
  - **Scale and tools first** (5.5M statements, DuckDB SQL, window functions, LightGBM),
    because that is what a screener scans for; the second bullet shows the business decision
    and what was built around the model.
  - **Every number traceable,** so any of them can be defended in an interview from a file.

### Problems hit in Phase 7

| Problem | Cause | Fix |
|---|---|---|
| The 20:1 example in the Phase 6 log was first written as 140.6 per 1,000 | 140.6 is the cost at the exact threshold, 0.09683 (140.57). The slider's option is the threshold to 3 significant figures, 0.0968, which gives 140.53 (0.097 would give 140.55); the app shows 140.5 | Corrected to 140.5 in 6.8, the number a user of the slider sees |
| Ruff's isort-style import formatting rewrapped import lists to 88 characters | Ruff's default line length is 88; the project's lines are longer (7.5) | Reverted the wrapping; kept only the rule fixes |
| The README's B_29 sentence was first drafted as "filled in from mid-2019" | Too vague: it said neither how much was missing before nor from which month | Made precise from `reports/drift.md`: missing on 92–94% of statements in every month up to May 2019, present on every statement from June 2019 (the README says "over 90%") |
| The headline tiles read `test_summary.json` without the startup check | `REQUIRED` listed the other nine files but not this one | Added to `REQUIRED` (7.7); found by the Phase 6 decision-log review |

### Interview questions: Phase 7

1. **"Walk me through the project in two minutes."**
   The task is to predict whether an Amex card customer will default within 120 days of their
   latest statement. The data is 5.5 million monthly statements for 458,913 customers. I
   built 1,044 features per customer in DuckDB SQL, such as the last value, the mean and the
   change from the previous month of each field, and split by customer 70/15/15. A logistic
   regression baseline scored 0.709 on the competition metric on the held-out test customers;
   LightGBM scored 0.789. I then set the decision threshold from an assumed 10:1 cost ratio,
   after correcting the probabilities back to the real-world default rate: the model flags
   4.4% of customers and catches 68.6% of defaulters, at an expected cost 21% below the
   baseline's. SHAP shows what drives each score, PSI shows the inputs and score stay stable
   through October 2019 apart from one explained data change, and a Streamlit dashboard
   puts it together.

2. **"Why didn't you report accuracy?"**
   Because doing nothing scores well on it. In the real population about 1.7% of customers
   default, so approving everyone is right about 98% of the time. Accuracy also counts both
   mistakes as equal, when a missed defaulter costs ten times a wrongly rejected customer
   here. I report ranking metrics (Amex metric, ROC-AUC), recall and precision at the chosen
   threshold, and expected cost, which uses the costs directly.

3. **"Your precision is only 26.5%. Isn't that bad?"**
   It is measured at the real-world mix, where defaulters are 1.7% of customers, so it is 15
   times the base rate. On Kaggle's sample, with fewer non-defaulters, the same rule gives
   87.8%. The real question is whether flagging these customers pays: with a 10:1 cost ratio
   it pays to flag anyone whose default probability is above 1/11, about 9%, if the
   probabilities are calibrated, and every flagged customer is above the 0.097 threshold.
   Raising the threshold would raise precision but miss more defaulters, and the cost curve
   says that would cost more.

4. **"What would you do differently with more time?"**
   Validate out of time: train on earlier months and test on later ones, if later labels were
   available, because my test split measures new customers from the same period, not the
   future. Round noisy fields like R_1 before training, since many of the model's R_1 splits
   fall in a noise band that disappears in the later data. Add a data contract on the feature
   pipeline, a hyperparameter search (I used one setting and tuned only the number of rounds),
   and a calibration check per month. And run the whole pipeline once from a fresh clone.

5. **"How would you know the model is still working in 2020?"**
   Labels arrive late: a default is only known 120 days after the statement. So in the
   meantime I'd watch PSI on the score and on every input each scoring run, not only the top
   features, because the biggest shifts here were in minor fields. I'd alert below the usual
   0.25: the October 2019 score shift was 0.066, real, and caused by one field changing how it
   was filled. I'd check incoming data against a contract to catch pipeline changes like that
   before scoring. Once labels arrive, I'd recompute the Amex metric, recall at the threshold
   and calibration for each month, and compare with the test results.

---

## Possible next steps

Not open decisions: the project is complete. These are the things worth doing next, roughly in
order of value.

- **A fresh-clone run** of every stage in README order, at least on a 10% sample
  (`--sample-pct 10`), to confirm nothing depends on files left on this machine (7.8).
- **Out-of-time validation,** if labels for later months were available: train on earlier
  statement months and test on later ones. Today's test set measures new customers from the
  same period (7.4).
- **Round noisy fields like R_1 before training,** so the model cannot split on noise that
  disappears in later data (187 of its 352 R_1 splits fall in the 0–0.01 noise band; 5.9).
- **A data contract on the feature pipeline:** expected types, ranges and missing rates per
  field, checked before scoring. It would have caught B_29's change in missing rate and
  D_59's new type and range (5.9) without PSI, and possibly R_1's lost noise.
- **Model and data version stamps, and drift alerts:** the model version and data date on
  every output and dashboard page; PSI on the score and all inputs each run, with an alert
  level set below 0.25 for the score.
- **A hyperparameter search** on validation (for example over leaves, learning rate and
  feature fraction), keeping the test set untouched.
- **A calibration check per month:** predicted against observed default rate for each
  statement month or as-of month, to see whether the real-world probabilities, and so the
  cost-based threshold, hold when histories are shorter (4.8).
