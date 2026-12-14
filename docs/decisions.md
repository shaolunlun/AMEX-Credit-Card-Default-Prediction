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
[Open decisions](#open-decisions-for-phase-4)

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
  `none` model's scores are converted to real-world probabilities (Open decisions).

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

## Open decisions for Phase 4

| Question | Proposal | Status |
|---|---|---|
| Cost assumptions for the decision threshold | Two costs, a missed defaulter and a wrongly declined good customer, stored in `config.yaml`. Costs are applied at the **real-world mix** (non-defaulters weighted 20). The chosen model was trained without reweighting, so its scores are first converted with the prior correction **p_pop = p / (p + 20(1 − p))** (non-defaulters were sampled at 5%, so the real odds are the sample odds / 20). The threshold is chosen on validation | Default set in Phase 4: approving a defaulter costs 10, rejecting a good customer 1 (`config.yaml`), with sensitivity over ratios 1–50 |
| Final evaluation | Score the test split **once**, with the chosen LightGBM, the baseline and the threshold fixed on validation; report the same metrics as 3.9 with bootstrap CIs | Proposed |
| Stability across statement months | As-of-month rescoring (0.8): rebuild features with `uv run python -m amex.features --as-of <date>` for each month; customers keep their split (2.11), so only test customers are rescored, against the same labels | Proposed |
| Explanations | SHAP: global (which features matter, and in which direction) and per customer for the highest-risk customers. Computed on a sample of customers to keep memory within limits | Proposed |
