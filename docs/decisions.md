# Decision log

Every significant choice in this project: what was decided, why, what else was considered,
and an example of what it looks like. Each phase ends with interview questions and short
model answers. Updated at the end of every phase.

Examples use real *aggregate* numbers from `reports/`. Where an example would need raw rows,
a small **toy** example is used instead: Kaggle's rules forbid redistributing the data.

**Contents:** [Phase 0: setup and data](#phase-0-setup-and-data) ·
[Phase 1: EDA in SQL](#phase-1-eda-in-sql) ·
[Phase 2: feature engineering and split](#phase-2-feature-engineering-and-split) ·
[Open decisions](#open-decisions-for-phase-3)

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

## Open decisions for Phase 3

| Question | Proposal | Status |
|---|---|---|
| Memory for training: the train split is 321,240 customers x ~1,044 features ≈ 1.34 GB as float32, plus LightGBM's own binned copy; free RAM during Phase 2 was 3.4–4.6 GB | Load train and validation only, as float32, and close other apps before training | Proposed |
| Logistic regression baseline | A small set of aggregated features, with missing-value indicator columns and standardisation fitted on train only | Proposed |
| Class imbalance: 25.9% defaulters, because Amex kept only 5% of non-defaulters | Handle it through the metric's weights and the choice of threshold rather than resampling; compare with LightGBM's `scale_pos_weight` | To decide in Phase 3 |
