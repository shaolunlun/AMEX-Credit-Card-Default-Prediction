# Decision log

Every significant choice in this project: what was decided, why, what else was considered,
and an example of what it looks like. Each phase ends with interview questions and short
model answers. Updated at the end of every phase.

Examples use real *aggregate* numbers from `reports/`. Where an example would need raw rows,
a small **toy** example is used instead: Kaggle's rules forbid redistributing the data.

**Contents:** [Phase 0: setup and data](#phase-0-setup-and-data) ·
[Phase 1: EDA in SQL](#phase-1-eda-in-sql) · [Open decisions](#open-decisions-for-phase-2)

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

## Open decisions for Phase 2

| Question | Proposal | Status |
|---|---|---|
| Which features get the full aggregate set (last, mean, std, min, max, last − previous)? | All 170 usable numeric features (177 minus the 7 near-empty), about 1,040 columns | Waiting for your answer |
| Categorical features | Last value + number of distinct values (mean/std are meaningless for codes) | Proposed |
| Memory for about 1,040 columns x 459k customers (about 1.9 GB as float32) | DuckDB writes features to parquet; Phase 3 loads them in float32, possibly in column batches | Proposed |
