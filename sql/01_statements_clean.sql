-- Cleaned statement view: every later query reads this, never `statements` directly.
--
-- Why: the community parquet stores 95 features as integers (its author removed the
-- uniform noise Amex added to the raw data). Integer columns cannot hold NaN, so a
-- missing value is stored as -1. Checked in Phase 0: no integer column contains NULL,
-- and these 55 are exactly the integer columns that contain -1 in train.parquet. Phase 5
-- added D_86: it never contains -1 in train, but does in the later test.parquet
-- (1,067 rows), where it means missing like everywhere else. Left as -1, a missing
-- value would drag every mean/min/std towards -1; as NULL, SQL aggregates skip it.
--
-- S_2 (statement date) arrives as text 'YYYY-MM-DD'; parse it once here.

CREATE OR REPLACE VIEW statements_clean AS
SELECT * REPLACE (
    CAST(S_2 AS DATE)     AS S_2,
    NULLIF(D_44, -1)      AS D_44,
    NULLIF(D_49, -1)      AS D_49,
    NULLIF(D_59, -1)      AS D_59,
    NULLIF(D_64, -1)      AS D_64,
    NULLIF(B_16, -1)      AS B_16,
    NULLIF(B_19, -1)      AS B_19,
    NULLIF(D_66, -1)      AS D_66,
    NULLIF(B_20, -1)      AS B_20,
    NULLIF(D_68, -1)      AS D_68,
    NULLIF(B_22, -1)      AS B_22,
    NULLIF(D_70, -1)      AS D_70,
    NULLIF(D_72, -1)      AS D_72,
    NULLIF(D_74, -1)      AS D_74,
    NULLIF(D_78, -1)      AS D_78,
    NULLIF(D_79, -1)      AS D_79,
    NULLIF(R_9, -1)       AS R_9,
    NULLIF(D_80, -1)      AS D_80,
    NULLIF(D_81, -1)      AS D_81,
    NULLIF(D_82, -1)      AS D_82,
    NULLIF(D_83, -1)      AS D_83,
    NULLIF(D_84, -1)      AS D_84,
    NULLIF(B_30, -1)      AS B_30,
    NULLIF(D_87, -1)      AS D_87,
    NULLIF(R_20, -1)      AS R_20,
    NULLIF(B_33, -1)      AS B_33,
    NULLIF(D_89, -1)      AS D_89,
    NULLIF(D_91, -1)      AS D_91,
    NULLIF(D_103, -1)     AS D_103,
    NULLIF(D_106, -1)     AS D_106,
    NULLIF(D_107, -1)     AS D_107,
    NULLIF(R_26, -1)      AS R_26,
    NULLIF(B_38, -1)      AS B_38,
    NULLIF(D_108, -1)     AS D_108,
    NULLIF(D_109, -1)     AS D_109,
    NULLIF(D_111, -1)     AS D_111,
    NULLIF(D_113, -1)     AS D_113,
    NULLIF(D_114, -1)     AS D_114,
    NULLIF(D_116, -1)     AS D_116,
    NULLIF(D_117, -1)     AS D_117,
    NULLIF(D_120, -1)     AS D_120,
    NULLIF(D_122, -1)     AS D_122,
    NULLIF(D_123, -1)     AS D_123,
    NULLIF(D_124, -1)     AS D_124,
    NULLIF(D_125, -1)     AS D_125,
    NULLIF(D_126, -1)     AS D_126,
    NULLIF(D_129, -1)     AS D_129,
    NULLIF(B_41, -1)      AS B_41,
    NULLIF(D_135, -1)     AS D_135,
    NULLIF(D_136, -1)     AS D_136,
    NULLIF(D_137, -1)     AS D_137,
    NULLIF(D_138, -1)     AS D_138,
    NULLIF(D_139, -1)     AS D_139,
    NULLIF(D_140, -1)     AS D_140,
    NULLIF(D_143, -1)     AS D_143,
    NULLIF(D_145, -1)     AS D_145,
    NULLIF(D_86, -1)      AS D_86
)
FROM statements;
