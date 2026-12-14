# Phase 3: baseline vs LightGBM on validation

All numbers are for the **validation split**: 68,836 customers, 25.9% defaulters. No customer
in it was used for training. Validation was also used to make choices: the baseline's
regularisation strength, LightGBM's number of boosting rounds (early stopping) and the
imbalance variant. These numbers are therefore slightly optimistic. The test split (68,837
customers) is untouched until the final evaluation in Phase 4.

Produced by `uv run python -m amex.train` and `uv run python -m amex.evaluate`. Tables:
[model_comparison.csv](model_comparison.csv), [training_log.csv](training_log.csv),
[model_selection.json](model_selection.json).

## Results

| Model | Features | Amex metric (95% CI) | Gini | Top-4% capture | ROC-AUC | PR-AUC (sample) | PR-AUC (real-world mix) |
|---|---:|---|---:|---:|---:|---:|---:|
| Logistic regression | 25 | 0.7176 (0.7099–0.7245) | 0.8862 | 0.5491 | 0.9431 | 0.8475 | 0.3319 |
| **LightGBM, no reweighting** (chosen) | 1,044 | **0.7929** (0.7852–0.7988) | 0.9247 | 0.6610 | 0.9624 | 0.8997 | 0.4817 |
| LightGBM, balanced classes | 1,044 | 0.7924 (0.7858–0.7992) | 0.9245 | 0.6602 | 0.9623 | 0.8995 | 0.4820 |
| LightGBM, population weights | 1,044 | 0.7947 (0.7874–0.8005) | 0.9251 | 0.6643 | 0.9626 | 0.9005 | 0.4878 |

- **LightGBM beats the baseline by 0.075 Amex points.** The 95% CI for the difference is
  0.070 to 0.081, from 200 paired bootstrap resamples of validation customers. The gain is
  largest in the top 4%: LightGBM catches 66.1% of all defaulters there, against 54.9%.
- **The three imbalance variants are tied.** Against no reweighting, the 95% CIs for the
  difference are −0.0041 to +0.0026 (balanced) and −0.0014 to +0.0052 (population). The rule
  set before seeing the results keeps the simplest variant unless another beats it with a CI
  that excludes zero. So the chosen model is **LightGBM with no reweighting**, saved as
  `models/lgbm.txt`.
- **PR-AUC depends on the default rate, so it is reported twice.** On the sample (25.9%
  defaulters) LightGBM's average precision is 0.900. When each non-defaulter is weighted 20,
  undoing Amex's 5% subsample (about 1.7% defaulters, closer to a real portfolio), it falls
  to 0.482. Same model, same ranking; there are just far more good customers to
  mistake for bad ones. ROC-AUC and the Amex metric do not change with that weighting
  (the Amex metric already applies it).
- Accuracy is not reported. Predicting "no default" for everyone would score 74% on the
  sample and about 98% in the real population.

![ROC and PR curves](figures/model_01_roc_pr_valid.png)

## The baseline

Logistic regression on 25 columns: `n_statements`, plus the last value and the mean of 12
source features. The 12 were chosen **on the training split only** by univariate AUC of
the last value. A feature was skipped if it was missing for over half of customers, or if its
Spearman correlation with an already-chosen feature was above 0.8. Chosen: P_2, D_48, D_77,
B_18, B_2, B_3, B_1, B_9, B_40, B_19, S_3, B_28 (full ranking in
[logreg_features.csv](logreg_features.csv)). D_61, B_7, D_44 and D_75 were strong too but
were skipped as near-duplicates of features already chosen.

Pipeline: median imputation plus a 0/1 "was missing" column per feature, then
standardisation, then L2-regularised logistic regression. All steps are fitted on train only.
The penalty strength barely matters: alpha = 1, 10 and 100 give 0.7176, 0.7175 and 0.7175.
With 321,240 customers and 25 columns there is little to regularise.

## LightGBM

Settings are in `config.yaml`: learning rate 0.05, 63 leaves, each tree sees 30% of the
features, 80% row bagging, L2 = 2, at least 100 customers per leaf. Training stops when
validation ROC-AUC has not improved for 200 rounds. The 11 categorical features' last values
are passed as categorical. Run on 8 threads, deterministic:

| Variant | `scale_pos_weight` | Best round | Training time |
|---|---:|---:|---:|
| No reweighting | 1 | 691 | 155 s |
| Balanced classes | 2.86 (= non-defaulters / defaulters) | 475 | 121 s |
| Population weights | 0.05 (= 1/20) | 1,383 | 279 s |

Peak memory: 1.59 GB while loading train as float32 (1.34 GB), then 1.0 GB once LightGBM had
binned it and the float copy was freed.

**What the model uses** (gain importance, chosen model; SHAP follows in Phase 4):
- **P_2 dominates.** Its last, min and mean values are the top three features.
- **The other top-5 features are D_48_last and B_1_last.** D_48 is the second-strongest
  feature in the EDA.
- **Gain by aggregate type:** last value 52%, mean 19%, min 13%, max 8%, std 5%, and
  last-minus-previous 4%.
- **Concentration:** the top 20 features carry 66% of the total gain, and 136 of the 1,044
  are never used in a split.

Full list: [importance_lgbm_none.csv](importance_lgbm_none.csv).

## Caveats

- **Sample size matters for the top-4% half of the metric.** On the 10% dev sample (about
  6,900 validation customers), the baseline scored 0.7297 against 0.7176 on the full
  validation set. A CI about three times wider (√10) explains a gap of that size.
- **Probabilities differ between variants; rankings barely do.** The "balanced" and
  "population" models shift every predicted probability up or down. This does not matter for
  ranking metrics, but it matters for a cost-based threshold. Phase 4 therefore converts
  scores to real-world default probabilities before choosing the threshold.
