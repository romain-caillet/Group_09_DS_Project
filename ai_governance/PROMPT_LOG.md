# Prompt log

We used Claude to draft the Week 1 and 2 code, ChatGPT to implement and check the Week 3 code, and Claude to draft the Week 4 code and the LaTeX version of the final report (see Section 9 of the report). Below are the seven most important prompts, following the module ownership in `CONTRIBUTIONS.md`. Romain Caillet wrote entries 1, 2 and 5; Léonard Chaumont wrote entries 3, 4, 6 and 7.

For each Week 1, 2 and 4 entry we show our first, bare prompt (v0) and the constrained prompt we actually used (v1). The constraints fix the data schema, the leakage boundaries, the statistical assumptions to check and a fallback test.

## 1. Exploratory analysis and statistical tests (Week 1, `notebooks/01_eda.py`)

**Author:** Romain Caillet

**v0 (bare):**

> Do an exploratory analysis of the AI4I 2020 dataset.

**v1 (constrained):**

> AI4I 2020, 10,000 rows, target "Machine failure" (3.4%), failure modes TWF/HDF/PWF/OSF/RNF.
> 1. Check quality: shape, dtypes, missing values, duplicate UDI. Use asserts, not prints.
> 2. Check label consistency: count failures with no active mode and modes active without failure.
> 3. Compare each numeric feature between classes. Do NOT assume normality: test it first, and if it is rejected use Mann-Whitney U and report an effect size, not only p-values.
> 4. Type vs failure: chi-square test + Cramér's V.
> 5. Outliers with the IQR rule: report the failure rate inside the outliers before deciding to clip anything.
> 6. Collinearity: Spearman matrix + VIF. Tell me if an engineered feature becomes an exact linear combination.
>
> Compute the descriptive statistics on the full data, but nothing that is fitted for modelling.

**What we kept and checked:** The quality checks are asserts in `src/data.py`. The label check finds 9 failures with no active mode and 18 mode flags without a failure. Each feature is compared with Mann-Whitney U, rank-biserial effect size and a Bonferroni correction, and Type with chi-square and Cramér's V. We did not keep a formal normality test: with 10,000 rows such tests reject even negligible deviations, so we used skewness and plots, then went straight to the non-parametric test. The IQR outliers were kept because they carry most failures (90% of torque outliers fail, 100% of power and strain outliers).

## 2. Split, physics features and leakage (Week 2, `src/data.py`, `src/features.py`)

**Author:** Romain Caillet

**v0 (bare):**

> Preprocess the data and add some useful features.

**v1 (constrained):**

> Write src/data.py and src/features.py. Stratified 80/20 split, seed 42, test set locked.
> X must contain only Type + 5 raw measurements; add an assert that no ID or failure-mode column is in X.
> Create a stateless sklearn transformer adding: temp diff, power P = T*omega (convert rpm to rad/s), strain = wear * torque. No statistics learned from data.
> If a new feature makes a raw column an exact linear combination, drop the raw column and explain why.
> OneHot(Type) + StandardScaler in a ColumnTransformer, fitted only inside a Pipeline.
> List 3 ways this could still leak.

**What we kept and checked:** `get_X_y` asserts that no ID, failure-mode or target column is in X. `PhysicsFeatures` learns nothing from the data, so it cannot leak between folds. It drops process temperature because process temperature = air temperature + temp diff exactly. The power formula uses 2π/60 to convert rpm to rad/s, and encoding and scaling are fitted inside each training fold through the Pipeline.

## 3. Evaluation protocol and metrics (Week 2, `src/evaluation.py`)

**Author:** Léonard Chaumont

**v0 (bare):**

> Evaluate my model with cross-validation.

**v1 (constrained):**

> Imbalanced problem (3.4%). Write an evaluation module:
> - outer StratifiedKFold(5) to estimate performance, separate inner CV to tune (nested CV).
> - metrics: PR-AUC (main), ROC-AUC, recall, precision, F1, F2, balanced accuracy; accuracy for reference only.
> - decision threshold tuned on F2 INSIDE each outer training fold (TunedThresholdClassifierCV), never on the held-out fold.
> - mean, std and 95% CI over folds. Tell me whether a plain t-interval is valid when folds share training data.
> - a test to compare two models on the same folds that accounts for overlapping training sets.

**What we kept and checked:** Nested CV, F2 threshold tuning inside each outer training fold, and PR-AUC as the main metric. The fold t-interval is documented as approximate and too narrow, because folds share training data. Models are compared with the Nadeau and Bengio corrected paired t-test. In Week 3 we found that the first version of this test returned p = 0 for identical scores, and we fixed it (`AI_AUDIT.md`, entry 1).

## 4. Baselines, calibration and permutation check (Week 2, `notebooks/02_baseline.py`)

**Author:** Léonard Chaumont

**v0 (bare):**

> Train a logistic regression baseline.

**v1 (constrained):**

> Baselines in increasing complexity: B0 majority class, B1 LR(class_weight="balanced") raw features, B2 + physics features, B3 = B2 with C tuned on PR-AUC (inner 3-fold) and threshold tuned on F2.
> Plot the validation curve on C and the learning curve to diagnose under/overfitting.
> Check probability calibration: does class_weight="balanced" distort probabilities? (Brier + reliability curve).
> Add a leakage sanity check: rerun B3 on permuted labels; PR-AUC must be near prevalence (0.034).

**What we kept and checked:** Baselines B0 to B3 with validation and learning curves (best C = 0.1). Class weighting does distort the probabilities: the Brier score is 0.113 with balanced weights against 0.024 without, so we use the scores for ranking, not as calibrated probabilities. On permuted labels, B3 reaches a PR-AUC of 0.038, close to the 0.034 prevalence, so the pipeline shows no leakage.

## 5. Product type under SMOTE (Week 3)

**Author:** Romain Caillet

**Prompt:**

> Wait, if I run normal SMOTE after one-hot encoding, can I end up with a row that's half L and half H? How do I check that in our data?

**What we checked:** We recreated the one-hot experiment on the development data. Of the 1,661 extra rows, 245 had a product-type value between 0 and 1. The SMOTENC version produced only L, M and H and restored the original sensor values within 0.0000001. The experiment uses SMOTENC within each training fit and computes the power and strain features after returning the measurements to their original units. This is the change from the Milestone 1 specification described in Section 4.5 of the report.

## 6. Where the alert cutoff comes from (Week 3)

**Author:** Léonard Chaumont

**Prompt:**

> We need 80% recall and 50% precision. How do I pick the cutoff inside each training split? What do I write if it works there but misses on the outer fold?

**What we checked:** We reran the soft vote's inner search on the first outer training fold. It reproduced the saved cutoff of 0.39548. We checked that every saved outer prediction used its recorded cutoff. Both targets were met on the vote's inner predictions in all 15 folds, but only 9 outer folds met both. For example, the second fold's recall fell from 80.2% inside the training split to 75.9% on outer validation. We report the outer result and keep the cutoff fixed when evaluating that fold.

## 7. Freezing the model, scoring the holdout and explaining it (Week 4, `notebooks/06_freeze_model.py`, `notebooks/07_final_holdout.py`)

**Author:** Léonard Chaumont

**v0 (bare):**

> Evaluate our final model on the test set.

**v1 (constrained):**

> AI4I 2020. Development set: 8,000 rows (271 failures). Holdout: 2,000 rows (68 failures), indices in results/week2/split_test_index.csv, never used so far. Inputs: Type (categorical L/M/H) + 5 raw sensors (air and process temperature [K], rotational speed [rpm], torque [Nm], tool wear [min]); UDI, Product ID and failure-mode columns (TWF, HDF, PWF, OSF, RNF) are never inputs, only used to group errors. Reuse our existing functions; do not rewrite them.
> 1. Freeze on development rows only: select Random Forest and HistGradientBoosting settings by 3-fold inner CV on AP, build the soft vote, pick the cutoff on out-of-fold predictions (highest precision with recall >= 0.80), refit on all 8,000 rows. Save settings and cutoff to a JSON file BEFORE loading the holdout; stop if the file already exists.
> 2. Score the holdout once: no refit, no cutoff change, no other model evaluated on it. Report AP, recall, precision, F2 and the confusion matrix. Assumptions to state: rows are independent, and recall/precision are binomial proportions. Use Wilson 95% intervals (not the normal approximation, which fails with 68 positives); if a count is 0 or equal to n, fall back to exact Clopper-Pearson intervals. For AP use a stratified bootstrap (2,000 resamples, seed 42); report AP with bootstrap percentile intervals and flag them as approximate, since only 68 positives drive the resampling.
> 3. Break errors down by product type (counts k/n, not only rates) and by failure mode (HDF, PWF, OSF, TWF-only, RNF).
> 4. Permutation importance on the 6 raw inputs, on the holdout only, scoring = average precision, 30 repeats, seed 42. Assumption: permuting one input breaks only its own link to the target, which is false for correlated inputs (speed/torque -0.92, air/process temperature 0.86). Fallback: also permute each correlated pair together and compare the two rankings. Do not apply SHAP TreeExplainer directly to a VotingClassifier of pipelines.
> 5. List every way this script could still leak holdout information.

**What we kept and checked:** "Never used so far" means never used to fit, tune or choose a cutoff: the Week 1 descriptive analysis had looked at all 10,000 rows. We saved the model and its cutoff (0.631) before loading the holdout and asserted that no holdout row was used for training. On the 2,000 holdout rows, the soft vote detects 56/68 failures (recall 0.824, Wilson CI [0.716, 0.896]) with precision 1.000 (56/56) and AP 0.906, close to the Week 3 estimate of 0.903. We corrected three faults in the first version of the script (`AI_AUDIT.md`, entry 7). Torque is the most important input; permuting the two temperatures together lowered their importance (0.474 against 0.585 for air temperature alone). We also scored the B3 baseline, declared as the reference before the holdout was opened, because the course asks for a comparison with the baseline.

