# AI audit and verification notes

Each entry names the student who caught the flaw, following the module ownership in `CONTRIBUTIONS.md`: Romain Caillet caught entries 2, 3 and 5, Léonard Chaumont caught entries 1, 4 and 6.

## 1. Identical scores gave a significant difference in the Week 2 helper

**Author:** Léonard Chaumont

- **Caught:** `corrected_paired_ttest([.4,.5,.6], [.4,.5,.6], 6400, 1600)` returns a mean difference of 0, an infinite t statistic and p = 0. The fallback treats a zero numerator as an infinite test statistic when variance is zero.
- **Week 3 change:** Report a paired AP difference with an approximate corrected interval. For constant differences, report the observed mean and leave the interval undefined. `corrected_paired_ttest` in `src/evaluation.py` now returns t = 0 and p = 1 for identical scores. None of the saved Week 2 comparisons has zero variance, so `results/week2/automl_vs_baseline_tests.csv` is unchanged.
- **Check:** Passing 15 zero differences to `paired_interval` returns a zero mean and two undefined bounds. Each published interval compares model scores on the same outer fold.

## 2. Plain SMOTE can interpolate the machine's product type

**Author:** Romain Caillet

- **Caught:** A diagnostic trial applied plain SMOTE to the Week 2 one-hot matrix. Of the 1,661 extra rows, 245 had a fractional L, M or H column. A physical measurement also needs its original units for the power and strain formulas.
- **Week 3 change:** Use SMOTENC with Type declared categorical. Scale the five numeric inputs inside each training fit for neighbour selection. Restore units before computing physics features. Keep the sampler in the imbalanced-learn pipeline, where it runs at fit time.
- **Check:** The same development sample produced 1,661 synthetic rows with Type in L, M or H and preserved the original numeric inputs after inverse scaling to 7 decimal places.

## 3. The first CatBoost draft failed inside model search

**Author:** Romain Caillet

- **Caught:** The AI-generated candidate passed `cat_features=['Type']`. Scikit-learn aborted when cloning the estimator for grid search. CatBoost copied the mutable list inside its constructor.
- **Week 3 change:** Pass the immutable tuple `('Type',)`, retaining native categorical treatment.
- **Check:** The corrected model cloned successfully and completed a small three-fold search before the full outer evaluation.

## 4. The first dependency install was weaker than the library's declared requirement

**Author:** Léonard Chaumont

- **Caught:** The initial trial omitted automatic dependency resolution and installed `sklearn-compat==0.1.5`. The imbalanced-learn 0.14.2 metadata requires version at least 0.1.6. The code could import under the weaker trial pin, so a smoke import alone would have missed the discrepancy.
- **Week 3 change:** Pin 0.1.6, install from `requirements.txt` using dependency resolution and compare the pins to the tested environment.
- **Check:** The corrected dependency set completed the CatBoost and resampling smoke searches.

## 5. Earlier advice blurred the scope of the outside-course algorithm

**Author:** Romain Caillet

- **Caught:** The initial suggestion identified XGBoost as a possible outside-course method. Lesson 1 actually names XGBoost and LightGBM in the ensemble section.
- **Week 3 change:** Use histogram gradient boosting for the class extension and CatBoost with ordered boosting for the paper-backed model.
- **Check:** The syllabus names the two packages. The supplied lesson text has no CatBoost entry. The CatBoost paper and author list were checked against the publication record.

## 6. The submitted run command depended on the working directory

**Author:** Léonard Chaumont

- **Caught:** The Week 2 script imports `src` using the parent of the current directory. Running the EDA script from the extracted project root in a clean shell failed with `ModuleNotFoundError: No module named 'src'`.
- **Week 3 change:** Resolve the project root using the script location. Notebooks 01 to 03 now find the project root by looking for the `src/` folder, so they also run from the archive root.
- **Check:** The Week 2 scripts run from both the archive root and `notebooks/`. The Week 3 command runs from the project root.
