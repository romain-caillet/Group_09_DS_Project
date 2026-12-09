# GR09 contributions

The group has two members, Romain Caillet and Léonard Chaumont. The brief asks for four modules with one owner per student. With two students, each member owns two of the four modules, and the split is the same in Week 2 and Week 3.

## Ownership matrix (4 modules, 2 per student)

| Module | Owner | Week 2 location | Week 3 location |
| --- | --- | --- | --- |
| 1. Data, preprocessing and features | Romain Caillet | `src/config.py`, `src/data.py`, `src/features.py`, `notebooks/01_eda.py` | Feature engineering and imbalance experiments (wear window, SMOTENC, sensor units) |
| 2. Model search and ensembles | Romain Caillet | `src/automl.py`, `notebooks/03_automl_v01.py` | `src/automl_v02.py`, `notebooks/04_automl_v02.py` (Random Forest, histogram gradient boosting, CatBoost, soft vote) |
| 3. Validation, baseline and threshold | Léonard Chaumont | `src/evaluation.py`, `notebooks/02_baseline.py` | Split checks, repeated CV, recall and precision targets |
| 4. Results, error analysis and interpretation | Léonard Chaumont | error analysis in `notebooks/03_automl_v01.py` | Paired intervals, wear-only errors, sensor-noise checks, figures, model recommendation |

Both members review all deliverables.

## Detail

The submitted report names Romain Caillet and Léonard Chaumont. This table records the ownership already labelled in their Week 2 source.

| Submitted Week 2 module | Owner in submitted source | Location |
| --- | --- | --- |
| Data, preprocessing and exploration | Romain Caillet | `src/config.py`, `src/data.py`, `src/features.py`, `notebooks/01_eda.py` |
| Baseline and evaluation | Léonard Chaumont | `src/evaluation.py`, `notebooks/02_baseline.py` |
| AutoML search | Romain Caillet | `src/automl.py`, `notebooks/03_automl_v01.py` |
| Error analysis | Léonard Chaumont | `notebooks/03_automl_v01.py` |

## Week 3 ownership

| Owner | Share | Modules and decisions owned |
| --- | ---: | --- |
| Romain Caillet | 50% | Model search and ensembles (Random Forest, histogram gradient boosting, CatBoost and the soft vote). Feature engineering and imbalance experiments (wear window, SMOTENC and sensor units). |
| Léonard Chaumont | 50% | Validation and threshold selection (split checks, repeated CV, recall and precision targets). Results and interpretation (paired intervals, wear-only errors, sensor-noise checks, figures and model recommendation). |
