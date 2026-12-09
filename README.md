# GR09 · AI4I predictive maintenance

Romain Caillet and Léonard Chaumont, Industry and Robotics, ESILV A4.
Repository: https://github.com/romain-caillet/Group_09_DS_Project
The final report is `report/Report_Group_09.pdf` (LaTeX source in `report/latex/`). It covers Milestones 1 to 4: data and preprocessing (Section 2), method (3), models (4), cross-validation results of Weeks 2 and 3 (5), the Week 4 frozen model and single holdout evaluation (6), discussion (7), conclusion (8) and use of generative AI (9).

## Archive layout

```
requirements.txt        pinned dependencies (CPython 3.12)
notebooks/              scripts 01 to 08 (.py) and their executed notebooks (.ipynb)
src/                    shared code (data, features, evaluation, AutoML, interpretation)
data/ai4i2020.csv       AI4I 2020 dataset (UCI, CC BY 4.0)
results/, figures/      outputs: week2/ (scripts 01-03), week3/ (04-05), week4/ (06-08)
report/                 Report_Group_09.pdf; latex/ holds the source and make_tables.py
ai_governance/          CONTRIBUTIONS.md, PROMPT_LOG.md, AI_AUDIT.md
```

## Reproduce

Tested with Python 3.12. Run everything from the archive root. A single seed (42) drives the split, the cross-validation, the models, the bootstrap and the permutations.

```sh
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt

# Weeks 1 and 2 (about 5 minutes)
python notebooks/01_eda.py
python notebooks/02_baseline.py
python notebooks/03_automl_v01.py

# Week 3 (about 3 minutes with 2 jobs)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python notebooks/04_automl_v02.py --jobs 2
MPLBACKEND=Agg python notebooks/05_week3_figures.py

# Week 4 (about 1 minute)
python notebooks/06_freeze_model.py         # freeze on development rows (verifies, never overwrites)
MPLBACKEND=Agg python notebooks/07_final_holdout.py   # single holdout evaluation and explanations
python notebooks/08_cutoff_sensitivity.py   # cutoff rule with 2/3/5/10 folds, development rows only
python notebooks/09_rules_baseline.py       # published generating rules vs the frozen vote on the holdout (comparison only)

# Report
python report/latex/make_tables.py
cd report/latex && latexmk -pdf Report_Group_09.tex
```

The scripts also run from inside `notebooks/`. The `.ipynb` files are the executed versions of scripts 01 to 07.

Reproduction check (Week 4, clean environment from `requirements.txt`): the Week 3 summary, paired intervals and parameters are reproduced identically at the stored precision. In Week 2 every output is reproduced except the polynomial logistic regression of AutoML v0.1, whose fold average precision moves by up to 0.003 between machines (floating-point differences in the optimiser); no value reported in the report changes.

## Week 4 protocol

1. `06_freeze_model.py` selects the Random Forest and histogram gradient boosting settings on the 8,000 development rows, builds their soft vote, picks the alert cutoff (highest precision with out-of-fold recall >= 0.80) and refits. It writes `results/week4/frozen_model.json` (settings, cutoff, SHA-256 of the model file and of the development and holdout indices) and `frozen_models.joblib`. If the JSON already exists, the script recomputes the freeze and checks that it matches, without overwriting.
2. `07_final_holdout.py` checks the fingerprints, scores the frozen soft vote and the pre-declared B3 baseline once on the 2,000 holdout rows with their frozen cutoffs (no refit, no cutoff change), and writes metrics with Wilson / Clopper-Pearson and stratified bootstrap intervals, error breakdowns, calibration, a sensor-noise check, permutation importance and exact Shapley values. The model was frozen at 09:41 UTC and the holdout first scored at 09:49 UTC on 9 December 2026 (`holdout_summary.json`); rerunning reproduces the same metrics, predictions and figures (only the run timestamp and run time change). `--dry-run` runs the same code on development rows only.

Holdout result of the final model: AP 0.906 [0.842, 0.962], recall 56/68 = 0.824 [0.716, 0.896], precision 56/56 = 1.000 [0.936, 1.000], no false alarm among 1,932 normal operations.

## Method notes

- The 2,000-row holdout was used only by the descriptive statistics of script 01 (no fitted step) until it was scored once by script 07.
- The Milestone 1 specification planned plain SMOTE. Week 3 uses SMOTENC instead, because plain SMOTE created invalid fractional product types (245 of 1,661 synthetic rows). See entry 2 of `ai_governance/AI_AUDIT.md`.
- Scaling, encoding, resampling and feature selection are fitted inside each training fold only. The failure-mode columns (TWF, HDF, PWF, OSF, RNF) are never model inputs.

## AI governance

`ai_governance/` holds the ownership matrix, the prompt log and the audit of AI errors.
