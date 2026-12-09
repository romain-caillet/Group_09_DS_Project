# GR09 · AI4I predictive maintenance

Romain Caillet and Léonard Chaumont, Industry and Robotics, ESILV A4.
The report is `report/Report_Group_09.pdf`: Sections 1 to 8 cover Weeks 1 and 2, Section 9 covers Week 3.

## Archive layout

```
requirements.txt        pinned dependencies (CPython 3.12)
notebooks/              analysis scripts and notebooks 01 to 05
src/                    shared code (data, features, evaluation, AutoML)
data/ai4i2020.csv       AI4I 2020 dataset (UCI, CC BY 4.0)
results/, figures/      outputs: week2/ (scripts 01-03), week3/ (scripts 04-05)
report/                 Report_Group_09.pdf
ai_governance/          CONTRIBUTIONS.md, PROMPT_LOG.md, AI_AUDIT.md
```

## Reproduce

Tested with Python 3.12. Run everything from the archive root. A single seed (42) drives the split, the cross-validation and the models. The 2,000-row holdout is reserved for Week 4 and is not used by any script below.

```sh
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt

# Week 1 and 2
python notebooks/01_eda.py
python notebooks/02_baseline.py
python notebooks/03_automl_v01.py

# Week 3 (several minutes)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python notebooks/04_automl_v02.py --jobs 2
MPLBACKEND=Agg python notebooks/05_week3_figures.py
```

The scripts also run from inside `notebooks/`. Scripts 01 to 03 write into `results/week2/` and `figures/week2/`, script 04 writes `results/week3/`, and script 05 writes `results/week3/summary.csv` and `figures/week3/precision_recall.png`. The `.ipynb` files are the executed versions of scripts 01 to 05 (notebook 04 takes a few minutes).

## Method notes

- The Milestone 1 specification planned plain SMOTE. Week 3 uses SMOTENC instead, because plain SMOTE created invalid fractional product types (245 of 1,661 synthetic rows). See entry 2 of `ai_governance/AI_AUDIT.md`.
- Scaling, encoding, resampling and feature selection are fitted inside each training fold only. The failure-mode columns (TWF, HDF, PWF, OSF, RNF) are never model inputs.

## AI governance

`ai_governance/` holds the ownership matrix, the prompt log and the audit of AI errors.
