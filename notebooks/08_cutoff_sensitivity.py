"""Week 4, sensitivity check: how much does the alert cutoff depend on the fold split?

Run from the project root, after script 06: python notebooks/08_cutoff_sensitivity.py

Owner: Romain CAILLET (Module 2 - final model); the cutoff rule itself is Léonard CHAUMONT's
Week 3 function (Module 3), reused unchanged.

Development rows only; the holdout is not read and the freeze is not modified.
The frozen soft-vote settings are re-applied, out-of-fold predictions are made
with 2, 3, 5 and 10 stratified folds, and the Week 3 rule (highest precision
with recall >= 0.80) is applied to each. The 3-fold row must reproduce the
frozen cutoff exactly. Output: results/week4/cutoff_sensitivity.csv
"""

import json
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.automl_v02 import candidate_searches, extensions
from src.config import RES_W4_DIR, SEED

FREEZE = runpy.run_path(str(ROOT / "notebooks" / "06_freeze_model.py"), run_name="freeze")
operating_threshold, PRIMARY = FREEZE["operating_threshold"], FREEZE["PRIMARY"]


def frozen_vote(settings):
    """Rebuild the unfitted soft vote with the frozen component settings."""
    searches = candidate_searches()
    models = {}
    for name in ("Random Forest", "HistGradientBoosting"):
        tuned = {k: v for k, v in settings[name].items() if k.startswith("clf__")}
        models[name] = clone(searches[name].estimator).set_params(**tuned)
    return extensions(models)[PRIMARY]


def main():
    frozen = json.loads(FREEZE["FROZEN"].read_text())
    X, y, _ = FREEZE["development_data"]()
    vote = frozen_vote(frozen["models"][PRIMARY]["settings"])
    rows = []
    for k in (2, 3, 5, 10):
        folds = StratifiedKFold(k, shuffle=True, random_state=SEED + 1)  # same seed as inner_cv
        oof = cross_val_predict(vote, X, y, method="predict_proba", cv=folds)[:, 1]
        cutoff, precision, recall = operating_threshold(y, oof)
        rows.append({"folds": k, "training_rows_per_fit": int(len(X) * (k - 1) / k),
                     "cutoff": cutoff, "oof_precision": precision, "oof_recall": recall,
                     "mean_score_failures": float(oof[y.to_numpy() == 1].mean())})
    table = pd.DataFrame(rows)
    three = table.set_index("folds").loc[3, "cutoff"]
    np.testing.assert_allclose(three, frozen["models"][PRIMARY]["cutoff"], rtol=1e-9)
    table.to_csv(RES_W4_DIR / "cutoff_sensitivity.csv", index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
