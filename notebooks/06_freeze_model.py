"""Week 4, step 1: freeze the final model before the holdout is opened.

Run from the project root: python notebooks/06_freeze_model.py

Owner: Romain CAILLET (Module 2 - final model). The cutoff rule is Léonard
CHAUMONT's Week 3 function (Module 3), reused unchanged from script 04.

Only the 8,000 development rows are used. The script
  1. selects the Random Forest and histogram gradient boosting settings by
     3-fold inner CV on average precision (the Week 3 grids),
  2. builds their equal-weight soft vote (the Week 3 main candidate),
  3. picks the alert cutoff on 3-fold out-of-fold predictions: the highest
     precision among cutoffs that reach recall >= 0.80 (the Week 3 rule),
  4. refits the vote on all development rows,
  5. saves the fitted model and a JSON record of settings, cutoff, data
     fingerprints and software versions.
The B3 logistic baseline is frozen the same way, as the reference declared
before the holdout is opened. The soft vote is the only model whose holdout
result answers the business question; B3 is scored only for comparison.

If results/week4/frozen_model.json already exists, nothing is overwritten:
the script recomputes the freeze and checks that it reproduces the file.
"""

import hashlib
import json
import platform
import runpy
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import catboost
import imblearn
import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.metrics import average_precision_score
from sklearn.model_selection import cross_val_predict

from src.automl_v02 import candidate_searches, extensions, selected
from src.config import RES_DIR, RES_W4_DIR, SEED
from src.data import get_X_y, load_raw, split
from src.evaluation import inner_cv

# Reuse the Week 3 cutoff rule exactly (same function, same recall target).
WEEK3 = runpy.run_path(str(ROOT / "notebooks" / "04_automl_v02.py"), run_name="week3")
operating_threshold = WEEK3["operating_threshold"]
RECALL_TARGET, PRECISION_TARGET = WEEK3["RECALL_TARGET"], WEEK3["PRECISION_TARGET"]

FROZEN = RES_W4_DIR / "frozen_model.json"
MODEL_FILE = RES_W4_DIR / "frozen_models.joblib"
PRIMARY, REFERENCE = "Soft vote", "B3 logistic"


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha256_index(index):
    """Fingerprint of a set of row indices (order-independent)."""
    text = ",".join(str(i) for i in sorted(int(v) for v in index))
    return hashlib.sha256(text.encode()).hexdigest()


def plain(value):
    """Convert numpy scalars so settings can be written to and compared in JSON."""
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def development_data():
    """Development rows only. The holdout rows are split off and discarded."""
    original = split(*get_X_y(load_raw()))
    holdout = pd.read_csv(RES_DIR / "split_test_index.csv")["test_index"].to_numpy()
    np.testing.assert_array_equal(original["X_test"].index, holdout)
    X, y = original["X_train"], original["y_train"]
    assert not X.index.isin(holdout).any(), "a holdout row entered the development data"
    assert len(X) == 8000 and int(y.sum()) == 271
    return X, y, holdout


def freeze(X, y):
    """Select, choose the cutoff and refit, on development rows only."""
    searches = candidate_searches()
    models, settings = {}, {}
    for name in ("Random Forest", "HistGradientBoosting", REFERENCE):
        models[name], settings[name] = selected(searches[name], X, y)
    candidates = {PRIMARY: extensions(models)[PRIMARY], REFERENCE: models[REFERENCE]}
    record = {}
    for name, model in candidates.items():
        oof = cross_val_predict(model, X, y, method="predict_proba", cv=inner_cv(3))[:, 1]
        cutoff, precision, recall = operating_threshold(y, oof)
        model.fit(X, y)
        record[name] = {
            "cutoff": cutoff,
            "oof_precision_at_cutoff": precision,
            "oof_recall_at_cutoff": recall,
            "oof_alerts": int((oof >= cutoff).sum()),
            "oof_AP": average_precision_score(y, oof),
            "training_AP": average_precision_score(y, model.predict_proba(X)[:, 1]),
            "precision_target_met_oof": bool(precision >= PRECISION_TARGET),
        }
    record[PRIMARY]["settings"] = plain({
        "Random Forest": {"n_estimators": 64, "min_samples_leaf": 4, **settings["Random Forest"]},
        "HistGradientBoosting": {"max_iter": 120, "early_stopping": False,
                                 **settings["HistGradientBoosting"]},
        "voting": "soft", "weights": [0.5, 0.5],
        "features": "Type + 5 raw sensors -> PhysicsFeatures (temp. difference, power, strain)",
    })
    record[REFERENCE]["settings"] = plain({
        "model": "LogisticRegression(class_weight='balanced')", **settings[REFERENCE],
        "features": "Type + 5 raw sensors -> PhysicsFeatures",
    })
    return candidates, record


def write_freeze(X, y, holdout):
    RES_W4_DIR.mkdir(parents=True, exist_ok=True)
    fitted, record = freeze(X, y)
    joblib.dump(fitted, MODEL_FILE, compress=3)
    document = {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "frozen before any holdout row was scored",
        "primary_model": PRIMARY,
        "reference_model": REFERENCE,
        "selection_rule": "3-fold inner CV on average precision over the Week 3 grids",
        "cutoff_rule": (f"highest precision with recall >= {RECALL_TARGET} on 3-fold "
                        "out-of-fold predictions of the development rows"),
        "targets": {"recall": RECALL_TARGET, "precision": PRECISION_TARGET},
        "seed": SEED,
        "development": {"rows": len(X), "failures": int(y.sum()),
                        "index_sha256": sha256_index(X.index)},
        "holdout": {"rows": len(holdout), "index_sha256": sha256_index(holdout),
                    "note": "indices only; no holdout input or label is read by this script"},
        "models": record,
        "model_file": MODEL_FILE.name,
        "model_sha256": sha256_file(MODEL_FILE),
        "software": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
                     "imbalanced-learn": imblearn.__version__, "catboost": catboost.__version__},
    }
    FROZEN.write_text(json.dumps(document, indent=2) + "\n")
    print(f"Frozen {PRIMARY} (cutoff {record[PRIMARY]['cutoff']:.5f}) and {REFERENCE} "
          f"(cutoff {record[REFERENCE]['cutoff']:.5f}) -> {FROZEN.relative_to(ROOT)}")
    return document


def verify_freeze(X, y, holdout):
    """Recompute the freeze and compare it with the saved file; never overwrite."""
    saved = json.loads(FROZEN.read_text())
    assert saved["development"]["index_sha256"] == sha256_index(X.index)
    assert saved["holdout"]["index_sha256"] == sha256_index(holdout)
    assert sha256_file(MODEL_FILE) == saved["model_sha256"], "model file changed after the freeze"
    refit, record = freeze(X, y)
    stored = joblib.load(MODEL_FILE)
    for name in (PRIMARY, REFERENCE):
        assert record[name]["settings"] == saved["models"][name]["settings"], name
        np.testing.assert_allclose(record[name]["cutoff"], saved["models"][name]["cutoff"],
                                   rtol=1e-9)
        np.testing.assert_allclose(refit[name].predict_proba(X)[:, 1],
                                   stored[name].predict_proba(X)[:, 1], atol=1e-9)
    print(f"{FROZEN.relative_to(ROOT)} already exists (frozen at {saved['frozen_at_utc']}): "
          "recomputed settings, cutoffs and predictions match; nothing was overwritten.")
    return saved


def main():
    X, y, holdout = development_data()
    if FROZEN.exists():
        return verify_freeze(X, y, holdout)
    return write_freeze(X, y, holdout)


if __name__ == "__main__":
    main()
