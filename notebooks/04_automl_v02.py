"""Run Week 3 from the project root: python notebooks/04_automl_v02.py --jobs 2.

Owners: Romain CAILLET (Module 2, model candidates in src/automl_v02.py) and
Léonard CHAUMONT (Modules 3 and 4: folds, thresholds, paired intervals).
"""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import cross_val_predict

from src.automl_v02 import candidate_searches, extensions, selected
from src.config import RES_DIR, RES_W3_DIR, SEED
from src.data import get_X_y, load_raw, split
from src.evaluation import inner_cv, outer_cv, scores

OUT = RES_W3_DIR
RECALL_TARGET = 0.80
PRECISION_TARGET = 0.50
REPEATS = 3
NOISE_SD = {
    "Air temperature [K]": 0.2,
    "Process temperature [K]": 0.2,
    "Rotational speed [rpm]": 20.0,
    "Torque [Nm]": 0.5,
}


def operating_threshold(y, score):
    """Maximise precision subject to minimum recall on inner predictions."""
    precision, recall, threshold = precision_recall_curve(y, score)
    # The final PR point has no threshold. With alerts for every row, recall is one.
    candidates = np.flatnonzero(recall[:-1] >= RECALL_TARGET)
    best = candidates[np.argmax(precision[candidates])]
    return float(threshold[best]), float(precision[best]), float(recall[best])


def perturb(X, fold_id):
    rng = np.random.default_rng(SEED + 100 + fold_id)
    noisy = X.copy()
    for column, sd in NOISE_SD.items():
        noisy[column] = X[column] + rng.normal(0.0, sd, len(X))
    return noisy


def fit_fold(fold_id, X_fit, y_fit, X_val, y_val, mode_val):
    models, params = {}, {}
    for name, search in candidate_searches().items():
        models[name], params[name] = selected(search, X_fit, y_fit)
    models.update(extensions(models))
    params["Soft vote"] = {"weights": [0.5, 0.5]}
    params["RF + wear window"] = params["Random Forest"].copy()
    params["RF + SMOTENC"] = {**params["Random Forest"], "sampling_strategy": 0.25}

    deterministic = mode_val[["HDF", "PWF", "OSF"]].any(axis=1)
    wear_only = y_val.eq(1) & mode_val["TWF"].eq(1) & ~deterministic & mode_val["RNF"].eq(0)
    X_noisy = perturb(X_val, fold_id)
    rows, predictions = [], []
    for name, model in models.items():
        inner_score = cross_val_predict(
            model, X_fit, y_fit, method="predict_proba", cv=inner_cv(3),
        )[:, 1]
        threshold, inner_precision, inner_recall = operating_threshold(y_fit, inner_score)
        model.fit(X_fit, y_fit)
        score = model.predict_proba(X_val)[:, 1]
        pred = score >= threshold
        noise_score = model.predict_proba(X_noisy)[:, 1]
        noise_pred = noise_score >= threshold
        metrics = scores(y_val, pred, score)
        rows.append({
            "model": name, "fold": fold_id, "repeat": fold_id // 5 + 1,
            **metrics, "threshold": threshold,
            "inner_precision": inner_precision, "inner_recall": inner_recall,
            "inner_target_met": inner_precision >= PRECISION_TARGET,
            "outer_target_met": metrics["Recall"] >= RECALL_TARGET
            and metrics["Precision"] >= PRECISION_TARGET,
            "training_AP": average_precision_score(y_fit, model.predict_proba(X_fit)[:, 1]),
            "noise_AP": average_precision_score(y_val, noise_score),
            "noise_recall": scores(y_val, noise_pred, noise_score)["Recall"],
            "noise_precision": scores(y_val, noise_pred, noise_score)["Precision"],
            "wear_only_count": int(wear_only.sum()),
            "wear_only_detected": int((pred & wear_only).sum()),
            "false_alarms": int((pred & y_val.eq(0)).sum()),
        })
        predictions.append(pd.DataFrame({
            "row_index": X_val.index, "model": name, "fold": fold_id,
            "repeat": fold_id // 5 + 1, "y": y_val.to_numpy(),
            "wear_only": wear_only.to_numpy(), "score": score, "pred": pred,
        }))
    print(f"Finished repeat {fold_id // 5 + 1}, fold {fold_id % 5 + 1}", flush=True)
    return rows, predictions, params


def paired_interval(differences):
    """Approximate corrected repeated-CV interval for a paired AP difference."""
    mean = differences.mean()
    sd = differences.std(ddof=1)
    if sd == 0:
        return mean, np.nan, np.nan
    se = sd * np.sqrt(1 / len(differences) + 1 / 4)
    margin = stats.t.ppf(0.975, df=len(differences) - 1) * se
    return mean, mean - margin, mean + margin


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1, help="parallel outer folds")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    original = split(*get_X_y(load_raw()))
    holdout = pd.read_csv(RES_DIR / "split_test_index.csv")["test_index"].to_numpy()
    np.testing.assert_array_equal(original["X_test"].index, holdout)
    X, y, modes = (original[key] for key in ("X_train", "y_train", "modes_train"))
    assert not X.index.isin(holdout).any()
    folds = list(outer_cv(REPEATS).split(X, y))
    for (train, val), (old_train, old_val) in zip(folds[:5], outer_cv().split(X, y)):
        np.testing.assert_array_equal(train, old_train)
        np.testing.assert_array_equal(val, old_val)

    results = Parallel(n_jobs=args.jobs)(
        delayed(fit_fold)(i, X.iloc[tr], y.iloc[tr], X.iloc[te], y.iloc[te], modes.iloc[te])
        for i, (tr, te) in enumerate(folds)
    )
    metrics = pd.DataFrame([row for rows, _, _ in results for row in rows])
    metrics.to_csv(OUT / "fold_metrics.csv", index=False)
    oof = pd.concat([frame for _, frames, _ in results for frame in frames], ignore_index=True)
    assert not oof.duplicated(["model", "repeat", "row_index"]).any()
    assert oof.groupby(["model", "repeat"]).size().eq(len(X)).all()
    assert not oof["row_index"].isin(holdout).any()
    oof.to_csv(OUT / "oof_predictions.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    with (OUT / "fold_parameters.json").open("w") as stream:
        json.dump([p for _, _, p in results], stream, indent=2, default=str)

    ap = metrics.pivot(index="fold", columns="model", values="PR-AUC")
    comparisons = [(model, reference) for model in ap for reference in ("B3 logistic", "v0.1 tree")
                   if model != reference]
    comparisons += [(variant, "Random Forest") for variant in ("RF + wear window", "RF + SMOTENC")]
    intervals = [
        (model, reference, *paired_interval(ap[model] - ap[reference]))
        for model, reference in comparisons
    ]
    pd.DataFrame(intervals, columns=["model", "reference", "mean_delta_AP", "low", "high"]).to_csv(
        OUT / "paired_ap_intervals.csv", index=False,
    )
    print(metrics.groupby("model")[["PR-AUC", "Recall", "Precision"]].mean().round(3))


if __name__ == "__main__":
    main()
