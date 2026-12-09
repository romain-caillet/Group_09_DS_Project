# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     name: python3
# ---

# %% [markdown]
# # 02 - Learning/testing plan and baseline
# **Owner: Léonard CHAUMONT (Module 3 - validation, baseline & evaluation protocol)**
#
# Protocol (decided in milestone 1, implemented here):
# 1. Stratified 80/20 split, seed 42. The holdout is included in the
#    descriptive EDA. Its first model scoring is planned for Week 4.
# 2. All model comparison is done on the training set with a **stratified
#    5-fold outer CV**. Anything that is tuned (C, decision threshold) is
#    tuned by an **inner CV inside each outer training fold** (nested CV).
# 3. Every fitted transformation (one-hot, scaler, feature selection) is
#    inside a scikit-learn `Pipeline`, so it is re-fitted on each training
#    fold only. The failure-mode columns are never inputs.
# 4. Main metric PR-AUC (average precision); decision metrics: recall and
#    precision on the failure class, F2 (threshold objective), F1.

# %%
import sys, json
from pathlib import Path
# Locate the project root whether run from the root or from notebooks/
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src").is_dir())
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (GridSearchCV, validation_curve,
                                     learning_curve, cross_val_predict)
from sklearn.metrics import (precision_recall_curve, brier_score_loss,
                             average_precision_score)
from sklearn.calibration import calibration_curve

from src.config import FIG_DIR, RES_DIR, SEED
from src.data import load_raw, get_X_y, split
from src.features import PhysicsFeatures, make_preprocessor
from src.evaluation import (outer_cv, inner_cv, with_threshold, evaluate_cv,
                            bootstrap_ci)

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 9})
np.random.seed(SEED)

X, y, modes = get_X_y(load_raw())
S = split(X, y, modes)
X_tr, y_tr = S["X_train"], S["y_train"]
print("train", X_tr.shape, f"failures={y_tr.sum()} ({y_tr.mean():.2%})")
print("test ", S["X_test"].shape, f"failures={S['y_test'].sum()} ({S['y_test'].mean():.2%})  <- LOCKED")
pd.Series(S["X_test"].index, name="test_index").to_csv(RES_DIR / "split_test_index.csv", index=False)

# %% [markdown]
# ## 1. Baseline models

# %%
def lr_pipe(mode, C=1.0):
    return Pipeline([("features", PhysicsFeatures(mode)),
                     ("prep", make_preprocessor()),
                     ("clf", LogisticRegression(C=C, class_weight="balanced",
                                                max_iter=5000))])

C_GRID = np.logspace(-3, 2, 11)

def calibrated_lr():
    """B3: C tuned on PR-AUC (inner 3-fold), threshold tuned on F2 (inner 5-fold)."""
    gs = GridSearchCV(lr_pipe("physics"), {"clf__C": C_GRID},
                      scoring="average_precision", cv=inner_cv(3))
    return with_threshold(gs)

baselines = {
    "B0 Majority class": lambda: DummyClassifier(strategy="most_frequent"),
    "B1 LR balanced, raw features": lambda: lr_pipe("raw"),
    "B2 LR balanced, + physics features": lambda: lr_pipe("physics"),
    "B3 LR calibrated (C + threshold)": calibrated_lr,
}
cv = outer_cv()
tables, folds, oofs = [], {}, {}
for name, mk in baselines.items():
    t, f, o = evaluate_cv(mk, X_tr, y_tr, cv, name)
    tables.append(t); folds[name] = f; oofs[name] = o
res = pd.concat(tables)
res.to_csv(RES_DIR / "baseline_cv.csv", index=False)
pivot = res.pivot(index="model", columns="metric", values="mean")[
    ["PR-AUC", "ROC-AUC", "Recall", "Precision", "F1", "F2", "Bal. acc.", "Accuracy"]]
pivot.round(3)

# %%
std = res.pivot(index="model", columns="metric", values="std")[pivot.columns]
fmt = pivot.round(3).astype(str) + " ± " + std.round(3).astype(str)
fmt.to_csv(RES_DIR / "baseline_cv_formatted.csv")
for name, o in oofs.items():
    if name.startswith("B0"):
        continue
    lo, hi = bootstrap_ci(o["y"], o["score"])
    print(f"{name}: pooled OOF PR-AUC={average_precision_score(o['y'], o['score']):.3f}  bootstrap 95% CI [{lo:.3f}, {hi:.3f}]")
fmt

# %% [markdown]
# ## 2. Calibration of the baseline (hyper-parameter C and threshold)
# **C (inverse L2 strength).** Validation curve on PR-AUC: train vs
# validation score as a function of C, to see under/over-fitting.

# %%
tr_s, va_s = validation_curve(lr_pipe("physics"), X_tr, y_tr, param_name="clf__C",
                              param_range=C_GRID, cv=cv, scoring="average_precision")
fig, axes = plt.subplots(1, 3, figsize=(11, 3.1))
for s, lab, c in ((tr_s, "Train", "#4C72B0"), (va_s, "Validation (CV)", "#C44E52")):
    axes[0].semilogx(C_GRID, s.mean(1), "o-", ms=3, label=lab, color=c)
    axes[0].fill_between(C_GRID, s.mean(1) - s.std(1), s.mean(1) + s.std(1), alpha=.2, color=c)
axes[0].set_xlabel("C (inverse regularisation strength)"); axes[0].set_ylabel("PR-AUC")
axes[0].set_title("(a) Validation curve, LR + physics"); axes[0].legend(fontsize=7)

sizes, ltr, lva = learning_curve(lr_pipe("physics"), X_tr, y_tr, cv=cv,
                                 train_sizes=np.linspace(.1, 1, 8),
                                 scoring="average_precision", shuffle=True, random_state=SEED)
for s, lab, c in ((ltr, "Train", "#4C72B0"), (lva, "Validation (CV)", "#C44E52")):
    axes[1].plot(sizes, s.mean(1), "o-", ms=3, label=lab, color=c)
    axes[1].fill_between(sizes, s.mean(1) - s.std(1), s.mean(1) + s.std(1), alpha=.2, color=c)
axes[1].set_xlabel("Number of training operations"); axes[1].set_ylabel("PR-AUC")
axes[1].set_title("(b) Learning curve, LR + physics"); axes[1].legend(fontsize=7)

# Threshold: precision / recall / F2 vs threshold on the B2 out-of-fold scores
o = oofs["B2 LR balanced, + physics features"]
prec, rec, thr = precision_recall_curve(o["y"], o["score"])
f2 = 5 * prec * rec / np.maximum(4 * prec + rec, 1e-12)
axes[2].plot(thr, prec[:-1], label="Precision", color="#4C72B0")
axes[2].plot(thr, rec[:-1], label="Recall", color="#C44E52")
axes[2].plot(thr, f2[:-1], label="F2", color="black", lw=1)
axes[2].axvline(0.5, color="grey", ls=":", lw=1)
best_thr = thr[np.argmax(f2[:-1])]
axes[2].axvline(best_thr, color="black", ls="--", lw=1)
axes[2].set_xlabel("Decision threshold on P(failure)"); axes[2].set_ylabel("Score")
axes[2].set_title(f"(c) Threshold choice (F2 max at {best_thr:.2f})"); axes[2].legend(fontsize=7)
fig.tight_layout(); fig.savefig(FIG_DIR / "fig5_baseline_calibration.png", bbox_inches="tight")
print("val PR-AUC by C:", dict(zip(np.round(C_GRID, 4), va_s.mean(1).round(3))))
print("train-val gap at C=1:", (tr_s.mean(1) - va_s.mean(1))[np.argmin(abs(C_GRID - 1))].round(3))

# %% [markdown]
# ## 3. Final calibrated baseline fitted on the whole training set
# (used only to read the selected C, threshold and coefficients; its
# performance estimate is the nested-CV one above.)

# %%
b3 = calibrated_lr().fit(X_tr, y_tr)
best_C = b3.estimator_.best_params_["clf__C"]
print("selected C =", best_C, " selected threshold =", round(b3.best_threshold_, 3))
lr = b3.estimator_.best_estimator_
names = lr[:-1].get_feature_names_out()
coef = pd.Series(lr[-1].coef_[0], index=names).sort_values(key=abs, ascending=False)
coef.to_csv(RES_DIR / "baseline_coefficients.csv")
coef.round(3)

# %% [markdown]
# ## 4. Probability calibration
# `class_weight="balanced"` re-weights failures ~28x, which pushes
# predicted probabilities upwards: they should not be read as real failure
# probabilities. We check this with the Brier score and a reliability
# curve on out-of-fold predictions.

# %%
p_bal = cross_val_predict(lr_pipe("physics", best_C), X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
unw = lr_pipe("physics", best_C); unw.set_params(clf__class_weight=None)
p_unw = cross_val_predict(unw, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
brier = {"balanced": brier_score_loss(y_tr, p_bal), "unweighted": brier_score_loss(y_tr, p_unw),
         "AP balanced": average_precision_score(y_tr, p_bal), "AP unweighted": average_precision_score(y_tr, p_unw)}
print({k: round(v, 4) for k, v in brier.items()})
fig, ax = plt.subplots(figsize=(3.6, 3.2))
for p, lab, c in ((p_bal, "class_weight=balanced", "#C44E52"), (p_unw, "unweighted", "#4C72B0")):
    fy, mp = calibration_curve(y_tr, p, n_bins=10, strategy="quantile")
    ax.plot(mp, fy, "o-", ms=3, label=lab, color=c)
ax.plot([0, 1], [0, 1], "k:", lw=1)
ax.set_xlabel("Mean predicted P(failure)"); ax.set_ylabel("Observed failure rate")
ax.set_title("Reliability curve (OOF, LR + physics)"); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(FIG_DIR / "fig6_reliability.png", bbox_inches="tight")

# %% [markdown]
# ## 5. Leakage sanity check (label permutation)
# If the protocol is leak-free, a model trained on shuffled labels must
# score at chance level, i.e. PR-AUC ~ failure prevalence (~0.034).

# %%
y_perm = pd.Series(np.random.default_rng(SEED).permutation(y_tr.values), index=y_tr.index)
t_perm, _, _ = evaluate_cv(calibrated_lr, X_tr, y_perm, cv, "B3 on permuted labels")
perm_ap = t_perm.set_index("metric").loc["PR-AUC", "mean"]
print(f"PR-AUC with permuted labels = {perm_ap:.3f} (prevalence {y_tr.mean():.3f})")

# %%
json.dump({"best_C": float(best_C), "threshold": float(b3.best_threshold_),
           "brier": brier, "perm_pr_auc": float(perm_ap),
           "val_curve": dict(zip(map(float, C_GRID), map(float, va_s.mean(1)))),
           "f2_best_threshold_B2_oof": float(best_thr)},
          open(RES_DIR / "baseline_summary.json", "w"), indent=2)
for name, o in oofs.items():
    o.to_csv(RES_DIR / f"oof_{name.split()[0]}.csv")
pd.DataFrame({name: [f["PR-AUC"] for f in fl] for name, fl in folds.items()}).to_csv(
    RES_DIR / "baseline_fold_prauc.csv", index=False)
