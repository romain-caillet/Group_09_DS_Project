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
# # 03 - AutoML pipeline v0.1
# **Owners: Romain CAILLET (Module 2 - model search) and Léonard CHAUMONT
# (Module 4 - error analysis)**
#
# For each standard model family (logistic regression, decision tree,
# k-NN, RBF SVM, Gaussian naive Bayes) the AutoML searches jointly over:
# data preparation (one-hot + scaling, fixed), feature set (raw vs physics),
# automatic feature creation (polynomial terms, linear model only),
# automatic feature selection (SelectKBest, mutual information) and the
# model hyper-parameters (20 random configurations, inner 3-fold CV on
# PR-AUC). The decision threshold of the winner is then tuned on F2 (inner
# 5-fold). This whole procedure is evaluated with the **same outer 5-fold
# CV as the baseline** (nested CV), so families can be compared fold
# by fold. The winning outer score is a development estimate. Ensembles (random forest,
# boosting) and resampling (SMOTE) are deliberately left for week 3.

# %%
import sys, json, time
from pathlib import Path
# Locate the project root whether run from the root or from notebooks/
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src").is_dir())
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, average_precision_score, confusion_matrix

from src.config import FIG_DIR, RES_DIR, SEED, FAILURE_MODES
from src.data import load_raw, get_X_y, split
from src.automl import FAMILIES, SearchThenThreshold
from src.evaluation import (outer_cv, evaluate_cv, bootstrap_ci,
                            corrected_paired_ttest)

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 9})
np.random.seed(SEED)
X, y, modes = get_X_y(load_raw())
S = split(X, y, modes)
X_tr, y_tr, m_tr = S["X_train"], S["y_train"], S["modes_train"]
cv = outer_cv()
N_ITER = 20

# %% [markdown]
# ## 1. Nested-CV evaluation of every family

# %%
tables, folds, oofs, params, timing = [], {}, {}, {}, {}
for fam in FAMILIES:
    t0 = time.time()
    fitted = []
    def make(fam=fam):
        m = SearchThenThreshold(fam, n_iter=N_ITER); fitted.append(m); return m
    t, f, o = evaluate_cv(make, X_tr, y_tr, cv, fam)
    tables.append(t); folds[fam] = f; oofs[fam] = o
    params[fam] = [{"best_params": {k: str(v) for k, v in m.best_params_.items()},
                    "inner_AP": m.inner_best_ap_, "threshold": float(m.threshold_)} for m in fitted]
    timing[fam] = time.time() - t0
    print(f"{fam:22s} PR-AUC={t.set_index('metric').loc['PR-AUC','mean']:.3f}  ({timing[fam]:.0f}s)")
res = pd.concat(tables)
res.to_csv(RES_DIR / "automl_cv.csv", index=False)
json.dump(params, open(RES_DIR / "automl_best_params_per_fold.json", "w"), indent=2)

# %%
base = pd.read_csv(RES_DIR / "baseline_cv.csv")
allres = pd.concat([base, res])
cols = ["PR-AUC", "ROC-AUC", "Recall", "Precision", "F1", "F2", "Bal. acc.", "Accuracy"]
mean = allres.pivot(index="model", columns="metric", values="mean")[cols]
std = allres.pivot(index="model", columns="metric", values="std")[cols]
order = list(base["model"].unique()) + list(FAMILIES)
mean, std = mean.loc[order], std.loc[order]
fmt = mean.round(3).astype(str) + " ± " + std.round(3).astype(str)
fmt.to_csv(RES_DIR / "comparison_formatted.csv")
mean.to_csv(RES_DIR / "comparison_mean.csv")
fmt

# %% [markdown]
# ## 2. AutoML selection and statistical comparison with the baseline
# Winner = best mean outer PR-AUC. Paired comparison with the calibrated
# baseline B3 on the same 5 outer folds, with the Nadeau-Bengio corrected
# resampled t-test (the naive t-test is over-confident because CV training
# sets overlap).

# %%
fold_ap = pd.read_csv(RES_DIR / "baseline_fold_prauc.csv")
for fam in FAMILIES:
    fold_ap[fam] = [f["PR-AUC"] for f in folds[fam]]
fold_ap.to_csv(RES_DIR / "all_fold_prauc.csv", index=False)
winner = mean.loc[list(FAMILIES), "PR-AUC"].idxmax()
n_tr = len(X_tr) * 4 / 5; n_te = len(X_tr) / 5
tests = []
for fam in FAMILIES:
    d, t, p = corrected_paired_ttest(fold_ap[fam], fold_ap["B3 LR calibrated (C + threshold)"], n_tr, n_te)
    lo, hi = bootstrap_ci(oofs[fam]["y"], oofs[fam]["score"])
    tests.append({"model": fam, "mean_AP": fold_ap[fam].mean(), "diff_vs_B3": d, "t": t, "p_corrected": p,
                  "pooled_OOF_AP": average_precision_score(oofs[fam]["y"], oofs[fam]["score"]),
                  "boot_lo": lo, "boot_hi": hi})
tests = pd.DataFrame(tests)
tests.to_csv(RES_DIR / "automl_vs_baseline_tests.csv", index=False)
print("AutoML v0.1 winner:", winner)
tests.round(4)

# %%
fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.4))
labels = ["B1 LR raw", "B2 LR phys.", "B3 LR calib."] + list(FAMILIES)
data = [fold_ap[c] for c in fold_ap.columns if not c.startswith("B0")]
bp = axes[0].boxplot(data, patch_artist=True, widths=.55)
for i, b in enumerate(bp["boxes"]):
    b.set_facecolor("#DDDDDD" if i < 3 else "#9DB4D6")
for i, d in enumerate(data):
    axes[0].scatter(np.full(len(d), i + 1) + np.random.default_rng(i).uniform(-.12, .12, len(d)), d, s=8, c="k", zorder=3)
axes[0].axhline(y_tr.mean(), color="grey", ls=":", lw=1, label="B0 / chance (prevalence)")
axes[0].set_xticks(range(1, len(labels) + 1), labels, rotation=30, ha="right")
axes[0].set_ylabel("PR-AUC on outer fold"); axes[0].set_ylim(0, 1)
axes[0].set_title("(a) Nested 5-fold CV, PR-AUC per fold"); axes[0].legend(fontsize=7, loc="lower right")
for fam, c in zip(["B3 LR calibrated (C + threshold)"] + list(FAMILIES),
                  ["#888888", "#4C72B0", "#C44E52", "#55A868", "#8172B2", "#CCB974"]):
    o = oofs[fam] if fam in oofs else pd.read_csv(RES_DIR / "oof_B3.csv", index_col=0)
    pr, rc, _ = precision_recall_curve(o["y"], o["score"])
    axes[1].plot(rc, pr, color=c, lw=1.2, label=f"{fam.split(' (')[0] if fam.startswith('B3') else fam} (AP={average_precision_score(o['y'], o['score']):.2f})")
axes[1].axhline(y_tr.mean(), color="grey", ls=":", lw=1)
axes[1].set_xlabel("Recall (failure class)"); axes[1].set_ylabel("Precision (failure class)")
axes[1].set_title("(b) Pooled out-of-fold precision-recall curves"); axes[1].legend(fontsize=6.5)
fig.tight_layout(); fig.savefig(FIG_DIR / "fig7_model_comparison.png", bbox_inches="tight")

# %% [markdown]
# ## 3. Error analysis of the winner (out-of-fold, never seen by the model)
# The failure-mode flags are used **only here**, after prediction, to see
# which kinds of failures are missed.

# %%
o = oofs[winner].join(m_tr)
rows = []
for mo in FAILURE_MODES:
    sel = (o["y"] == 1) & (o[mo] == 1)
    rows.append({"mode": mo, "failures": int(sel.sum()), "detected": int(o.loc[sel, "pred"].sum()),
                 "recall": o.loc[sel, "pred"].mean() if sel.any() else np.nan})
no_mode = (o["y"] == 1) & (o[FAILURE_MODES].sum(axis=1) == 0)
rows.append({"mode": "no mode flag", "failures": int(no_mode.sum()), "detected": int(o.loc[no_mode, "pred"].sum()),
             "recall": o.loc[no_mode, "pred"].mean()})
rnf_nf = (o["y"] == 0) & (o["RNF"] == 1)
by_mode = pd.DataFrame(rows)
by_mode.to_csv(RES_DIR / "winner_recall_by_mode.csv", index=False)
cm = confusion_matrix(o["y"], o["pred"])
print("Confusion matrix (OOF, 5 folds pooled):\n", cm)
print("False alarms by product type:", o[(o.y == 0) & (o.pred == 1)].join(X_tr["Type"])["Type"].value_counts().to_dict())
by_mode.round(3)

# %%
fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.0), gridspec_kw={"width_ratios": [1, 1.5]})
axes[0].imshow(cm, cmap="Blues")
for i in range(2):
    for j in range(2):
        axes[0].text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
axes[0].set_xticks([0, 1], ["No failure", "Failure"]); axes[0].set_yticks([0, 1], ["No failure", "Failure"])
axes[0].set_xlabel("Predicted"); axes[0].set_ylabel("Actual")
axes[0].set_title(f"(a) {winner}, OOF confusion matrix")
axes[1].bar(by_mode["mode"], by_mode["recall"] * 100, color="#C44E52")
for i, r in by_mode.iterrows():
    axes[1].text(i, r["recall"] * 100 if r["recall"] == r["recall"] else 0, f"{r['detected']}/{r['failures']}", ha="center", va="bottom", fontsize=8)
axes[1].set_ylabel("Recall (%)"); axes[1].set_ylim(0, 110)
axes[1].set_title("(b) Recall by failure mode (OOF)")
fig.tight_layout(); fig.savefig(FIG_DIR / "fig8_error_analysis.png", bbox_inches="tight")

# %% [markdown]
# ## 4. Final AutoML v0.1 model on the whole training set
# Refitted once on all 8 000 training rows to fix the v0.1 configuration
# that week 3 will try to improve. Holdout scoring is planned for Week 4.

# %%
final = SearchThenThreshold(winner, n_iter=N_ITER).fit(X_tr, y_tr)
summary = {"winner": winner, "final_params": {k: str(v) for k, v in final.best_params_.items()},
           "final_threshold": float(final.threshold_), "final_inner_AP": float(final.inner_best_ap_),
           "timing_s": timing, "n_iter": N_ITER}
json.dump(summary, open(RES_DIR / "automl_summary.json", "w"), indent=2)
for fam, o in oofs.items():
    o.to_csv(RES_DIR / f"oof_automl_{fam.split()[0]}.csv")
summary

# %% [markdown]
# ## 5. Ablation: effect of the physics features on the winner
# Same tree hyper-parameters (final v0.1 configuration) and same threshold
# tuning, evaluated on the same outer folds with raw vs physics features.

# %%
from sklearn.base import clone
from src.automl import base_pipeline, FAMILIES as _F
from src.evaluation import with_threshold
abl = []
for mode in ["raw", "physics"]:
    def mk(mode=mode):
        p = base_pipeline(clone(_F[winner][0]))
        p.set_params(**{k: v for k, v in final.best_params_.items() if k != "features__mode"})
        p.set_params(features__mode=mode)
        return with_threshold(p)
    t, f, _ = evaluate_cv(mk, X_tr, y_tr, cv, f"{winner} ({mode} features)")
    abl.append(t)
abl = pd.concat(abl)
abl.to_csv(RES_DIR / "ablation_features.csv", index=False)
abl.pivot(index="model", columns="metric", values="mean")[["PR-AUC", "Recall", "Precision", "F1"]].round(3)
