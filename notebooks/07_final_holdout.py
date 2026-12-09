"""Week 4, step 2: score the frozen model once on the 2,000-row holdout.

Run from the project root, after script 06:
    python notebooks/07_final_holdout.py

Owner: Léonard CHAUMONT (Modules 3 and 4 - holdout protocol, intervals and
error analysis). The explanations call src/interpretation.py (Romain CAILLET).

Rules (fixed in results/week4/frozen_model.json before this script existed):
  * no refit, no cutoff change, no model chosen on these rows;
  * the soft vote is the model that answers the business question; the B3
    baseline was declared as the reference in the same freeze file;
  * the frozen record and the model file are checked against their stored
    fingerprints before any holdout row is read.
Re-running the script recomputes exactly the same numbers; it cannot change a
decision. --dry-run runs the same code on 2,000 development rows (in-sample
for the frozen model, so the numbers mean nothing) and writes to
results/week4/dry_run/; it was used to debug this script before the holdout
was opened.

Ways this script could still leak holdout information, and the guard used:
  1. a holdout row inside the development data -> index fingerprints and a
     disjointness assert;
  2. a model refitted or modified after the freeze -> SHA-256 of the model
     file, and a check that predictions on development rows are unchanged at
     the end of the script;
  3. a cutoff re-tuned on the holdout -> the cutoff is read from the freeze
     file; no cutoff search exists in this script;
  4. a statistic fitted on holdout rows (scaler, sampler, background) -> no
     fit call on these rows; the Shapley background is drawn from development
     inputs only;
  5. a second model chosen because it scores better here -> only the two
     models declared in the freeze file are scored;
  6. already known: the Week 1 descriptive EDA used all 10,000 rows (no fitted
     step); the model choice came from Week 3 development CV only.
"""

import argparse
import hashlib
import json
import runpy
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             fbeta_score, precision_recall_curve)
from sklearn.model_selection import train_test_split

from src.config import FIG_W4_DIR, RES_DIR, RES_W3_DIR, RES_W4_DIR, SEED
from src.data import get_X_y, load_raw, split
from src.evaluation import binomial_ci, percentile_interval, scores, stratified_bootstrap
from src.interpretation import exact_shapley, grouped_permutation_importance

FREEZE = runpy.run_path(str(ROOT / "notebooks" / "06_freeze_model.py"), run_name="freeze")
sha256_file, sha256_index = FREEZE["sha256_file"], FREEZE["sha256_index"]
FROZEN, MODEL_FILE = FREEZE["FROZEN"], FREEZE["MODEL_FILE"]
PRIMARY, REFERENCE = FREEZE["PRIMARY"], FREEZE["REFERENCE"]
perturb, NOISE_SD = FREEZE["WEEK3"]["perturb"], FREEZE["WEEK3"]["NOISE_SD"]

N_BOOT, N_REPEATS, N_BACKGROUND = 2000, 30, 100
NOISE_DRAW = 15  # seed offset for the sensor-noise draw (Week 3 used 0-14)
AIR, PROC = "Air temperature [K]", "Process temperature [K]"
SPEED, TORQUE, WEAR = "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"
SHORT = {"Type": "Type", AIR: "Air temp.", PROC: "Process temp.", SPEED: "Speed",
         TORQUE: "Torque", WEAR: "Tool wear"}
PAIRS = {"Speed + torque": [SPEED, TORQUE], "Air + process temp.": [AIR, PROC]}
BLUE, ORANGE, GREY, INK = "#257de0", "#f47230", "#8a8a8a", "#333333"


# ----------------------------------------------------------------------------- data

def load_frozen():
    frozen = json.loads(FROZEN.read_text())
    assert sha256_file(MODEL_FILE) == frozen["model_sha256"], "model file changed after freeze"
    models = joblib.load(MODEL_FILE)
    assert set(models) == {PRIMARY, REFERENCE}
    return frozen, models, sha256_file(FROZEN)


def evaluation_rows(frozen, dry_run):
    original = split(*get_X_y(load_raw()))
    holdout = pd.read_csv(RES_DIR / "split_test_index.csv")["test_index"].to_numpy()
    np.testing.assert_array_equal(original["X_test"].index, holdout)
    assert sha256_index(original["X_train"].index) == frozen["development"]["index_sha256"]
    assert sha256_index(holdout) == frozen["holdout"]["index_sha256"]
    assert not original["X_train"].index.isin(holdout).any()
    X_dev = original["X_train"]
    if dry_run:  # code test only: development rows the frozen model was fitted on
        _, rows = train_test_split(X_dev.index, test_size=2000, stratify=original["y_train"],
                                   random_state=SEED)
        return (X_dev.loc[rows], original["y_train"].loc[rows],
                original["modes_train"].loc[rows], X_dev)
    return original["X_test"], original["y_test"], original["modes_test"], X_dev


# -------------------------------------------------------------------------- metrics

def operating_metrics(y, score, cutoff):
    """Threshold-free and fixed-cutoff metrics with binomial intervals."""
    alert = score >= cutoff
    tn, fp, fn, tp = confusion_matrix(y, alert, labels=[0, 1]).ravel()
    row = {key: value for key, value in scores(y, alert, score).items()}
    for name, (k, n) in {"recall": (tp, tp + fn), "precision": (tp, tp + fp),
                         "false_alarm_rate": (fp, fp + tn)}.items():
        value, low, high = binomial_ci(k, n)
        row.update({f"{name}": value, f"{name}_low": low, f"{name}_high": high,
                    f"{name}_k": int(k), f"{name}_n": int(n)})
    row.update({"TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
                "alerts": int(tp + fp), "alerts_per_1000": 1000 * (tp + fp) / len(y),
                "cutoff": cutoff, "Brier": brier_score_loss(y, score)})
    return row


def group_table(mask_by_group, y, alert):
    """Recall (failures) and false alarms (normal rows) per group, as k/n with intervals."""
    rows = []
    for group, mask in mask_by_group.items():
        mask = np.asarray(mask)
        failures, normal = mask & (y == 1), mask & (y == 0)
        rec = binomial_ci((alert & failures).sum(), failures.sum())
        far = binomial_ci((alert & normal).sum(), normal.sum())
        prec = binomial_ci((alert & failures).sum(), (alert & mask).sum())
        rows.append({"group": group, "rows": int(mask.sum()), "failures": int(failures.sum()),
                     "detected": int((alert & failures).sum()), "recall": rec[0],
                     "recall_low": rec[1], "recall_high": rec[2],
                     "alerts": int((alert & mask).sum()),
                     "false_alarms": int((alert & normal).sum()), "precision": prec[0],
                     "precision_low": prec[1], "precision_high": prec[2],
                     "false_alarm_rate": far[0], "false_alarm_low": far[1],
                     "false_alarm_high": far[2]})
    return pd.DataFrame(rows)


def failure_groups(y, modes):
    deterministic = modes[["HDF", "PWF", "OSF"]].any(axis=1)
    failed = y.eq(1)
    return {
        "HDF (heat dissipation)": failed & modes["HDF"].eq(1),
        "PWF (power)": failed & modes["PWF"].eq(1),
        "OSF (overstrain)": failed & modes["OSF"].eq(1),
        "Any deterministic mode": failed & deterministic,
        "TWF only (tool wear)": failed & modes["TWF"].eq(1) & ~deterministic & modes["RNF"].eq(0),
        "RNF (random)": failed & modes["RNF"].eq(1),
        "No mode flag": failed & ~modes.any(axis=1),
    }


def reliability(y, score, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    which = np.clip(np.digitize(score, edges[1:-1]), 0, bins - 1)
    rows = []
    for b in range(bins):
        mask = which == b
        if mask.any():
            rate = binomial_ci(y[mask].sum(), mask.sum())
            rows.append({"bin_low": edges[b], "bin_high": edges[b + 1], "rows": int(mask.sum()),
                         "failures": int(y[mask].sum()), "mean_predicted": score[mask].mean(),
                         "observed_rate": rate[0], "observed_low": rate[1],
                         "observed_high": rate[2]})
    return pd.DataFrame(rows)


# -------------------------------------------------------------------------- figures

def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#bbbbbb")
    ax.tick_params(colors=INK, labelsize=8)
    ax.grid(alpha=0.15)


def figure_performance(y, score, alert, ref_score, ref_alert, cv_curve, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    for values, flags, color, label in ((score, alert, BLUE, f"{PRIMARY} (holdout)"),
                                        (ref_score, ref_alert, ORANGE, f"{REFERENCE} (holdout)")):
        precision, recall, _ = precision_recall_curve(y, values)
        ax.step(recall, precision, where="post", color=color, linewidth=2, label=label)
        tp = (flags & (y == 1)).sum()
        ax.plot(tp / y.sum(), tp / flags.sum(), "o", color=color, markersize=8,
                markeredgecolor="white", markeredgewidth=1.5, zorder=5)
    ax.step(cv_curve[1], cv_curve[0], where="post", color=GREY, linewidth=1.5, linestyle="--",
            label=f"{PRIMARY} (Week 3 CV, repeat 1)")
    ax.axhline(y.mean(), color=GREY, linestyle=":", linewidth=1, label="Failure prevalence")
    ax.axvline(0.8, color="#bbbbbb", linestyle="--", linewidth=1)
    ax.axhline(0.5, color="#bbbbbb", linestyle="--", linewidth=1)
    ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1.01), ylim=(0, 1.03))
    ax.set_title("(a) Precision-recall, dots = frozen cutoffs", fontsize=9, color=INK, loc="left")
    ax.legend(loc="lower left", fontsize=7.5, frameon=False)
    style(ax)
    ax = axes[1]
    matrix = confusion_matrix(y, alert, labels=[0, 1])
    ax.imshow(matrix, cmap="Blues", norm=plt.matplotlib.colors.LogNorm(vmin=1, vmax=matrix.max()))
    for (i, j), value in np.ndenumerate(matrix):
        ax.text(j, i, f"{value:,}", ha="center", va="center", fontsize=11,
                color="white" if value > 300 else INK)
    ax.set_xticks([0, 1], ["No alert", "Alert"])
    ax.set_yticks([0, 1], ["No failure", "Failure"])
    ax.set_title(f"(b) {PRIMARY}, holdout confusion matrix", fontsize=9, color=INK, loc="left")
    ax.tick_params(labelsize=8, colors=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def figure_breakdown(by_mode, by_type, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1.4, 1]})
    for ax, table, title in ((axes[0], by_mode, "(a) Recall by failure mode"),
                             (axes[1], by_type, "(b) Recall by product type")):
        table = table.loc[table["failures"] > 0].iloc[::-1]
        pos = np.arange(len(table))
        ax.errorbar(table["recall"], pos,
                    xerr=[table["recall"] - table["recall_low"],
                          table["recall_high"] - table["recall"]],
                    fmt="o", color=BLUE, ecolor="#9cc3ee", elinewidth=3, capsize=0, markersize=7)
        for p, (_, row) in zip(pos, table.iterrows()):
            ax.text(1.04, p, f"{row['detected']}/{row['failures']}", va="center", fontsize=8,
                    color=INK)
        ax.set_yticks(pos, table["group"])
        ax.axvline(0.8, color="#bbbbbb", linestyle="--", linewidth=1)
        ax.set(xlim=(0, 1.15), xlabel="Recall (95% Wilson / exact interval)")
        ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def figure_explanation(importance, shap_groups, path):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), gridspec_kw={"width_ratios": [1, 1.35]})
    ax = axes[0]
    table = importance.sort_values("mean_drop")
    pos = np.arange(len(table))
    colors = [BLUE if kind == "single input" else ORANGE for kind in table["kind"]]
    ax.barh(pos, table["mean_drop"], xerr=table["sd_drop"], color=colors, height=0.6,
            error_kw={"ecolor": INK, "elinewidth": 1})
    ax.set_yticks(pos, table["input"])
    ax.set_xlabel("Drop in AP when shuffled (mean ± sd, 30 repeats)", fontsize=8.5)
    ax.set_title("(a) Permutation importance (blue: one input, orange: pair)",
                 fontsize=9, color=INK, loc="left")
    style(ax)
    ax = axes[1]
    shap_groups = shap_groups.loc[shap_groups["rows"] > 0]  # an empty group has no mean
    counts = shap_groups.pop("rows")
    values = shap_groups.to_numpy()
    assert np.isfinite(values).all(), "non-finite Shapley mean in the heatmap"
    limit = np.abs(values).max()
    image = ax.imshow(values, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
    for (i, j), value in np.ndenumerate(values):
        ax.text(j, i, f"{value:+.2f}", ha="center", va="center", fontsize=7.5,
                color="white" if abs(value) > 0.55 * limit else INK)
    ax.set_xticks(range(values.shape[1]), shap_groups.columns, rotation=30, ha="right")
    ax.set_yticks(range(values.shape[0]),
                  [f"{name} (n={n})" for name, n in zip(shap_groups.index, counts)])
    ax.tick_params(labelsize=8, colors=INK)
    ax.set_title("(b) Mean Shapley contribution to P(failure)",
                 fontsize=9, color=INK, loc="left")
    fig.colorbar(image, ax=ax, fraction=0.04, pad=0.02).ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def figure_reliability(table, brier, path):
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.plot([0, 1], [0, 1], color="#bbbbbb", linestyle="--", linewidth=1)
    ax.errorbar(table["mean_predicted"], table["observed_rate"],
                yerr=[table["observed_rate"] - table["observed_low"],
                      table["observed_high"] - table["observed_rate"]],
                fmt="o", color=BLUE, ecolor="#9cc3ee", elinewidth=3, capsize=0, markersize=7)
    for k, (x, rate, n) in enumerate(zip(table["mean_predicted"], table["observed_rate"],
                                         table["rows"])):
        ax.annotate(f"n={int(n)}", (x, rate), textcoords="offset points",
                    xytext=(5, -11 if k % 2 == 0 else 6), fontsize=7, color=INK)
    ax.set(xlim=(-0.02, 1.02), ylim=(-0.02, 1.05), xlabel="Mean predicted failure probability",
           ylabel="Observed failure rate (95% interval)")
    ax.set_title(f"{PRIMARY} on the holdout, Brier {brier:.4f}", fontsize=9, color=INK,
                 loc="left")
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------- main

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true",
                        help="test the code on development rows instead of the holdout")
    args = parser.parse_args(argv)
    started = time.time()
    frozen, models, frozen_sha = load_frozen()
    out = RES_W4_DIR / "dry_run" if args.dry_run else RES_W4_DIR
    fig_dir = out if args.dry_run else FIG_W4_DIR
    out.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    X, y, modes, X_dev = evaluation_rows(frozen, args.dry_run)
    y_np = y.to_numpy()
    background = X_dev.sample(N_BACKGROUND, random_state=SEED)
    dev_check = {name: model.predict_proba(background)[:, 1] for name, model in models.items()}

    # 1. Single scoring pass with the frozen cutoffs.
    score = {name: models[name].predict_proba(X)[:, 1] for name in (PRIMARY, REFERENCE)}
    cutoff = {name: frozen["models"][name]["cutoff"] for name in (PRIMARY, REFERENCE)}
    alert = {name: score[name] >= cutoff[name] for name in score}
    metrics = pd.DataFrame([{"model": name, **operating_metrics(y_np, score[name], cutoff[name])}
                            for name in (PRIMARY, REFERENCE)])

    # 2. Stratified bootstrap (paired: same resampled rows for both models).
    ap_boot = stratified_bootstrap(y_np, score, average_precision_score, N_BOOT)
    f2_boot = stratified_bootstrap(y_np, {name: alert[name].astype(int) for name in alert},
                                   lambda t, p: fbeta_score(t, p, beta=2, zero_division=0),
                                   N_BOOT)
    for name in (PRIMARY, REFERENCE):
        row = metrics["model"].eq(name)
        metrics.loc[row, ["AP_boot_low", "AP_boot_high"]] = percentile_interval(ap_boot[name])
        metrics.loc[row, ["F2_boot_low", "F2_boot_high"]] = percentile_interval(f2_boot[name])
    delta = ap_boot[PRIMARY] - ap_boot[REFERENCE]
    metrics.to_csv(out / "holdout_metrics.csv", index=False)
    pd.DataFrame({"row_index": X.index, "y": y_np, "Type": X["Type"].to_numpy(),
                  **{mode: modes[mode].to_numpy() for mode in modes},
                  "score_vote": score[PRIMARY], "alert_vote": alert[PRIMARY],
                  "score_B3": score[REFERENCE], "alert_B3": alert[REFERENCE]}).to_csv(
        out / "holdout_predictions.csv", index=False)

    # 3. Comparison with the development estimates (Week 3 CV and the freeze OOF).
    week3 = pd.read_csv(RES_W3_DIR / "fold_metrics.csv")
    vote_cv = week3.loc[week3["model"].eq(PRIMARY)]
    first_repeat = pd.read_csv(RES_W3_DIR / "oof_predictions.csv.gz")
    first_repeat = first_repeat.loc[first_repeat["model"].eq(PRIMARY) & first_repeat["repeat"].eq(1)]
    cv_curve = precision_recall_curve(first_repeat["y"], first_repeat["score"])[:2]
    vote = metrics.set_index("model").loc[PRIMARY]
    comparison = pd.DataFrame([
        {"estimate": "Week 3 repeated CV (15 outer folds, mean)", "AP": vote_cv["PR-AUC"].mean(),
         "AP_low": vote_cv["PR-AUC"].min(), "AP_high": vote_cv["PR-AUC"].max(),
         "recall": vote_cv["Recall"].mean(), "precision": vote_cv["Precision"].mean(),
         "note": f"AP_low/high = min/max over folds; {int(vote_cv['outer_target_met'].sum())}"
                 f"/{len(vote_cv)} folds met both targets"},
        {"estimate": "Freeze: 3-fold OOF on development rows",
         "AP": frozen["models"][PRIMARY]["oof_AP"], "AP_low": np.nan, "AP_high": np.nan,
         "recall": frozen["models"][PRIMARY]["oof_recall_at_cutoff"],
         "precision": frozen["models"][PRIMARY]["oof_precision_at_cutoff"],
         "note": "cutoff chosen on these predictions"},
        {"estimate": "Holdout (2,000 rows, scored once)", "AP": vote["PR-AUC"],
         "AP_low": vote["AP_boot_low"], "AP_high": vote["AP_boot_high"],
         "recall": vote["recall"], "precision": vote["precision"],
         "note": "AP interval = stratified bootstrap percentile (approximate)"},
        {"estimate": f"Holdout difference {PRIMARY} - {REFERENCE}",
         "AP": vote["PR-AUC"] - metrics.set_index("model").loc[REFERENCE, "PR-AUC"],
         "AP_low": percentile_interval(delta)[0], "AP_high": percentile_interval(delta)[1],
         "recall": np.nan, "precision": np.nan,
         "note": "observed difference; interval = paired stratified bootstrap percentile"},
    ])
    comparison.to_csv(out / "holdout_vs_development.csv", index=False)

    # 4. Error breakdown: failure modes, product types, label noise.
    by_mode = group_table(failure_groups(y, modes), y_np, alert[PRIMARY])
    by_type = group_table({t: X["Type"].eq(t) for t in ("L", "M", "H")}, y_np, alert[PRIMARY])
    by_mode.to_csv(out / "holdout_by_failure_mode.csv", index=False)
    by_type.to_csv(out / "holdout_by_type.csv", index=False)
    label_noise = {"RNF flag without failure": int((modes["RNF"].eq(1) & y.eq(0)).sum()),
                   "alerts on those rows": int((alert[PRIMARY] & modes["RNF"].eq(1).to_numpy()
                                                & (y_np == 0)).sum())}

    # 5. Calibration of the vote's probabilities.
    reliability_table = reliability(y_np, score[PRIMARY])
    reliability_table.to_csv(out / "holdout_reliability.csv", index=False)
    prevalence = frozen["development"]["failures"] / frozen["development"]["rows"]
    brier = brier_score_loss(y_np, score[PRIMARY])
    brier_reference = brier_score_loss(y_np, np.full(len(y_np), prevalence))
    calibration = {"Brier": brier, "Brier_constant_prevalence": brier_reference,
                   "Brier_skill_score": 1 - brier / brier_reference,
                   "expected_failures": float(score[PRIMARY].sum()),
                   "observed_failures": int(y_np.sum())}

    # 6. Sensor-noise check with the Week 3 noise levels (frozen model and cutoff).
    noisy_score = models[PRIMARY].predict_proba(perturb(X, NOISE_DRAW))[:, 1]
    noisy_alert = noisy_score >= cutoff[PRIMARY]
    noise = {"noise_sd": NOISE_SD, "AP": average_precision_score(y_np, noisy_score),
             "recall": float((noisy_alert & (y_np == 1)).sum() / y_np.sum()),
             "precision": float((noisy_alert & (y_np == 1)).sum() / max(noisy_alert.sum(), 1)),
             "alerts": int(noisy_alert.sum())}

    # 7. Permutation importance on the six raw inputs, then correlated pairs together.
    def ap_scorer(model, data, target):
        return average_precision_score(target, model.predict_proba(data)[:, 1])

    sk = permutation_importance(models[PRIMARY], X, y, scoring="average_precision",
                                n_repeats=N_REPEATS, random_state=SEED)
    singles = pd.DataFrame({"input": [SHORT[c] for c in X.columns], "columns": list(X.columns),
                            "n_columns": 1, "mean_drop": sk.importances_mean,
                            "sd_drop": sk.importances_std, "kind": "single input"})
    pairs = grouped_permutation_importance(models[PRIMARY], X, y, PAIRS, ap_scorer,
                                           n_repeats=N_REPEATS, seed=SEED)
    pairs["kind"] = "correlated pair"
    importance = pd.concat([singles, pairs.drop(columns="baseline")], ignore_index=True)
    importance["rank_singles"] = singles["mean_drop"].rank(ascending=False).reindex(
        importance.index).astype("Int64")
    paired_view = pd.concat([singles.loc[~singles["columns"].isin(sum(PAIRS.values(), []))],
                             pairs.drop(columns="baseline")])
    rank_pairs = paired_view.set_index("input")["mean_drop"].rank(ascending=False).astype(int)
    importance["rank_with_pairs"] = importance["input"].map(rank_pairs).astype("Int64")
    importance.to_csv(out / "permutation_importance.csv", index=False)

    # 8. Exact interventional Shapley values of the vote's failure probability.
    def predict(frame):
        return models[PRIMARY].predict_proba(frame)[:, 1]

    phi, base = exact_shapley(predict, X, background)
    phi.columns = [SHORT[c] for c in phi.columns]
    phi_out = phi.assign(row_index=X.index, y=y_np, score=score[PRIMARY], alert=alert[PRIMARY],
                         base_value=base)
    phi_out.to_csv(out / "shapley_values.csv.gz", index=False,
                   compression={"method": "gzip", "mtime": 0})
    groups = failure_groups(y, modes)
    detected = {f"Detected {k.split(' ')[0]}": v & alert[PRIMARY]
                for k, v in groups.items() if k.split(" ")[0] in ("HDF", "PWF", "OSF")}
    row_groups = {**detected,
                  "Missed failures": y.eq(1) & ~alert[PRIMARY],
                  "False alarms": y.eq(0) & alert[PRIMARY],
                  "Normal, no alert": y.eq(0) & ~alert[PRIMARY]}
    shap_groups = pd.DataFrame({g: phi.loc[np.asarray(m)].mean() for g, m in row_groups.items()}).T
    shap_groups["rows"] = [int(np.asarray(m).sum()) for m in row_groups.values()]
    shap_summary = pd.DataFrame({"mean_abs_all_rows": phi.abs().mean(),
                                 "mean_abs_failures": phi.loc[y_np == 1].abs().mean()})
    shap_groups.to_csv(out / "shapley_by_group.csv")
    shap_summary.to_csv(out / "shapley_mean_abs.csv")

    # 9. The frozen models were not modified by any step above.
    for name, model in models.items():
        np.testing.assert_array_equal(model.predict_proba(background)[:, 1], dev_check[name])
    assert sha256_file(MODEL_FILE) == frozen["model_sha256"]

    # 10. Figures and summary.
    figure_performance(y_np, score[PRIMARY], alert[PRIMARY], score[REFERENCE], alert[REFERENCE],
                       cv_curve, fig_dir / "fig9_holdout_performance.png")
    figure_breakdown(by_mode.loc[~by_mode["group"].eq("Any deterministic mode")], by_type,
                     fig_dir / "fig10_holdout_breakdown.png")
    figure_explanation(importance, shap_groups,
                       fig_dir / "fig11_explanation.png")
    figure_reliability(reliability_table, brier, fig_dir / "fig12_reliability.png")
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    previous = out / "holdout_summary.json"
    first = json.loads(previous.read_text()).get("first_scored_at_utc") if previous.exists() else None
    summary = {
        "first_scored_at_utc": first or now,  # kept across re-runs, which reproduce the numbers
        "last_run_at_utc": now,
        "evaluated_rows": "development rows (dry run, in-sample)" if args.dry_run
        else "holdout (2,000 rows)",
        "frozen_record_sha256": frozen_sha, "frozen_at_utc": frozen["frozen_at_utc"],
        "script_sha256": sha256_file(Path(__file__)),
        "rows": len(y_np), "failures": int(y_np.sum()),
        "metrics": metrics.set_index("model").to_dict(orient="index"),
        "AP_difference_vs_reference": {"observed": float(vote["PR-AUC"] - metrics.set_index(
            "model").loc[REFERENCE, "PR-AUC"]), "boot_low": percentile_interval(delta)[0],
            "boot_high": percentile_interval(delta)[1]},
        "calibration": calibration, "sensor_noise": noise, "label_noise": label_noise,
        "shapley_base_value": base, "bootstrap_resamples": N_BOOT,
        "runtime_s": round(time.time() - started, 1),
    }
    (out / "holdout_summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
    print(metrics.set_index("model")[["PR-AUC", "AP_boot_low", "AP_boot_high", "recall",
                                      "recall_low", "recall_high", "precision", "precision_low",
                                      "precision_high", "alerts"]].round(3).T)
    print(f"Written to {out.relative_to(ROOT)} in {summary['runtime_s']} s")
    return summary


if __name__ == "__main__":
    main()
