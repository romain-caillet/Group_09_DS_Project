"""Write the numeric LaTeX tables of the report from the result files.

Owner: Léonard CHAUMONT (Module 4 - results and interpretation)

Run from the project root: python report/latex/make_tables.py
Every number in report/latex/tables/*.tex comes from results/; nothing is typed by hand.
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
OUT = Path(__file__).resolve().parent / "tables"
OUT.mkdir(exist_ok=True)


def f3(x):
    return f"{x:.3f}"


def ci(low, high, digits=3):
    return f"[{low:.{digits}f}, {high:.{digits}f}]"


def write(name, body):
    (OUT / f"{name}.tex").write_text(body.strip() + "\n", encoding="utf-8")


def pm(text):
    """Re-format 'mean ± sd' strings with three decimals."""
    mean, sd = (float(part) for part in text.split(" ± "))
    return f"{mean:.3f} $\\pm$ {sd:.3f}"


# ---------------------------------------------------------------- Table: descriptive statistics
desc = pd.read_csv(RES / "week2" / "eda_describe.csv", index_col=0)
mw = pd.read_csv(RES / "week2" / "eda_mannwhitney.csv", index_col=0)
rows = []
for var in desc.index:
    d, m = desc.loc[var], mw.loc[var]
    rows.append(f"{var.replace('[', '[').replace('%', r'\%')} & {d['mean']:.1f} & {d['std']:.1f} & "
                f"{d['min']:.1f} & {d['max']:.1f} & {d['skew']:.2f} & "
                f"{m['median_ok']:.1f} / {m['median_fail']:.1f} & {m['rank_biserial']:+.2f} \\\\")
write("descriptive", r"""
\begin{tabular}{lrrrrrcr}
\toprule
Variable & Mean & Std & Min & Max & Skew & Median OK / failure & Effect $r$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}""")

# ---------------------------------------------------------------- Table: baselines
base = pd.read_csv(RES / "week2" / "baseline_cv_formatted.csv")
names = {"B0 Majority class": "B0 majority class", "B1 LR balanced, raw features": "B1 LR, raw inputs",
         "B2 LR balanced, + physics features": "B2 LR + physics features",
         "B3 LR calibrated (C + threshold)": "B3 LR, tuned $C$ and threshold"}
rows = [" & ".join([names[r["model"]]] + [pm(r[c]) for c in
                   ["PR-AUC", "ROC-AUC", "Recall", "Precision", "F1", "F2", "Accuracy"]]) + r" \\"
        for _, r in base.iterrows()]
write("baselines", r"""
\begin{tabular}{lccccccc}
\toprule
Model & PR-AUC & ROC-AUC & Recall & Precision & F1 & F2 & Accuracy \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}""")

# ---------------------------------------------------------------- Table: AutoML v0.1
comp = pd.read_csv(RES / "week2" / "comparison_formatted.csv").set_index("model")
tests = pd.read_csv(RES / "week2" / "automl_vs_baseline_tests.csv").set_index("model")
rows = [" & ".join(["B3 baseline"] + [pm(comp.loc["B3 LR calibrated (C + threshold)", c]) for c in
                   ["PR-AUC", "ROC-AUC", "Recall", "Precision", "F1"]] + ["--"]) + r" \\"]
for fam, label in [("Logistic regression", "Logistic regression"), ("Decision tree", "Decision tree"),
                   ("k-NN", "$k$-NN"), ("SVM (RBF)", "SVM (RBF)"), ("Gaussian NB", "Gaussian NB")]:
    t = tests.loc[fam]
    p = f"{t['p_corrected']:.3f}" if t["p_corrected"] >= 0.001 else "< 0.001"
    rows.append(" & ".join([label] + [pm(comp.loc[fam, c]) for c in
                ["PR-AUC", "ROC-AUC", "Recall", "Precision", "F1"]]
                + [f"{t['diff_vs_B3']:+.3f} ($p$ {('= ' + p) if not p.startswith('<') else p})"])
                + r" \\")
write("automl_v01", r"""
\begin{tabular}{lcccccc}
\toprule
Model & PR-AUC & ROC-AUC & Recall & Precision & F1 & $\Delta$PR-AUC vs B3 \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}""")

# ---------------------------------------------------------------- Table: ablation
abl = pd.read_csv(RES / "week2" / "ablation_features.csv")
rows = []
for model, label in [("Decision tree (raw features)", "Raw measurements"),
                     ("Decision tree (physics features)", "Raw + physics features")]:
    sub = abl.loc[abl["model"].eq(model)].set_index("metric")
    rows.append(label + " & " + " & ".join(
        f"{sub.loc[m, 'mean']:.3f} $\\pm$ {sub.loc[m, 'std']:.3f}"
        for m in ["PR-AUC", "Recall", "Precision", "F1"]) + r" \\")
write("ablation", r"""
\begin{tabular}{lcccc}
\toprule
Feature set & PR-AUC & Recall & Precision & F1 \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}""")

# ---------------------------------------------------------------- Table: Week 3 comparison
s = pd.read_csv(RES / "week3" / "summary.csv", index_col=0)
label = {"B3 logistic": "B3 logistic baseline", "v0.1 tree": "v0.1 decision tree",
         "Random Forest": "Random Forest", "HistGradientBoosting": "Histogram gradient boosting",
         "Soft vote": r"\textbf{Soft vote (RF + HGB)}", "CatBoost": "CatBoost (ordered boosting)",
         "RF + SMOTENC": "RF + SMOTENC", "RF + wear window": "RF + wear window"}
rows = []
for model, r in s.iterrows():
    rows.append(f"{label[model]} & {r['mean_AP']:.3f} $\\pm$ {r['sd_AP']:.3f} & {r['train_AP']:.3f} & "
                f"{r['train_AP'] - r['mean_AP']:.3f} & {r['precision']:.3f} & {r['recall']:.3f} & "
                f"{int(r['qualifying_outer'])}/15 \\\\")
write("week3", r"""
\begin{tabular}{lcccccc}
\toprule
Model & AP $\pm$ SD & Train AP & Gap & Precision & Recall & Both targets \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}""")

rows = []
for model in ["v0.1 tree", "Random Forest", "RF + wear window", "RF + SMOTENC", "HistGradientBoosting",
              "Soft vote"]:
    r = s.loc[model]
    rows.append(f"{label[model].replace(chr(92) + 'textbf{', '').replace('}', '') if model == 'Soft vote' else label[model]}"
                f" & {int(r['wear_detected_repeat1'])}/{int(r['wear_total_repeat1'])} & "
                f"{int(r['false_alarms_repeat1'])} & {r['noise_AP']:.3f} & {r['noise_recall']:.3f} \\\\")
write("week3_wear_noise", r"""
\begin{tabular}{lcccc}
\toprule
 & \multicolumn{2}{c}{Repeat 1 (each row once)} & \multicolumn{2}{c}{With sensor noise (15 folds)} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
Model & Wear-only caught & False alarms & AP & Recall \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}""")

# ---------------------------------------------------------------- Table: frozen model
fr = json.loads((RES / "week4" / "frozen_model.json").read_text())
v, b = fr["models"]["Soft vote"], fr["models"]["B3 logistic"]
rf, hgb = v["settings"]["Random Forest"], v["settings"]["HistGradientBoosting"]
write("frozen", r"""
\begin{tabular}{>{\raggedright\arraybackslash}p{3.6cm}>{\raggedright\arraybackslash}p{5.6cm}>{\raggedright\arraybackslash}p{4.6cm}}
\toprule
 & Soft vote (final model) & B3 logistic (reference) \\
\midrule
Components and settings & RF: """ + f"{rf['n_estimators']} trees, max depth {rf['clf__max_depth']}, min.\\ leaf {rf['min_samples_leaf']}, "
f"no class weight" + r"\newline HGB: " + f"{hgb['max_iter']} iterations, {hgb['clf__max_leaf_nodes']} leaves, L2 = {hgb['clf__l2_regularization']:g}"
+ r"\newline equal-weight average of the two probabilities" + " & " +
f"Logistic regression, balanced class weights, $C = {b['settings']['clf__C']:g}$" + r""" \\
Inputs & \multicolumn{2}{p{10.6cm}}{Type + 5 raw sensors $\rightarrow$ temperature difference, power, strain (process temperature dropped)} \\
Cutoff (frozen) & """ + f"{v['cutoff']:.4f} & {b['cutoff']:.4f}" + r""" \\
OOF AP (development) & """ + f"{v['oof_AP']:.3f} & {b['oof_AP']:.3f}" + r""" \\
OOF recall / precision at cutoff & """ + f"{v['oof_recall_at_cutoff']:.3f} / {v['oof_precision_at_cutoff']:.3f} ({v['oof_alerts']:,} alerts)"
+ f" & {b['oof_recall_at_cutoff']:.3f} / {b['oof_precision_at_cutoff']:.3f} ({b['oof_alerts']:,} alerts)" + r""" \\
Training AP (refit, 8{,}000 rows) & """ + f"{v['training_AP']:.3f} & {b['training_AP']:.3f}" + r""" \\
\bottomrule
\end{tabular}""")

# ---------------------------------------------------------------- Table: holdout metrics
m = pd.read_csv(RES / "week4" / "holdout_metrics.csv").set_index("model")


def kn(row, name):
    return f"{int(row[name + '_k'])}/{int(row[name + '_n'])}"


lines = []
for metric, fmt in [
    ("AP (PR-AUC)", lambda r: f"{f3(r['PR-AUC'])} {ci(r['AP_boot_low'], r['AP_boot_high'])}"),
    ("ROC-AUC", lambda r: f3(r["ROC-AUC"])),
    ("Recall", lambda r: f"{f3(r['recall'])} ({kn(r, 'recall')}) {ci(r['recall_low'], r['recall_high'])}"),
    ("Precision", lambda r: f"{f3(r['precision'])} ({kn(r, 'precision')}) {ci(r['precision_low'], r['precision_high'])}"),
    ("False-alarm rate", lambda r: f"{r['false_alarm_rate']:.4f} ({kn(r, 'false_alarm_rate')}) "
                                   f"{ci(r['false_alarm_rate_low'], r['false_alarm_rate_high'], 4)}"),
    ("F2", lambda r: f"{f3(r['F2'])} {ci(r['F2_boot_low'], r['F2_boot_high'])}"),
    ("F1 / balanced accuracy", lambda r: f"{f3(r['F1'])} / {f3(r['Bal. acc.'])}"),
    ("Accuracy (reference only)", lambda r: f3(r["Accuracy"])),
    ("Alerts per 1{,}000 operations", lambda r: f"{r['alerts_per_1000']:.1f}"),
    ("Brier score", lambda r: f"{r['Brier']:.4f}"),
]:
    lines.append(f"{metric} & {fmt(m.loc['Soft vote'])} & {fmt(m.loc['B3 logistic'])} \\\\")
write("holdout_metrics", r"""
\begin{tabular}{lll}
\toprule
Metric on the 2{,}000 holdout rows (68 failures) & Soft vote (final) & B3 logistic (reference) \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}""")

# ---------------------------------------------------------------- Table: holdout vs development
hv = pd.read_csv(RES / "week4" / "holdout_vs_development.csv")
labels = ["Week 3 repeated CV (15 outer folds)", "Freeze: 3-fold OOF, development rows",
          "Holdout, scored once", "Holdout difference soft vote $-$ B3"]
notes = ["mean; [min, max] over folds", "the cutoff was chosen here", "stratified bootstrap",
         "paired stratified bootstrap"]
rows = []
for lab, note, (_, r) in zip(labels, notes, hv.iterrows()):
    interval = ci(r["AP_low"], r["AP_high"]) if pd.notna(r["AP_low"]) else "--"
    rec = f3(r["recall"]) if pd.notna(r["recall"]) else "--"
    prec = f3(r["precision"]) if pd.notna(r["precision"]) else "--"
    sign = "+" if lab.startswith("Holdout difference") else ""
    rows.append(f"{lab} & {sign}{f3(r['AP'])} & {interval} & {rec} & {prec} & {note} \\\\")
write("holdout_vs_dev", r"""
\begin{tabular}{lccccl}
\toprule
Estimate (soft vote) & AP & Interval & Recall & Precision & Interval type \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}""")

# ---------------------------------------------------------------- Table: breakdown
mode = pd.read_csv(RES / "week4" / "holdout_by_failure_mode.csv")
typ = pd.read_csv(RES / "week4" / "holdout_by_type.csv")
rows = []
for _, r in mode.iterrows():
    if r["failures"] == 0:
        rows.append(f"{r['group']} & 0 & -- & -- \\\\")
        continue
    rows.append(f"{r['group']} & {int(r['failures'])} & {int(r['detected'])}/{int(r['failures'])} = "
                f"{f3(r['recall'])} & {ci(r['recall_low'], r['recall_high'])} \\\\")
rows.append(r"\midrule")
for _, r in typ.iterrows():
    normal = int(r["rows"] - r["failures"])
    rows.append(f"Type {r['group']} ({int(r['rows']):,} rows) & {int(r['failures'])} & "
                f"{int(r['detected'])}/{int(r['failures'])} = {f3(r['recall'])} & "
                f"{ci(r['recall_low'], r['recall_high'])}; false alarms {int(r['false_alarms'])}/{normal:,} "
                f"(upper bound {r['false_alarm_high']:.4f}) \\\\")
write("holdout_breakdown", r"""
\begin{tabular}{lcll}
\toprule
Group & Failures & Detected (recall) & 95\% interval \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}""")

# ---------------------------------------------------------------- Table: importance
imp = pd.read_csv(RES / "week4" / "permutation_importance.csv").set_index("input")
shap = pd.read_csv(RES / "week4" / "shapley_mean_abs.csv", index_col=0)
order = ["Torque", "Air temp.", "Speed", "Tool wear", "Process temp.", "Type"]
pair_of = {"Torque": "Speed + torque", "Speed": "Speed + torque", "Air temp.": "Air + process temp.",
           "Process temp.": "Air + process temp."}
rows = []
for name in order:
    r = imp.loc[name]
    pair = pair_of.get(name)
    pair_txt = (f"{pair}: {imp.loc[pair, 'mean_drop']:.3f} $\\pm$ {imp.loc[pair, 'sd_drop']:.3f}"
                if pair else "--")
    rows.append(f"{name} & {r['mean_drop']:.3f} $\\pm$ {r['sd_drop']:.3f} & {int(r['rank_singles'])} & "
                f"{pair_txt} & {shap.loc[name, 'mean_abs_failures']:.3f} & "
                f"{shap.loc[name, 'mean_abs_all_rows']:.3f} \\\\")
write("importance", r"""
\begin{tabular}{lcclcc}
\toprule
 & \multicolumn{2}{c}{Permutation, one input} & Permutation, correlated pair & \multicolumn{2}{c}{Mean $|$Shapley$|$} \\
\cmidrule(lr){2-3}\cmidrule(lr){5-6}
Input & AP drop & Rank & AP drop & Failures & All rows \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}""")
print("tables written to", OUT.relative_to(ROOT))
