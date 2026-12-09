"""Generate the Week 3 summary and figures from cross-validation results.

Owner: Léonard CHAUMONT (Module 4 - results and interpretation)
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import precision_recall_curve

from src.config import FIG_W3_DIR, RES_W3_DIR

RESULTS = RES_W3_DIR
FIGURES = FIG_W3_DIR

ORDER = [
    "B3 logistic", "v0.1 tree", "Random Forest", "HistGradientBoosting",
    "Soft vote", "CatBoost", "RF + SMOTENC", "RF + wear window",
]


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    metrics = pd.read_csv(RESULTS / "fold_metrics.csv")
    oof = pd.read_csv(RESULTS / "oof_predictions.csv.gz")
    first = metrics.loc[metrics["repeat"].eq(1)].groupby("model")
    grouped = metrics.groupby("model")
    summary = grouped.agg(
        mean_AP=("PR-AUC", "mean"), sd_AP=("PR-AUC", "std"),
        precision=("Precision", "mean"), recall=("Recall", "mean"),
        f2=("F2", "mean"), train_AP=("training_AP", "mean"),
        qualifying_inner=("inner_target_met", "sum"),
        qualifying_outer=("outer_target_met", "sum"),
        wear_detected_mean_per_repeat=("wear_only_detected", lambda values: values.sum() / 3),
        false_alarms_mean_per_repeat=("false_alarms", lambda values: values.sum() / 3),
        noise_AP=("noise_AP", "mean"), noise_recall=("noise_recall", "mean"),
        noise_precision=("noise_precision", "mean"),
    ).reindex(ORDER)
    summary["wear_detected_repeat1"] = first["wear_only_detected"].sum()
    summary["wear_total_repeat1"] = first["wear_only_count"].sum()
    summary["false_alarms_repeat1"] = first["false_alarms"].sum()
    summary.to_csv(RESULTS / "summary.csv", float_format="%.6f")

    fig, ax = plt.subplots(figsize=(8, 4))
    first_oof = oof.loc[oof["repeat"].eq(1)]
    for name in ["B3 logistic", "v0.1 tree", "Random Forest", "HistGradientBoosting",
                 "Soft vote", "CatBoost"]:
        model = first_oof.loc[first_oof["model"].eq(name)]
        precision, recall, _ = precision_recall_curve(model["y"], model["score"])
        ax.step(recall, precision, where="post", label=name, linewidth=1.5)
    ax.axhline(first_oof["y"].mean(), color="0.5", linestyle=":", label="Failure prevalence")
    ax.axvline(0.8, color="0.6", linestyle="--", linewidth=1)
    ax.axhline(0.5, color="0.6", linestyle="--", linewidth=1)
    ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.03))
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(alpha=0.15)
    fig.savefig(FIGURES / "precision_recall.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
