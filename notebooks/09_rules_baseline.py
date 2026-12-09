"""Week 4, comparison: the published generating rules of AI4I 2020 on the holdout.

Run from the project root, after script 07: python notebooks/09_rules_baseline.py

Owner: Léonard CHAUMONT (Module 4 - results and error analysis)

The UCI documentation of the dataset describes how three failure modes are
generated from the inputs. This script applies those three rules, with no
learning, to the 2,000 holdout rows and compares them with the frozen soft vote
(predictions read from results/week4/holdout_predictions.csv). It was written
after the holdout run: it fits nothing and does not change the frozen model.

  HDF: process - air temperature < 8.6 K and rotational speed < 1,380 rpm
  PWF: power = torque x speed x 2*pi/60 < 3,500 W or > 9,000 W
  OSF: tool wear x torque > 11,000 / 12,000 / 13,000 min.Nm for L / M / H

Tool-wear failures (TWF) occur at a random wear between 200 and 240 min and
random failures (RNF) have no rule, so neither can be written as a rule.
Output: results/week4/rules_baseline.csv
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.config import RES_W4_DIR
from src.data import get_X_y, load_raw, split


def rule_alerts(X: pd.DataFrame) -> pd.Series:
    """Alert when any of the three documented generating rules fires."""
    d_temp = X["Process temperature [K]"] - X["Air temperature [K]"]
    speed, torque = X["Rotational speed [rpm]"], X["Torque [Nm]"]
    power = torque * speed * 2 * np.pi / 60
    strain_limit = X["Type"].map({"L": 11_000, "M": 12_000, "H": 13_000})
    hdf = (d_temp < 8.6) & (speed < 1380)
    pwf = (power < 3500) | (power > 9000)
    osf = X["Tool wear [min]"] * torque > strain_limit
    return (hdf | pwf | osf).astype(int)


def counts(name, y, alert):
    tp = int(((alert == 1) & (y == 1)).sum())
    fp = int(((alert == 1) & (y == 0)).sum())
    return {"model": name, "detected": tp, "failures": int(y.sum()),
            "false_alarms": fp, "alerts": tp + fp,
            "recall": round(tp / y.sum(), 3)}


def main():
    data = split(*get_X_y(load_raw()))
    X, y = data["X_test"], data["y_test"]
    rules = rule_alerts(X)

    pred = pd.read_csv(RES_W4_DIR / "holdout_predictions.csv")
    assert len(pred) == len(X) == 2000
    vote_col = [c for c in pred.columns if "vote" in c.lower() and "alert" in c.lower()]
    assert len(vote_col) == 1, f"cannot find the vote alert column in {list(pred.columns)}"
    idx_col = pred.columns[0]
    vote = pred.set_index(idx_col).loc[X.index, vote_col[0]].astype(int)

    rows = [counts("Generating rules (no learning)", y, rules),
            counts("Soft vote (frozen)", y, vote)]
    both = int(((rules == 1) & (vote == 1) & (y == 1)).sum())
    out = pd.DataFrame(rows)
    out["detected_by_both"] = both
    out.to_csv(RES_W4_DIR / "rules_baseline.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
