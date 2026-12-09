"""Model-agnostic explanations in the six raw physical inputs (Week 4).

Owner: Romain CAILLET (Module 1 - data, features and their physical reading)

Both methods explain a fitted, frozen model; nothing here is fitted on the
rows being explained, so they cannot leak information into the model.

* grouped_permutation_importance: drop in a score when one input, or a group
  of correlated inputs, is shuffled. Shuffling a group with ONE shared row
  permutation keeps the joint distribution inside the group (for example
  speed and torque, Spearman -0.92), so the model is not scored on physically
  impossible combinations such as high speed with high torque.
* exact_shapley: interventional Shapley values computed exactly by
  enumerating the 2^6 = 64 coalitions of the six raw inputs, against a
  background sample. With six inputs no sampling approximation is needed,
  and the values work for any model, including a soft vote of pipelines
  (TreeExplainer cannot be applied to such a VotingClassifier directly).
"""
from itertools import combinations
from math import factorial

import numpy as np
import pandas as pd

from .config import SEED


def grouped_permutation_importance(model, X, y, groups, scorer, n_repeats=30,
                                   seed=SEED):
    """Mean and sd of the score drop when each group of columns is shuffled.

    groups: {label: [column, ...]}. Columns of a group share one permutation.
    scorer: function(model, X, y) -> score (higher is better).
    Returns a DataFrame with one row per group.
    """
    rng = np.random.default_rng(seed)
    baseline = scorer(model, X, y)
    rows = []
    for label, columns in groups.items():
        drops = np.empty(n_repeats)
        for r in range(n_repeats):
            order = rng.permutation(len(X))
            shuffled = X.copy()
            for column in columns:
                shuffled[column] = X[column].to_numpy()[order]
            drops[r] = baseline - scorer(model, shuffled, y)
        rows.append({"input": label, "columns": " + ".join(columns),
                     "n_columns": len(columns), "mean_drop": drops.mean(),
                     "sd_drop": drops.std(ddof=1), "baseline": baseline})
    return pd.DataFrame(rows)


def _coalition_frame(x_rows, background, members):
    """Rows where `members` come from x_rows and the others from background.

    Output has len(x_rows) * len(background) rows: for each explained row,
    every background row, with the coalition columns overwritten.
    """
    n, m = len(x_rows), len(background)
    frame = background.iloc[np.tile(np.arange(m), n)].reset_index(drop=True)
    for column in members:
        frame[column] = np.repeat(x_rows[column].to_numpy(), m)
    return frame


def exact_shapley(predict, x_rows, background, chunk=200):
    """Exact interventional Shapley values of predict(X) for every column.

    predict: function(DataFrame) -> 1-D array (e.g. failure probability).
    v(S) = mean over background rows b of predict(x_S, b_rest).
    Returns (phi DataFrame indexed like x_rows, base value v(empty set)).
    Efficiency check: phi.sum(axis=1) == predict(x_rows) - base (asserted).
    """
    columns = list(x_rows.columns)
    p = len(columns)
    base = float(np.mean(predict(background)))
    phi = np.zeros((len(x_rows), p))
    weights = {s: factorial(s) * factorial(p - s - 1) / factorial(p) for s in range(p)}
    for start in range(0, len(x_rows), chunk):
        block = x_rows.iloc[start:start + chunk]
        value = {}
        for size in range(p + 1):
            for members in combinations(range(p), size):
                if size == 0:
                    value[members] = np.full(len(block), base)
                    continue
                frame = _coalition_frame(block, background, [columns[i] for i in members])
                value[members] = predict(frame).reshape(len(block), len(background)).mean(axis=1)
        for i in range(p):
            others = [j for j in range(p) if j != i]
            for size in range(p):
                for members in combinations(others, size):
                    with_i = tuple(sorted(members + (i,)))
                    phi[start:start + len(block), i] += weights[size] * (
                        value[with_i] - value[members])
    phi = pd.DataFrame(phi, index=x_rows.index, columns=columns)
    full = predict(x_rows)
    np.testing.assert_allclose(phi.sum(axis=1).to_numpy(), full - base, atol=1e-9)
    return phi, base
