"""Evaluation protocol: metrics, CV schemes, threshold tuning, intervals.

Owner: Léonard CHAUMONT (Module 3 - validation, baseline & evaluation)
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (average_precision_score, roc_auc_score,
                             recall_score, precision_score, f1_score,
                             fbeta_score, balanced_accuracy_score,
                             accuracy_score, make_scorer, confusion_matrix)
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold
from sklearn.model_selection import TunedThresholdClassifierCV

from .config import SEED

F2 = make_scorer(fbeta_score, beta=2)  # recall weighted 2x precision


def outer_cv(n_repeats=1):
    """Outer loop used to *estimate* performance."""
    if n_repeats == 1:
        return StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    return RepeatedStratifiedKFold(n_splits=5, n_repeats=n_repeats,
                                   random_state=SEED)


def inner_cv(k=3):
    """Inner loop used to *tune* (hyper-parameters and threshold)."""
    return StratifiedKFold(n_splits=k, shuffle=True, random_state=SEED + 1)


def with_threshold(estimator, cv=None):
    """Wrap a model so its decision threshold is tuned by inner CV on F2.

    The threshold is learned only from the data the wrapper is fitted on,
    so inside an outer CV loop the held-out fold never influences it.
    """
    return TunedThresholdClassifierCV(estimator, scoring=F2,
                                      cv=cv or inner_cv(5),
                                      random_state=SEED)


def scores(y_true, y_pred, y_score):
    """All metrics reported in the project for one evaluation split."""
    return {
        "PR-AUC": average_precision_score(y_true, y_score),
        "ROC-AUC": roc_auc_score(y_true, y_score),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "F2": fbeta_score(y_true, y_pred, beta=2, zero_division=0),
        "Bal. acc.": balanced_accuracy_score(y_true, y_pred),
        "Accuracy": accuracy_score(y_true, y_pred),
    }


def continuous_score(model, X):
    """Probability of failure if available, decision function otherwise."""
    if hasattr(model, "predict_proba"):
        try:
            return model.predict_proba(X)[:, 1]
        except AttributeError:
            pass
    return model.decision_function(X)


def summarise(fold_scores: list[dict], name: str) -> pd.DataFrame:
    """Mean, std and 95% t-interval of the fold scores.

    Note: folds share training data, so the t-interval is approximate
    (it tends to be too narrow); it is reported as an indication only.
    """
    df = pd.DataFrame(fold_scores)
    n = len(df)
    t = stats.t.ppf(0.975, n - 1)
    out = pd.DataFrame({
        "mean": df.mean(), "std": df.std(ddof=1),
        "ci_low": df.mean() - t * df.std(ddof=1) / np.sqrt(n),
        "ci_high": df.mean() + t * df.std(ddof=1) / np.sqrt(n)})
    out.index.name = "metric"
    out.insert(0, "model", name)
    return out.reset_index()


def evaluate_cv(make_model, X, y, cv, name, modes=None):
    """Fit a fresh model on each outer training fold, score on its test fold.

    make_model: zero-argument function returning an *unfitted* estimator
    (Pipeline), so nothing is shared between folds.
    Returns (summary table, list of fold dicts, out-of-fold predictions).
    """
    fold_scores, oof = [], []
    for k, (tr, te) in enumerate(cv.split(X, y)):
        model = make_model()
        model.fit(X.iloc[tr], y.iloc[tr])
        s = continuous_score(model, X.iloc[te])
        p = model.predict(X.iloc[te])
        fs = scores(y.iloc[te], p, s)
        fs["fold"] = k
        fold_scores.append(fs)
        oof.append(pd.DataFrame({"y": y.iloc[te].values, "score": s,
                                 "pred": p, "fold": k},
                                index=X.index[te]))
    oof = pd.concat(oof)
    table = summarise([{k: v for k, v in f.items() if k != "fold"}
                       for f in fold_scores], name)
    return table, fold_scores, oof


def bootstrap_ci(y_true, y_score, metric=average_precision_score,
                 n_boot=1000, seed=SEED):
    """Percentile bootstrap 95% CI for a metric on a fixed prediction set."""
    rng = np.random.default_rng(seed)
    y_true, y_score = np.asarray(y_true), np.asarray(y_score)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y_true), len(y_true))
        if y_true[i].sum() == 0:
            continue
        vals.append(metric(y_true[i], y_score[i]))
    return np.percentile(vals, [2.5, 97.5])


def corrected_paired_ttest(a, b, n_train, n_test):
    """Nadeau & Bengio (2003) corrected resampled t-test on paired fold scores.

    The plain paired t-test is over-confident in CV because training sets
    overlap; the correction inflates the variance by n_test / n_train.
    Returns (mean difference a-b, t statistic, two-sided p-value).
    """
    d = np.asarray(a) - np.asarray(b)
    k = len(d)
    var = d.var(ddof=1) * (1 / k + n_test / n_train)
    if var > 0:
        t = d.mean() / np.sqrt(var)
    else:  # identical scores: no evidence of a difference if the means are equal
        t = 0.0 if d.mean() == 0 else np.inf * np.sign(d.mean())
    p = 2 * stats.t.sf(abs(t), k - 1)
    return d.mean(), t, p


# --- Week 4 additions (holdout evaluation). Existing functions above are unchanged. ---

def binomial_ci(k, n, level=0.95):
    """Interval for a proportion k/n (recall, precision, false-alarm rate).

    Assumption: the n rows are independent Bernoulli trials. The Wilson score
    interval is used because the normal (Wald) approximation fails with few
    positives (68 failures in the holdout). When k = 0 or k = n the Wilson
    bound is pinned to 0 or 1 by construction, so we fall back to the exact
    Clopper-Pearson interval. Returns (proportion, low, high); NaN if n = 0.
    """
    k, n = int(k), int(n)
    if n == 0:
        return np.nan, np.nan, np.nan
    method = "exact" if k in (0, n) else "wilson"
    ci = stats.binomtest(k, n).proportion_ci(confidence_level=level, method=method)
    return k / n, float(ci.low), float(ci.high)


def stratified_bootstrap(y_true, score_sets, metric, n_boot=2000, seed=SEED):
    """Stratified bootstrap distribution of a metric for one or more score sets.

    Positives and negatives are resampled separately with replacement, so every
    resample keeps the observed number of failures (68 in the holdout) and the
    metric is always defined. The same resampled rows are used for every score
    set, which gives paired distributions for model differences.
    Returns {name: array of n_boot metric values}.
    """
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    pos, neg = np.flatnonzero(y_true == 1), np.flatnonzero(y_true == 0)
    out = {name: np.empty(n_boot) for name in score_sets}
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        for name, values in score_sets.items():
            out[name][b] = metric(y_true[idx], np.asarray(values)[idx])
    return out


def percentile_interval(values, level=0.95):
    """Percentile interval of a bootstrap distribution."""
    alpha = (1 - level) / 2
    return tuple(np.percentile(values, [100 * alpha, 100 * (1 - alpha)]))
