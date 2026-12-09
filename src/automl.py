"""AutoML v0.1: model + hyper-parameter + feature-set search, then threshold.

Owner: Romain CAILLET (Module 2 - model search)

For every model family we search, by randomised inner CV on PR-AUC:
  - the feature set (raw measurements vs raw + physics features),
  - optional automatic feature creation (degree-2 polynomial terms, linear
    models only) and automatic feature selection (SelectKBest on mutual
    information),
  - the model hyper-parameters.
The decision threshold of the best configuration is then tuned on F2 by a
second inner CV. Everything is fitted on the data passed to `fit`, so the
class can be used inside an outer CV loop without leakage.
"""
from functools import partial

import numpy as np
from scipy.stats import loguniform, randint
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .config import SEED
from .evaluation import inner_cv, with_threshold
from .features import PhysicsFeatures, make_preprocessor

MI = partial(mutual_info_classif, random_state=SEED)


def base_pipeline(clf):
    return Pipeline([
        ("features", PhysicsFeatures("physics")),
        ("prep", make_preprocessor()),
        ("poly", "passthrough"),
        ("select", SelectKBest(MI, k="all")),
        ("clf", clf),
    ])


FEATURE_SPACE = {"features__mode": ["raw", "physics"],
                 "select__k": ["all", 6, 8]}

FAMILIES = {
    "Logistic regression": (
        LogisticRegression(class_weight="balanced", max_iter=5000),
        {"clf__C": loguniform(1e-3, 1e2),
         "poly": ["passthrough", PolynomialFeatures(2, include_bias=False)]}),
    "Decision tree": (
        DecisionTreeClassifier(random_state=SEED),
        {"clf__max_depth": [3, 4, 5, 6, 8, 10, 12, None],
         "clf__min_samples_leaf": [1, 2, 5, 10, 20, 40],
         "clf__criterion": ["gini", "entropy"],
         "clf__class_weight": [None, "balanced"]}),
    "k-NN": (
        KNeighborsClassifier(),
        {"clf__n_neighbors": randint(3, 52),
         "clf__weights": ["uniform", "distance"]}),
    "SVM (RBF)": (
        SVC(kernel="rbf", class_weight="balanced", random_state=SEED),
        {"clf__C": loguniform(1e-1, 1e2),
         "clf__gamma": loguniform(1e-3, 1e0)}),
    "Gaussian NB": (
        GaussianNB(),
        {"clf__var_smoothing": loguniform(1e-11, 1e-5)}),
}


def make_search(family, n_iter=20):
    clf, space = FAMILIES[family]
    return RandomizedSearchCV(
        base_pipeline(clf), {**FEATURE_SPACE, **space}, n_iter=n_iter,
        scoring="average_precision", cv=inner_cv(3), refit=False,
        random_state=SEED, n_jobs=-1, error_score="raise")


class SearchThenThreshold(BaseEstimator, ClassifierMixin):
    """Hyper-parameter search (PR-AUC) followed by threshold tuning (F2)."""

    def __init__(self, family, n_iter=20):
        self.family = family
        self.n_iter = n_iter

    def fit(self, X, y):
        search = make_search(self.family, self.n_iter).fit(X, y)
        self.best_params_ = search.best_params_
        self.inner_best_ap_ = search.best_score_
        best = clone(search.estimator).set_params(**search.best_params_)
        self.model_ = with_threshold(best).fit(X, y)
        self.threshold_ = self.model_.best_threshold_
        self.classes_ = self.model_.classes_
        return self

    def predict(self, X):
        return self.model_.predict(X)

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def decision_function(self, X):
        return self.model_.decision_function(X)
