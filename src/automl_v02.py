"""Model candidates for the Week 3 comparison.

Owner: Romain CAILLET (Module 2 - model search and ensembles)
"""

import numpy as np
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline as ResamplingPipeline
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import (
    HistGradientBoostingClassifier, RandomForestClassifier, VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .automl import make_search
from .config import RAW_NUM_COLS, SEED
from .evaluation import inner_cv
from .features import PhysicsFeatures, WEAR, make_preprocessor


class WearWindow(PhysicsFeatures):
    """Add the 200–240 minute range described in the dataset documentation."""

    def transform(self, X):
        result = super().transform(X)
        result["Wear in 200–240 min"] = X[WEAR].between(200, 240).astype(int)
        return result

    def get_feature_names_out(self, input_features=None):
        names = super().get_feature_names_out(input_features)
        return np.append(names, "Wear in 200–240 min")


class ScaledSMOTENC(BaseEstimator):
    """Resample training rows in scaled sensor space and restore physical units."""

    def fit_resample(self, X, y):
        scaled = X.copy()
        scaler = StandardScaler()
        scaled[RAW_NUM_COLS] = scaler.fit_transform(scaled[RAW_NUM_COLS])
        resampled, labels = SMOTENC(
            categorical_features=["Type"], sampling_strategy=0.25, random_state=SEED,
        ).fit_resample(scaled, y)
        resampled[RAW_NUM_COLS] = scaler.inverse_transform(resampled[RAW_NUM_COLS])
        return resampled, labels


def pipeline(classifier, features=None):
    return Pipeline([
        ("features", PhysicsFeatures() if features is None else features),
        ("prep", make_preprocessor()),
        ("clf", classifier),
    ])


def grid(estimator, params):
    return GridSearchCV(
        estimator, params, scoring="average_precision", cv=inner_cv(3),
        error_score="raise", refit=False,
    )


def selected(search, X, y):
    search.fit(X, y)
    return clone(search.estimator).set_params(**search.best_params_), search.best_params_


def week2_baseline():
    return grid(
        pipeline(LogisticRegression(class_weight="balanced", max_iter=5000)),
        {"clf__C": np.logspace(-3, 2, 11)},
    )


def candidate_searches():
    forest = RandomForestClassifier(
        n_estimators=64, min_samples_leaf=4, random_state=SEED, n_jobs=1,
    )
    forest_params = {
        "clf__max_depth": [6, 12],
        "clf__class_weight": [None, "balanced"],
    }
    boost = HistGradientBoostingClassifier(
        max_iter=120, early_stopping=False, random_state=SEED,
    )
    boost_params = {"clf__max_leaf_nodes": [7, 15], "clf__l2_regularization": [0.0, 2.0]}
    cat = Pipeline([
        ("features", PhysicsFeatures()),
        ("clf", CatBoostClassifier(
            boosting_type="Ordered", loss_function="Logloss",
            iterations=80, learning_rate=0.10, l2_leaf_reg=5.0, random_seed=SEED,
            cat_features=("Type",), one_hot_max_size=2,
            thread_count=1, verbose=False, allow_writing_files=False,
        )),
    ])
    tree = make_search("Decision tree")
    tree.n_jobs = 1
    return {
        "B3 logistic": week2_baseline(),
        "v0.1 tree": tree,
        "Random Forest": grid(pipeline(forest), forest_params),
        "HistGradientBoosting": grid(pipeline(boost), boost_params),
        "CatBoost": grid(cat, {"clf__depth": [4, 6]}),
    }


def extensions(models):
    forest = models["Random Forest"]
    return {
        "Soft vote": VotingClassifier(
            [("forest", forest), ("boost", models["HistGradientBoosting"])], voting="soft",
        ),
        "RF + SMOTENC": ResamplingPipeline([
            ("resample", ScaledSMOTENC()), *clone(forest).steps,
        ]),
        "RF + wear window": clone(forest).set_params(features=WearWindow()),
    }
