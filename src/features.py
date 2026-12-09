"""Feature engineering and preprocessing pipeline.

Owner: Romain CAILLET (Module 1 - data & preprocessing)

All transformers here are stateless or fitted inside sklearn Pipelines, so
they are re-fitted on the training part of every CV fold (no leakage).
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

AIR, PROC = "Air temperature [K]", "Process temperature [K]"
SPEED, TORQUE, WEAR = "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"

PHYSICS_COLS = ["Temp diff [K]", "Power [W]", "Strain [min.Nm]"]


class PhysicsFeatures(BaseEstimator, TransformerMixin):
    """Add physically meaningful features computed row by row.

    mode="raw"     : keep the 5 raw measurements only.
    mode="physics" : add temperature difference, mechanical power and
                     tool strain (wear x torque); drop process temperature,
                     which becomes an exact linear combination
                     (process = air + diff) and would make the design
                     matrix perfectly collinear for linear models.

    The transformer is stateless (no statistics learned from data), so it
    cannot leak information between folds.
    """

    def __init__(self, mode="physics"):
        self.mode = mode

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        X = X.copy()
        if self.mode == "raw":
            return X
        if self.mode != "physics":
            raise ValueError(f"unknown mode {self.mode}")
        X["Temp diff [K]"] = X[PROC] - X[AIR]
        X["Power [W]"] = X[TORQUE] * X[SPEED] * 2 * np.pi / 60  # P = T * omega
        X["Strain [min.Nm]"] = X[WEAR] * X[TORQUE]
        return X.drop(columns=[PROC])

    def get_feature_names_out(self, input_features=None):
        names = list(self.feature_names_in_ if input_features is None
                     else input_features)
        if self.mode == "physics":
            names = [c for c in names if c != PROC] + PHYSICS_COLS
        return np.asarray(names, dtype=object)


def make_preprocessor():
    """One-hot encode Type, standardise every numeric column.

    Columns are selected by dtype so the same preprocessor works for the
    raw and the physics feature sets.
    """
    from sklearn.compose import make_column_selector
    return ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore", drop=None),
          make_column_selector(dtype_exclude=np.number)),
         ("num", StandardScaler(),
          make_column_selector(dtype_include=np.number))],
        verbose_feature_names_out=False)
