"""Loading and splitting the AI4I 2020 data.

Owner: Romain CAILLET (Module 1 - data & preprocessing)
"""
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import (DATA_PATH, SEED, TEST_SIZE, TARGET, ID_COLS,
                     FAILURE_MODES, CAT_COLS, RAW_NUM_COLS)


def load_raw(path=DATA_PATH) -> pd.DataFrame:
    """Read the CSV and run basic integrity checks."""
    df = pd.read_csv(path)
    assert df.shape == (10_000, 14), f"unexpected shape {df.shape}"
    assert df.isna().sum().sum() == 0, "unexpected missing values"
    assert df["UDI"].is_unique
    return df


def get_X_y(df: pd.DataFrame):
    """Return inputs X, target y and the failure-mode table (analysis only).

    The five failure-mode flags are a decomposition of the target: using
    them as inputs would be target leakage, so they are kept aside.
    """
    X = df[CAT_COLS + RAW_NUM_COLS].copy()
    y = df[TARGET].astype(int).copy()
    modes = df[FAILURE_MODES].copy()
    leak = set(FAILURE_MODES + ID_COLS + [TARGET]) & set(X.columns)
    assert not leak, f"leakage columns in X: {leak}"
    return X, y, modes


def split(X, y, modes=None):
    """Stratified 80/20 split with a fixed seed (identical on every run)."""
    idx_train, idx_test = train_test_split(
        X.index, test_size=TEST_SIZE, stratify=y, random_state=SEED)
    out = dict(X_train=X.loc[idx_train], X_test=X.loc[idx_test],
               y_train=y.loc[idx_train], y_test=y.loc[idx_test])
    if modes is not None:
        out["modes_train"] = modes.loc[idx_train]
        out["modes_test"] = modes.loc[idx_test]
    return out
