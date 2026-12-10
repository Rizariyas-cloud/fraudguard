"""Phase 1: data layer and leakage control.

Order of operations, enforced here and checked in tests/test_data.py:
  1. load and validate the raw CSV
  2. stratified 60/20/20 split with a fixed seed
  3. fit the scaler on the TRAINING split only
  4. (optional) SMOTE on the scaled TRAINING split only; validation and test are never resampled
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.constants import (
    DATA_PROCESSED,
    DATA_RAW,
    FEATURES,
    SECONDS_PER_DAY,
    SEED,
    TARGET,
    TEST_SIZE,
    VAL_SIZE,
)


def validate_schema(df: pd.DataFrame, require_target: bool = True) -> None:
    """Raise ValueError if the frame does not look like the credit-card dataset."""
    needed = FEATURES + ([TARGET] if require_target else [])
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if df[needed].isna().any().any():
        raise ValueError("Data contains missing values")
    if not np.isfinite(df[FEATURES].to_numpy(dtype=float)).all():
        raise ValueError("Data contains infinite values")
    if (df["Amount"] < 0).any() or (df["Time"] < 0).any():
        raise ValueError("Amount and Time must be non-negative")
    if require_target and not set(df[TARGET].unique()) <= {0, 1}:
        raise ValueError("Class must contain only 0 and 1")


def load_raw(path: Path | str = DATA_RAW) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}.\n"
            "Download creditcard.csv from https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud "
            "and place it at data/raw/creditcard.csv"
        )
    df = pd.read_csv(path)
    validate_schema(df)
    return df


def days_covered(df: pd.DataFrame) -> float:
    """How many days of transactions the data spans (about 2 for the public dataset)."""
    span = (df["Time"].max() - df["Time"].min()) / SECONDS_PER_DAY
    return max(span, 1e-9)


@dataclass
class Splits:
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series


def split(df: pd.DataFrame, seed: int = SEED) -> Splits:
    """Stratified 60/20/20 split. Indices of the original frame are kept so overlap can be tested."""
    X = df[FEATURES].astype(float)
    y = df[TARGET].astype(int)
    X_rest, X_test, y_rest, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=seed)
    val_share_of_rest = VAL_SIZE / (1 - TEST_SIZE)          # 0.20 / 0.80 = 0.25
    X_train, X_val, y_train, y_val = train_test_split(
        X_rest, y_rest, test_size=val_share_of_rest, stratify=y_rest, random_state=seed)
    return Splits(X_train, X_val, X_test, y_train, y_val, y_test)


def fit_scaler(X_train: pd.DataFrame) -> StandardScaler:
    """Fit on the training split only. Never call this on validation or test data."""
    return StandardScaler().fit(X_train[FEATURES])


def transform(scaler: StandardScaler, X: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(scaler.transform(X[FEATURES]), columns=FEATURES, index=X.index)


def resample_train(X_train_scaled: pd.DataFrame, y_train: pd.Series, seed: int = SEED):
    """SMOTE on the scaled training split only. Returns new objects; inputs are not modified."""
    from imblearn.over_sampling import SMOTE

    X_res, y_res = SMOTE(random_state=seed).fit_resample(X_train_scaled, y_train)
    return pd.DataFrame(X_res, columns=FEATURES), pd.Series(y_res, name=TARGET)


def save_splits(splits: Splits, scaler: StandardScaler, out_dir: Path = DATA_PROCESSED) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"splits": splits, "scaler": scaler}, out_dir / "splits.joblib", compress=3)
