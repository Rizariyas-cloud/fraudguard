"""Leakage-control tests. If any of these fail, the reported results cannot be trusted."""

import hashlib

import numpy as np
import pandas as pd
import pytest

from src.constants import FEATURES
from src.data import fit_scaler, resample_train, split, transform, validate_schema


def _hash(frame: pd.DataFrame) -> str:
    return hashlib.sha256(pd.util.hash_pandas_object(frame, index=True).values.tobytes()).hexdigest()


def test_splits_do_not_overlap(synthetic_df):
    s = split(synthetic_df)
    train, val, test = set(s.X_train.index), set(s.X_val.index), set(s.X_test.index)
    assert not train & val and not train & test and not val & test
    assert len(train) + len(val) + len(test) == len(synthetic_df)


def test_split_sizes_are_60_20_20(synthetic_df):
    s = split(synthetic_df)
    n = len(synthetic_df)
    assert abs(len(s.X_train) / n - 0.6) < 0.01
    assert abs(len(s.X_val) / n - 0.2) < 0.01
    assert abs(len(s.X_test) / n - 0.2) < 0.01


def test_prevalence_preserved_in_every_split(synthetic_df):
    s = split(synthetic_df)
    overall = synthetic_df["Class"].mean()
    for y in (s.y_train, s.y_val, s.y_test):
        expected_frauds = overall * len(y)
        assert abs(y.sum() - expected_frauds) <= 1


def test_scaler_is_fitted_on_train_only(synthetic_df):
    s = split(synthetic_df)
    scaler = fit_scaler(s.X_train)
    assert np.allclose(scaler.mean_, s.X_train[FEATURES].mean().to_numpy())
    full_mean = synthetic_df[FEATURES].mean().to_numpy()
    assert not np.allclose(scaler.mean_, full_mean)


def test_smote_touches_training_data_only(synthetic_df):
    s = split(synthetic_df)
    scaler = fit_scaler(s.X_train)
    Xtr, Xte = transform(scaler, s.X_train), transform(scaler, s.X_test)
    test_hash, test_prev = _hash(Xte), s.y_test.mean()
    train_hash = _hash(Xtr)

    X_res, y_res = resample_train(Xtr, s.y_train)

    assert _hash(Xte) == test_hash, "test features changed after resampling"
    assert s.y_test.mean() == test_prev, "test prevalence changed after resampling"
    assert _hash(Xtr) == train_hash, "resampling modified the input training frame in place"
    assert y_res.mean() == pytest.approx(0.5), "SMOTE should balance the training classes"
    assert len(X_res) > len(Xtr)


def test_schema_validation_rejects_bad_data(synthetic_df):
    with pytest.raises(ValueError):
        validate_schema(synthetic_df.drop(columns=["V14"]))
    bad = synthetic_df.copy()
    bad.loc[bad.index[0], "Amount"] = -1
    with pytest.raises(ValueError):
        validate_schema(bad)
