"""Test setup. Tests run on a small SYNTHETIC dataset with the same columns as creditcard.csv,
so they work without downloading Kaggle data and never touch your real results/ or artifacts/."""

import os
import tempfile
from pathlib import Path

_TMP = Path(tempfile.mkdtemp(prefix="fraudguard_tests_"))
for name in ("ARTIFACTS", "RESULTS", "PROCESSED", "DEMO"):
    os.environ[f"FRAUDGUARD_{name}"] = str(_TMP / name.lower())

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from src.constants import FEATURES, TARGET, V_FEATURES  # noqa: E402


def make_synthetic(n: int = 8000, n_fraud: int = 120, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(n, len(V_FEATURES))), columns=V_FEATURES)
    df.insert(0, "Time", np.sort(rng.uniform(0, 172_800, n)))
    df["Amount"] = np.round(rng.lognormal(3, 1.2, n), 2)
    y = np.zeros(n, dtype=int)
    y[rng.choice(n, n_fraud, replace=False)] = 1
    df.loc[y == 1, "V14"] -= 3.0
    df.loc[y == 1, "V10"] -= 2.0
    df.loc[y == 1, "V4"] += 2.0
    df[TARGET] = y
    return df[FEATURES + [TARGET]]


@pytest.fixture(scope="session")
def synthetic_df() -> pd.DataFrame:
    return make_synthetic()


@pytest.fixture(scope="session")
def trained(synthetic_df):
    """Runs the full pipeline once (quick mode) and returns the metrics dict."""
    from src.train import run
    return run(df=synthetic_df, quick=True)
