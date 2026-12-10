"""Project-wide settings: paths, seeds, feature names and the stated cost assumptions.

Every business assumption used to choose the alert threshold lives here, so it can be
read, questioned and changed in one place.
"""

import os
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = Path(os.environ.get("FRAUDGUARD_DATA", ROOT / "data" / "raw" / "creditcard.csv"))
DATA_PROCESSED = Path(os.environ.get("FRAUDGUARD_PROCESSED", ROOT / "data" / "processed"))
DEMO_DIR = Path(os.environ.get("FRAUDGUARD_DEMO", ROOT / "data" / "demo"))
ARTIFACTS = Path(os.environ.get("FRAUDGUARD_ARTIFACTS", ROOT / "artifacts"))
RESULTS = Path(os.environ.get("FRAUDGUARD_RESULTS", ROOT / "results"))
FIGURES = RESULTS / "figures"
BUNDLE_PATH = ARTIFACTS / "model_bundle.joblib"

MODEL_VERSION = "2.0.0"

# ---------------------------------------------------------------- reproducibility
SEED = 42                      # used for the data split and the final model
MODEL_SEEDS = (42, 7, 2024)    # extra model seeds, to check whether gaps are within noise

# ---------------------------------------------------------------- data
V_FEATURES = [f"V{i}" for i in range(1, 29)]
FEATURES = ["Time", *V_FEATURES, "Amount"]
TARGET = "Class"
TEST_SIZE = 0.20               # 60 / 20 / 20 split
VAL_SIZE = 0.20
SECONDS_PER_DAY = 86_400
# Documented prevalence of the public dataset (492 / 284,807). The pipeline always
# recomputes prevalence from the data it is given; this is only for documentation.
DOCUMENTED_PREVALENCE = 492 / 284_807

# ---------------------------------------------------------------- cost assumptions (stated, not measured)
# Amount in this dataset is in euros (European cardholders, 2013).
REVIEW_MINUTES = 5                     # analyst minutes to review one alert
ANALYST_HOURLY_COST_EUR = 30.0         # loaded hourly cost of one analyst
COST_PER_REVIEW = REVIEW_MINUTES / 60 * ANALYST_HOURLY_COST_EUR   # = EUR 2.50 per alert
FRAUD_LOSS_MULTIPLIER = 1.0            # a missed fraud costs its own Amount x this multiplier
DAILY_REVIEW_CAPACITY = 500            # alerts the analyst team can clear per day

# ---------------------------------------------------------------- monitoring (simulated)
DRIFT_WINDOWS = 6
PSI_THRESHOLD = 0.20
PRAUC_DROP_TOLERANCE = 0.10            # retrain if window PR-AUC falls this far below validation PR-AUC
MIN_WINDOW_FRAUDS = 20                 # below this, window PR-AUC is too noisy to act on

# ---------------------------------------------------------------- API limits
MAX_AMOUNT = 100_000.0
MAX_TIME = 10_000_000.0
MAX_BATCH_ROWS = 20_000


def display_name(feature: str) -> str:
    """Honest label for a feature. V1-V28 are anonymised PCA components with no business meaning."""
    if feature in V_FEATURES:
        return f"{feature} (latent PCA component)"
    if feature == "Time":
        return "Time (seconds since first transaction)"
    if feature == "Amount":
        return "Amount (EUR)"
    return feature
