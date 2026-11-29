"""AuditLens configuration constants and filesystem paths."""

import os
from pathlib import Path

# Base paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DOCS_DIR = PROJECT_ROOT / "docs"

# Raw dataset files
TRAIN_CSV_PATH = RAW_DATA_DIR / "fraudTrain.csv"
TEST_CSV_PATH = RAW_DATA_DIR / "fraudTest.csv"

# Saved artifact files
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
TEST_SCORES_PATH = ARTIFACTS_DIR / "test_scores.parquet"
CUSTOMER_PROFILES_PATH = ARTIFACTS_DIR / "customer_profiles.parquet"
RECENT_TXNS_PATH = ARTIFACTS_DIR / "recent_txns.parquet"

# Model and preprocessor artifact paths
SCALER_PATH = ARTIFACTS_DIR / "scaler.joblib"
ENCODER_PATH = ARTIFACTS_DIR / "encoder.joblib"
PCA_PATH = ARTIFACTS_DIR / "pca.joblib"
KMEANS_PATH = ARTIFACTS_DIR / "kmeans.joblib"
KMEANS_SCALER_PATH = ARTIFACTS_DIR / "kmeans_scaler.joblib"
GMM_PATH = ARTIFACTS_DIR / "em_gmm.joblib"
HMM_PATH = ARTIFACTS_DIR / "hmm.joblib"
CART_PATH = ARTIFACTS_DIR / "cart_model.joblib"
XGB_PATH = ARTIFACTS_DIR / "xgb_model.joblib"
BEST_MODEL_INFO_PATH = ARTIFACTS_DIR / "best_model_info.joblib"

# Reproducibility
RANDOM_SEED = 42

# Currency conversion for display only
USD_TO_INR = 83.0

# Train/validation chronological split ratio for fraudTrain.csv
TRAIN_RATIO = 0.80

# Forbidden identifier columns (never used as features)
FORBIDDEN_COLS = [
    "cc_num",
    "trans_num",
    "first",
    "last",
    "street",
    "Unnamed: 0",
]

# Raw features to extract
NUM_FEATURE_COLS = [
    "amt",
    "log_amt",
    "hour",
    "day_of_week",
    "is_night",
    "distance_km",
    "age",
    "gender",
    "city_pop",
    "secs_since_last_txn",
    "amt_zscore_vs_customer_history",
    "txn_count_last_24h",
]

CAT_FEATURE_COLS = [
    "category",
]

UNSUPERVISED_FEATURE_COLS = [
    "gmm_score",
    "hmm_score",
    "customer_cluster",
    "cluster_distance",
]

# Default risk thresholds
DEFAULT_SUSPICIOUS_THRESHOLD = 0.20
DEFAULT_FRAUD_THRESHOLD = 0.50

