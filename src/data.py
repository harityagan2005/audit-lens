"""Data ingestion and chronological train/validation/test splitting."""

import pandas as pd
from typing import Tuple
from src.config import TRAIN_CSV_PATH, TEST_CSV_PATH, TRAIN_RATIO


def check_raw_data_exists() -> bool:
    """Check if the raw dataset files are present in data/raw."""
    return TRAIN_CSV_PATH.is_file() and TEST_CSV_PATH.is_file()


def load_raw_dataset(path: str) -> pd.DataFrame:
    """Load raw dataset CSV and ensure proper datetime parsing and sorting."""
    df = pd.read_csv(path)
    df["trans_date_trans_time"] = pd.to_datetime(df["trans_date_trans_time"])
    df["dob"] = pd.to_datetime(df["dob"])
    if "unix_time" not in df.columns or df["unix_time"].isna().any():
        df["unix_time"] = (df["trans_date_trans_time"] - pd.Timestamp("1970-01-01")) // pd.Timedelta("1s")
    df = df.sort_values("trans_date_trans_time").reset_index(drop=True)
    return df


def load_all_splits() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load fraudTrain.csv and fraudTest.csv and produce chronological splits.
    train: earlier 80% of fraudTrain.csv
    validation: last 20% of fraudTrain.csv
    test: full fraudTest.csv
    """
    if not check_raw_data_exists():
        raise FileNotFoundError(
            f"Dataset files missing. Place fraudTrain.csv and fraudTest.csv in data/raw/.\n"
            f"Expected: {TRAIN_CSV_PATH} and {TEST_CSV_PATH}"
        )

    train_raw = load_raw_dataset(str(TRAIN_CSV_PATH))
    test_df = load_raw_dataset(str(TEST_CSV_PATH))

    # Chronological 80/20 split on fraudTrain.csv
    split_idx = int(len(train_raw) * TRAIN_RATIO)
    train_df = train_raw.iloc[:split_idx].reset_index(drop=True)
    val_df = train_raw.iloc[split_idx:].reset_index(drop=True)

    # Verification: assert strict chronological progression
    assert train_df["trans_date_trans_time"].max() <= val_df["trans_date_trans_time"].min(), (
        "Time overlap detected between train and validation splits."
    )
    assert val_df["trans_date_trans_time"].max() <= test_df["trans_date_trans_time"].min(), (
        "Time overlap detected between validation and test splits."
    )

    return train_df, val_df, test_df

