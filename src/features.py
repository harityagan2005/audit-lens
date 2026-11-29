"""Feature engineering, causal history calculations, and preprocessing."""

import numpy as np
import pandas as pd
import joblib
from typing import Tuple, List, Dict
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from src.config import (
    NUM_FEATURE_COLS,
    CAT_FEATURE_COLS,
    SCALER_PATH,
    ENCODER_PATH,
    CUSTOMER_PROFILES_PATH,
    RANDOM_SEED,
)


def haversine_distance(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    """Compute Haversine distance in kilometers between two sets of GPS coordinates."""
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlam = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2.0) ** 2
    c = 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return 6371.0 * c


def compute_causal_customer_history(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute causal past-only customer behavioral features.
    Guaranteed zero future lookahead: each transaction strictly reads past events for that customer.
    """
    df = df.copy()
    if "_orig_idx" not in df.columns:
        df["_orig_idx"] = np.arange(len(df))

    # Sort strictly by customer and timestamp
    df = df.sort_values(["cc_num", "unix_time"]).reset_index(drop=True)

    cc_arr = df["cc_num"].values
    unix_arr = df["unix_time"].values
    amt_arr = df["amt"].values
    n = len(df)

    secs_since = np.full(n, 86400.0 * 30.0, dtype=np.float32)  # 30-day default for first transaction
    txn_24h = np.zeros(n, dtype=np.float32)
    zscore_arr = np.zeros(n, dtype=np.float32)

    if n > 0:
        change_indices = np.flatnonzero(np.diff(cc_arr)) + 1
        starts = np.concatenate(([0], change_indices))
        ends = np.concatenate((change_indices, [n]))

        for s, e in zip(starts, ends):
            m = e - s
            u = unix_arr[s:e]
            a = amt_arr[s:e]

            # 1. Seconds since last transaction (strictly prior transaction)
            if m > 1:
                secs_since[s + 1 : e] = u[1:] - u[:-1]

            # 2. Transaction count in trailing 24 hours (past only, excludes current transaction)
            left = np.searchsorted(u, u - 86400, side="left")
            txn_24h[s:e] = np.arange(m) - left

            # 3. Amount z-score vs past customer transactions only
            if m > 1:
                past_a = a[:-1]
                c_sum = np.cumsum(past_a)
                counts = np.arange(1, m)
                mean_p = c_sum / counts
                c_sq = np.cumsum(past_a ** 2)
                denom_var = np.maximum(counts - 1, 1)
                var_p = (c_sq - (c_sum ** 2) / counts) / denom_var
                var_p = np.where(counts > 1, np.maximum(var_p, 0.0), 0.0)
                std_p = np.sqrt(var_p)
                denom_std = np.where(std_p > 1e-4, std_p, 1.0)
                z = np.where(std_p > 1e-4, (a[1:] - mean_p) / denom_std, 0.0)
                zscore_arr[s + 1 : e] = np.clip(z, -50.0, 50.0)

    df["secs_since_last_txn"] = secs_since
    df["txn_count_last_24h"] = txn_24h
    df["amt_zscore_vs_customer_history"] = zscore_arr

    # Restore chronological row ordering
    df = df.sort_values("_orig_idx").reset_index(drop=True)
    df = df.drop(columns=["_orig_idx"])
    return df


def extract_features_df(df: pd.DataFrame) -> pd.DataFrame:
    """Extract all individual raw features from dataset records."""
    df = df.copy()
    dt = pd.to_datetime(df["trans_date_trans_time"])
    dob = pd.to_datetime(df["dob"])

    df["log_amt"] = np.log1p(df["amt"].values)
    df["hour"] = dt.dt.hour.values
    df["day_of_week"] = dt.dt.dayofweek.values
    df["is_night"] = ((df["hour"] >= 22) | (df["hour"] < 6)).astype(int).values

    # Haversine distance
    df["distance_km"] = haversine_distance(
        df["lat"].values,
        df["long"].values,
        df["merch_lat"].values,
        df["merch_long"].values,
    )

    # Approximate age at transaction time
    df["age"] = ((dt - dob).dt.days // 365.25).clip(18, 100).fillna(45).astype(int).values

    # Gender binary encoding: 1 for M, 0 for F
    df["gender"] = (df["gender"] == "M").astype(int).values

    return df


def prepare_full_chronological_features(
    train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Concatenate train, validation, and test chronologically, compute causal past-only
    features across the full customer timeline, then split back cleanly.
    """
    n_train = len(train_df)
    n_val = len(val_df)
    n_test = len(test_df)

    combined = pd.concat([train_df, val_df, test_df], ignore_index=True)
    combined["_orig_idx"] = np.arange(len(combined))

    # Base feature calculations
    combined = extract_features_df(combined)

    # Causal customer history calculations
    combined = compute_causal_customer_history(combined)

    # Split back
    train_feat = combined.iloc[:n_train].copy().reset_index(drop=True)
    val_feat = combined.iloc[n_train : n_train + n_val].copy().reset_index(drop=True)
    test_feat = combined.iloc[n_train + n_val :].copy().reset_index(drop=True)

    return train_feat, val_feat, test_feat


def fit_and_save_transformers(train_df: pd.DataFrame) -> Tuple[StandardScaler, OneHotEncoder, List[str]]:
    """Fit StandardScaler and OneHotEncoder on train split only and persist to artifacts."""
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    encoder.fit(train_df[CAT_FEATURE_COLS])

    cat_feature_names = list(encoder.get_feature_names_out(CAT_FEATURE_COLS))

    scaler = StandardScaler()
    scaler.fit(train_df[NUM_FEATURE_COLS])

    # Save to disk
    joblib.dump(scaler, SCALER_PATH)
    joblib.dump(encoder, ENCODER_PATH)

    all_feature_names = NUM_FEATURE_COLS + cat_feature_names
    return scaler, encoder, all_feature_names


def transform_features(
    df: pd.DataFrame, scaler: StandardScaler, encoder: OneHotEncoder
) -> Tuple[np.ndarray, List[str]]:
    """Transform numerical and categorical features using pre-fitted transformers."""
    num_vals = scaler.transform(df[NUM_FEATURE_COLS])
    cat_vals = encoder.transform(df[CAT_FEATURE_COLS])
    cat_names = list(encoder.get_feature_names_out(CAT_FEATURE_COLS))
    all_names = NUM_FEATURE_COLS + cat_names
    x_matrix = np.hstack([num_vals, cat_vals])
    return x_matrix, all_names


def build_customer_profiles(train_df: pd.DataFrame) -> pd.DataFrame:
    """
    Build customer segment profile table (1 row per customer) from the train split.
    Features: avg_amount, spread, txns_per_day, category shares, avg_distance.
    """
    categories = sorted(train_df["category"].unique())
    profiles = []

    for cc, grp in train_df.groupby("cc_num"):
        n_txns = len(grp)
        min_date = grp["trans_date_trans_time"].min()
        max_date = grp["trans_date_trans_time"].max()
        days_active = max(1.0, (max_date - min_date).total_seconds() / 86400.0)

        avg_amt = grp["amt"].mean()
        spread_amt = grp["amt"].std() if n_txns > 1 else 0.0
        if pd.isna(spread_amt):
            spread_amt = 0.0

        txns_per_day = n_txns / days_active
        avg_dist = grp["distance_km"].mean()

        row = {
            "cc_num": cc,
            "avg_amount": float(avg_amt),
            "spread": float(spread_amt),
            "txns_per_day": float(txns_per_day),
            "avg_distance": float(avg_dist),
        }

        # Category shares
        cat_counts = grp["category"].value_counts()
        for cat in categories:
            row[f"cat_share_{cat}"] = float(cat_counts.get(cat, 0) / n_txns)

        profiles.append(row)

    profile_df = pd.DataFrame(profiles)
    profile_df.to_parquet(CUSTOMER_PROFILES_PATH, index=False)
    return profile_df

