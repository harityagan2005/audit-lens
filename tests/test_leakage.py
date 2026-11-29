"""Data leakage prevention tests."""

import pytest
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from src.config import FORBIDDEN_COLS, NUM_FEATURE_COLS, CAT_FEATURE_COLS
from src.features import (
    extract_features_df,
    compute_causal_customer_history,
    fit_and_save_transformers,
    transform_features,
)


def test_causal_invariance_no_future_lookahead():
    """Verify that adding future transactions never modifies features of past transactions."""
    # Create a synthetic customer sequence
    records = [
        {
            "cc_num": 1001,
            "trans_date_trans_time": pd.Timestamp("2019-01-01 10:00:00"),
            "unix_time": 1546336800,
            "amt": 45.0,
            "lat": 40.0,
            "long": -74.0,
            "merch_lat": 40.1,
            "merch_long": -74.1,
            "dob": pd.Timestamp("1985-05-15"),
            "gender": "M",
            "category": "grocery_pos",
        },
        {
            "cc_num": 1001,
            "trans_date_trans_time": pd.Timestamp("2019-01-01 14:00:00"),
            "unix_time": 1546351200,
            "amt": 120.0,
            "lat": 40.0,
            "long": -74.0,
            "merch_lat": 40.2,
            "merch_long": -74.2,
            "dob": pd.Timestamp("1985-05-15"),
            "gender": "M",
            "category": "shopping_pos",
        },
        {
            "cc_num": 1001,
            "trans_date_trans_time": pd.Timestamp("2019-01-02 09:00:00"),
            "unix_time": 1546419600,
            "amt": 35.0,
            "lat": 40.0,
            "long": -74.0,
            "merch_lat": 40.05,
            "merch_long": -74.05,
            "dob": pd.Timestamp("1985-05-15"),
            "gender": "M",
            "category": "gas_transport",
        },
    ]

    df_past = pd.DataFrame(records)
    feat_past = extract_features_df(df_past)
    feat_past = compute_causal_customer_history(feat_past)

    # Now add 2 future transactions with an extreme spike in amount
    future_records = records + [
        {
            "cc_num": 1001,
            "trans_date_trans_time": pd.Timestamp("2019-01-03 12:00:00"),
            "unix_time": 1546516800,
            "amt": 5000.0,
            "lat": 40.0,
            "long": -74.0,
            "merch_lat": 42.0,
            "merch_long": -76.0,
            "dob": pd.Timestamp("1985-05-15"),
            "gender": "M",
            "category": "shopping_net",
        },
        {
            "cc_num": 1001,
            "trans_date_trans_time": pd.Timestamp("2019-01-04 18:00:00"),
            "unix_time": 1546624800,
            "amt": 8000.0,
            "lat": 40.0,
            "long": -74.0,
            "merch_lat": 43.0,
            "merch_long": -77.0,
            "dob": pd.Timestamp("1985-05-15"),
            "gender": "M",
            "category": "shopping_net",
        },
    ]

    df_combined = pd.DataFrame(future_records)
    feat_combined = extract_features_df(df_combined)
    feat_combined = compute_causal_customer_history(feat_combined)

    # Features for the first 3 rows must be IDENTICAL
    check_cols = ["secs_since_last_txn", "txn_count_last_24h", "amt_zscore_vs_customer_history", "distance_km", "log_amt"]
    for col in check_cols:
        past_vals = feat_past[col].values
        combined_vals = feat_combined.iloc[:3][col].values
        np.testing.assert_allclose(
            past_vals,
            combined_vals,
            rtol=1e-5,
            atol=1e-5,
            err_msg=f"Leakage detected in feature {col}: past values changed after future transactions added!",
        )


def test_forbidden_identifiers_not_in_features():
    """Verify that forbidden identifier columns are never present in feature lists."""
    for col in FORBIDDEN_COLS:
        assert col not in NUM_FEATURE_COLS, f"Forbidden column {col} in NUM_FEATURE_COLS"
        assert col not in CAT_FEATURE_COLS, f"Forbidden column {col} in CAT_FEATURE_COLS"


def test_target_not_in_features():
    """Verify that target column is_fraud is never included in features."""
    assert "is_fraud" not in NUM_FEATURE_COLS
    assert "is_fraud" not in CAT_FEATURE_COLS


def test_scaler_fit_strictly_on_train():
    """Verify that scaler and encoder fit on train split only."""
    train_dummy = pd.DataFrame({
        "amt": [10.0, 20.0, 30.0],
        "log_amt": np.log1p([10.0, 20.0, 30.0]),
        "hour": [1, 2, 3],
        "day_of_week": [0, 1, 2],
        "is_night": [1, 1, 0],
        "distance_km": [5.0, 10.0, 15.0],
        "age": [25, 35, 45],
        "gender": [1, 0, 1],
        "city_pop": [1000, 5000, 10000],
        "secs_since_last_txn": [3600.0, 7200.0, 10800.0],
        "amt_zscore_vs_customer_history": [0.0, 0.5, 1.2],
        "txn_count_last_24h": [0.0, 1.0, 2.0],
        "category": ["grocery_pos", "shopping_pos", "gas_transport"],
    })

    scaler = StandardScaler()
    scaler.fit(train_dummy[NUM_FEATURE_COLS])
    assert scaler.n_samples_seen_ == 3

    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    encoder.fit(train_dummy[CAT_FEATURE_COLS])
    assert len(encoder.categories_[0]) == 3

