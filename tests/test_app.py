"""Headless Streamlit UI testing with streamlit.testing.v1.AppTest."""

import pytest
from streamlit.testing.v1 import AppTest
import pandas as pd
from src.report import generate_html_report


def test_app_headless_full_execution():
    """Run app headless, switch tabs, click all run buttons, and assert zero exceptions."""
    at = AppTest.from_file("app.py", default_timeout=30)
    at.run()
    assert not at.exception, f"Exception occurred during initial app run: {at.exception}"

    # Verify tabs exist
    tab_labels = [t.label for t in at.tabs]
    assert "Overview" in tab_labels
    assert "Transactions" in tab_labels
    assert "Algorithms" in tab_labels
    assert "How it works" in tab_labels

    # Click every Run button in Algorithms tab
    button_keys = [
        "btn_pca",
        "btn_kmeans",
        "btn_gmm",
        "btn_em",
        "btn_hmm",
        "btn_fwd",
        "btn_vit",
        "btn_cart",
        "btn_xgb",
        "btn_ens",
    ]

    for key in button_keys:
        btn = at.button(key=key)
        assert btn is not None, f"Button with key '{key}' not found."
        btn.click().run()
        assert not at.exception, f"Exception after clicking '{key}': {at.exception}"


def test_report_generation():
    """Verify that report generator produces valid HTML with required fields and synthetic notice."""
    sample_row = pd.Series({
        "trans_num": "TEST12345",
        "trans_date_trans_time": "2020-07-01 14:30:00",
        "first": "John",
        "last": "Doe",
        "cc_num": 123456789,
        "merchant": "fraud_TestMerchant",
        "category": "grocery_pos",
        "amt_usd": 150.0,
        "distance_km": 42.5,
        "hour": 14,
        "verdict": "Fraud",
        "risk_score": 96,
    })
    reasons = [
        "Amount is 4.5 times cardholder usual spend.",
        "Merchant location is 42.5 km away from home address.",
        "Sequential anomaly detected by HMM transition path.",
    ]
    cust_profile = pd.Series({
        "avg_amount": 35.0,
        "avg_distance": 8.0,
    })

    html = generate_html_report(sample_row, reasons, cust_profile, usd_to_inr=83.0)
    assert "<!DOCTYPE html>" in html
    assert "TEST12345" in html
    assert "John Doe" in html
    assert "FRAUD" in html.upper()
    assert "SYNTHETIC" in html.upper()
    assert "₹" in html

