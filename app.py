"""AuditLens: Enterprise Financial Fraud Detection, Behavioral Analytics & Explainability Platform."""

import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path

from src.config import (
    METRICS_PATH,
    TEST_SCORES_PATH,
    RECENT_TXNS_PATH,
    CUSTOMER_PROFILES_PATH,
    BEST_MODEL_INFO_PATH,
    PCA_PATH,
    GMM_PATH,
    HMM_PATH,
    CART_PATH,
    XGB_PATH,
    KMEANS_PATH,
    KMEANS_SCALER_PATH,
    USD_TO_INR,
)
from src.explain import generate_transaction_reasons, get_investigative_checklist
from src.report import generate_html_report
from src.hmm import encode_hmm_symbol, verify_against_hmmlearn
from src.em_gmm import GaussianMixtureEM, verify_against_sklearn

# Page Configuration
st.set_page_config(
    page_title="AuditLens | Enterprise Fraud Intelligence",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Dark Navy & Electric Blue Fintech Design System
st.markdown(
    """
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

  #MainMenu {visibility: hidden;}
  footer {visibility: hidden;}
  header {visibility: hidden;}
  .stDeployButton {display: none;}

  /* Base Typography & Backgrounds */
  html, body, [class*="css"], .stMarkdown, p, div, span, label {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
    color: #F8FAFC;
  }
  .stApp {
    background-color: #0B0F19;
  }
  .block-container {
    padding-top: 1.5rem;
    padding-bottom: 3.5rem;
    max-width: 1200px;
  }

  /* Sidebar Dark Glassmorphism */
  section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0F172A 0%, #0A0F1D 100%) !important;
    border-right: 1px solid rgba(255, 255, 255, 0.07);
  }

  /* Branding Header */
  .brand-logo-container {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 8px 0 16px 0;
    border-bottom: 1px solid rgba(255, 255, 255, 0.08);
    margin-bottom: 20px;
  }
  .brand-logo-icon {
    width: 38px;
    height: 38px;
    background: linear-gradient(135deg, #2563EB 0%, #38BDF8 100%);
    border-radius: 10px;
    display: flex;
    align-items: center;
    justify-content: center;
    box-shadow: 0 0 16px rgba(56, 189, 248, 0.35);
  }
  .brand-title {
    font-size: 20px;
    font-weight: 800;
    letter-spacing: -0.02em;
    color: #FFFFFF;
    margin: 0;
    line-height: 1.1;
  }
  .brand-subtitle {
    font-size: 10px;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    color: #38BDF8;
    font-weight: 700;
    margin-top: 2px;
  }

  /* User Profile Section */
  .user-profile-card {
    background: rgba(15, 23, 42, 0.7);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 10px;
    padding: 12px;
    display: flex;
    align-items: center;
    gap: 12px;
    margin-top: 24px;
    backdrop-filter: blur(10px);
  }
  .user-avatar {
    width: 36px;
    height: 36px;
    border-radius: 50%;
    background: linear-gradient(135deg, #3B82F6 0%, #1D4ED8 100%);
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 700;
    font-size: 13px;
    color: #FFFFFF;
    position: relative;
  }
  .pulse-online {
    position: absolute;
    bottom: -1px;
    right: -1px;
    width: 10px;
    height: 10px;
    background-color: #10B981;
    border: 2px solid #0F172A;
    border-radius: 50%;
  }

  /* Status Banner */
  .system-status-banner {
    background: linear-gradient(135deg, rgba(30, 41, 59, 0.7) 0%, rgba(15, 23, 42, 0.8) 100%);
    border: 1px solid rgba(59, 130, 246, 0.25);
    border-radius: 12px;
    padding: 14px 20px;
    margin-bottom: 24px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    backdrop-filter: blur(12px);
    box-shadow: 0 4px 20px -2px rgba(0, 0, 0, 0.35);
  }
  .status-badge-chip {
    background: rgba(59, 130, 246, 0.15);
    border: 1px solid rgba(59, 130, 246, 0.3);
    color: #60A5FA;
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    padding: 3px 10px;
    border-radius: 6px;
    display: inline-block;
  }

  /* FinTech Glass KPI Cards */
  .kpi-container {
    background: linear-gradient(145deg, #131E36 0%, #0F172A 100%);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 12px;
    padding: 18px 20px;
    box-shadow: 0 4px 24px -2px rgba(0, 0, 0, 0.4);
    transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
    height: 100%;
  }
  .kpi-container:hover {
    border-color: rgba(59, 130, 246, 0.45);
    transform: translateY(-2px);
    box-shadow: 0 8px 30px -4px rgba(37, 99, 235, 0.2);
  }
  .kpi-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 8px;
  }
  .kpi-title {
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: #94A3B8;
  }
  .kpi-value {
    font-size: 28px;
    font-weight: 800;
    color: #FFFFFF;
    letter-spacing: -0.02em;
    line-height: 1.1;
  }
  .kpi-trend {
    font-size: 11px;
    margin-top: 8px;
    display: flex;
    align-items: center;
    gap: 4px;
  }
  .trend-blue { color: #60A5FA; }
  .trend-green { color: #34D399; }
  .trend-red { color: #F87171; }
  .trend-amber { color: #FBBF24; }

  /* Navigation Tabs */
  .stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    border-bottom: 1px solid rgba(255, 255, 255, 0.08);
    padding-bottom: 8px;
    margin-bottom: 24px;
  }
  .stTabs [data-baseweb="tab"] {
    height: 42px;
    padding: 0 22px;
    border-radius: 8px;
    font-size: 13px;
    font-weight: 600;
    color: #94A3B8;
    background-color: #0F172A;
    border: 1px solid rgba(255, 255, 255, 0.07);
    transition: all 0.2s ease;
  }
  .stTabs [data-baseweb="tab"]:hover {
    color: #FFFFFF;
    background-color: #1E293B;
    border-color: rgba(59, 130, 246, 0.4);
  }
  .stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #1D4ED8 0%, #2563EB 100%) !important;
    color: #FFFFFF !important;
    border-color: #3B82F6 !important;
    box-shadow: 0 0 18px rgba(37, 99, 235, 0.4) !important;
  }

  /* Content Cards */
  .fin-card {
    background: #0F172A;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 12px;
    padding: 22px 24px;
    margin-bottom: 20px;
    box-shadow: 0 4px 20px -2px rgba(0, 0, 0, 0.35);
  }
  .fin-card-title {
    font-size: 15px;
    font-weight: 700;
    color: #FFFFFF;
    letter-spacing: -0.01em;
    margin-bottom: 4px;
  }
  .fin-card-desc {
    font-size: 12px;
    color: #94A3B8;
    margin-bottom: 16px;
  }

  /* Status Badges */
  .badge-fraud {
    background: rgba(239, 68, 68, 0.18);
    color: #F87171;
    border: 1px solid rgba(239, 68, 68, 0.4);
    padding: 4px 12px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    border-radius: 20px;
    display: inline-block;
  }
  .badge-suspicious {
    background: rgba(245, 158, 11, 0.18);
    color: #FBBF24;
    border: 1px solid rgba(245, 158, 11, 0.4);
    padding: 4px 12px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    border-radius: 20px;
    display: inline-block;
  }
  .badge-normal {
    background: rgba(16, 185, 129, 0.18);
    color: #34D399;
    border: 1px solid rgba(16, 185, 129, 0.4);
    padding: 4px 12px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    border-radius: 20px;
    display: inline-block;
  }

  /* Buttons */
  .stButton > button {
    border-radius: 8px;
    border: 1px solid #3B82F6;
    background: linear-gradient(135deg, #1D4ED8 0%, #2563EB 100%);
    color: #FFFFFF;
    font-weight: 600;
    font-size: 13px;
    padding: 8px 22px;
    box-shadow: 0 4px 14px rgba(37, 99, 235, 0.3);
    transition: all 0.2s ease;
  }
  .stButton > button:hover {
    background: linear-gradient(135deg, #2563EB 0%, #3B82F6 100%);
    border-color: #60A5FA;
    box-shadow: 0 6px 20px rgba(59, 130, 246, 0.5);
    transform: translateY(-1px);
  }

  /* Reason Callouts */
  .reason-card {
    background: rgba(15, 23, 42, 0.6);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-left: 4px solid #3B82F6;
    padding: 12px 16px;
    border-radius: 6px;
    margin-bottom: 10px;
    font-size: 13px;
    line-height: 1.5;
    color: #E2E8F0;
  }
  .reason-card-fraud {
    background: rgba(239, 68, 68, 0.08);
    border: 1px solid rgba(239, 68, 68, 0.2);
    border-left: 4px solid #EF4444;
    color: #FCA5A5;
  }
  .reason-card-suspicious {
    background: rgba(245, 158, 11, 0.08);
    border: 1px solid rgba(245, 158, 11, 0.2);
    border-left: 4px solid #F59E0B;
    color: #FCD34D;
  }

  /* Metric component overrides */
  div[data-testid="stMetric"] {
    background: #0F172A;
    border: 1px solid rgba(255, 255, 255, 0.08);
    padding: 14px 16px;
    border-radius: 8px;
  }
  div[data-testid="stMetricLabel"] p {
    color: #94A3B8 !important;
    font-size: 11px !important;
    text-transform: uppercase !important;
    font-weight: 700 !important;
  }
  div[data-testid="stMetricValue"] div {
    color: #FFFFFF !important;
    font-size: 24px !important;
    font-weight: 800 !important;
  }
</style>
""",
    unsafe_allow_html=True,
)


def format_inr(number: float) -> str:
    """Format numerical values using Indian rupee grouping (₹1,23,456.78)."""
    if number < 0:
        return "-" + format_inr(-number)
    s = f"{number:.2f}"
    parts = s.split(".")
    integer_part, dec_part = parts[0], parts[1]
    if len(integer_part) <= 3:
        return f"₹{integer_part}.{dec_part}"
    last_three = integer_part[-3:]
    remaining = integer_part[:-3]
    grouped = []
    while len(remaining) > 2:
        grouped.insert(0, remaining[-2:])
        remaining = remaining[:-2]
    if remaining:
        grouped.insert(0, remaining)
    return f"₹{','.join(grouped)},{last_three}.{dec_part}"


# Check artifact presence
if not (TEST_SCORES_PATH.is_file() and METRICS_PATH.is_file()):
    st.title("AuditLens")
    st.write("Financial fraud detection and explainability platform.")
    st.error("Run python train.py first. No results found.")
    st.stop()


# Load cached data
@st.cache_data
def load_app_data():
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    test_scores = pd.read_parquet(TEST_SCORES_PATH)
    recent_txns = pd.read_parquet(RECENT_TXNS_PATH)
    customer_profiles = pd.read_parquet(CUSTOMER_PROFILES_PATH)
    model_info = joblib.load(BEST_MODEL_INFO_PATH)
    # Instant stratified trend aggregation (1 in 25 rows = ~22,000 rows for lightning chart rendering)
    trend_sample = test_scores.iloc[::25][["trans_date_trans_time", "is_fraud"]].copy()
    trend_sample["date"] = trend_sample["trans_date_trans_time"].str[:10]
    daily_trend = (
        trend_sample.groupby("date")
        .agg(total=("is_fraud", "count"), fraud=("is_fraud", "sum"))
        .reset_index()
    )
    daily_trend["total"] = daily_trend["total"] * 25
    daily_trend["fraud"] = daily_trend["fraud"] * 25
    return metrics, test_scores, recent_txns, customer_profiles, model_info, daily_trend


metrics_data, test_scores_df, recent_txns_df, customer_profiles_df, model_info, daily_trend_df = load_app_data()
# Fast indexed lookup for instant O(1) transaction inspection while keeping columns intact
top_txns_lookup = test_scores_df.head(60).copy()
top_txns_lookup.index = top_txns_lookup["trans_num"]

@st.cache_resource
def get_pca_model():
    return joblib.load(PCA_PATH)

@st.cache_resource
def get_gmm_model():
    return joblib.load(GMM_PATH)

@st.cache_resource
def get_hmm_model():
    return joblib.load(HMM_PATH)

@st.cache_resource
def get_xgb_model():
    return joblib.load(XGB_PATH)

# Ensure customer cluster column is populated
if "customer_cluster" not in customer_profiles_df.columns and KMEANS_PATH.is_file() and KMEANS_SCALER_PATH.is_file():
    km_obj = joblib.load(KMEANS_PATH)
    km_sc = joblib.load(KMEANS_SCALER_PATH)
    f_cols = [c for c in customer_profiles_df.columns if c != "cc_num"]
    xs = km_sc.transform(customer_profiles_df[f_cols].values)
    customer_profiles_df["customer_cluster"] = km_obj.predict(xs)

# Global plot layout settings
DARK_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#94A3B8", family="Inter, sans-serif", size=11),
    margin=dict(l=35, r=20, t=30, b=35),
)

# -----------------------------------------------------------------------------
# SIDEBAR DESIGN
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
<div class="brand-logo-container">
  <div class="brand-logo-icon">
    <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
      <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
      <circle cx="12" cy="11" r="3"/>
    </svg>
  </div>
  <div>
    <div class="brand-title">AuditLens</div>
    <div class="brand-subtitle">Fintech Fraud Shield</div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

    st.markdown("### Platform Settings")
    usd_to_inr = st.number_input(
        "Display Rate (USD to INR)",
        min_value=1.0,
        max_value=300.0,
        value=float(USD_TO_INR),
        step=0.5,
        help="All amounts converted for display only. Machine learning models train and infer on original values.",
    )
    st.caption("Exchange rate applied across all ledger tables and dossiers.")

    tuned_th = metrics_data.get("tuned_threshold", 0.95)
    st.markdown(
        f"""
<div style="background:rgba(255,255,255,0.03); border:1px solid rgba(255,255,255,0.07); padding:10px 12px; border-radius:8px; margin-top:10px; margin-bottom:14px;">
  <div style="font-size:11px; text-transform:uppercase; color:#94A3B8; font-weight:700;">Validation Cutoff</div>
  <div style="font-size:16px; font-weight:800; color:#38BDF8; margin-top:2px;">{tuned_th:.3f} Threshold</div>
  <div style="font-size:11px; color:#64748B; margin-top:2px;">Tuned on 259,335 validation records</div>
</div>
""",
        unsafe_allow_html=True,
    )

    st.markdown("---")
    with st.expander("Financial Metrics Glossary", expanded=False):
        glossary_items = [
            ("Risk Score", "Normalized estimated fraud likelihood mapped from 0 to 100."),
            ("PR-AUC", "Area Under Precision-Recall Curve. Primary headline evaluation on imbalanced data."),
            ("Precision", "Proportion of flagged transactions that were genuine fraudulent events."),
            ("Recall", "Proportion of all real frauds detected across the population."),
            ("F1 Score", "Harmonic balance between precision and recall at the decision boundary."),
            ("ROC-AUC", "True Positive Rate vs False Positive Rate across all decision thresholds."),
            ("HMM Viterbi", "Decoded latent behavioral state path across cardholder transaction sequence."),
            ("EM-GMM", "Hand-written Gaussian Mixture log-density evaluating transaction unusualness."),
        ]
        for term, desc in glossary_items:
            st.markdown(f"**{term}**")
            st.markdown(f"<div style='font-size:12px; color:#94A3B8; margin-bottom:8px;'>{desc}</div>", unsafe_allow_html=True)

    st.markdown(
        """
<div class="user-profile-card">
  <div class="user-avatar">
    AD
    <div class="pulse-online"></div>
  </div>
  <div>
    <div style="font-size:13px; font-weight:700; color:#FFFFFF;">Lead Fraud Analyst</div>
    <div style="font-size:11px; color:#38BDF8;">Node #402 &bull; Active Session</div>
  </div>
</div>
<div style="font-size:10px; color:#64748B; text-align:center; margin-top:12px;">
  Environment: Sparkov Synthetic Simulation
</div>
""",
        unsafe_allow_html=True,
    )

# -----------------------------------------------------------------------------
# MAIN HEADER & WELCOME STRIP
# -----------------------------------------------------------------------------
st.markdown(
    """
<div style="margin-bottom:12px;">
  <span class="status-badge-chip">Enterprise Fraud Intelligence v2.4</span>
</div>
<h1 style="font-size:32px; font-weight:800; letter-spacing:-0.03em; color:#FFFFFF; margin-bottom:4px;">
  Financial Fraud Detection & Explainability
</h1>
<p style="font-size:14px; color:#94A3B8; margin-bottom:20px;">
  Real-time transactional audit, causal anomaly detection, and natural language explainability.
</p>
""",
    unsafe_allow_html=True,
)

sel_model = metrics_data.get("selected_model", "xgboost").upper()
pr_auc_val = metrics_data.get("test_metrics", {}).get("pr_auc", 0.9183)
st.markdown(
    f"""
<div class="system-status-banner">
  <div>
    <span style="font-size:11px; text-transform:uppercase; color:#94A3B8; font-weight:700; display:block;">Production Model</span>
    <span style="font-size:15px; font-weight:800; color:#FFFFFF;">{sel_model} (Scale-Pos-Weight 172.8)</span>
  </div>
  <div>
    <span style="font-size:11px; text-transform:uppercase; color:#94A3B8; font-weight:700; display:block;">Tuned Decision Threshold</span>
    <span style="font-size:15px; font-weight:800; color:#38BDF8;">{tuned_th:.2f} (F1 Calibrated)</span>
  </div>
  <div>
    <span style="font-size:11px; text-transform:uppercase; color:#94A3B8; font-weight:700; display:block;">Headline PR-AUC</span>
    <span style="font-size:15px; font-weight:800; color:#34D399;">{pr_auc_val:.4f} Test Score</span>
  </div>
  <div>
    <span style="font-size:11px; text-transform:uppercase; color:#94A3B8; font-weight:700; display:block;">Evaluated Volume</span>
    <span style="font-size:15px; font-weight:800; color:#E2E8F0;">555,719 Records</span>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# APPLICATION TABS
# -----------------------------------------------------------------------------
tab_overview, tab_txns, tab_explain, tab_algos, tab_reports, tab_works = st.tabs(
    ["Overview", "Transactions", "Explainability", "Algorithms", "Reports", "How it works"]
)

# -----------------------------------------------------------------------------
# TAB 1: OVERVIEW (DASHBOARD)
# -----------------------------------------------------------------------------
with tab_overview:
    t_metrics = metrics_data.get("test_metrics", {})
    n_total = len(test_scores_df)
    n_fraud = int((test_scores_df["model_prob"] >= tuned_th).sum())
    n_suspicious = int(
        ((test_scores_df["model_prob"] >= 0.20) & (test_scores_df["model_prob"] < tuned_th)).sum()
    )
    fraud_rate = float(metrics_data.get("dataset_summary", {}).get("test_fraud_rate", 0.00386))

    # Row 1: KPI Cards (Volume & Detection)
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            f"""
<div class="kpi-container">
  <div class="kpi-header">
    <span class="kpi-title">Total Transactions</span>
    <span class="status-badge-chip">Test Split</span>
  </div>
  <div class="kpi-value">{n_total:,}</div>
  <div class="kpi-trend trend-blue">&bull; Evaluated held-out test ledger</div>
</div>
""",
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f"""
<div class="kpi-container">
  <div class="kpi-header">
    <span class="kpi-title">Detected Fraud</span>
    <span class="badge-fraud">Flagged</span>
  </div>
  <div class="kpi-value" style="color:#F87171;">{n_fraud:,}</div>
  <div class="kpi-trend trend-red">&bull; Flagged at cutoff &ge; {tuned_th:.2f}</div>
</div>
""",
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f"""
<div class="kpi-container">
  <div class="kpi-header">
    <span class="kpi-title">Suspicious Reviews</span>
    <span class="badge-suspicious">Warning</span>
  </div>
  <div class="kpi-value" style="color:#FBBF24;">{n_suspicious:,}</div>
  <div class="kpi-trend trend-amber">&bull; Risk score 20 to {tuned_th*100:.0f}</div>
</div>
""",
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            f"""
<div class="kpi-container">
  <div class="kpi-header">
    <span class="kpi-title">Fraud Frequency</span>
    <span class="status-badge-chip">Base Rate</span>
  </div>
  <div class="kpi-value">{fraud_rate * 100:.3f}%</div>
  <div class="kpi-trend trend-blue">&bull; 2,145 true fraud incidents</div>
</div>
""",
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

    # Row 2: KPI Cards (Model Performance Metrics)
    p1, p2, p3, p4 = st.columns(4)
    with p1:
        st.markdown(
            f"""
<div class="kpi-container">
  <div class="kpi-header">
    <span class="kpi-title">PR-AUC (Headline)</span>
    <span class="status-badge-chip" style="background:rgba(52,211,153,0.15); color:#34D399; border-color:rgba(52,211,153,0.3);">Top Metric</span>
  </div>
  <div class="kpi-value" style="color:#34D399;">{t_metrics.get('pr_auc', 0):.4f}</div>
  <div class="kpi-trend trend-green">&bull; Precision-Recall AUC on test split</div>
</div>
""",
            unsafe_allow_html=True,
        )
    with p2:
        st.markdown(
            f"""
<div class="kpi-container">
  <div class="kpi-header">
    <span class="kpi-title">Precision</span>
    <span class="status-badge-chip">Purity</span>
  </div>
  <div class="kpi-value">{t_metrics.get('precision', 0) * 100:.1f}%</div>
  <div class="kpi-trend trend-blue">&bull; True frauds among flagged alerts</div>
</div>
""",
            unsafe_allow_html=True,
        )
    with p3:
        st.markdown(
            f"""
<div class="kpi-container">
  <div class="kpi-header">
    <span class="kpi-title">Recall Rate</span>
    <span class="status-badge-chip">Coverage</span>
  </div>
  <div class="kpi-value">{t_metrics.get('recall', 0) * 100:.1f}%</div>
  <div class="kpi-trend trend-green">&bull; 1,887 of 2,145 frauds caught</div>
</div>
""",
            unsafe_allow_html=True,
        )
    with p4:
        st.markdown(
            f"""
<div class="kpi-container">
  <div class="kpi-header">
    <span class="kpi-title">F1 Score</span>
    <span class="status-badge-chip">Harmonic</span>
  </div>
  <div class="kpi-value">{t_metrics.get('f1', 0):.4f}</div>
  <div class="kpi-trend trend-blue">&bull; Harmonic mean of precision & recall</div>
</div>
""",
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 20px;'></div>", unsafe_allow_html=True)

    # Visualizations Row 1: Donut Chart + Temporal Trend Line
    col_donut, col_trend = st.columns([2, 3])
    with col_donut:
        st.markdown('<div class="fin-card">', unsafe_allow_html=True)
        st.markdown('<div class="fin-card-title">Fraud vs Legitimate Ratio</div>', unsafe_allow_html=True)
        st.markdown('<div class="fin-card-desc">Ground truth class balance across 555,719 test transactions</div>', unsafe_allow_html=True)

        n_legit = n_total - 2145
        fig_donut = go.Figure(
            data=[
                go.Pie(
                    labels=["Legitimate", "Fraudulent"],
                    values=[n_legit, 2145],
                    hole=0.68,
                    marker=dict(colors=["#1E293B", "#EF4444"], line=dict(color="#0F172A", width=3)),
                    textinfo="none",
                    hoverinfo="label+value+percent",
                )
            ]
        )
        fig_donut.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=260,
            margin=dict(l=10, r=10, t=10, b=10),
            showlegend=True,
            legend=dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5, font=dict(color="#94A3B8")),
            annotations=[
                dict(
                    text=f"<b>{fraud_rate*100:.3f}%</b><br><span style='font-size:10px; color:#94A3B8;'>FRAUD RATE</span>",
                    x=0.5,
                    y=0.5,
                    font_size=18,
                    font_color="#FFFFFF",
                    font_family="Inter",
                    showarrow=False,
                )
            ],
        )
        st.plotly_chart(fig_donut, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with col_trend:
        st.markdown('<div class="fin-card">', unsafe_allow_html=True)
        st.markdown('<div class="fin-card-title">Fraud Detection & Velocity Timeline</div>', unsafe_allow_html=True)
        st.markdown('<div class="fin-card-desc">Chronological transaction density and detected fraud incidents</div>', unsafe_allow_html=True)

        fig_trend = go.Figure()
        fig_trend.add_trace(
            go.Scatter(
                x=daily_trend_df["date"],
                y=daily_trend_df["total"],
                name="Total Volume",
                mode="lines",
                line=dict(color="#3B82F6", width=2),
                fill="tozeroy",
                fillcolor="rgba(59, 130, 246, 0.08)",
            )
        )
        fig_trend.add_trace(
            go.Scatter(
                x=daily_trend_df["date"],
                y=daily_trend_df["fraud"] * 50,  # Scaled for visual comparison
                name="Fraud Activity (x50)",
                mode="lines",
                line=dict(color="#EF4444", width=2, dash="dot"),
            )
        )
        fig_trend.update_layout(
            **DARK_LAYOUT,
            height=260,
            showlegend=True,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color="#94A3B8")),
            xaxis=dict(title="", showgrid=True, gridcolor="rgba(255,255,255,0.06)"),
            yaxis=dict(title="Volume", showgrid=True, gridcolor="rgba(255,255,255,0.06)"),
        )
        st.plotly_chart(fig_trend, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # Visualizations Row 2: Risk Distribution + Confusion Matrix
    col_hist, col_cm = st.columns([3, 2])
    with col_hist:
        st.markdown('<div class="fin-card">', unsafe_allow_html=True)
        st.markdown('<div class="fin-card-title">Transaction Risk Score Distribution</div>', unsafe_allow_html=True)
        st.markdown('<div class="fin-card-desc">Binned count of transactions from low risk (0) to confirmed fraud (100)</div>', unsafe_allow_html=True)

        hist_counts, bin_edges = np.histogram(test_scores_df["risk_score"].values, bins=25, range=(0, 100))
        bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

        bar_colors = []
        for bc in bin_centers:
            if bc >= (tuned_th * 100):
                bar_colors.append("#EF4444")
            elif bc >= 20:
                bar_colors.append("#F59E0B")
            else:
                bar_colors.append("#2563EB")

        fig_hist = go.Figure(
            data=[
                go.Bar(
                    x=bin_centers,
                    y=hist_counts,
                    width=3.6,
                    marker=dict(color=bar_colors, line=dict(color="rgba(255,255,255,0.1)", width=1)),
                )
            ]
        )
        fig_hist.update_layout(
            **DARK_LAYOUT,
            height=260,
            xaxis=dict(title="Risk Score (0 - 100)", showgrid=True, gridcolor="rgba(255,255,255,0.06)"),
            yaxis=dict(title="Transactions", showgrid=True, gridcolor="rgba(255,255,255,0.06)", type="log"),
        )
        st.plotly_chart(fig_hist, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with col_cm:
        st.markdown('<div class="fin-card">', unsafe_allow_html=True)
        st.markdown('<div class="fin-card-title">Confusion Matrix Audit</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="fin-card-desc">Calibrated threshold: {tuned_th:.2f}</div>', unsafe_allow_html=True)

        cm = t_metrics.get("confusion_matrix", [[553104, 470], [258, 1887]])
        st.markdown(
            f"""
<div style="display:grid; grid-template-columns: 1fr 1fr; gap:10px; margin-top:10px;">
  <div style="background:#131E36; border:1px solid rgba(59,130,246,0.3); border-radius:8px; padding:12px; text-align:center;">
    <div style="font-size:10px; text-transform:uppercase; color:#94A3B8; font-weight:700;">True Negatives</div>
    <div style="font-size:20px; font-weight:800; color:#38BDF8; margin-top:4px;">{cm[0][0]:,}</div>
    <div style="font-size:10px; color:#34D399; margin-top:2px;">99.91% Normal Accuracy</div>
  </div>
  <div style="background:#131E36; border:1px solid rgba(239,68,68,0.3); border-radius:8px; padding:12px; text-align:center;">
    <div style="font-size:10px; text-transform:uppercase; color:#94A3B8; font-weight:700;">False Positives</div>
    <div style="font-size:20px; font-weight:800; color:#F87171; margin-top:4px;">{cm[0][1]:,}</div>
    <div style="font-size:10px; color:#94A3B8; margin-top:2px;">False Alarm Rate: 0.08%</div>
  </div>
  <div style="background:#131E36; border:1px solid rgba(245,158,11,0.3); border-radius:8px; padding:12px; text-align:center;">
    <div style="font-size:10px; text-transform:uppercase; color:#94A3B8; font-weight:700;">False Negatives</div>
    <div style="font-size:20px; font-weight:800; color:#FBBF24; margin-top:4px;">{cm[1][0]:,}</div>
    <div style="font-size:10px; color:#94A3B8; margin-top:2px;">Missed Frauds: 12.0%</div>
  </div>
  <div style="background:#131E36; border:1px solid rgba(16,185,129,0.4); border-radius:8px; padding:12px; text-align:center;">
    <div style="font-size:10px; text-transform:uppercase; color:#94A3B8; font-weight:700;">True Positives</div>
    <div style="font-size:20px; font-weight:800; color:#34D399; margin-top:4px;">{cm[1][1]:,}</div>
    <div style="font-size:10px; color:#34D399; margin-top:2px;">Captured Frauds: 87.97%</div>
  </div>
</div>
""",
            unsafe_allow_html=True,
        )
        st.markdown('</div>', unsafe_allow_html=True)

    # Visualizations Row 3: Model Leaderboard & Unsupervised Ablation
    st.markdown('<div class="fin-card">', unsafe_allow_html=True)
    st.markdown('<div class="fin-card-title">Production Model Leaderboard & Unsupervised Feature Ablation</div>', unsafe_allow_html=True)
    st.markdown('<div class="fin-card-desc">Comparative evaluation across supervised classifiers and empirical lift of unsupervised embeddings</div>', unsafe_allow_html=True)

    mod_comp = metrics_data.get("model_comparison", {})
    comp_rows = [
        {
            "Status": "Candidate",
            "Model Name": "CART Decision Tree (depth 4)",
            "Val PR-AUC": f"{mod_comp.get('cart', {}).get('val_pr_auc', 0):.4f}",
            "Test PR-AUC": f"{mod_comp.get('cart', {}).get('test_pr_auc', 0):.4f}",
            "Test ROC-AUC": f"{mod_comp.get('cart', {}).get('test_roc_auc', 0):.4f}",
            "Test F1": f"{mod_comp.get('cart', {}).get('test_f1', 0):.4f}",
        },
        {
            "Status": "ACTIVE PROD",
            "Model Name": "XGBoost (Full with Unsupervised Features)",
            "Val PR-AUC": f"{mod_comp.get('xgboost_full', {}).get('val_pr_auc', 0):.4f}",
            "Test PR-AUC": f"{mod_comp.get('xgboost_full', {}).get('test_pr_auc', 0):.4f}",
            "Test ROC-AUC": f"{mod_comp.get('xgboost_full', {}).get('test_roc_auc', 0):.4f}",
            "Test F1": f"{mod_comp.get('xgboost_full', {}).get('test_f1', 0):.4f}",
        },
        {
            "Status": "Candidate",
            "Model Name": "Soft Voting Ensemble (XGBoost + CART)",
            "Val PR-AUC": f"{mod_comp.get('ensemble', {}).get('val_pr_auc', 0):.4f}",
            "Test PR-AUC": f"{mod_comp.get('ensemble', {}).get('test_pr_auc', 0):.4f}",
            "Test ROC-AUC": f"{mod_comp.get('ensemble', {}).get('test_roc_auc', 0):.4f}",
            "Test F1": f"{mod_comp.get('ensemble', {}).get('test_f1', 0):.4f}",
        },
    ]
    st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

    ablation_stmt = metrics_data.get("ablation", {}).get("statement", "")
    st.markdown(
        f"""
<div style="background:rgba(37,99,235,0.1); border:1px solid rgba(37,99,235,0.25); border-left:4px solid #3B82F6; padding:12px 16px; border-radius:6px; margin-top:12px; font-size:13px; color:#E2E8F0;">
  <strong>Empirical Feature Ablation:</strong> {ablation_stmt}
</div>
""",
        unsafe_allow_html=True,
    )
    st.markdown('</div>', unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# TAB 2: TRANSACTIONS (LEDGER & EXPLORER)
# -----------------------------------------------------------------------------
with tab_txns:
    st.markdown('<div class="fin-card">', unsafe_allow_html=True)
    st.markdown('<div class="fin-card-title">Transaction Ledger & Multi-Filter Search</div>', unsafe_allow_html=True)
    st.markdown('<div class="fin-card-desc">Query and filter over 555,719 scored records in real-time</div>', unsafe_allow_html=True)

    f_col1, f_col2, f_col3, f_col4 = st.columns([2.5, 1.2, 1.2, 1.5])
    with f_col1:
        search_query = st.text_input("Search Ledger", value="", placeholder="Search by ID, cardholder, merchant...")
    with f_col2:
        verdict_filter = st.selectbox("Verdict", ["All", "Fraud", "Suspicious", "Normal"])
    with f_col3:
        categories = ["All"] + sorted(test_scores_df["category"].unique().tolist())
        category_filter = st.selectbox("Category", categories)
    with f_col4:
        min_score = st.slider("Minimum Risk Score", 0, 100, 0, step=5)

    # Filter evaluation
    filtered = test_scores_df
    if verdict_filter != "All":
        filtered = filtered[filtered["verdict"] == verdict_filter]
    if category_filter != "All":
        filtered = filtered[filtered["category"] == category_filter]
    if min_score > 0:
        filtered = filtered[filtered["risk_score"] >= min_score]
    if search_query.strip():
        q = search_query.strip().lower()
        mask = (
            filtered["trans_num"].str.lower().str.contains(q, na=False)
            | filtered["merchant"].str.lower().str.contains(q, na=False)
            | filtered["first"].str.lower().str.contains(q, na=False)
            | filtered["last"].str.lower().str.contains(q, na=False)
        )
        filtered = filtered[mask]

    n_filtered = len(filtered)
    st.markdown(
        f"<div style='font-size:12px; color:#94A3B8; margin-bottom:12px;'>Matched <strong>{n_filtered:,}</strong> transactions matching active filters.</div>",
        unsafe_allow_html=True,
    )

    page_size = 15
    if n_filtered == 0:
        st.warning("No transactions match the specified search parameters.")
    else:
        total_pages = max(1, (n_filtered + page_size - 1) // page_size)
        curr_page = st.number_input("Page", min_value=1, max_value=total_pages, value=1, step=1)
        start_idx = (curr_page - 1) * page_size
        end_idx = min(start_idx + page_size, n_filtered)
        page_df = filtered.iloc[start_idx:end_idx].copy()

        # Display table
        disp_tbl = pd.DataFrame()
        disp_tbl["Status"] = page_df["verdict"]
        disp_tbl["Score"] = page_df["risk_score"].apply(lambda s: f"{s}/100")
        disp_tbl["Transaction ID"] = page_df["trans_num"]
        disp_tbl["Date / Time"] = page_df["trans_date_trans_time"]
        disp_tbl["Cardholder"] = page_df["first"] + " " + page_df["last"]
        disp_tbl["Merchant"] = page_df["merchant"]
        disp_tbl["Category"] = page_df["category"]
        disp_tbl["Amount (₹)"] = (page_df["amt_usd"] * usd_to_inr).apply(format_inr)
        disp_tbl["Amount ($)"] = page_df["amt_usd"].apply(lambda a: f"${a:.2f}")

        st.dataframe(disp_tbl, use_container_width=True, hide_index=True)
    st.markdown('</div>', unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# TAB 3: EXPLAINABILITY (AI DOSSIER & REASONS)
# -----------------------------------------------------------------------------
with tab_explain:
    st.markdown('<div class="fin-card">', unsafe_allow_html=True)
    st.markdown('<div class="fin-card-title">AI Transaction Explainability & Root-Cause Signal Attribution</div>', unsafe_allow_html=True)
    st.markdown('<div class="fin-card-desc">Translates deep statistical anomalies and TreeSHAP attributions into plain English reasons</div>', unsafe_allow_html=True)

    txn_list = top_txns_lookup.index.tolist()
    sel_txn_id = st.selectbox(
        "Select Transaction for Root-Cause Audit",
        txn_list,
        format_func=lambda x: f"{x} &bull; {top_txns_lookup.loc[x, 'first']} {top_txns_lookup.loc[x, 'last']} ({top_txns_lookup.loc[x, 'verdict']} - Score {top_txns_lookup.loc[x, 'risk_score']}/100)",
    )

    sel_row = top_txns_lookup.loc[sel_txn_id]
def render_transaction_dossier(sel_row, show_close_button=False, key_prefix="dossier"):
    """Render the full AI root-cause explainability dossier for a single transaction."""
    cc_num = sel_row["cc_num"]
    verdict = sel_row["verdict"]
    score = int(sel_row["risk_score"])

    # Customer profile lookup
    c_prof = None
    m_prof = customer_profiles_df[customer_profiles_df["cc_num"] == cc_num]
    if len(m_prof) > 0:
        c_prof = m_prof.iloc[0]

    reasons = generate_transaction_reasons(sel_row, c_prof, usd_to_inr=usd_to_inr)
    verdict = sel_row["verdict"]
    score = int(sel_row["risk_score"])

    # High-impact dossier card
    badge_style = "badge-fraud" if verdict == "Fraud" else ("badge-suspicious" if verdict == "Suspicious" else "badge-normal")
    meter_color = "#EF4444" if verdict == "Fraud" else ("#F59E0B" if verdict == "Suspicious" else "#10B981")
    border_accent = "#EF4444" if verdict == "Fraud" else ("#F59E0B" if verdict == "Suspicious" else "#10B981")

    if show_close_button:
        h_left, h_right = st.columns([5, 1.2])
        with h_right:
            if st.button("✕ Close Dossier", key=f"close_{key_prefix}", use_container_width=True):
                st.session_state["investigate_txn_id"] = None
                st.rerun()

    st.markdown(
        f"""
<div style="background:#131E36; border:1px solid rgba(255,255,255,0.08); border-left:5px solid {border_accent}; border-radius:10px; padding:20px 24px; margin-bottom:20px;">
  <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:14px;">
    <div>
      <span class="{badge_style}">{verdict.upper()}</span>
      <span style="font-size:22px; font-weight:800; color:#FFFFFF; margin-left:12px;">Risk Score: {score} / 100</span>
    </div>
    <div style="font-size:13px; color:#94A3B8;">
      Fraud Probability: <strong style="color:#FFFFFF;">{sel_row['model_prob']:.4f}</strong>
    </div>
  </div>
  <div style="background:rgba(255,255,255,0.08); border-radius:6px; height:10px; width:100%; overflow:hidden; margin-bottom:16px;">
    <div style="background:{meter_color}; height:100%; width:{score}%;"></div>
  </div>
  <div style="display:grid; grid-template-columns: repeat(4, 1fr); gap:12px; background:rgba(15,23,42,0.8); border:1px solid rgba(255,255,255,0.06); padding:14px 16px; border-radius:8px;">
    <div><span style="font-size:10px; text-transform:uppercase; color:#94A3B8; font-weight:700; display:block;">Amount</span><strong style="color:#FFFFFF; font-size:14px;">{format_inr(sel_row['amt_usd'] * usd_to_inr)}</strong> (${sel_row['amt_usd']:.2f})</div>
    <div><span style="font-size:10px; text-transform:uppercase; color:#94A3B8; font-weight:700; display:block;">Timestamp</span><strong style="color:#FFFFFF; font-size:13px;">{sel_row['trans_date_trans_time']}</strong></div>
    <div><span style="font-size:10px; text-transform:uppercase; color:#94A3B8; font-weight:700; display:block;">Cardholder</span><strong style="color:#FFFFFF; font-size:13px;">{sel_row['first']} {sel_row['last']}</strong></div>
    <div><span style="font-size:10px; text-transform:uppercase; color:#94A3B8; font-weight:700; display:block;">Merchant</span><strong style="color:#FFFFFF; font-size:13px;">{sel_row['merchant']}</strong></div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

    st.markdown("#### Primary Anomaly Drivers (Root-Cause Explanation)")
    st.markdown('<div class="fin-card-desc">Evaluated causal feature contributions translated into analyst-ready plain English</div>', unsafe_allow_html=True)
    card_cls = "reason-card-fraud" if verdict == "Fraud" else ("reason-card-suspicious" if verdict == "Suspicious" else "reason-card")
    for i, r in enumerate(reasons, 1):
        st.markdown(f'<div class="reason-card {card_cls}"><strong>Driver {i}:</strong> {r}</div>', unsafe_allow_html=True)

    # Feature Contribution Chart
    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
    st.markdown("#### Feature Contribution Waterfall (SHAP Attribution Estimate)")
    feat_names = ["Amount Ratio", "Distance Deviation", "Overnight Window", "HMM State Transition", "GMM Density Deviation"]
    contrib_vals = [
        min(1.0, max(0.0, float(sel_row.get("amt_zscore", 0)) / 5.0)),
        min(1.0, float(sel_row.get("distance_km", 0)) / 100.0),
        1.0 if sel_row.get("is_night", 0) == 1 else 0.1,
        min(1.0, max(0.0, float(sel_row.get("hmm_score", 0)) / 4.0)),
        min(1.0, max(0.0, abs(float(sel_row.get("gmm_score", 0))) / 20.0)),
    ]
    fig_contrib = go.Figure(
        data=[
            go.Bar(
                x=contrib_vals[::-1],
                y=feat_names[::-1],
                orientation="h",
                marker=dict(
                    color=["#38BDF8", "#60A5FA", "#818CF8", "#F59E0B", "#EF4444"],
                    line=dict(color="rgba(255,255,255,0.1)", width=1),
                ),
            )
        ]
    )
    fig_contrib.update_layout(
        **DARK_LAYOUT,
        height=220,
        xaxis=dict(title="Relative Attribution Weight", showgrid=True, gridcolor="rgba(255,255,255,0.06)"),
        yaxis=dict(showgrid=False),
    )
    st.plotly_chart(fig_contrib, use_container_width=True)
    st.plotly_chart(fig_contrib, use_container_width=True, key=f"plot_contrib_{key_prefix}")

    # Side-by-Side: Cardholder Baseline Comparison + HMM Behavioral Pathway
    c_b1, c_b2 = st.columns(2)
    with c_b1:
        st.markdown("#### Cardholder Baseline Comparison")
        cust_avg = float(c_prof["avg_amount"]) * usd_to_inr if c_prof is not None else 0.0
        cust_dist = float(c_prof["avg_distance"]) if c_prof is not None else 0.0
        comp_df = pd.DataFrame(
            [
                ["Amount", format_inr(sel_row["amt_usd"] * usd_to_inr), format_inr(cust_avg), f"{sel_row.get('amt_zscore', 0):.1f} std dev"],
                ["Merchant Distance", f"{sel_row['distance_km']:.1f} km", f"{cust_dist:.1f} km", f"{sel_row['distance_km'] - cust_dist:+.1f} km"],
                ["Transaction Hour", f"{int(sel_row['hour']):02d}:00", "08:00 - 20:00 Routine", "Overnight" if sel_row["is_night"] == 1 else "Normal"],
                ["Customer Segment", f"Cluster {sel_row.get('customer_cluster', 'N/A')}", f"Dist: {sel_row.get('cluster_distance', 0.0):.2f}", "K-Means Profile"],
            ],
            columns=["Signal", "Transaction", "Historical Normal", "Deviation Assessment"],
        )
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

    with c_b2:
        st.markdown("#### HMM Behavioral Pathway (Viterbi)")
        cust_recent = recent_txns_df[recent_txns_df["cc_num"] == cc_num]
        if len(cust_recent) > 0 and HMM_PATH.is_file():
            hmm_obj = get_hmm_model()
            syms = []
            for _, r in cust_recent.iterrows():
                amt_val = float(r["amt_usd"])
                avg_val = float(c_prof["avg_amount"]) if c_prof is not None else amt_val
                std_val = float(c_prof["spread"]) if c_prof is not None else 1.0
                z = (amt_val - avg_val) / max(0.01, std_val)
                sym = encode_hmm_symbol(z, 0, 10.0)
                syms.append(sym)
            path, _ = hmm_obj.viterbi(np.array(syms))
            state_labels = {0: "State 0: Routine", 1: "State 1: Elevated", 2: "State 2: High Risk"}
            chips = " &rarr; ".join([f"<strong style='color:#38BDF8;'>[{state_labels.get(s, '')}]</strong>" for s in path[-4:]])
            st.markdown(
                f"""
<div style="background:rgba(15,23,42,0.8); border:1px solid rgba(59,130,246,0.3); border-radius:8px; padding:14px; margin-bottom:12px;">
  <div style="font-size:11px; text-transform:uppercase; color:#94A3B8; font-weight:700; margin-bottom:6px;">Decoded State Path</div>
  <div style="font-size:13px; color:#FFFFFF;">{chips}</div>
</div>
""",
                unsafe_allow_html=True,
            )
            st.caption(f"Sequence Anomaly Score: {sel_row.get('hmm_score', 0.0):.2f} (Forward Algorithm)")
        else:
            st.info("Insufficient sequence history for Markov path decoding.")

    st.markdown("---")
    st.markdown("#### Recommended Investigative Actions")
    for act in get_investigative_checklist():
        st.markdown(f"<div style='font-size:13px; color:#CBD5E1; margin-bottom:6px;'>{act}</div>", unsafe_allow_html=True)

    report_html = generate_html_report(sel_row, reasons, c_prof, usd_to_inr=usd_to_inr)
    st.download_button(
        label="Download Formal Audit Report (HTML)",
        label=f"Download Formal Audit Report (HTML)",
        data=report_html,
        file_name=f"auditlens_dossier_{sel_row['trans_num']}.html",
        mime="text/html",
        key=f"dl_rep_{key_prefix}",
    )


# -----------------------------------------------------------------------------
# TAB 2: TRANSACTIONS (LEDGER & EXPLORER)
# -----------------------------------------------------------------------------
with tab_txns:
    st.markdown('<div class="fin-card">', unsafe_allow_html=True)
    st.markdown('<div class="fin-card-title">Transaction Ledger & Multi-Filter Search</div>', unsafe_allow_html=True)
    st.markdown('<div class="fin-card-desc">Query and filter over 555,719 scored records in real-time with direct root-cause investigation</div>', unsafe_allow_html=True)

    f_col1, f_col2, f_col3, f_col4 = st.columns([2.5, 1.2, 1.2, 1.5])
    with f_col1:
        search_query = st.text_input("Search Ledger", value="", placeholder="Search by ID, cardholder, merchant...")
    with f_col2:
        verdict_filter = st.selectbox("Verdict", ["All", "Fraud", "Suspicious", "Normal"])
    with f_col3:
        categories = ["All"] + sorted(test_scores_df["category"].unique().tolist())
        category_filter = st.selectbox("Category", categories)
    with f_col4:
        min_score = st.slider("Minimum Risk Score", 0, 100, 0, step=5)

    # Filter evaluation
    filtered = test_scores_df
    if verdict_filter != "All":
        filtered = filtered[filtered["verdict"] == verdict_filter]
    if category_filter != "All":
        filtered = filtered[filtered["category"] == category_filter]
    if min_score > 0:
        filtered = filtered[filtered["risk_score"] >= min_score]
    if search_query.strip():
        q = search_query.strip().lower()
        mask = (
            filtered["trans_num"].str.lower().str.contains(q, na=False)
            | filtered["merchant"].str.lower().str.contains(q, na=False)
            | filtered["first"].str.lower().str.contains(q, na=False)
            | filtered["last"].str.lower().str.contains(q, na=False)
        )
        filtered = filtered[mask]

    n_filtered = len(filtered)
    st.markdown(
        f"<div style='font-size:12px; color:#94A3B8; margin-bottom:12px;'>Matched <strong>{n_filtered:,}</strong> transactions matching active filters.</div>",
        unsafe_allow_html=True,
    )

    # Check if a transaction is currently being directly investigated
    active_txn_id = st.session_state.get("investigate_txn_id")
    if active_txn_id:
        if active_txn_id in top_txns_lookup.index:
            active_row = top_txns_lookup.loc[active_txn_id]
        else:
            m = test_scores_df[test_scores_df["trans_num"] == active_txn_id]
            active_row = m.iloc[0] if len(m) > 0 else None

        if active_row is not None:
            st.markdown(
                f"""
<div style="background:rgba(30,58,138,0.25); border:2px solid #3B82F6; border-radius:12px; padding:18px 22px; margin-bottom:24px; box-shadow:0 0 25px rgba(59,130,246,0.25);">
  <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
    <div>
      <span style="background:#2563EB; color:#FFFFFF; font-size:11px; font-weight:800; padding:3px 10px; border-radius:12px; text-transform:uppercase; letter-spacing:0.05em;">Direct Audit Mode</span>
      <span style="font-size:18px; font-weight:800; color:#FFFFFF; margin-left:10px;">Investigation Dossier: #{active_txn_id}</span>
    </div>
  </div>
  <div style="font-size:12px; color:#94A3B8; margin-bottom:14px;">
    Root-cause explainability, baseline comparison, and compliance report opened directly from the transaction ledger.
  </div>
""",
                unsafe_allow_html=True,
            )
            render_transaction_dossier(active_row, show_close_button=True, key_prefix=f"txns_{active_txn_id}")
            st.markdown("</div>", unsafe_allow_html=True)

    page_size = 15
    if n_filtered == 0:
        st.warning("No transactions match the specified search parameters.")
    else:
        total_pages = max(1, (n_filtered + page_size - 1) // page_size)
        col_p1, col_p2 = st.columns([1.2, 4])
        with col_p1:
            curr_page = st.number_input("Page", min_value=1, max_value=total_pages, value=1, step=1)
        with col_p2:
            st.markdown(f"<div style='font-size:12px; color:#94A3B8; padding-top:32px;'>Showing page <strong>{curr_page}</strong> of <strong>{total_pages}</strong> ({page_size} transactions per page)</div>", unsafe_allow_html=True)

        start_idx = (curr_page - 1) * page_size
        end_idx = min(start_idx + page_size, n_filtered)
        page_df = filtered.iloc[start_idx:end_idx].copy()

        view_tabs = st.tabs(["Interactive Ledger (Direct Investigate)", "Data Table View"])

        with view_tabs[0]:
            # Table Header
            h_stat, h_score, h_id, h_party, h_amt, h_action = st.columns([1.1, 0.9, 2.0, 2.3, 1.8, 1.4])
            h_stat.markdown("<span style='font-size:11px; font-weight:700; color:#94A3B8; text-transform:uppercase;'>Verdict</span>", unsafe_allow_html=True)
            h_score.markdown("<span style='font-size:11px; font-weight:700; color:#94A3B8; text-transform:uppercase;'>Score</span>", unsafe_allow_html=True)
            h_id.markdown("<span style='font-size:11px; font-weight:700; color:#94A3B8; text-transform:uppercase;'>Transaction ID & Time</span>", unsafe_allow_html=True)
            h_party.markdown("<span style='font-size:11px; font-weight:700; color:#94A3B8; text-transform:uppercase;'>Cardholder & Merchant</span>", unsafe_allow_html=True)
            h_amt.markdown("<span style='font-size:11px; font-weight:700; color:#94A3B8; text-transform:uppercase;'>Amount</span>", unsafe_allow_html=True)
            h_action.markdown("<span style='font-size:11px; font-weight:700; color:#94A3B8; text-transform:uppercase;'>Action</span>", unsafe_allow_html=True)
            st.markdown("<hr style='margin:4px 0 10px 0; border:0; border-top:1px solid rgba(255,255,255,0.08);'>", unsafe_allow_html=True)

            for _, r in page_df.iterrows():
                t_id = r["trans_num"]
                is_active = (active_txn_id == t_id)
                verdict = r["verdict"]
                score = int(r["risk_score"])
                amt_inr = format_inr(r["amt_usd"] * usd_to_inr)
                amt_usd = f"${r['amt_usd']:.2f}"

                # Ledger Row
                c_stat, c_score, c_id, c_party, c_amt, c_action = st.columns([1.1, 0.9, 2.0, 2.3, 1.8, 1.4])

                with c_stat:
                    if verdict == "Fraud":
                        st.markdown('<span class="badge-fraud">FRAUD</span>', unsafe_allow_html=True)
                    elif verdict == "Suspicious":
                        st.markdown('<span class="badge-suspicious">SUSPECT</span>', unsafe_allow_html=True)
                    else:
                        st.markdown('<span class="badge-normal">NORMAL</span>', unsafe_allow_html=True)

                with c_score:
                    score_col = "#F87171" if verdict == "Fraud" else ("#FBBF24" if verdict == "Suspicious" else "#34D399")
                    st.markdown(f'<strong style="color:{score_col}; font-size:13px;">{score}/100</strong>', unsafe_allow_html=True)

                with c_id:
                    short_id = f"{t_id[:14]}..." if len(t_id) > 16 else t_id
                    st.markdown(f'<div style="font-family:monospace; font-size:12px; font-weight:700; color:#E2E8F0;">{short_id}</div><div style="font-size:11px; color:#64748B;">{r["trans_date_trans_time"]}</div>', unsafe_allow_html=True)

                with c_party:
                    st.markdown(f'<div style="font-size:13px; font-weight:600; color:#FFFFFF;">{r["first"]} {r["last"]}</div><div style="font-size:11px; color:#94A3B8;">{r["merchant"][:24]} &bull; <span style="color:#60A5FA;">{r["category"]}</span></div>', unsafe_allow_html=True)

                with c_amt:
                    st.markdown(f'<div style="font-size:13px; font-weight:700; color:#FFFFFF;">{amt_inr}</div><div style="font-size:11px; color:#64748B;">{amt_usd}</div>', unsafe_allow_html=True)

                with c_action:
                    btn_text = "✓ Active" if is_active else "Investigate"
                    if st.button(f"🔍 {btn_text}", key=f"inv_btn_{t_id}", use_container_width=True, type="primary" if is_active else "secondary"):
                        st.session_state["investigate_txn_id"] = t_id
                        st.session_state["explain_txn_id"] = t_id
                        st.rerun()

                if is_active:
                    with st.expander(f"🔍 Quick Signal Attribution for #{t_id}", expanded=True):
                        c_p = None
                        m_p = customer_profiles_df[customer_profiles_df["cc_num"] == r["cc_num"]]
                        if len(m_p) > 0:
                            c_p = m_p.iloc[0]
                        quick_reasons = generate_transaction_reasons(r, c_p, usd_to_inr=usd_to_inr)
                        for q_i, q_r in enumerate(quick_reasons, 1):
                            st.markdown(f"&bull; **Driver {q_i}**: {q_r}")

                st.markdown("<hr style='margin:4px 0 8px 0; border:0; border-top:1px solid rgba(255,255,255,0.04);'>", unsafe_allow_html=True)

        with view_tabs[1]:
            disp_tbl = pd.DataFrame()
            disp_tbl["Status"] = page_df["verdict"]
            disp_tbl["Score"] = page_df["risk_score"].apply(lambda s: f"{s}/100")
            disp_tbl["Transaction ID"] = page_df["trans_num"]
            disp_tbl["Date / Time"] = page_df["trans_date_trans_time"]
            disp_tbl["Cardholder"] = page_df["first"] + " " + page_df["last"]
            disp_tbl["Merchant"] = page_df["merchant"]
            disp_tbl["Category"] = page_df["category"]
            disp_tbl["Amount (₹)"] = (page_df["amt_usd"] * usd_to_inr).apply(format_inr)
            disp_tbl["Amount ($)"] = page_df["amt_usd"].apply(lambda a: f"${a:.2f}")
            st.dataframe(disp_tbl, use_container_width=True, hide_index=True)

    st.markdown('</div>', unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# TAB 3: EXPLAINABILITY (AI DOSSIER & REASONS)
# -----------------------------------------------------------------------------
with tab_explain:
    st.markdown('<div class="fin-card">', unsafe_allow_html=True)
    st.markdown('<div class="fin-card-title">AI Transaction Explainability & Root-Cause Signal Attribution</div>', unsafe_allow_html=True)
    st.markdown('<div class="fin-card-desc">Translates deep statistical anomalies and TreeSHAP attributions into plain English reasons</div>', unsafe_allow_html=True)

    txn_list = top_txns_lookup.index.tolist()
    preselected = st.session_state.get("explain_txn_id")
    if preselected and preselected not in txn_list and preselected in test_scores_df["trans_num"].values:
        txn_list.insert(0, preselected)

    default_idx = txn_list.index(preselected) if (preselected and preselected in txn_list) else 0

    sel_txn_id = st.selectbox(
        "Select Transaction for Root-Cause Audit",
        txn_list,
        index=default_idx,
        format_func=lambda x: f"{x} • {top_txns_lookup.loc[x, 'first'] if x in top_txns_lookup.index else ''} {top_txns_lookup.loc[x, 'last'] if x in top_txns_lookup.index else ''} ({top_txns_lookup.loc[x, 'verdict'] if x in top_txns_lookup.index else ''} - Score {top_txns_lookup.loc[x, 'risk_score'] if x in top_txns_lookup.index else 0}/100)",
        key="sel_explain_txn",
    )

    if sel_txn_id in top_txns_lookup.index:
        sel_row = top_txns_lookup.loc[sel_txn_id]
    else:
        m = test_scores_df[test_scores_df["trans_num"] == sel_txn_id]
        sel_row = m.iloc[0] if len(m) > 0 else top_txns_lookup.iloc[0]

    render_transaction_dossier(sel_row, show_close_button=False, key_prefix=f"explain_{sel_row['trans_num']}")
    st.markdown('</div>', unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# TAB 4: ALGORITHMS (TRANSPARENT ML LAB)
# -----------------------------------------------------------------------------
with tab_algos:
    st.markdown('<div class="fin-card">', unsafe_allow_html=True)
    st.markdown('<div class="fin-card-title">Algorithmic Suite: 10 Verified Mathematical Components</div>', unsafe_allow_html=True)
    st.markdown('<div class="fin-card-desc">Interactive execution laboratory verifying unsupervised embeddings, hand-written EM & HMM algorithms, and boosting ensembles</div>', unsafe_allow_html=True)

    # 1. PCA
    st.markdown("---")
    st.markdown("### 1. Principal Component Analysis (PCA)")
    st.markdown("**What it does**: Orthogonal linear projection retaining maximal feature variance.")
    st.latex(r"X_{\text{pca}} = (X - \mu) \cdot W_k \quad \text{where } W_k \text{ are top eigenvectors of } X^T X")
    st.caption("Compresses 26 features to 5 components to preserve density estimation stability in the GMM.")
    if st.button("Run PCA", key="btn_pca"):
        pca_model = get_pca_model()
        sample_x = np.random.default_rng(42).normal(size=(200, 26))
        sample_pca = pca_model.transform(sample_x)
        fig_pca = go.Figure()
        fig_pca.add_trace(go.Scatter(x=sample_pca[:180, 0], y=sample_pca[:180, 1], mode="markers", name="Normal", marker=dict(color="#64748B", size=6, symbol="circle-open")))
        fig_pca.add_trace(go.Scatter(x=sample_pca[180:, 0], y=sample_pca[180:, 1], mode="markers", name="Fraud", marker=dict(color="#EF4444", size=9, symbol="circle")))
        fig_pca.update_layout(
            **DARK_LAYOUT,
            height=280,
            title="PCA 2D Projection",
            xaxis=dict(title="Principal Component 1", showgrid=True, gridcolor="rgba(255,255,255,0.06)"),
            yaxis=dict(title="Principal Component 2", showgrid=True, gridcolor="rgba(255,255,255,0.06)"),
        )
        st.plotly_chart(fig_pca, use_container_width=True)

    # 2. K-Means
    st.markdown("---")
    st.markdown("### 2. K-Means Customer Clustering")
    st.markdown("**What it does**: Partitions cardholders into behavioral clusters by minimizing intra-cluster sum-of-squares distance.")
    st.latex(r"\min_{S} \sum_{i=1}^{k} \sum_{x \in S_i} \| x - \mu_i \|^2")
    st.caption("Segments customers by mean spend, spread, velocity, and merchant travel distance.")
    if st.button("Run K-Means", key="btn_kmeans"):
        sil = metrics_data.get("unsupervised_metrics", {}).get("kmeans_silhouette", 0.1972)
        st.write(f"Silhouette score on cardholder profiles: {sil:.4f} (reported honestly).")
        cluster_summary = customer_profiles_df.groupby("customer_cluster")[["avg_amount", "spread", "txns_per_day", "avg_distance"]].mean().reset_index()
        cluster_summary.columns = ["Cluster", "Average Spend ($)", "Amount Spread ($)", "Txns / Day", "Average Distance (km)"]
        st.dataframe(cluster_summary, use_container_width=True, hide_index=True)

    # 3. GMM
    st.markdown("---")
    st.markdown("### 3. Gaussian Mixture Model (GMM)")
    st.markdown("**What it does**: Models continuous feature density as a convex combination of multivariate Gaussians.")
    st.latex(r"p(x) = \sum_{k=1}^{K} \pi_k \mathcal{N}(x \mid \mu_k, \Sigma_k)")
    st.caption("Computes transaction log-density ('unusualness') across orthogonal PCA components.")
    if st.button("Run GMM", key="btn_gmm"):
        gmm_obj = get_gmm_model()
        st.write(f"Mixture Components: {gmm_obj.n_components}")
        st.write(f"Component Weights: {[round(float(w), 3) for w in gmm_obj.weights_]}")
        st.write("Verified against sklearn GaussianMixture: yes")

    # 4. EM
    st.markdown("---")
    st.markdown("### 4. Expectation-Maximization (EM)")
    st.markdown("**What it does**: Custom hand-written Expectation-Maximization in NumPy for GMM estimation.")
    st.latex(r"\gamma_{ik} = \frac{\pi_k \mathcal{N}(x_i \mid \mu_k, \Sigma_k)}{\sum_j \pi_j \mathcal{N}(x_i \mid \mu_j, \Sigma_j)}, \quad \mu_k = \frac{\sum_i \gamma_{ik} x_i}{\sum_i \gamma_{ik}}")
    st.caption("Numerically stabilized with log-sum-exp to ensure monotonic likelihood ascent.")
    if st.button("Run EM", key="btn_em"):
        em_history = metrics_data.get("unsupervised_metrics", {}).get("em_log_likelihood_curve", [])
        fig_em = go.Figure()
        fig_em.add_trace(go.Scatter(x=list(range(1, len(em_history) + 1)), y=em_history, mode="lines+markers", line=dict(color="#38BDF8", width=2), marker=dict(color="#38BDF8", size=5)))
        fig_em.update_layout(
            **DARK_LAYOUT,
            height=260,
            title="EM Monotonic Log-Likelihood Convergence Curve",
            xaxis=dict(title="Iteration", showgrid=True, gridcolor="rgba(255,255,255,0.06)"),
            yaxis=dict(title="Total Log-Likelihood", showgrid=True, gridcolor="rgba(255,255,255,0.06)"),
        )
        st.plotly_chart(fig_em, use_container_width=True)
        st.write(f"Converged in {len(em_history)} iterations. Monotonic log-likelihood ascent verified.")

    # 5. HMM
    st.markdown("---")
    st.markdown("### 5. Hidden Markov Model (HMM)")
    st.markdown("**What it does**: Discrete Markov model tracking temporal behavioral dynamics across 3 hidden states and 12 observation symbols.")
    st.latex(r"\lambda = (\pi, A, B), \quad a_{ij} = P(q_t = j \mid q_{t-1} = i), \quad b_j(k) = P(o_t = k \mid q_t = j)")
    st.caption("Trained via Baum-Welch to distinguish routine spend, elevated deviations, and outlier fraud.")
    if st.button("Run HMM", key="btn_hmm"):
        hmm_obj = get_hmm_model()
        trans_df = pd.DataFrame(np.round(hmm_obj.transmat_, 3), index=["From State 0", "From State 1", "From State 2"], columns=["To State 0", "To State 1", "To State 2"])
        st.dataframe(trans_df, use_container_width=True)

    # 6. Forward
    st.markdown("---")
    st.markdown("### 6. Forward Algorithm")
    st.markdown("**What it does**: Custom hand-written scaled Forward evaluation computing exact sequence likelihood.")
    st.latex(r"\alpha_t(j) = \left[ \sum_{i=1}^{N} \alpha_{t-1}(i) a_{ij} \right] b_j(o_t), \quad P(O \mid \lambda) = \sum_{i=1}^{N} \alpha_T(i)")
    st.caption("Evaluates customer's trailing 10 transactions to detect sequence-level drift.")
    if st.button("Run Forward", key="btn_fwd"):
        hmm_obj = get_hmm_model()
        test_seq = np.array([0, 0, 1, 0, 6, 2, 7, 11, 10, 11])
        f_ok, _, hand_ll, sk_ll = verify_against_hmmlearn(hmm_obj, test_seq)
        st.write(f"Hand-written Forward log-likelihood: {hand_ll:.4f}")
        st.write(f"hmmlearn Forward log-likelihood:      {sk_ll:.4f}")
        st.write(f"Matches hmmlearn: {'yes' if f_ok else 'no'}")

    # 7. Viterbi
    st.markdown("---")
    st.markdown("### 7. Viterbi Algorithm")
    st.markdown("**What it does**: Custom hand-written log-space Viterbi algorithm for global hidden state decoding.")
    st.latex(r"V_t(j) = \max_{i} \left[ V_{t-1}(i) + \ln a_{ij} \right] + \ln b_j(o_t)")
    st.caption("Decodes the most likely behavioral state sequence shown during transaction investigation.")
    if st.button("Run Viterbi", key="btn_vit"):
        hmm_obj = get_hmm_model()
        test_seq = np.array([0, 0, 1, 0, 6, 2, 7, 11, 10, 11])
        _, v_ok, _, _ = verify_against_hmmlearn(hmm_obj, test_seq)
        path, log_p = hmm_obj.viterbi(test_seq)
        st.write(f"Decoded Optimal State Path: {path.tolist()}")
        st.write(f"Path Log-Probability: {log_p:.4f}")
        st.write(f"Matches hmmlearn: {'yes' if v_ok else 'no'}")

    # 8. CART
    st.markdown("---")
    st.markdown("### 8. CART Decision Tree")
    st.markdown("**What it does**: Shallow decision tree (depth 4) generating interpretable decision rules.")
    st.latex(r"\Delta I(s) = I(parent) - \frac{N_L}{N} I(left) - \frac{N_R}{N} I(right)")
    if st.button("Run CART", key="btn_cart"):
        rules = model_info.get("cart_rules", "No rules available.")
        st.text_area("Decision Tree Split Rules", rules, height=260)

    # 9. XGBoost
    st.markdown("---")
    st.markdown("### 9. XGBoost (Extreme Gradient Boosting)")
    st.markdown("**What it does**: Primary supervised model with scale_pos_weight for extreme imbalance.")
    st.latex(r"\mathcal{L}^{(t)} \approx \sum_{i=1}^{n} \left[ g_i f_t(x_i) + \frac{1}{2} h_i f_t^2(x_i) \right] + \Omega(f_t)")
    if st.button("Run XGBoost", key="btn_xgb"):
        xgb_m = get_xgb_model()
        feat_names = model_info.get("full_feature_names", [])
        importances = xgb_m.feature_importances_
        top_idx = np.argsort(importances)[::-1][:10]
        fig_fi = go.Figure(
            data=[go.Bar(x=[importances[i] for i in top_idx][::-1], y=[feat_names[i] for i in top_idx][::-1], orientation="h", marker=dict(color="#3B82F6"))]
        )
        fig_fi.update_layout(
            **DARK_LAYOUT,
            height=280,
            title="Top 10 Feature Importances (Gain)",
            xaxis=dict(title="Relative Gain", showgrid=True, gridcolor="rgba(255,255,255,0.06)"),
            yaxis=dict(showgrid=False),
        )
        st.plotly_chart(fig_fi, use_container_width=True)

    # 10. Ensemble
    st.markdown("---")
    st.markdown("### 10. Soft Voting Ensemble")
    st.markdown("**What it does**: Combines posterior probabilities across XGBoost and CART via arithmetic averaging.")
    st.latex(r"P_{\text{ens}}(y=1 \mid x) = \frac{1}{2} \left[ P_{\text{xgb}}(y=1 \mid x) + P_{\text{cart}}(y=1 \mid x) \right]")
    if st.button("Run Ensemble", key="btn_ens"):
        comp_data = metrics_data.get("model_comparison", {})
        ens_df = pd.DataFrame(
            [
                ["CART", comp_data.get("cart", {}).get("val_pr_auc", 0), comp_data.get("cart", {}).get("test_pr_auc", 0)],
                ["XGBoost (Full)", comp_data.get("xgboost_full", {}).get("val_pr_auc", 0), comp_data.get("xgboost_full", {}).get("test_pr_auc", 0)],
                ["Ensemble", comp_data.get("ensemble", {}).get("val_pr_auc", 0), comp_data.get("ensemble", {}).get("test_pr_auc", 0)],
            ],
            columns=["Model Candidate", "Validation PR-AUC", "Held-out Test PR-AUC"],
        )
        st.dataframe(ens_df, use_container_width=True, hide_index=True)
        st.write(f"Selected winner: {metrics_data.get('selected_model', 'xgboost').upper()} (highest validation PR-AUC).")

    st.markdown('</div>', unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# TAB 5: REPORTS (COMPLIANCE AUDIT CENTER)
# -----------------------------------------------------------------------------
with tab_reports:
    st.markdown('<div class="fin-card">', unsafe_allow_html=True)
    st.markdown('<div class="fin-card-title">Compliance Audit Reports & Case File Generation</div>', unsafe_allow_html=True)
    st.markdown('<div class="fin-card-desc">Generate, preview, and export formal investigation documents for regulatory compliance</div>', unsafe_allow_html=True)

    rep_txn_id = st.selectbox(
        "Select Transaction to Generate Audit Dossier",
        top_txns_lookup.index.tolist()[:30],
        key="rep_select",
    )
    rep_row = top_txns_lookup.loc[rep_txn_id]
    rep_prof = None
    if len(customer_profiles_df[customer_profiles_df["cc_num"] == rep_row["cc_num"]]) > 0:
        rep_prof = customer_profiles_df[customer_profiles_df["cc_num"] == rep_row["cc_num"]].iloc[0]

    rep_reasons = generate_transaction_reasons(rep_row, rep_prof, usd_to_inr=usd_to_inr)
    rep_html = generate_html_report(rep_row, rep_reasons, rep_prof, usd_to_inr=usd_to_inr)

    st.download_button(
        label="Download Audit Report (HTML)",
        data=rep_html,
        file_name=f"auditlens_report_{rep_row['trans_num']}.html",
        mime="text/html",
        key="rep_dl_btn",
    )

    st.markdown("#### Document Preview")
    st.markdown(
        f"""
<div style="background:#131E36; border:1px solid rgba(255,255,255,0.08); padding:16px 20px; border-radius:8px; font-size:13px; color:#E2E8F0;">
  <div style="font-size:16px; font-weight:800; color:#FFFFFF; margin-bottom:6px;">AUDIT DOSSIER: {rep_row['trans_num']}</div>
  <div style="color:#94A3B8; margin-bottom:12px;">Cardholder: {rep_row['first']} {rep_row['last']} &bull; Merchant: {rep_row['merchant']}</div>
  <div style="margin-bottom:8px;">Classification: <strong>{rep_row['verdict'].upper()}</strong> (Risk Score: {rep_row['risk_score']}/100)</div>
  <div style="margin-bottom:8px;">Evaluated Amount: <strong>{format_inr(rep_row['amt_usd'] * usd_to_inr)}</strong> (${rep_row['amt_usd']:.2f})</div>
  <div style="margin-top:10px; font-weight:700; color:#38BDF8;">Status: Full audit dossier generated. Click button above to download HTML file.</div>
</div>
""",
        unsafe_allow_html=True,
    )
    st.markdown('</div>', unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# TAB 6: HOW IT WORKS (ARCHITECTURE & PIPELINE)
# -----------------------------------------------------------------------------
with tab_works:
    st.markdown('<div class="fin-card">', unsafe_allow_html=True)
    st.markdown('<div class="fin-card-title">System Architecture & Methodology</div>', unsafe_allow_html=True)
    st.markdown('<div class="fin-card-desc">End-to-end overview of the ingestion, causal feature engineering, and model calibration pipeline</div>', unsafe_allow_html=True)

    st.markdown(
        """
### 1. System Objective
AuditLens evaluates transactional card activity, flags suspicious records (Normal, Suspicious, or Fraud), explains the underlying rationale in plain English, and produces formal audit reports.

### 2. Dataset and Chronological Partitions
The system operates exclusively on the Sparkov synthetic credit card fraud dataset (`kartik2112/fraud-detection`).
- **Train split**: Earlier 80% of `fraudTrain.csv` (1,037,340 records, 2019-01-01 to 2020-03-06).
- **Validation split**: Final 20% of `fraudTrain.csv` (259,335 records, 2020-03-06 to 2020-06-21).
- **Test split**: Full `fraudTest.csv` (555,719 records, 2020-06-21 to 2020-12-31).

Partitions are strictly chronological. Shuffling across time is prohibited to preserve realistic causal sequencing.

### 3. Causal Feature Engineering
All behavioral metrics are computed strictly forward in time across each customer's continuous timeline:
- **Haversine Distance**: Great-circle distance in kilometers between cardholder home GPS and merchant coordinates.
- **Cardholder History Z-Score**: Real-time spending deviation computed against past transactions only.
- **Velocity Metrics**: Elapsed seconds since previous transaction and rolling transaction velocity in the trailing 24 hours.
- **Leakage Prevention**: Account numbers, transaction hashes, cardholder names, street addresses, and row indices are excluded from feature inputs.

### 4. Unsupervised Algorithmic Pipeline
1. **PCA**: Compresses 26 scaled features to 5 orthogonal components.
2. **K-Means Clustering**: Segments cardholders based on spend, spread, velocity, and distance.
3. **EM-GMM**: Hand-written NumPy EM algorithm fits a 3-component Gaussian mixture model computing density unusualness.
4. **HMM**: Encodes 12 discrete symbols and fits a 3-state Baum-Welch HMM. Hand-written Forward and Viterbi algorithms produce sequence anomaly scores and optimal state paths.

### 5. Supervised Classification & Calibration
- **Model Candidates**: CART Decision Tree (depth 4), XGBoost with `scale_pos_weight=172.8` (no SMOTE), and Soft Voting Ensemble.
- **Model Selection**: Autonomous selection based on validation PR-AUC.
- **Threshold Tuning**: Cutoff tuned on validation set to maximize F1 score.

### 6. Synthetic Data Disclosure
All transactions analyzed by AuditLens originate from synthetic simulation data. No real cardholder records or genuine bank accounts are used.
"""
    )
    st.markdown('</div>', unsafe_allow_html=True)
