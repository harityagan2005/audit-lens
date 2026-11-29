"""Machine learning models, unsupervised algorithms, ensemble, and evaluation."""

import json
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, List, Optional
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    silhouette_score,
)
import xgboost as xgb

from src.config import (
    RANDOM_SEED,
    PCA_PATH,
    KMEANS_PATH,
    KMEANS_SCALER_PATH,
    CART_PATH,
    XGB_PATH,
    BEST_MODEL_INFO_PATH,
    METRICS_PATH,
    TEST_SCORES_PATH,
    USD_TO_INR,
    DEFAULT_SUSPICIOUS_THRESHOLD,
)


class SoftVotingEnsemble:
    """Soft voting ensemble averaging predicted probabilities from XGBoost and CART."""

    def __init__(self, xgb_model: xgb.XGBClassifier, cart_model: DecisionTreeClassifier):
        self.xgb_model = xgb_model
        self.cart_model = cart_model

    def predict_proba(self, X_xgb: np.ndarray, X_cart: np.ndarray) -> np.ndarray:
        """Average predicted probabilities of positive class."""
        p_xgb = self.xgb_model.predict_proba(X_xgb)[:, 1]
        p_cart = self.cart_model.predict_proba(X_cart)[:, 1]
        p_avg = 0.5 * (p_xgb + p_cart)
        # Return 2D probability array matching sklearn convention
        return np.column_stack([1.0 - p_avg, p_avg])


def train_pca(X_train: np.ndarray, n_components: int = 5) -> Tuple[PCA, np.ndarray]:
    """Fit PCA on scaled training features and return model and 5 components."""
    pca = PCA(n_components=n_components, random_state=RANDOM_SEED)
    X_pca = pca.fit_transform(X_train)
    joblib.dump(pca, PCA_PATH)
    return pca, X_pca


def train_customer_kmeans(
    customer_profiles_df: pd.DataFrame, n_clusters: int = 4
) -> Tuple[KMeans, Any, float, pd.DataFrame]:
    """
    Train K-Means clustering on 1 row per customer.
    Features: avg_amount, spread, txns_per_day, category shares, avg_distance.
    Returns (kmeans, scaler, silhouette, profile_with_clusters).
    """
    feature_cols = [c for c in customer_profiles_df.columns if c != "cc_num"]
    X_cust = customer_profiles_df[feature_cols].values

    from sklearn.preprocessing import StandardScaler
    kmeans_scaler = StandardScaler()
    X_cust_scaled = kmeans_scaler.fit_transform(X_cust)

    kmeans = KMeans(n_clusters=n_clusters, random_state=RANDOM_SEED, n_init=10)
    cluster_labels = kmeans.fit_predict(X_cust_scaled)

    # Compute silhouette score honestly
    sil_score = float(silhouette_score(X_cust_scaled, cluster_labels))

    # Calculate distance to assigned centroid
    centroids = kmeans.cluster_centers_
    distances = np.linalg.norm(X_cust_scaled - centroids[cluster_labels], axis=1)

    result_df = customer_profiles_df.copy()
    result_df["customer_cluster"] = cluster_labels
    result_df["cluster_distance"] = distances

    joblib.dump(kmeans, KMEANS_PATH)
    joblib.dump(kmeans_scaler, KMEANS_SCALER_PATH)

    return kmeans, kmeans_scaler, sil_score, result_df


def train_cart_model(X_train: np.ndarray, y_train: np.ndarray, feature_names: List[str]) -> Tuple[DecisionTreeClassifier, str]:
    """Train CART decision tree (depth 4) with readable rules."""
    cart = DecisionTreeClassifier(
        max_depth=4,
        class_weight="balanced",
        random_state=RANDOM_SEED,
    )
    cart.fit(X_train, y_train)
    rules_text = export_text(cart, feature_names=feature_names)
    joblib.dump(cart, CART_PATH)
    return cart, rules_text


def train_xgboost_model(
    X_train: np.ndarray, y_train: np.ndarray, scale_pos_weight: float
) -> xgb.XGBClassifier:
    """Train XGBoost with scale_pos_weight (no SMOTE)."""
    model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    joblib.dump(model, XGB_PATH)
    return model


def tune_decision_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> Tuple[float, float]:
    """
    Tune the decision threshold strictly on the validation set to maximize F1 score.
    Returns (best_threshold, best_f1).
    """
    thresholds = np.linspace(0.05, 0.95, 91)
    best_th = 0.50
    best_f1 = -1.0

    for th in thresholds:
        preds = (y_prob >= th).astype(int)
        score = f1_score(y_true, preds, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_th = float(th)

    return best_th, best_f1


def evaluate_binary_predictions(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float
) -> Dict[str, Any]:
    """Compute test set evaluation metrics at specified threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    pr_auc = float(average_precision_score(y_true, y_prob))
    roc_auc = float(roc_auc_score(y_true, y_prob))
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    cm = confusion_matrix(y_true, y_pred).tolist()

    return {
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": cm,
        "threshold": threshold,
    }


def save_test_scores_parquet(
    test_df: pd.DataFrame,
    y_prob: np.ndarray,
    tuned_threshold: float,
    suspicious_threshold: float = DEFAULT_SUSPICIOUS_THRESHOLD,
):
    """
    Precompute and save risk scores and verdicts for all test transactions in Parquet format.
    Ensures zero raw CSV parsing latency during app runtime.
    """
    scores_df = pd.DataFrame()
    scores_df["trans_date_trans_time"] = test_df["trans_date_trans_time"].dt.strftime("%Y-%m-%d %H:%M:%S")
    scores_df["cc_num"] = test_df["cc_num"]
    scores_df["trans_num"] = test_df["trans_num"]
    scores_df["merchant"] = test_df["merchant"]
    scores_df["category"] = test_df["category"]
    scores_df["amt_usd"] = test_df["amt"].round(2)
    scores_df["amt_inr"] = (test_df["amt"] * USD_TO_INR).round(2)
    scores_df["distance_km"] = test_df["distance_km"].round(1)
    scores_df["hour"] = test_df["hour"]
    scores_df["is_night"] = test_df["is_night"]
    scores_df["first"] = test_df["first"]
    scores_df["last"] = test_df["last"]
    scores_df["is_fraud"] = test_df["is_fraud"]

    scores_df["model_prob"] = y_prob.round(4)
    scores_df["risk_score"] = (y_prob * 100).clip(0, 100).astype(int)

    # Risk label definitions
    verdicts = []
    for p in y_prob:
        if p >= tuned_threshold:
            verdicts.append("Fraud")
        elif p >= suspicious_threshold:
            verdicts.append("Suspicious")
        else:
            verdicts.append("Normal")

    scores_df["verdict"] = verdicts

    if "gmm_score" in test_df.columns:
        scores_df["gmm_score"] = test_df["gmm_score"].round(3)
    if "hmm_score" in test_df.columns:
        scores_df["hmm_score"] = test_df["hmm_score"].round(3)
    if "customer_cluster" in test_df.columns:
        scores_df["customer_cluster"] = test_df["customer_cluster"]
    if "cluster_distance" in test_df.columns:
        scores_df["cluster_distance"] = test_df["cluster_distance"].round(2)
    if "amt_zscore_vs_customer_history" in test_df.columns:
        scores_df["amt_zscore"] = test_df["amt_zscore_vs_customer_history"].round(2)
    if "txn_count_last_24h" in test_df.columns:
        scores_df["txn_count_24h"] = test_df["txn_count_last_24h"].astype(int)

    scores_df.to_parquet(TEST_SCORES_PATH, index=False)

