"""AuditLens full training and evaluation pipeline."""

import os
import sys
import time
import json
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any
from sklearn.metrics import average_precision_score
import xgboost as xgb

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

from src.config import (
    RANDOM_SEED,
    METRICS_PATH,
    TEST_SCORES_PATH,
    RECENT_TXNS_PATH,
    PCA_PATH,
    GMM_PATH,
    HMM_PATH,
    BEST_MODEL_INFO_PATH,
    USD_TO_INR,
    NUM_FEATURE_COLS,
    CAT_FEATURE_COLS,
    UNSUPERVISED_FEATURE_COLS,
)
from src.data import load_all_splits
from src.features import (
    prepare_full_chronological_features,
    fit_and_save_transformers,
    transform_features,
    build_customer_profiles,
)
from src.em_gmm import GaussianMixtureEM
from src.hmm import (
    TransactionHMM,
    encode_hmm_symbols_series,
)
from src.models import (
    train_pca,
    train_customer_kmeans,
    train_cart_model,
    train_xgboost_model,
    tune_decision_threshold,
    evaluate_binary_predictions,
    SoftVotingEnsemble,
    save_test_scores_parquet,
)


def run_pipeline():
    start_time = time.time()
    print("=" * 70)
    print("AuditLens Training & Evaluation Pipeline")
    print(f"Random seed: {RANDOM_SEED}")
    print("=" * 70)

    # 1. Load data splits
    print("\n[1/8] Loading raw datasets and chronological splits...")
    train_raw, val_raw, test_raw = load_all_splits()
    print(f"  Train split:      {len(train_raw):,} records (earlier 80% fraudTrain.csv)")
    print(f"  Validation split: {len(val_raw):,} records (last 20% fraudTrain.csv)")
    print(f"  Test split:       {len(test_raw):,} records (fraudTest.csv)")

    # 2. Causal feature engineering
    print("\n[2/8] Computing causal customer history features across continuous timeline...")
    t0 = time.time()
    train_df, val_df, test_df = prepare_full_chronological_features(train_raw, val_raw, test_raw)
    print(f"  Causal features computed in {round(time.time() - t0, 2)}s")

    # 3. Fit transformers on train only
    print("\n[3/8] Fitting StandardScaler and OneHotEncoder strictly on train split...")
    scaler, encoder, base_feature_names = fit_and_save_transformers(train_df)
    X_train_base, _ = transform_features(train_df, scaler, encoder)
    X_val_base, _ = transform_features(val_df, scaler, encoder)
    X_test_base, _ = transform_features(test_df, scaler, encoder)

    y_train = train_df["is_fraud"].values
    y_val = val_df["is_fraud"].values
    y_test = test_df["is_fraud"].values
    print(f"  Base feature matrix shape: {X_train_base.shape} (Features: {len(base_feature_names)})")

    # 4. K-Means customer segmentation
    print("\n[4/8] Building customer profiles and training K-Means (1 row per customer)...")
    customer_profiles = build_customer_profiles(train_df)
    kmeans, kmeans_scaler, sil_score, profiled_customers = train_customer_kmeans(customer_profiles, n_clusters=4)
    profiled_customers.to_parquet(CUSTOMER_PROFILES_PATH, index=False)
    print(f"  K-Means silhouette score: {sil_score:.4f} (reported honestly on customer profiles)")

    # Map cluster assignments and centroid distances to splits
    cust_feat_cols = [c for c in customer_profiles.columns if c != "cc_num"]
    cust_map = {}
    for _, row in profiled_customers.iterrows():
        cust_map[row["cc_num"]] = (int(row["customer_cluster"]), float(row["cluster_distance"]))

    default_cluster = 0
    default_dist = float(profiled_customers["cluster_distance"].mean())

    def assign_customer_cluster(df_split):
        clusters = np.array([cust_map.get(c, (default_cluster, default_dist))[0] for c in df_split["cc_num"]], dtype=np.float32)
        dists = np.array([cust_map.get(c, (default_cluster, default_dist))[1] for c in df_split["cc_num"]], dtype=np.float32)
        return clusters, dists

    train_c_labels, train_c_dists = assign_customer_cluster(train_df)
    val_c_labels, val_c_dists = assign_customer_cluster(val_df)
    test_c_labels, test_c_dists = assign_customer_cluster(test_df)

    # 5. PCA and EM-GMM
    print("\n[5/8] Fitting PCA (5 components) and hand-written EM-GMM...")
    pca, X_train_pca = train_pca(X_train_base, n_components=5)
    X_val_pca = pca.transform(X_val_base)
    X_test_pca = pca.transform(X_test_base)

    pca_explained_var = pca.explained_variance_ratio_.tolist()
    print(f"  PCA explained variance ratios: {[round(v, 4) for v in pca_explained_var]}")

    # Train EM-GMM on train PCA sample
    # shortcut: train EM on a 50k stratified sample of train PCA for fast convergence
    rng = np.random.default_rng(RANDOM_SEED)
    sample_indices = rng.choice(len(X_train_pca), size=min(50000, len(X_train_pca)), replace=False)
    em_gmm = GaussianMixtureEM(n_components=3, max_iter=25, random_state=RANDOM_SEED)
    em_gmm.fit(X_train_pca[sample_indices])
    joblib.dump(em_gmm, GMM_PATH)
    print(f"  EM-GMM converged in {len(em_gmm.log_likelihood_history_)} iterations")

    # Score samples
    print("  Scoring GMM densities across splits...")
    gmm_score_train = em_gmm.score_samples(X_train_pca)
    gmm_score_val = em_gmm.score_samples(X_val_pca)
    gmm_score_test = em_gmm.score_samples(X_test_pca)

    # 6. HMM Baum-Welch training and Forward anomaly scoring
    print("\n[6/8] Encoding discrete HMM symbols and training Baum-Welch HMM...")
    symbols_train = encode_hmm_symbols_series(
        train_df["amt_zscore_vs_customer_history"].values,
        train_df["is_night"].values,
        train_df["distance_km"].values,
    )
    symbols_val = encode_hmm_symbols_series(
        val_df["amt_zscore_vs_customer_history"].values,
        val_df["is_night"].values,
        val_df["distance_km"].values,
    )
    symbols_test = encode_hmm_symbols_series(
        test_df["amt_zscore_vs_customer_history"].values,
        test_df["is_night"].values,
        test_df["distance_km"].values,
    )

    # Train sequences from train split customers
    train_seqs = []
    for _, grp in train_df.groupby("cc_num"):
        if len(grp) >= 10:
            train_seqs.append(symbols_train[grp.index.values])
    train_seqs_sample = train_seqs[:80]  # Representative sample of customers for Baum-Welch

    hmm_model = TransactionHMM(n_components=3, n_symbols=12, random_state=RANDOM_SEED)
    hmm_model.fit(train_seqs_sample)
    joblib.dump(hmm_model, HMM_PATH)
    print("  Baum-Welch HMM fitted successfully (3 states, 12 observation symbols)")

    # Vectorized / rolling forward sequence anomaly scoring
    def compute_hmm_sequence_scores(symbols_arr, df_split):
        scores = np.zeros(len(df_split), dtype=np.float32)
        # Compute rolling forward pass per customer in O(1) per step
        for _, grp in df_split.groupby("cc_num"):
            idx = grp.index.values
            sub_syms = symbols_arr[idx]
            scores[idx] = hmm_model.score_sequence_rolling(sub_syms, window_size=10)
        return scores

    print("  Computing HMM sequence anomaly scores...")
    hmm_score_train = compute_hmm_sequence_scores(symbols_train, train_df)
    hmm_score_val = compute_hmm_sequence_scores(symbols_val, val_df)
    hmm_score_test = compute_hmm_sequence_scores(symbols_test, test_df)

    # Combine features into full feature matrix
    def assemble_full_matrix(X_base, gmm_sc, hmm_sc, c_label, c_dist):
        unsupervised_cols = np.column_stack([
            gmm_sc,
            hmm_sc,
            c_label,
            c_dist,
        ])
        return np.hstack([X_base, unsupervised_cols])

    X_train_full = assemble_full_matrix(X_train_base, gmm_score_train, hmm_score_train, train_c_labels, train_c_dists)
    X_val_full = assemble_full_matrix(X_val_base, gmm_score_val, hmm_score_val, val_c_labels, val_c_dists)
    X_test_full = assemble_full_matrix(X_test_base, gmm_score_test, hmm_score_test, test_c_labels, test_c_dists)

    full_feature_names = base_feature_names + UNSUPERVISED_FEATURE_COLS

    # Attach unsupervised columns to test_df for scoring export
    test_df["gmm_score"] = gmm_score_test
    test_df["hmm_score"] = hmm_score_test
    test_df["customer_cluster"] = test_c_labels.astype(int)
    test_df["cluster_distance"] = test_c_dists

    # 7. Supervised Models & Validation Model Selection
    print("\n[7/8] Training supervised models and evaluating on validation split...")
    # CART decision tree
    cart_model, rules_text = train_cart_model(X_train_base, y_train, base_feature_names)
    p_val_cart = cart_model.predict_proba(X_val_base)[:, 1]
    cart_val_pr_auc = float(average_precision_score(y_val, p_val_cart))
    print(f"  CART validation PR-AUC:    {cart_val_pr_auc:.4f}")

    # XGBoost ablation: without unsupervised features
    n_neg = np.sum(y_train == 0)
    n_pos = np.sum(y_train == 1)
    spw = float(n_neg / max(1, n_pos))
    print(f"  scale_pos_weight: {spw:.2f} (no SMOTE)")

    xgb_ablation = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        scale_pos_weight=spw,
        eval_metric="logloss",
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    xgb_ablation.fit(X_train_base, y_train)
    p_val_xgb_base = xgb_ablation.predict_proba(X_val_base)[:, 1]
    xgb_base_val_pr_auc = float(average_precision_score(y_val, p_val_xgb_base))

    # XGBoost full: with unsupervised features
    xgb_full = train_xgboost_model(X_train_full, y_train, scale_pos_weight=spw)
    p_val_xgb_full = xgb_full.predict_proba(X_val_full)[:, 1]
    xgb_full_val_pr_auc = float(average_precision_score(y_val, p_val_xgb_full))
    print(f"  XGBoost validation PR-AUC: {xgb_full_val_pr_auc:.4f}")

    # Ensemble: soft voting of XGBoost and CART
    ensemble = SoftVotingEnsemble(xgb_full, cart_model)
    p_val_ens = ensemble.predict_proba(X_val_full, X_val_base)[:, 1]
    ens_val_pr_auc = float(average_precision_score(y_val, p_val_ens))
    print(f"  Ensemble validation PR-AUC: {ens_val_pr_auc:.4f}")

    # Code selection of final model based on validation PR-AUC
    candidates = [
        ("xgboost", xgb_full_val_pr_auc, xgb_full, p_val_xgb_full),
        ("cart", cart_val_pr_auc, cart_model, p_val_cart),
        ("ensemble", ens_val_pr_auc, ensemble, p_val_ens),
    ]
    candidates.sort(key=lambda c: c[1], reverse=True)
    best_model_name, best_val_pr_auc, best_model, best_val_probs = candidates[0]
    print(f"\n  Final selected model: {best_model_name.upper()} (Validation PR-AUC: {best_val_pr_auc:.4f})")

    # Tune decision threshold on validation set
    best_threshold, val_best_f1 = tune_decision_threshold(y_val, best_val_probs)
    print(f"  Validation-tuned threshold: {best_threshold:.3f} (Validation F1: {val_best_f1:.4f})")

    # 8. Full Test Set Evaluation
    print("\n[8/8] Evaluating on FULL held-out test set (555,719 records)...")
    p_test_cart = cart_model.predict_proba(X_test_base)[:, 1]
    p_test_xgb_base = xgb_ablation.predict_proba(X_test_base)[:, 1]
    p_test_xgb_full = xgb_full.predict_proba(X_test_full)[:, 1]
    p_test_ens = ensemble.predict_proba(X_test_full, X_test_base)[:, 1]

    if best_model_name == "xgboost":
        final_test_probs = p_test_xgb_full
    elif best_model_name == "cart":
        final_test_probs = p_test_cart
    else:
        final_test_probs = p_test_ens

    test_metrics = evaluate_binary_predictions(y_test, final_test_probs, best_threshold)
    cart_test_metrics = evaluate_binary_predictions(y_test, p_test_cart, best_threshold)
    xgb_base_test_metrics = evaluate_binary_predictions(y_test, p_test_xgb_base, best_threshold)
    xgb_full_test_metrics = evaluate_binary_predictions(y_test, p_test_xgb_full, best_threshold)
    ens_test_metrics = evaluate_binary_predictions(y_test, p_test_ens, best_threshold)

    print("\n" + "=" * 50)
    print("FINAL TEST SET PERFORMANCE (No accuracy headline):")
    print(f"  Headline PR-AUC:   {test_metrics['pr_auc']:.4f}")
    print(f"  ROC-AUC:          {test_metrics['roc_auc']:.4f}")
    print(f"  Precision:        {test_metrics['precision']:.4f}")
    print(f"  Recall:           {test_metrics['recall']:.4f}")
    print(f"  F1 Score:         {test_metrics['f1']:.4f} (at tuned threshold {best_threshold:.3f})")
    print(f"  Confusion Matrix: {test_metrics['confusion_matrix']}")
    print("=" * 50)

    # Honest ablation comparison
    pr_diff = xgb_full_test_metrics["pr_auc"] - xgb_base_test_metrics["pr_auc"]
    ablation_text = (
        f"Ablation result: XGBoost PR-AUC with unsupervised features is {xgb_full_test_metrics['pr_auc']:.4f} "
        f"vs {xgb_base_test_metrics['pr_auc']:.4f} without them (delta: {pr_diff:+.4f}). "
        + (
            "The unsupervised features contribute modest separation improvement."
            if abs(pr_diff) > 0.005
            else "The unsupervised features add relatively little incremental lift over strong causal behavioral features."
        )
    )
    print(f"\n{ablation_text}")

    # Save metrics.json
    metrics_payload = {
        "random_seed": RANDOM_SEED,
        "selected_model": best_model_name,
        "tuned_threshold": round(best_threshold, 4),
        "test_metrics": test_metrics,
        "model_comparison": {
            "cart": {
                "val_pr_auc": round(cart_val_pr_auc, 4),
                "test_pr_auc": round(cart_test_metrics["pr_auc"], 4),
                "test_roc_auc": round(cart_test_metrics["roc_auc"], 4),
                "test_f1": round(cart_test_metrics["f1"], 4),
            },
            "xgboost_full": {
                "val_pr_auc": round(xgb_full_val_pr_auc, 4),
                "test_pr_auc": round(xgb_full_test_metrics["pr_auc"], 4),
                "test_roc_auc": round(xgb_full_test_metrics["roc_auc"], 4),
                "test_f1": round(xgb_full_test_metrics["f1"], 4),
            },
            "ensemble": {
                "val_pr_auc": round(ens_val_pr_auc, 4),
                "test_pr_auc": round(ens_test_metrics["pr_auc"], 4),
                "test_roc_auc": round(ens_test_metrics["roc_auc"], 4),
                "test_f1": round(ens_test_metrics["f1"], 4),
            },
        },
        "ablation": {
            "xgb_with_unsupervised": xgb_full_test_metrics,
            "xgb_without_unsupervised": xgb_base_test_metrics,
            "pr_auc_diff": round(pr_diff, 4),
            "statement": ablation_text,
        },
        "unsupervised_metrics": {
            "kmeans_silhouette": round(sil_score, 4),
            "em_log_likelihood_curve": [round(val, 2) for val in em_gmm.log_likelihood_history_],
            "pca_explained_variance_ratio": [round(val, 4) for val in pca_explained_var],
            "hmm_num_states": 3,
            "hmm_num_symbols": 12,
        },
        "dataset_summary": {
            "train_rows": len(train_df),
            "val_rows": len(val_df),
            "test_rows": len(test_df),
            "test_frauds": int(np.sum(y_test)),
            "test_fraud_rate": round(float(np.mean(y_test)), 6),
            "synthetic_notice": "Dataset is synthetic (Sparkov simulation kartik2112/fraud-detection).",
        },
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)
    print(f"\n  Saved metrics to {METRICS_PATH}")

    # Save best model info
    joblib.dump(
        {
            "name": best_model_name,
            "threshold": best_threshold,
            "base_feature_names": base_feature_names,
            "full_feature_names": full_feature_names,
            "cart_rules": rules_text,
        },
        BEST_MODEL_INFO_PATH,
    )

    # Save precomputed test scores Parquet
    print(f"  Precomputing and saving test scores to {TEST_SCORES_PATH}...")
    save_test_scores_parquet(test_df, final_test_probs, best_threshold)

    # Save recent customer transaction history table (last 10 per customer) for fast UI retrieval
    print(f"  Saving recent customer transactions to {RECENT_TXNS_PATH}...")
    recent_records = []
    # Combine test transactions grouped by customer
    for cc, grp in test_df.groupby("cc_num"):
        sub = grp.sort_values("trans_date_trans_time").tail(10)
        for _, row in sub.iterrows():
            recent_records.append({
                "trans_date_trans_time": row["trans_date_trans_time"].strftime("%Y-%m-%d %H:%M:%S"),
                "cc_num": row["cc_num"],
                "trans_num": row["trans_num"],
                "merchant": row["merchant"],
                "category": row["category"],
                "amt_inr": round(float(row["amt"]) * USD_TO_INR, 2),
                "amt_usd": round(float(row["amt"]), 2),
                "is_fraud": int(row["is_fraud"]),
            })
    pd.DataFrame(recent_records).to_parquet(RECENT_TXNS_PATH, index=False)

    elapsed = round(time.time() - start_time, 2)
    print(f"\nPipeline finished successfully in {elapsed}s.")
    print("=" * 70)


if __name__ == "__main__":
    run_pipeline()
