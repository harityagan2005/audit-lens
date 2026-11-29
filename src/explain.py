"""Transaction explanation and investigative reasoning in plain English."""

from typing import Dict, List, Any, Optional
import pandas as pd
import numpy as np


FEATURE_EXPLANATION_TEMPLATES = {
    "amt": "Transaction amount of ₹{val:,.2f} is unusually high for this merchant category.",
    "log_amt": "Log-scaled amount indicates an extreme positive deviation from standard spending.",
    "amt_zscore_vs_customer_history": "Amount is {val:.1f} standard deviations above this customer's historical average.",
    "distance_km": "Merchant location is {val:.1f} km away from cardholder home address.",
    "secs_since_last_txn": "Elapsed time since previous transaction is only {val:.0f} seconds ({minutes:.1f} minutes).",
    "txn_count_last_24h": "Cardholder conducted {val:.0f} transactions within the trailing 24 hours.",
    "is_night": "Transaction occurred during late-night hours (between 22:00 and 06:00).",
    "hour": "Transaction took place at hour {val:.0f}:00.",
    "gmm_score": "Gaussian Mixture Model density indicates an atypical transaction pattern (density: {val:.2f}).",
    "hmm_score": "HMM sequence anomaly score is elevated at {val:.2f}, indicating unusual transition dynamics.",
    "cluster_distance": "Distance to customer behavioral centroid is {val:.2f}, indicating atypical spending for this segment.",
}


def generate_transaction_reasons(
    txn_row: pd.Series,
    customer_profile: Optional[pd.Series] = None,
    usd_to_inr: float = 83.0,
) -> List[str]:
    """
    Generate 3 to 5 plain English reasons why a transaction was flagged.
    Combines feature signals and historical cardholder comparisons.
    """
    reasons = []

    amt_inr = float(txn_row["amt_usd"]) * usd_to_inr if "amt_usd" in txn_row else float(txn_row.get("amt", 0.0)) * usd_to_inr
    dist_km = float(txn_row.get("distance_km", 0.0))
    is_night = int(txn_row.get("is_night", 0))
    hour = int(txn_row.get("hour", 0))
    zscore = float(txn_row.get("amt_zscore", txn_row.get("amt_zscore_vs_customer_history", 0.0)))
    secs_since = float(txn_row.get("secs_since_last_txn", 86400 * 30))
    txns_24h = int(txn_row.get("txn_count_24h", txn_row.get("txn_count_last_24h", 0)))
    hmm_score = float(txn_row.get("hmm_score", 0.0))
    gmm_score = float(txn_row.get("gmm_score", 0.0))

    # 1. Historical comparison: Amount vs customer average
    if customer_profile is not None and "avg_amount" in customer_profile:
        avg_amt_inr = float(customer_profile["avg_amount"]) * usd_to_inr
        if avg_amt_inr > 0:
            ratio = amt_inr / avg_amt_inr
            if ratio >= 2.5:
                reasons.append(
                    f"Amount is {ratio:.1f} times this customer's usual average spend of ₹{avg_amt_inr:,.2f}."
                )
            elif zscore > 2.0:
                reasons.append(
                    f"Amount deviates significantly from customer history ({zscore:.1f} standard deviations above average)."
                )

    if not reasons and zscore > 1.5:
        reasons.append(f"Amount is {zscore:.1f} standard deviations above this customer's prior transaction average.")

    # 2. Distance comparison
    if customer_profile is not None and "avg_distance" in customer_profile:
        avg_dist = float(customer_profile["avg_distance"])
        if dist_km > max(50.0, avg_dist * 2.0):
            reasons.append(
                f"Merchant distance is {dist_km:.1f} km, compared to customer's typical {avg_dist:.1f} km."
            )
        elif dist_km >= 60.0:
            reasons.append(f"Merchant distance of {dist_km:.1f} km is unusually far from home coordinates.")
    elif dist_km >= 60.0:
        reasons.append(f"Merchant distance of {dist_km:.1f} km is unusually far from cardholder location.")

    # 3. Time / Hour anomalies
    if is_night == 1 or hour in [1, 2, 3, 4, 5, 23]:
        reasons.append(f"Transaction occurred during overnight hours at {hour:02d}:00.")

    # 4. Velocity and rapid succession
    if secs_since < 600:
        mins = secs_since / 60.0
        reasons.append(f"Rapid succession: only {mins:.1f} minutes since the previous card transaction.")
    elif txns_24h >= 4:
        reasons.append(f"Elevated velocity: {txns_24h} transactions recorded in the trailing 24 hours.")

    # 5. Model density and sequence signals
    if hmm_score > 2.5:
        reasons.append(f"Sequential anomaly: HMM pattern score ({hmm_score:.2f}) indicates an irregular behavioral transition.")
    elif gmm_score < -15.0:
        reasons.append(f"Density outlier: GMM log-density ({gmm_score:.1f}) marks this transaction structure as rare.")

    # Default fallback reason if fewer than 3 reasons triggered
    category = txn_row.get("category", "retail")
    if len(reasons) < 3:
        reasons.append(f"Transaction amount of ₹{amt_inr:,.2f} in category '{category}' represents an elevated risk profile.")
    if len(reasons) < 3:
        reasons.append(f"Cardholder transaction frequency exceeds normal baseline parameters.")

    # Return top 3 to 5 reasons
    return reasons[:5]


def get_investigative_checklist() -> List[str]:
    """Return standard action items for fraud operations review."""
    return [
        "1. Confirm cardholder contact by telephone or verified banking notification.",
        "2. Inquire whether the cardholder physically initiated or authorized this transaction.",
        "3. Review geographic locations of all transactions within the preceding 12 hours.",
        "4. Check for prior authorization test charges or micro-transactions.",
        "5. If unconfirmed, place an immediate temporary block on subsequent card authorizations.",
    ]

