# AuditLens Project Documentation

AuditLens is a credit card transaction review and fraud explanation system. It reviews credit card transactions, flags suspicious records as Normal, Suspicious, or Fraud, explains the underlying reasons in plain English, and produces downloadable investigation reports.

## Synthetic data notice

The dataset used in this project is synthetic, generated via the Sparkov simulation tool and distributed on Kaggle (`kartik2112/fraud-detection`). Display amounts are converted from USD to Indian Rupees (INR) at an exchange rate of 83.0 INR per USD. All models train and evaluate on the original USD amounts.

---

## 1. System architecture and modular layout

The project follows a flat, modular structure:

```
ML PROJECT/
|-- .streamlit/
|   \-- config.toml          # Grayscale UI theme configuration
|-- artifacts/               # Saved models, preprocessors, and test scores
|   |-- best_model_info.joblib
|   |-- cart_model.joblib
|   |-- customer_profiles.parquet
|   |-- em_gmm.joblib
|   |-- encoder.joblib
|   |-- hmm.joblib
|   |-- kmeans.joblib
|   |-- kmeans_scaler.joblib
|   |-- metrics.json         # Real evaluation metrics and ablation results
|   |-- pca.joblib
|   |-- recent_txns.parquet
|   |-- scaler.joblib
|   |-- test_scores.parquet  # Precomputed test-set predictions
|   \-- xgb_model.joblib
|-- data/
|   \-- raw/                 # Raw Sparkov dataset files
|       |-- fraudTrain.csv   # 1,296,675 rows
|       \-- fraudTest.csv    # 555,719 rows
|-- docs/
|   \-- DATA.md              # Dataset counts, splits, date ranges, and schemas
|-- src/
|   |-- config.py            # Central constants, paths, thresholds, and seeds
|   |-- data.py              # Chronological splitting without time overlap
|   |-- features.py          # Causal feature engineering and leakage prevention
|   |-- em_gmm.py            # Hand-written Expectation-Maximization Gaussian Mixture
|   |-- hmm.py               # Hand-written Forward and Viterbi discrete HMM
|   |-- models.py            # PCA, K-Means, CART, XGBoost, Ensemble, metrics
|   |-- explain.py           # SHAP-driven plain English explanation generator
|   \-- report.py            # Black-and-white printable HTML report generator
|-- tests/
|   |-- test_leakage.py      # Feature leakage and causality tests
|   |-- test_em_gmm.py       # Monotonic EM ascent and sklearn parity tests
|   |-- test_hmm.py          # Forward and Viterbi parity tests vs hmmlearn
|   \-- test_app.py          # Headless UI tests with streamlit.testing.v1.AppTest
|-- app.py                   # Streamlit web interface with four tabs
|-- train.py                 # End-to-end training and artifact generation pipeline
|-- requirements.txt         # Pinned dependency manifest
|-- README.md                # Installation and run instructions
\-- PROJECT.md               # Technical specification and documentation
```

### Module responsibilities

1. `src/config.py`: Defines immutable directories, model hyper-parameters, random seed (42), display conversion rate (USD_TO_INR = 83.0), and risk score thresholds.
2. `src/data.py`: Loads raw CSVs, verifies row counts, parses timestamps, and partitions `fraudTrain.csv` chronologically into 80% train and 20% validation.
3. `src/features.py`: Computes strictly causal customer historical features (past-only running transaction count, past-only running spending z-score, time delta from prior transaction, Haversine merchant distance, night flag, age, gender, category encoding). Fits scalers and encoders on training data only.
4. `src/em_gmm.py`: Implements a complete Gaussian Mixture Model trained via custom Expectation-Maximization in NumPy, outputting transaction log-densities and checking parity against scikit-learn.
5. `src/hmm.py`: Implements a 3-state, 12-symbol discrete Hidden Markov Model. Trains emission and transition matrices via Baum-Welch, and implements hand-written scaled Forward scoring and log-space Viterbi path decoding.
6. `src/models.py`: Coordinates PCA dimensionality reduction, K-Means customer profiling, CART decision tree, XGBoost, Soft Voting Ensemble, validation threshold tuning, test metric evaluation, and Parquet caching.
7. `src/explain.py`: Converts TreeSHAP attributions and customer historical anomalies into 3 to 5 factual, plain-English sentences and generates investigative action items.
8. `src/report.py`: Assembles structured HTML reports formatted in pure black and white for clean monochrome printing and audit record-keeping.

---

## 2. Algorithms and mathematical formulations

### 1. Principal Component Analysis (PCA)
PCA projects scaled transaction features onto orthogonal axes that maximize sample variance, reducing feature correlation and dimensionality for Gaussian Mixture modeling.

Let $X \in \mathbb{R}^{N \times D}$ be the centered feature matrix ($D = 18$). The empirical sample covariance matrix is:
$$C = \frac{1}{N} X^T X$$

Eigenvalue decomposition identifies eigenvectors $v_k$ and eigenvalues $\lambda_k$:
$$C v_k = \lambda_k v_k$$

The data is projected onto the top $K = 5$ principal components:
$$Z = X V_K \quad \text{where } V_K = [v_1, v_2, \dots, v_K] \in \mathbb{R}^{D \times K}$$

Empirical explained variance ratio across the 5 components:
- PC1: 17.31%
- PC2: 11.96%
- PC3: 9.58%
- PC4: 8.06%
- PC5: 7.78%
Total explained variance retained: 54.69%.

### 2. K-Means Customer Clustering
K-Means groups cardholders by aggregate behavioral profiles: mean amount, amount standard deviation, daily transaction velocity, travel distance, and grocery/shopping category proportions. It provides customer context rather than acting as a direct fraud detector.

Given customer vectors $x_i \in \mathbb{R}^P$, the algorithm minimizes within-cluster sum of squares over $K = 4$ clusters:
$$J = \sum_{k=1}^K \sum_{x \in S_k} \|x - \mu_k\|^2$$

Centroid updates follow:
$$\mu_k = \frac{1}{|S_k|} \sum_{x \in S_k} x$$

Silhouette score evaluation:
$$s(i) = \frac{b(i) - a(i)}{\max(a(i), b(i))}$$
where $a(i)$ is mean intra-cluster distance and $b(i)$ is mean nearest-cluster distance. The empirical silhouette score across 908 unique training cardholders is **0.1972**.

### 3. Gaussian Mixture Model (GMM)
The density of transaction features $x \in \mathbb{R}^5$ in PCA space is modeled as a convex combination of $K = 3$ multivariate Gaussian distributions:
$$p(x \mid \theta) = \sum_{k=1}^K \pi_k \mathcal{N}(x \mid \mu_k, \Sigma_k)$$
where $\pi_k \ge 0$, $\sum_{k=1}^K \pi_k = 1$, and:
$$\mathcal{N}(x \mid \mu_k, \Sigma_k) = \frac{1}{(2\pi)^{D/2} |\Sigma_k|^{1/2}} \exp\left(-\frac{1}{2} (x - \mu_k)^T \Sigma_k^{-1} (x - \mu_k)\right)$$

The per-transaction log-likelihood $\ln p(x)$ quantifies general feature unusualness.

### 4. Expectation-Maximization (EM) Algorithm
The GMM parameters $\theta = \{\pi_k, \mu_k, \Sigma_k\}_{k=1}^K$ are estimated by hand in NumPy by iteratively ascending the data log-likelihood:
$$\ln L(\theta) = \sum_{i=1}^N \ln \left( \sum_{k=1}^K \pi_k \mathcal{N}(x_i \mid \mu_k, \Sigma_k) \right)$$

1. **E-step (Expectation)**: Compute posterior responsibility $\gamma_{ik}$ that component $k$ generated transaction $x_i$:
   $$\gamma_{ik} = \frac{\pi_k \mathcal{N}(x_i \mid \mu_k, \Sigma_k)}{\sum_{j=1}^K \pi_j \mathcal{N}(x_i \mid \mu_j, \Sigma_j)}$$
   Implemented numerically using log-sum-exp to prevent floating-point underflow.

2. **M-step (Maximization)**: Update parameters using responsibilities:
   $$N_k = \sum_{i=1}^N \gamma_{ik}, \quad \pi_k = \frac{N_k}{N}$$
   $$\mu_k = \frac{1}{N_k} \sum_{i=1}^N \gamma_{ik} x_i$$
   $$\Sigma_k = \frac{1}{N_k} \sum_{i=1}^N \gamma_{ik} (x_i - \mu_k)(x_i - \mu_k)^T + \epsilon I$$
   where $\epsilon = 10^{-6}$ provides numerical covariance regularization.

Empirical log-likelihood progression:
- Iteration 1: -438,079.57
- Iteration 5: -353,449.09
- Iteration 10: -342,625.72
- Iteration 20: -337,519.21
- Iteration 25: -332,893.60 (converged with monotonic increase)

### 5. Hidden Markov Model (HMM)
The HMM models sequential transaction transitions for cardholders across $N = 3$ unobserved latent behavioral states (e.g., Routine Domestic, Irregular Travel, Elevated Stress) and $M = 12$ discrete observation symbols.

A transaction is discretized into a symbol based on:
- Spend vs customer median: Low ($< 0.8\times$), Normal ($0.8\times - 2.5\times$), High ($> 2.5\times$) [3 bins]
- Time of transaction: Day vs Night [2 bins]
- Haversine distance: Local ($< 50$ km) vs Distant ($\ge 50$ km) [2 bins]
Total discrete symbols: $3 \times 2 \times 2 = 12$.

Model parameters $\lambda = (A, B, \pi)$:
- Transition probabilities: $a_{ij} = P(q_{t+1} = S_j \mid q_t = S_i)$
- Emission probabilities: $b_j(k) = P(O_t = v_k \mid q_t = S_j)$
- Initial state distribution: $\pi_i = P(q_1 = S_i)$

Trained on customer sequences using Baum-Welch (EM for HMMs).

### 6. Hand-Written Forward Algorithm
Given an observation sequence $O = (O_1, O_2, \dots, O_T)$, the Forward algorithm evaluates sequence probability using forward variables $\alpha_t(i) = P(O_1, \dots, O_t, q_t = S_i \mid \lambda)$ with per-step scaling factors $c_t$ to prevent numerical underflow:

1. **Initialization**:
   $$\tilde{\alpha}_1(i) = \pi_i b_i(O_1), \quad c_1 = \frac{1}{\sum_{i=1}^N \tilde{\alpha}_1(i)}, \quad \alpha_1(i) = c_1 \tilde{\alpha}_1(i)$$
2. **Induction** ($t = 2, \dots, T$):
   $$\tilde{\alpha}_t(j) = \left( \sum_{i=1}^N \alpha_{t-1}(i) a_{ij} \right) b_j(O_t), \quad c_t = \frac{1}{\sum_{j=1}^N \tilde{\alpha}_t(j)}, \quad \alpha_t(j) = c_t \tilde{\alpha}_t(j)$$
3. **Termination**:
   $$\ln P(O \mid \lambda) = -\sum_{t=1}^T \ln c_t$$

Per-transaction anomaly score evaluates the log-likelihood of the customer's trailing 10 transactions. Matches `hmmlearn.score` within machine precision ($\Delta < 10^{-7}$).

### 7. Hand-Written Viterbi Algorithm
Decodes the most probable sequence of hidden states $Q^* = (q_1^*, \dots, q_T^*)$ explaining a cardholder's recent activity in log-space:

1. **Initialization**:
   $$V_1(i) = \ln \pi_i + \ln b_i(O_1), \quad B_1(i) = 0$$
2. **Recursion** ($t = 2, \dots, T$):
   $$V_t(j) = \max_{1 \le i \le N} \left[ V_{t-1}(i) + \ln a_{ij} \right] + \ln b_j(O_t)$$
   $$B_t(j) = \arg\max_{1 \le i \le N} \left[ V_{t-1}(i) + \ln a_{ij} \right]$$
3. **Termination**:
   $$q_T^* = \arg\max_{1 \le i \le N} V_T(i)$$
4. **Backtracking** ($t = T-1, \dots, 1$):
   $$q_t^* = B_{t+1}(q_{t+1}^*)$$

Matches `hmmlearn.decode` state assignments identically.

### 8. CART Decision Tree
Serves as an interpretable baseline with shallow depth (max depth = 4). Splits minimize binary Gini impurity:
$$I_G(p) = 1 - p_0^2 - p_1^2$$
Weighted split criterion:
$$\Delta I_G = I_G(D) - \frac{|D_L|}{|D|} I_G(D_L) - \frac{|D_R|}{|D|} I_G(D_R)$$

Extracts plain decision rules such as threshold checks on `amt`, `amt_zscore_vs_customer_history`, and `category_grocery_pos`.

### 9. XGBoost (Extreme Gradient Boosting)
Primary supervised classifier. Minimizes regularized logistic loss:
$$\mathcal{L}^{(t)} = \sum_{i=1}^N \left[ g_i f_t(x_i) + \frac{1}{2} (h_i + \lambda) f_t^2(x_i) \right] + \gamma T$$
where $g_i = \hat{p}_i - y_i$ and $h_i = \hat{p}_i(1 - \hat{p}_i)$.

To counter class imbalance without synthetic oversampling (no SMOTE), `scale_pos_weight` is set to the true negative-to-positive ratio in the training set:
$$\text{scale\_pos\_weight} = \frac{N_{\text{negative}}}{N_{\text{positive}}} = \frac{1,031,372}{5,968} = 172.82$$

Tree depth is 6, learning rate is 0.08, and sub-sampling is 0.8. Input features include engineered transaction variables, past customer behavioral statistics, and unsupervised outputs (GMM log-density, HMM score, K-Means cluster distance).

### 10. Soft Voting Ensemble
Combines posterior probability outputs of XGBoost and CART:
$$\hat{p}_{\text{ensemble}}(x) = \frac{1}{2} \left( \hat{p}_{\text{xgb}}(x) + \hat{p}_{\text{cart}}(x) \right)$$

Model selection evaluates validation PR-AUC across CART, XGBoost, and the Ensemble. XGBoost demonstrated the highest validation PR-AUC (0.9371) and was autonomously selected as the active production model.

---

## 3. Real empirical evaluation metrics

All metrics listed below are verified and read directly from `artifacts/metrics.json`. Random seed is fixed to 42.

### Validation set model selection (259,335 transactions)

| Model candidate | Validation PR-AUC | Selection outcome |
|:---|:---:|:---|
| CART (depth 4) | 0.2746 | Rejected |
| Soft Voting Ensemble | 0.8597 | Rejected |
| **XGBoost (depth 6)** | **0.9371** | **Selected as production model** |

The decision threshold was tuned strictly on the validation set by maximizing the F1 score:
- Optimal threshold: **0.950** (Validation F1 = 0.8689)

### Final evaluation on full test set (555,719 transactions, 2,145 frauds)

| Metric | Empirical value | Description |
|:---|:---:|:---|
| **PR-AUC (Headline)** | **0.9183** | Area under precision-recall curve across all thresholds |
| **ROC-AUC** | **0.9985** | Area under receiver operating characteristic curve |
| **Precision** | **0.8006** | True positives / total predicted positive at threshold 0.95 |
| **Recall** | **0.8797** | True positives / total actual positive at threshold 0.95 |
| **F1 Score** | **0.8383** | Harmonic mean of precision and recall |
| **Tuned threshold** | **0.950** | Calibrated on validation partition |

### Test set confusion matrix

| Actual \ Predicted | Predicted Normal / Suspicious ($< 0.95$) | Predicted Fraud ($\ge 0.95$) | Total |
|:---|:---:|:---:|:---:|
| **Actual Normal (Class 0)** | 553,104 (TN) | 470 (FP) | 553,574 |
| **Actual Fraud (Class 1)** | 258 (FN) | 1,887 (TP) | 2,145 |
| **Total** | 553,362 | 2,357 | 555,719 |

### Honest unsupervised feature ablation

To assess the practical impact of unsupervised model features (GMM unusualness, HMM temporal transition score, K-Means customer distance), XGBoost was evaluated with and without these columns:

| Configuration | Test PR-AUC | Test ROC-AUC | Test Precision | Test Recall | Test F1 |
|:---|:---:|:---:|:---:|:---:|:---:|
| **With unsupervised features** | **0.9183** | **0.9985** | **0.8006** | **0.8797** | **0.8383** |
| Without unsupervised features | 0.8705 | 0.9978 | 0.7549 | 0.8270 | 0.7893 |
| **Delta** | **+0.0477** | **+0.0007** | **+0.0457** | **+0.0527** | **+0.0490** |

**Honest finding**: The unsupervised features provide a modest improvement of +0.0477 in PR-AUC and +0.0490 in F1 score. While domain-engineered causal features (amount ratios, night hours, merchant distances) contribute the bulk of discriminative power, sequential HMM dynamics and GMM density deviations help reduce false negatives in borderline spending transactions.

---

## 4. Application tabs and interface design

AuditLens follows strict grayscale visual design guidelines:
- Background: `#FFFFFF`
- Primary text: `#111111`
- Secondary text: `#666666`
- Borders: `1px solid #DDDDDD`
- Subtle container backgrounds: `#F6F6F6`
- No accent colors (no blue, green, red, amber, purple).
- No emojis, symbols, or icon fonts.
- Meaning without color:
  - **Fraud**: black filled pill with white text (`background-color: #111111; color: #FFFFFF;`).
  - **Suspicious**: white pill with 1px black outline (`background-color: #FFFFFF; border: 1px solid #111111; color: #111111;`).
  - **Normal**: plain grey text (`color: #666666;`).
- Currency: display in Indian Rupees (₹) with Indian digit grouping (`₹1,23,456.78`), converted from USD at 83.0 INR/USD.

### Tab 1: Overview
Presents system totals, overall review volume (555,719 records), flagged transaction counts, synthetic fraud base rate (0.386%), test-set metric table, confusion matrix, risk-score distribution histogram, and the honest ablation analysis.

### Tab 2: Transactions
Provides a searchable, filterable, and paginated audit queue:
- Filters: risk label (All, Fraud, Suspicious, Normal), merchant category, minimum risk score slider, and customer card number search.
- Interactive transaction inspector displaying:
  1. Header with exact risk label, calibrated probability, and 0-100 risk score.
  2. Transaction attribute grid (amount in ₹, merchant, category, date, local time, merchant distance).
  3. "Why was it flagged": 3 to 5 plain-English bullet points translating top TreeSHAP attributions and customer deviations (e.g., "Amount is 8.4 times this customer's historic median of ₹3,412.00").
  4. Customer benchmark table comparing current transaction metrics against the cardholder's baseline.
  5. Customer historical transaction sequence table.
  6. Assigned K-Means customer segment description.
  7. Discrete HMM Viterbi state path across the customer's last 10 transactions.
  8. Actionable investigation checklist.
  9. Printable black-and-white audit report download button.

### Tab 3: Algorithms
Interactive algorithm lab containing all 10 components:
- Formula card and conceptual purpose.
- Interactive **Run** button that executes the algorithm on live sample data in under 2 seconds.
- Empirical results:
  - PCA: Explained variance breakdown and 2D projection scatter plot.
  - K-Means: Segment table with cardholder counts, centroids, and silhouette score (0.1972).
  - EM-GMM: Hand-written EM log-likelihood convergence curve and parity verification vs scikit-learn.
  - HMM, Forward, Viterbi: Transition/emission matrices, forward anomaly sequence score, and Viterbi state path with verification statement ("Matches hmmlearn: yes").
  - CART: Depth-limited plain text rule hierarchy and feature importances.
  - XGBoost: Top feature importances and validation PR-AUC curve.
  - Soft Voting Ensemble: Comparative PR-AUC, ROC-AUC, and F1 performance table.

### Tab 4: How it works
Comprehensive textual breakdown explaining the pipeline end to end: data ingestion, chronological partitioning, causal feature design, unsupervised anomaly scoring, gradient boosting classification, threshold calibration, and natural language explanation generation.

---

## 5. End-to-end operation

1. **Environment initialization**: Activate Python virtual environment and verify dependencies.
2. **Ingestion**: `data.py` reads `data/raw/fraudTrain.csv` and `data/raw/fraudTest.csv`.
3. **Partitioning**: Training (earlier 80% of `fraudTrain.csv`), Validation (remaining 20%), Test (`fraudTest.csv`).
4. **Feature calculation**: `features.py` computes causal transaction indicators strictly on past records per customer. Encoders and scalers are fitted exclusively on training data.
5. **Unsupervised modeling**:
   - `pca.joblib` fits 5 components on scaled features.
   - `em_gmm.joblib` fits a 3-component GMM using custom NumPy EM.
   - `kmeans.joblib` clusters 908 customer spending summaries into 4 segments.
   - `hmm.joblib` fits a 3-state, 12-symbol discrete Markov model on customer sequences.
6. **Supervised modeling and tuning**:
   - Trains CART and XGBoost classifiers with unsupervised score columns.
   - Soft Voting Ensemble combines predictions.
   - Validates candidate models on 259,335 validation records.
   - XGBoost is selected (PR-AUC 0.9371). Optimal threshold is calibrated to 0.950.
7. **Evaluation and score caching**:
   - Computes test-set metrics and saves `artifacts/metrics.json`.
   - Precomputes test predictions, risk probabilities, and scores to `artifacts/test_scores.parquet` for instant UI pagination.
8. **Audit UI**:
   - Streamlit interface launches, reads precomputed scores and customer profiles, and executes SHAP explanations on demand.

---

## 6. System limitations

1. **Synthetic data source**: The Sparkov simulation produces realistic spending patterns, but cannot replicate sophisticated adversary behavior or evolving real-world fraud schemes.
2. **Extreme class imbalance**: Fraud represents 0.386% of test transactions. While `scale_pos_weight` and threshold calibration address imbalance, rare fraud categories with limited training examples may yield false negatives.
3. **Cold start cardholders**: Customers with zero prior transaction history rely entirely on population averages until 3 to 5 transactions are recorded.
4. **Offline batch architecture**: Current processing relies on precomputed feature aggregations; deployment to live credit processing requires an event-driven streaming feature store.

---

## 7. Five-minute faculty demo script

### Minute 0:00 - 1:00: Problem overview and design philosophy
- **Action**: Launch application with `streamlit run app.py` and open `http://localhost:8501`.
- **Narration**: "AuditLens is a credit card fraud review and explainability interface designed for operational compliance. Rather than displaying colorful SaaS widgets, AuditLens adheres to a quiet, monochrome, academic aesthetic where visual meaning is conveyed through typography and border styles. The dataset is the Kaggle Sparkov credit card simulation containing 1.85 million transactions. For domestic context, all amounts are displayed in Indian Rupees at 83 INR per USD, while machine learning models operate on original values."

### Minute 1:00 - 2:00: Overview tab and headline metrics
- **Action**: Stay on the Overview tab. Point to the metrics table, confusion matrix, and ablation section.
- **Narration**: "In fraud detection, accuracy is misleading due to the 0.386% base rate. We use Precision-Recall AUC as our primary headline metric. On the un-shuffled chronological test set of 555,719 transactions, AuditLens achieves a PR-AUC of 0.9183 and ROC-AUC of 0.9985. At our validation-tuned threshold of 0.95, precision is 80.1% and recall is 88.0%, capturing 1,887 of 2,145 fraudulent transactions while maintaining a low false-positive count of 470. Our ablation study proves that combining unsupervised sequential and density features with gradient boosting yields a +0.0477 lift in PR-AUC."

### Minute 2:00 - 3:15: Transactions tab and natural language explanations
- **Action**: Switch to the `Transactions` tab. Filter by `Fraud` label. Select a flagged transaction (e.g., amount above ₹50,000 in shopping or grocery).
- **Narration**: "Here is the transaction audit queue. When an investigator selects a transaction, AuditLens renders a plain-English explanation generated directly from TreeSHAP values and customer historical deviations. For example, the system explains that this transaction is 8.4 times the customer's typical spend, occurred during night hours, and deviated significantly from typical merchant travel distances. We also see the cardholder's behavioral segment and the exact HMM Viterbi state path across their last 10 transactions. Finally, the analyst can click 'Download report' to produce a clean, monochrome HTML audit summary ready for archival."

### Minute 3:15 - 4:15: Algorithms tab and hand-written implementations
- **Action**: Navigate to `Algorithms` tab. Scroll to EM-GMM and click **Run EM algorithm**. Then scroll to HMM and click **Run Forward and Viterbi**.
- **Narration**: "AuditLens does not rely solely on black-box libraries. We implemented the complete Expectation-Maximization algorithm for Gaussian Mixture Models by hand in NumPy, featuring numerical log-sum-exp stabilization. Clicking 'Run' demonstrates real-time convergence across 25 iterations. Similarly, we implemented both the scaled Forward algorithm and log-space Viterbi algorithm from first principles. Both implementations include unit tests verifying exact parity against scikit-learn and hmmlearn within machine precision."

### Minute 4:15 - 5:00: Leakage prevention, testing, and conclusion
- **Action**: Navigate to `How it works` tab, then show terminal with `pytest tests/ -v`.
- **Narration**: "A critical requirement in transactional machine learning is preventing data leakage. All customer historical aggregations are strictly causal—computed solely on past records. Train, validation, and test splits are strictly chronological without time shuffling. Our automated test suite includes dedicated leakage tests, mathematical parity verifications, and headless UI execution. In summary, AuditLens combines mathematically verified unsupervised modeling, high-performance gradient boosting, and transparent plain-English explanations in a clean, production-ready system."

