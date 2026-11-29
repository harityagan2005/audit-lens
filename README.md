# AuditLens

Reviews card transactions and explains why a transaction looks suspicious.

## Synthetic data notice

The dataset used by this application is synthetic (Sparkov simulation, Kaggle kartik2112/fraud-detection). Amounts are converted from USD to INR for display only at a rate of 83.0 INR per USD. All models train on the original USD values.

## Installation

AuditLens requires Python 3.10 or higher.

### 1. Set up a virtual environment

On Windows (PowerShell):
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

On macOS / Linux (bash/zsh):
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

Pinned dependencies include:
- pandas==2.3.2
- numpy==2.3.2
- scikit-learn==1.7.1
- xgboost==3.4.1
- shap==0.54.1
- hmmlearn==0.3.3
- streamlit==1.37.1
- plotly==7.1.0
- pyarrow==21.0.0
- pytest==9.1.1

## Dataset setup

Place the raw Sparkov dataset files in the `data/raw/` directory:
- `data/raw/fraudTrain.csv`
- `data/raw/fraudTest.csv`

The data split is strictly chronological:
- Train: earlier 80% of `fraudTrain.csv` (1,037,340 rows, 2019-01-01 to 2020-03-06)
- Validation: last 20% of `fraudTrain.csv` (259,335 rows, 2020-03-06 to 2020-06-21)
- Test: full `fraudTest.csv` (555,719 rows, 2020-06-21 to 2020-12-31)

No records are shuffled across time. Further details are documented in [docs/DATA.md](file:///c:/Users/harit/OneDrive/Desktop/ML%20PROJECT/docs/DATA.md).

## Running AuditLens

Execute exactly two commands:

### Step 1: Train models and precompute scores

```bash
python train.py
```

This trains the unsupervised pipelines (PCA, customer K-Means, hand-written EM-GMM, discrete HMM), trains the supervised classifiers (CART, XGBoost, Soft Voting Ensemble), tunes the decision threshold on validation PR-AUC, writes evaluation metrics to `artifacts/metrics.json`, and precomputes test-set scores to `artifacts/test_scores.parquet`.

If artifacts are missing, the web application displays:
`Run python train.py first. No results found.`

### Step 2: Start the web interface

```bash
streamlit run app.py
```

The application opens in your browser at `http://localhost:8501`.

## Application layout

AuditLens contains four tabs:
1. Overview: test-set performance metrics, total reviewed transactions, fraud rate, risk-score distribution histogram, confusion matrix, and unsupervised ablation.
2. Transactions: filterable, searchable, paginated transaction table with detailed investigation panels (risk verdict, 0-100 score, plain-English reasons, customer history comparison, K-Means customer segment, HMM Viterbi state path, investigation checklist, and black-and-white printable report download).
3. Algorithms: mathematical formulations, explanations, interactive single-click execution, and empirical outputs for all 10 algorithms (PCA, K-Means, EM, GMM, HMM, Forward, Viterbi, CART, XGBoost, Soft Voting Ensemble).
4. How it works: end-to-end description of the pipeline, feature engineering, causal protections, unsupervised anomaly integration, and risk classification.

## Running automated tests

Run the test suite with pytest:

```bash
python -m pytest tests/ -v
```

The test suite covers:
- `tests/test_leakage.py`: causal history invariance, absence of forbidden identifier columns, target leak checks, and train-only scaler/encoder fitting.
- `tests/test_em_gmm.py`: hand-written EM monotonic log-likelihood ascent, finite densities, and parameter parity with scikit-learn.
- `tests/test_hmm.py`: discrete symbol mapping, hand-written Forward log-likelihood parity with hmmlearn, and hand-written Viterbi path parity with hmmlearn.
- `tests/test_app.py`: headless execution of all four tabs, execution of all 10 algorithm run buttons, and black-and-white report generation using `streamlit.testing.v1.AppTest`.

