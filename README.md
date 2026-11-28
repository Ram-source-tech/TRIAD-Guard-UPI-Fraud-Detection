# TRIAD-Guard — Synthetic UPI-Style Fraud Detection Prototype

TRIAD-Guard is an educational machine-learning project that analyses **fictional person-to-person UPI-style transaction events**. It combines a supervised model, unsupervised anomaly detection, streaming anomaly scoring, and transaction-network features.

> **Important limitation:** The generated records are made-up data. This project is not connected to Google Pay, a bank, NPCI, or the live UPI payment path. It cannot see, stop, hold, or reverse real payments. The API is a local demonstration that scores already-engineered feature values.

## 1. What each library does

| Library | Role in this project | Plain-language meaning |
|---|---|---|
| Pandas / NumPy | Data generation support, cleaning, feature tables | Organises transaction rows and prepares values for ML |
| LightGBM | Supervised fraud classifier | Learns patterns from the examples marked genuine or fraud |
| scikit-learn Isolation Forest | Unsupervised anomaly detector | Finds records that look different from the majority, even without using fraud labels |
| River HalfSpaceTrees | Streaming anomaly detection | Scores each event as it arrives, then learns from that event for later comparisons |
| NetworkX | Transaction graph features | Tracks who pays whom and counts past sender/receiver connections |
| SHAP | Explanation of LightGBM predictions | Shows which input features pushed a model prediction higher or lower |
| FastAPI | Demo prediction endpoint | Makes the trained model available through a local HTTP API |

## 2. Fraud scenarios in the synthetic dataset

The generator plants three fictional patterns:

1. **Account takeover-like activity:** unusual hour, larger amount, and a device not previously seen for that sender.
2. **Mule-account-like inflows:** multiple different senders pay selected receiver accounts.
3. **Velocity bursts:** one sender makes several payments within a short period.

The `fraud_type` and `label` columns are for training/evaluation only. `fraud_type`, IDs, and the label are **not** used as model features. The feature builder processes transactions in timestamp order and computes histories before updating them, reducing future-data leakage.

## 3. Project structure

```text
triad_guard_project/
├── api/
│   └── main.py                 # FastAPI demo endpoint
├── data/                       # Generated CSV files appear here
├── models/                     # Trained model bundle appears here
├── reports/                    # Metrics, charts, and predictions appear here
├── src/triad_guard/
│   ├── config.py                # Paths and feature list
│   ├── synthetic_data.py        # Fictional transaction generator
│   ├── features.py              # Behavioural + NetworkX graph features
│   ├── streaming.py             # River streaming anomaly scores
│   └── modeling.py              # Training, fusion, metrics, charts
├── generate_data.py             # Step 1
├── train.py                     # Step 2
├── predict.py                   # Step 3
├── explain.py                   # Step 4
├── requirements.txt
└── README.md
```

## 4. Windows 10/11 setup (CPU only)

Python **3.11** is recommended. No NVIDIA GPU is required.

Open PowerShell in this project folder:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks environment activation, run this once in that PowerShell window and activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

If you do not have the Python 3.11 launcher, install Python 3.11 from python.org, reopen PowerShell, and run the commands again.

## 5. Run the project in development order

A 20,000-row starter dataset is included in `data/`, so you can run `python train.py` immediately after installing the requirements. For a larger experiment, use Step 1 to generate a fresh dataset.

### Step 1 — Generate your made-up dataset

```powershell
python generate_data.py --rows 20000 --fraud-rate 0.04 --seed 42
```

This creates `data/synthetic_upi_transactions.csv`. You can change `--rows` (for example, 5000, 20000, or 50000). Keep the fraud rate between 0.005 and 0.20 for this demo.

### Step 2 — Build features, train ML models, and evaluate

```powershell
python train.py
```

This command:

- Builds past-only user behaviour features (transaction frequency, typical amount, new device/payee, and time gap).
- Uses NetworkX to derive historical sender/receiver graph features.
- Trains LightGBM on the first 70% of transactions, validates on the next 15%, and tests on the final 15% in time order.
- Fits Isolation Forest using only the training portion.
- Computes River HalfSpaceTrees anomaly scores in event order. Each event is scored before it is learned by the streaming detector.
- Combines the scores with a transparent weighted TRIAD risk score and selects the decision threshold using the validation portion.
- Saves metrics and charts under `reports/`, and the model bundle under `models/`.

### Step 3 — Score the engineered dataset

```powershell
python predict.py
```

This writes `reports/batch_scored_transactions.csv`. The batch helper scores LightGBM, Isolation Forest, and graph signals. The full streaming fusion evaluation is in `reports/metrics.json`; the batch helper does not replay a fresh River stream.

### Step 4 — Explain model behaviour with SHAP

```powershell
python explain.py
```

This creates `reports/shap_summary.png`. SHAP explains the LightGBM component, not the whole fusion algorithm.

### Step 5 — Build the React dashboard

The React frontend is built into `api/static/`, where FastAPI serves it at `/app/`.
Node.js 18 or newer is required.

```powershell
npm ci
npm run build
```

Rebuild after changing files under `frontend/`.

### Step 6 — Start the local API

```powershell
uvicorn api.main:app --reload
```

Open `http://127.0.0.1:8000/app/` for the React dashboard, `http://127.0.0.1:8000/docs` to test the `/score` endpoint, and `http://127.0.0.1:8000/health` for service status. The API accepts **engineered feature values**, not a UPI ID, mobile number, UPI PIN, OTP, or bank credentials. It is a prototype, not a payment integration.

## 6. How to read the evaluation

Open `reports/metrics.json` and `reports/classification_report.txt`.

- **Precision:** Of the transactions flagged by the model, how many were actually labelled fraud in this synthetic test set?
- **Recall:** Of all fraud-labelled transactions in this synthetic test set, how many did it catch?
- **F1-score:** A combined view of precision and recall.
- **PR-AUC:** Useful for imbalanced fraud datasets because it focuses on the fraud class.
- **Accuracy:** Overall fraction of correct predictions; it can look impressive even when a model misses fraud, so do not report it alone.

Use the exact test-set numbers generated on your machine in a résumé. Do not claim a pre-set accuracy value. Synthetic performance is not evidence of real banking performance.

## 7. Experiments to try

1. Change the dataset size and fraud rate, then compare precision, recall, F1, and PR-AUC.
2. Remove the Isolation Forest contribution (weight 0.15) and retrain to see whether it helps.
3. Remove graph risk (weight 0.05) and compare mule-pattern detection.
4. Compare LightGBM-only metrics with TRIAD fusion metrics.
5. Change the validation-selected threshold and inspect the precision/recall trade-off.
6. Add more realistic, independently designed fraud scenarios instead of only increasing the dataset size.

For a stronger research project, use a separate, legally usable benchmark dataset, keep a time-based holdout, perform ablation studies, and document false-positive costs. Do not tune decisions using the final test set.

## 8. Known simplifications

- The generator is synthetic and intentionally makes some fraud patterns learnable; real fraud is more adaptive and less cleanly separated.
- Device, account, and payee histories are simplified.
- The graph uses a cumulative history for unique sender/receiver relationships and a 24-hour receiver window.
- The API expects features to have already been computed by a trusted event-processing layer. It is not yet a full stateful transaction ingestion service.
- A real deployment would require authorised banking/payment-system partnerships, privacy/security controls, audited models, robust streaming infrastructure, and a human-review/appeal process.

## 9. Troubleshooting

**`No module named lightgbm` / `river` / `shap`:** activate `.venv` and rerun `pip install -r requirements.txt`.

**River warning during training:** the code has a fallback for environments where River is missing, but the streaming component will be a statistical fallback rather than River HalfSpaceTrees. Install the requirements to activate River.

**Slow training:** try `--rows 5000`, then move to 20000 once the pipeline works. Close other memory-heavy applications.

**Model missing in API:** run `python generate_data.py` and `python train.py` before starting Uvicorn.

---

**Project:** TRIAD-Guard — Transaction Risk Inference using Individual, Peer and Network Context (prototype name).  
**Data status:** Fully synthetic.  
**Intended use:** Learning, portfolio demonstration, and controlled experimentation only.
