# 🛡️ PhishGuard AI — Explainable Phishing URL Detector

Final-year CSE project: ML phishing detection with an interactive Streamlit dashboard,
a Flask REST API, SQLite logging and a Chrome extension for real-time browsing protection.

## Quick start
```bash
pip install -r requirements.txt
python -m src.train        # trains XGBoost + Logistic Regression, writes models/ + metrics.json
streamlit run app.py       # dashboard on http://localhost:8501
python backend/api.py      # REST API on http://127.0.0.1:5000 (needed by the extension)
```

## Project layout
```
phishguard/
├── app.py               Streamlit dashboard (8 interactive sections)
├── src/features.py      27 URL + page-content features (IP host, typosquatting, WHOIS age, …)
├── src/data.py          Realistic labelled URL corpus generator (hard cases + label noise)
├── src/train.py         Model training + metrics export
├── src/predict.py       Scoring + SHAP explanations
├── src/db.py            SQLite scan log shared by dashboard, API and extension
├── backend/api.py       Flask: /predict /batch /history /health
├── extension/           Manifest V3 Chrome extension (badge, popup, warning banner)
└── models/              Trained artefacts + metrics.json
```

## Dashboard sections
Scanner (gauge + SHAP) · Live Analytics · Threat Intelligence Map · Batch CSV Scanner ·
Scan History · Feature Importance Explorer · Model Performance · Chrome Extension status.

## Model
XGBoost (350 trees, depth 5) as the primary classifier, Logistic Regression as the baseline,
SHAP TreeExplainer / LinearExplainer for per-prediction explanations.
Test-set results are written to `models/metrics.json` and shown in the dashboard.

## Chrome extension
1. `python backend/api.py`
2. `chrome://extensions` → Developer mode → **Load unpacked** → select `extension/`.
