"""Scoring + SHAP explanation layer."""
from __future__ import annotations
import os, json, functools, joblib, numpy as np
from .features import extract_features, FEATURE_NAMES, FEATURE_LABELS

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

@functools.lru_cache(maxsize=4)
def load(model: str = "xgboost"):
    path = os.path.join(MODEL_DIR, f"{model}.joblib")
    if not os.path.exists(path):
        from .train import train; train()
    return joblib.load(path)

@functools.lru_cache(maxsize=1)
def metrics() -> dict:
    p = os.path.join(MODEL_DIR, "metrics.json")
    if not os.path.exists(p):
        from .train import train; return train()
    return json.load(open(p))

@functools.lru_cache(maxsize=2)
def _explainer(model_name: str):
    import shap
    m = load(model_name)
    if model_name == "xgboost":
        return shap.TreeExplainer(m)
    bg = np.load(os.path.join(MODEL_DIR, "X_background.npy"))
    return shap.LinearExplainer(m.named_steps["lr"], m.named_steps["sc"].transform(bg))

def verdict_of(score: float) -> str:
    return "Phishing" if score >= 70 else ("Suspicious" if score >= 40 else "Safe")

def score_features(feats: dict, model_name: str = "xgboost") -> float:
    """Score a raw feature dict (used by the interactive What-If simulator)."""
    x = np.array([[float(feats[k]) for k in FEATURE_NAMES]], dtype=float)
    return float(load(model_name).predict_proba(x)[0, 1] * 100)


def analyze(url: str, model_name: str = "xgboost", whois_lookup: bool = False, explain: bool = True) -> dict:
    feats = extract_features(url, whois_lookup=whois_lookup)
    if feats["domain_age_days"] < 0:   # unknown age -> neutral prior
        feats["domain_age_days"] = 800
    x = np.array([[feats[k] for k in FEATURE_NAMES]], dtype=float)
    model = load(model_name)
    score = float(model.predict_proba(x)[0, 1] * 100)
    out = {"url": url, "score": round(score, 1), "verdict": verdict_of(score),
           "features": feats, "model": model_name, "shap": []}
    if explain:
        try:
            ex = _explainer(model_name)
            xv = x if model_name == "xgboost" else model.named_steps["sc"].transform(x)
            vals = np.array(ex.shap_values(xv)).reshape(-1)
            out["shap"] = sorted(
                [{"feature": k, "label": FEATURE_LABELS[k], "value": feats[k], "shap": float(v)}
                 for k, v in zip(FEATURE_NAMES, vals)],
                key=lambda d: abs(d["shap"]), reverse=True)
        except Exception as e:  # SHAP is optional at runtime
            out["shap_error"] = str(e)
    return out

def top_reasons(res: dict, n: int = 3) -> list[str]:
    pos = [s for s in res.get("shap", []) if s["shap"] > 0][:n]
    return [f"{s['label']} = {s['value']}" for s in pos] or ["No dominant risk signal"]
