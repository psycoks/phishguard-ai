"""Trains XGBoost (primary) + Logistic Regression (baseline) and stores metrics."""
from __future__ import annotations
import os, json, joblib, numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, precision_recall_curve, confusion_matrix)
from xgboost import XGBClassifier

from .data import build_dataset
from .features import FEATURE_NAMES

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

def train(n=6000, seed=42):
    os.makedirs(MODEL_DIR, exist_ok=True)
    df = build_dataset(n, seed)
    X, y = df[FEATURE_NAMES].values, df["label"].values
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=seed, stratify=y)

    xgb = XGBClassifier(n_estimators=350, max_depth=5, learning_rate=0.08, subsample=0.9,
                        colsample_bytree=0.9, reg_lambda=1.2, eval_metric="logloss",
                        random_state=seed)
    xgb.fit(Xtr, ytr)
    lr = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(max_iter=2000, C=1.0))])
    lr.fit(Xtr, ytr)

    metrics = {}
    for name, m in (("xgboost", xgb), ("logreg", lr)):
        p = m.predict_proba(Xte)[:, 1]; pred = (p >= 0.5).astype(int)
        fpr, tpr, _ = roc_curve(yte, p)
        prec, rec, _ = precision_recall_curve(yte, p)
        metrics[name] = {
            "accuracy": accuracy_score(yte, pred), "precision": precision_score(yte, pred),
            "recall": recall_score(yte, pred), "f1": f1_score(yte, pred),
            "auc": roc_auc_score(yte, p),
            "confusion": confusion_matrix(yte, pred).tolist(),
            "roc": {"fpr": fpr[::max(1, len(fpr)//200)].tolist(), "tpr": tpr[::max(1, len(tpr)//200)].tolist()},
            "pr": {"precision": prec[::max(1, len(prec)//200)].tolist(), "recall": rec[::max(1, len(rec)//200)].tolist()},
        }
    joblib.dump(xgb, os.path.join(MODEL_DIR, "xgboost.joblib"))
    joblib.dump(lr, os.path.join(MODEL_DIR, "logreg.joblib"))
    np.save(os.path.join(MODEL_DIR, "X_background.npy"), Xtr[:400])
    df.to_csv(os.path.join(MODEL_DIR, "..", "data", "dataset.csv"), index=False)
    with open(os.path.join(MODEL_DIR, "metrics.json"), "w") as fh:
        json.dump(metrics, fh, indent=2)
    return metrics

if __name__ == "__main__":
    m = train()
    for k, v in m.items():
        print(k, {kk: round(vv, 4) for kk, vv in v.items() if isinstance(vv, float)})
