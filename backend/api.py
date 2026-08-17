"""Flask API consumed by the Chrome extension and any external client."""
from __future__ import annotations
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from flask import Flask, jsonify, request
from flask_cors import CORS
from src.predict import analyze, top_reasons
from src import db

app = Flask(__name__)
CORS(app)

@app.get("/health")
def health():
    return jsonify(status="ok", model="xgboost", version="1.0.0")

@app.post("/predict")
def predict():
    data = request.get_json(force=True) or {}
    url = (data.get("url") or "").strip()
    if not url:
        return jsonify(error="url is required"), 400
    res = analyze(url, data.get("model", "xgboost"))
    res["reasons"] = top_reasons(res, 3)
    db.log_scan(res["url"], res["score"], res["verdict"], data.get("source", "extension"),
                "; ".join(res["reasons"]))
    return jsonify(res)

@app.post("/batch")
def batch():
    urls = (request.get_json(force=True) or {}).get("urls", [])
    out = []
    for u in urls[:500]:
        r = analyze(u, explain=False)
        db.log_scan(r["url"], r["score"], r["verdict"], "batch")
        out.append({"url": u, "score": r["score"], "verdict": r["verdict"]})
    return jsonify(results=out, count=len(out))

@app.get("/history")
def history():
    limit = int(request.args.get("limit", 20))
    return jsonify(db.history(limit).to_dict(orient="records"))

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
