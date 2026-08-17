"""PhishGuard AI — interactive phishing URL detection dashboard (Streamlit)."""
from __future__ import annotations
import io, socket, time, datetime
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.predict import analyze, metrics, top_reasons, load, score_features
from src.features import FEATURE_NAMES, FEATURE_LABELS
from src import db

st.set_page_config(page_title="PhishGuard AI", page_icon="🛡️", layout="wide",
                   initial_sidebar_state="expanded")

SAFE, WARN, BAD = "#22c55e", "#f59e0b", "#ef4444"
COLOR = {"Safe": SAFE, "Suspicious": WARN, "Phishing": BAD}
EMOJI = {"Safe": "🟢", "Suspicious": "🟡", "Phishing": "🔴"}

st.markdown(f"""<style>
.stApp {{ background: radial-gradient(1200px 600px at 15% -10%, #16233a 0%, #0b1220 55%, #070b14 100%); }}
section[data-testid="stSidebar"] {{ background:#0d1524; border-right:1px solid #1e2b45; }}
h1,h2,h3,h4 {{ color:#e8eefc; letter-spacing:-.02em; }}
p, label, span, div {{ color:#c7d3ea; }}
div[data-testid="stMetric"] {{ background:#101a2e; border:1px solid #1f2f4d; border-radius:14px;
  padding:14px 16px; box-shadow:0 6px 22px rgba(0,0,0,.35); }}
div[data-testid="stMetricValue"] {{ color:#f3f7ff; }}
.stButton>button {{ background:linear-gradient(135deg,#2563eb,#0ea5e9); color:#fff; border:0;
  border-radius:12px; padding:.55rem 1.4rem; font-weight:600; }}
.stButton>button:hover {{ filter:brightness(1.12); }}
.badge {{ display:inline-block; padding:.45rem 1.1rem; border-radius:999px; font-weight:700;
  font-size:1.05rem; letter-spacing:.02em; }}
.card {{ background:#101a2e; border:1px solid #1f2f4d; border-radius:16px; padding:18px 20px; }}
.dot {{ height:11px; width:11px; border-radius:50%; display:inline-block; margin-right:8px; }}
</style>""", unsafe_allow_html=True)

if "session_scans" not in st.session_state:
    st.session_state.session_scans = []
if "selected_url" not in st.session_state:
    st.session_state.selected_url = ""
if "feed" not in st.session_state:
    st.session_state.feed = []
if "watchlist" not in st.session_state:
    st.session_state.watchlist = []

# ───────────────────────────── sidebar ─────────────────────────────
with st.sidebar:
    st.markdown("## 🛡️ PhishGuard AI")
    st.caption("ML-powered phishing URL detection · XGBoost + SHAP")
    page = st.radio("Navigation", ["🔍 URL Scanner", "📈 Live Analytics", "🗺️ Threat Map",
                                   "🕵️ Batch Scanner", "📋 Scan History", "🔬 Feature Explorer",
                                   "⚖️ Model Performance", "🎛️ What-If Simulator",
                                   "⚔️ URL Comparison", "🔴 Live Threat Feed",
                                   "🌐 Chrome Extension"], label_visibility="collapsed")
    st.divider()
    model_name = st.selectbox("Model", ["xgboost", "logreg"],
                              format_func=lambda m: "XGBoost (primary)" if m == "xgboost" else "Logistic Regression (baseline)")
    whois_on = st.toggle("Live WHOIS domain-age lookup", value=False,
                         help="Requires internet. Off = neutral prior is used.")
    with st.expander("🎚️ Decision thresholds"):
        preset = st.radio("Risk appetite", ["Balanced", "Strict", "Lenient", "Custom"],
                          horizontal=True, help="Controls where Safe / Suspicious / Phishing begin.")
        defaults = {"Balanced": (40, 70), "Strict": (25, 55), "Lenient": (55, 85)}
        lo, hi = defaults.get(preset, (st.session_state.get("thr_lo", 40), st.session_state.get("thr_hi", 70)))
        if preset == "Custom":
            lo = st.slider("Suspicious above", 5, 90, int(lo), 5)
            hi = st.slider("Phishing above", int(lo) + 5, 99, max(int(hi), int(lo) + 5), 5)
        st.session_state.thr_lo, st.session_state.thr_hi = lo, hi
        st.caption(f"Safe < {lo}%  ·  Suspicious {lo}–{hi}%  ·  Phishing ≥ {hi}%")
    s = db.stats()
    st.divider()
    st.metric("All-time scans", s["total"])
    st.metric("Phishing rate", f"{s['phish_rate']}%")
    st.caption("Final-year CSE project · Streamlit + Flask + Chrome Extension")

def verdict_of(score: float) -> str:
    lo = st.session_state.get("thr_lo", 40); hi = st.session_state.get("thr_hi", 70)
    return "Phishing" if score >= hi else ("Suspicious" if score >= lo else "Safe")

def retag(res: dict) -> dict:
    res["verdict"] = verdict_of(res["score"])
    return res

def radar(res: dict):
    keys = ["url_length", "num_subdomains", "suspicious_word_count", "typosquat_score",
            "tld_risk", "entropy", "digit_ratio", "num_special_chars"]
    caps = {"url_length": 120, "num_subdomains": 5, "suspicious_word_count": 5, "typosquat_score": 1,
            "tld_risk": 1, "entropy": 5, "digit_ratio": 1, "num_special_chars": 15}
    vals = [min(float(res["features"][k]) / caps[k], 1) * 100 for k in keys]
    fig = go.Figure(go.Scatterpolar(r=vals + [vals[0]], theta=[FEATURE_LABELS[k] for k in keys] + [FEATURE_LABELS[keys[0]]],
                                    fill="toself", line=dict(color=COLOR[res["verdict"]], width=2)))
    fig.update_layout(height=330, margin=dict(l=50, r=50, t=30, b=30), showlegend=False,
                      paper_bgcolor="rgba(0,0,0,0)", font_color="#c7d3ea",
                      polar=dict(bgcolor="rgba(16,26,46,.6)", radialaxis=dict(range=[0, 100], showticklabels=False)))
    return fig

def report_md(res: dict) -> str:
    lines = [f"# PhishGuard AI report", f"", f"**URL:** {res['url']}", f"**Risk score:** {res['score']}%",
             f"**Verdict:** {res['verdict']}", f"**Model:** {res['model']}",
             f"**Generated:** {datetime.datetime.now().isoformat(timespec='seconds')}", "", "## Top reasons"]
    lines += [f"- {r}" for r in top_reasons(res, 5)]
    lines += ["", "## Features", "| Feature | Value |", "|---|---|"]
    lines += [f"| {FEATURE_LABELS[k]} | {v} |" for k, v in res["features"].items()]
    return "\n".join(lines)

def gauge(score: float, verdict: str):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=score, number={"suffix": "%", "font": {"size": 46, "color": "#f3f7ff"}},
        gauge={"axis": {"range": [0, 100], "tickcolor": "#8fa3c4"},
               "bar": {"color": COLOR[verdict], "thickness": 0.3},
               "bgcolor": "#0d1524", "borderwidth": 0,
               "steps": [{"range": [0, 40], "color": "rgba(34,197,94,.22)"},
                         {"range": [40, 70], "color": "rgba(245,158,11,.22)"},
                         {"range": [70, 100], "color": "rgba(239,68,68,.22)"}],
               "threshold": {"line": {"color": "#f3f7ff", "width": 3}, "thickness": .8, "value": score}}))
    fig.update_layout(height=270, margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor="rgba(0,0,0,0)")
    return fig

def record(res: dict, source="dashboard"):
    db.log_scan(res["url"], res["score"], res["verdict"], source, "; ".join(top_reasons(res)))
    st.session_state.session_scans.append(res)

def render_result(res: dict):
    retag(res)
    c1, c2 = st.columns([1, 1.6])
    with c1:
        st.plotly_chart(gauge(res["score"], res["verdict"]), use_container_width=True)
        st.markdown(f"<div style='text-align:center'><span class='badge' style='background:{COLOR[res['verdict']]}22;"
                    f"color:{COLOR[res['verdict']]};border:1px solid {COLOR[res['verdict']]}'>"
                    f"{EMOJI[res['verdict']]} {res['verdict']}</span></div>", unsafe_allow_html=True)
    with c2:
        st.markdown("#### Top reasons")
        for r in top_reasons(res, 5):
            st.markdown(f"- {r}")
        st.markdown(f"<div class='card'>Scanned URL<br><code>{res['url'][:160]}</code></div>", unsafe_allow_html=True)
        a, b, c = st.columns(3)
        a.download_button("📄 Report (.md)", report_md(res).encode(), "phishguard_report.md", "text/markdown")
        import json as _json
        b.download_button("🧾 JSON", _json.dumps(res, indent=2).encode(), "phishguard_scan.json", "application/json")
        if c.button("⭐ Watchlist", key=f"wl_{abs(hash(res['url']))}"):
            if res["url"] not in st.session_state.watchlist:
                st.session_state.watchlist.append(res["url"])
            st.toast(f"Added to watchlist ({len(st.session_state.watchlist)})")

    with st.expander("🕸️ Risk fingerprint (radar)", expanded=False):
        st.plotly_chart(radar(res), use_container_width=True)

    with st.expander("❓ Why is this flagged? (SHAP explanation)", expanded=True):
        sh = pd.DataFrame(res.get("shap", []))
        if sh.empty:
            st.info("SHAP explanation unavailable for this model.")
        else:
            top = sh.head(12).iloc[::-1]
            fig = px.bar(top, x="shap", y="label", orientation="h",
                         color=top["shap"] > 0, color_discrete_map={True: BAD, False: SAFE},
                         labels={"shap": "SHAP contribution → phishing", "label": ""})
            fig.update_layout(showlegend=False, height=430, paper_bgcolor="rgba(0,0,0,0)",
                              plot_bgcolor="rgba(0,0,0,0)", font_color="#c7d3ea")
            st.plotly_chart(fig, use_container_width=True)
            st.caption("Red bars push the prediction toward *phishing*; green bars toward *safe*.")

    with st.expander("🔎 Full feature breakdown"):
        fdf = pd.DataFrame([{"Feature": FEATURE_LABELS[k], "Value": v} for k, v in res["features"].items()])
        if res.get("shap"):
            m = {s["label"]: round(s["shap"], 4) for s in res["shap"]}
            fdf["SHAP"] = fdf["Feature"].map(m)
            fdf = fdf.sort_values("SHAP", key=abs, ascending=False)
        st.dataframe(fdf, use_container_width=True, hide_index=True)

# ───────────────────────────── A. Scanner ─────────────────────────────
if page == "🔍 URL Scanner":
    st.title("🔍 URL Scanner")
    st.caption("Paste any URL — the model extracts 27 features and returns an explainable risk score.")
    st.markdown("**Quick examples**")
    ex = {"🏦 Fake bank login": "http://secure-hdfc-verify.tk/login?id=8823",
          "📦 Parcel scam": "http://dhl-parcel-redelivery.duckdns.org/pay",
          "✅ Real site": "https://github.com/features/actions",
          "🎣 Typosquat": "http://paypa1-secure-login.com/verify"}
    ecols = st.columns(len(ex))
    for (lbl, u), col in zip(ex.items(), ecols):
        if col.button(lbl, use_container_width=True):
            st.session_state.selected_url = u
            st.rerun()
    url = st.text_input("URL", value=st.session_state.selected_url or "http://paypa1-secure-login.tk/verify?id=8823")
    c1, c2, c3, _ = st.columns([1, 1, 1.2, 3])
    go_scan = c1.button("⚡ Analyze", type="primary")
    if c2.button("🎲 Random example"):
        import random
        from src.data import _phish, _legit
        rng = random.Random()
        st.session_state.selected_url = _phish(rng) if rng.random() < .5 else _legit(rng)
        st.rerun()
    live = c3.toggle("Live mode", value=False, help="Re-scores automatically as you type.")
    if (go_scan or live) and url.strip():
        with st.spinner("Extracting features, running model and computing SHAP values…"):
            res = analyze(url, model_name, whois_lookup=whois_on)
            retag(res)
            if go_scan:
                record(res)
        st.session_state.selected_url = url
        render_result(res)
    elif st.session_state.session_scans:
        st.info("Showing your most recent scan.")
        render_result(st.session_state.session_scans[-1])
    if st.session_state.watchlist:
        with st.expander(f"⭐ Watchlist ({len(st.session_state.watchlist)})"):
            for w in st.session_state.watchlist:
                st.code(w, language="text")
            if st.button("Clear watchlist"):
                st.session_state.watchlist = []; st.rerun()

# ───────────────────────────── B. Analytics ─────────────────────────────
elif page == "📈 Live Analytics":
    st.title("📈 Live Analytics")
    hist = db.history(5000)
    s = db.stats()
    delta = s["today"] - s["yesterday"]
    c = st.columns(4)
    c[0].metric("Scans (session)", len(st.session_state.session_scans))
    c[1].metric("Scans (all-time)", s["total"], delta=f"{delta:+d} vs yesterday")
    c[2].metric("Phishing rate", f"{s['phish_rate']}%")
    c[3].metric("Avg risk score", f"{hist.score.mean():.1f}%" if not hist.empty else "—")
    if hist.empty:
        st.warning("No scans logged yet — run a scan from the URL Scanner page.")
    else:
        l, r = st.columns(2)
        with l:
            st.subheader("Risk distribution")
            fig = px.histogram(hist, x="score", nbins=20, color="verdict", color_discrete_map=COLOR)
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#c7d3ea")
            st.plotly_chart(fig, use_container_width=True)
        with r:
            st.subheader("Most triggered red flags")
            flags = pd.Series("; ".join(hist.top_features.dropna()).split("; ")).str.split(" = ").str[0]
            flags = flags[flags.str.len() > 1].value_counts().head(10)[::-1]
            fig = px.bar(x=flags.values, y=flags.index, orientation="h", labels={"x": "occurrences", "y": ""})
            fig.update_traces(marker_color="#38bdf8")
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#c7d3ea")
            st.plotly_chart(fig, use_container_width=True)
        st.subheader("Scans over time")
        t = hist.copy(); t["day"] = t.ts.str[:10]
        agg = t.groupby(["day", "verdict"]).size().reset_index(name="count")
        fig = px.area(agg, x="day", y="count", color="verdict", color_discrete_map=COLOR)
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#c7d3ea")
        st.plotly_chart(fig, use_container_width=True)

# ───────────────────────────── C. Threat map ─────────────────────────────
elif page == "🗺️ Threat Map":
    st.title("🗺️ Threat Intelligence Map")
    st.caption("Domains are resolved to IPs and geolocated with the free ip-api.com service.")
    hist = db.history(60)
    use_live = st.toggle("Live geolocation lookups (needs internet)", value=False)
    if hist.empty:
        st.warning("Scan some URLs first.")
    else:
        import folium
        from folium.plugins import MarkerCluster
        from streamlit_folium import st_folium
        from urllib.parse import urlparse
        rows = []
        rng = np.random.default_rng(7)
        for _, r in hist.iterrows():
            host = urlparse(r.url if "://" in r.url else "http://" + r.url).hostname or "?"
            lat = lon = None; country = isp = "Unknown"
            if use_live:
                try:
                    import requests
                    ip = socket.gethostbyname(host)
                    j = requests.get(f"http://ip-api.com/json/{ip}", timeout=4).json()
                    lat, lon, country, isp = j.get("lat"), j.get("lon"), j.get("country", "?"), j.get("isp", "?")
                except Exception:
                    pass
            if lat is None:  # deterministic offline placement so the map still demos
                h = abs(hash(host)) % 1000
                lat, lon = 20 + (h % 60) - 30, (h * 7 % 340) - 170
                country, isp = "Simulated", "Offline demo"
            rows.append(dict(host=host, lat=lat, lon=lon, country=country, isp=isp,
                             score=r.score, verdict=r.verdict))
        m = folium.Map(location=[20, 10], zoom_start=2, tiles="CartoDB dark_matter")
        cluster = MarkerCluster().add_to(m)
        for d in rows:
            folium.CircleMarker([d["lat"], d["lon"]], radius=7, color=COLOR[d["verdict"]],
                fill=True, fill_opacity=.85,
                tooltip=f"{d['host']} · {d['country']} · {d['isp']} · risk {d['score']}%").add_to(cluster)
        st_folium(m, height=520, use_container_width=True)
        st.dataframe(pd.DataFrame(rows)[["host", "country", "isp", "score", "verdict"]],
                     use_container_width=True, hide_index=True)

# ───────────────────────────── D. Batch scanner ─────────────────────────────
elif page == "🕵️ Batch Scanner":
    st.title("🕵️ Batch URL Scanner")
    st.caption("Upload a CSV with a `url` column (or one URL per line) to score them in bulk.")
    up = st.file_uploader("CSV file", type=["csv"])
    demo = st.button("Use demo file (40 mixed URLs)")
    urls: list[str] = []
    if up is not None:
        raw = pd.read_csv(up)
        col = "url" if "url" in raw.columns else raw.columns[0]
        urls = raw[col].astype(str).tolist()
    elif demo:
        import random
        from src.data import _phish, _legit
        rng = random.Random(3)
        urls = [_phish(rng) if i % 2 else _legit(rng) for i in range(40)]
    if urls:
        prog = st.progress(0.0, "Scoring URLs…")
        out = []
        for i, u in enumerate(urls):
            r = analyze(u, model_name, explain=False)
            db.log_scan(r["url"], r["score"], r["verdict"], "batch")
            out.append({"URL": u, "Risk score": r["score"], "Verdict": r["verdict"]})
            prog.progress((i + 1) / len(urls))
        prog.empty()
        res = pd.DataFrame(out).sort_values("Risk score", ascending=False)
        c1, c2 = st.columns([1.6, 1])
        c1.dataframe(res, use_container_width=True, hide_index=True, height=420)
        pie = res.Verdict.value_counts().reset_index()
        fig = px.pie(pie, names="Verdict", values="count", hole=.55, color="Verdict", color_discrete_map=COLOR)
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#c7d3ea")
        c2.plotly_chart(fig, use_container_width=True)
        st.download_button("⬇️ Download results CSV", res.to_csv(index=False).encode(),
                           "phishguard_results.csv", "text/csv", type="primary")

# ───────────────────────────── E. History ─────────────────────────────
elif page == "📋 Scan History":
    st.title("📋 Recent Scans")
    f = st.multiselect("Filter by verdict", ["Safe", "Suspicious", "Phishing"],
                       default=["Safe", "Suspicious", "Phishing"])
    n = st.slider("Rows", 10, 200, 50, 10)
    hist = db.history(n)
    hist = hist[hist.verdict.isin(f)] if not hist.empty else hist
    if hist.empty:
        st.warning("No scans yet.")
    else:
        hist = hist.rename(columns={"url": "URL", "ts": "Timestamp", "score": "Risk score",
                                    "verdict": "Verdict", "source": "Source", "top_features": "Top signals"})
        ev = st.dataframe(hist, use_container_width=True, hide_index=True, height=460,
                          on_select="rerun", selection_mode="single-row")
        sel = ev.selection.rows if hasattr(ev, "selection") else []
        if sel:
            u = hist.iloc[sel[0]]["URL"]
            st.subheader("Re-analysis")
            render_result(analyze(u, model_name))
        if st.button("🗑️ Clear history"):
            import os
            os.remove(db.DB_PATH); st.rerun()

# ───────────────────────────── F. Feature explorer ─────────────────────────────
elif page == "🔬 Feature Explorer":
    st.title("🔬 Feature Importance Explorer")
    tab1, tab2 = st.tabs(["Global importance", "SHAP beeswarm"])
    import shap
    from src.predict import _explainer
    Xbg = np.load("models/X_background.npy")
    with st.spinner("Computing SHAP values on the background sample…"):
        ex = _explainer(model_name)
        X = Xbg if model_name == "xgboost" else load("logreg").named_steps["sc"].transform(Xbg)
        sv = np.array(ex.shap_values(X))
    with tab1:
        imp = pd.DataFrame({"feature": [FEATURE_LABELS[f] for f in FEATURE_NAMES],
                            "importance": np.abs(sv).mean(0)}).sort_values("importance").tail(15)
        fig = px.bar(imp, x="importance", y="feature", orientation="h",
                     labels={"importance": "mean |SHAP|", "feature": ""})
        fig.update_traces(marker_color="#38bdf8")
        fig.update_layout(height=520, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#c7d3ea")
        st.plotly_chart(fig, use_container_width=True)
        st.info("**Plain English:** domain age, high-risk TLDs and typosquatting similarity dominate, "
                "because freshly registered look-alike domains are the cheapest way to run a campaign. "
                "Page signals such as a login form only matter once the URL already looks odd.")
    with tab2:
        idx = np.argsort(np.abs(sv).mean(0))[::-1][:10]
        rows = []
        for j in idx:
            for k in range(len(X)):
                rows.append({"feature": FEATURE_LABELS[FEATURE_NAMES[j]],
                             "shap": sv[k, j], "value": Xbg[k, j]})
        bee = pd.DataFrame(rows)
        fig = px.strip(bee, x="shap", y="feature", color="value", color_continuous_scale="Bluered",
                       labels={"shap": "SHAP value", "feature": "", "value": "feature value"})
        fig.update_layout(height=560, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#c7d3ea")
        st.plotly_chart(fig, use_container_width=True)
        st.info("**Plain English:** each dot is one training URL. Red dots on the right mean a *high* value "
                "of that feature pushed the model toward 'phishing'.")

# ───────────────────────────── G. Performance ─────────────────────────────
elif page == "⚖️ Model Performance":
    st.title("⚖️ Model Performance")
    M = metrics()
    m = M[model_name]
    c = st.columns(5)
    for col, k in zip(c, ["accuracy", "precision", "recall", "f1", "auc"]):
        base = M["logreg" if model_name == "xgboost" else "xgboost"][k]
        col.metric(k.upper(), f"{m[k]*100:.2f}%", delta=f"{(m[k]-base)*100:+.2f} pts vs other model")
    l, r = st.columns(2)
    with l:
        st.subheader("Confusion matrix")
        cm = np.array(m["confusion"])
        fig = px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                        x=["Pred Safe", "Pred Phishing"], y=["True Safe", "True Phishing"])
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#c7d3ea")
        st.plotly_chart(fig, use_container_width=True)
        st.subheader("Precision–Recall curve")
        fig = px.area(x=m["pr"]["recall"], y=m["pr"]["precision"], labels={"x": "Recall", "y": "Precision"})
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#c7d3ea")
        st.plotly_chart(fig, use_container_width=True)
    with r:
        st.subheader("ROC curve — both models")
        fig = go.Figure()
        for name, color in (("xgboost", "#38bdf8"), ("logreg", "#f59e0b")):
            fig.add_scatter(x=M[name]["roc"]["fpr"], y=M[name]["roc"]["tpr"], name=f"{name} (AUC {M[name]['auc']:.3f})",
                            line=dict(color=color, width=3))
        fig.add_scatter(x=[0, 1], y=[0, 1], name="chance", line=dict(dash="dash", color="#64748b"))
        fig.update_layout(height=430, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          font_color="#c7d3ea", xaxis_title="FPR", yaxis_title="TPR")
        st.plotly_chart(fig, use_container_width=True)
        st.subheader("Side-by-side comparison")
        comp = pd.DataFrame({k.upper(): {n: round(M[n][k], 4) for n in ("xgboost", "logreg")}
                             for k in ("accuracy", "precision", "recall", "f1", "auc")}).T
        st.dataframe(comp, use_container_width=True)

# ───────────────────────────── H. What-If simulator ─────────────────────────────
elif page == "🎛️ What-If Simulator":
    st.title("🎛️ What-If Simulator")
    st.caption("Start from a real URL, then drag the sliders to see how each signal moves the risk score in real time.")
    base_url = st.text_input("Base URL", st.session_state.selected_url or "http://paypa1-secure-login.tk/verify?id=8823")
    base = analyze(base_url, model_name, explain=False)
    feats = dict(base["features"])
    knobs = [("url_length", 10, 200, 1), ("num_subdomains", 0, 6, 1), ("num_dots", 1, 10, 1),
             ("num_hyphens", 0, 10, 1), ("suspicious_word_count", 0, 8, 1), ("typosquat_score", 0.0, 1.0, 0.05),
             ("tld_risk", 0.0, 1.0, 0.05), ("domain_age_days", 0, 4000, 10), ("entropy", 1.0, 6.0, 0.1)]
    left, right = st.columns([1, 1.3])
    with left:
        for k, lo_, hi_, step in knobs:
            feats[k] = st.slider(FEATURE_LABELS[k], lo_, hi_, type(step)(min(max(feats[k], lo_), hi_)), step)
        t1, t2, t3 = st.columns(3)
        feats["uses_https"] = 1 if t1.toggle("HTTPS", bool(feats["uses_https"])) else 0
        feats["has_ip"] = 1 if t2.toggle("IP host", bool(feats["has_ip"])) else 0
        feats["has_login_form"] = 1 if t3.toggle("Login form", bool(feats["has_login_form"])) else 0
    new_score = round(score_features(feats, model_name), 1)
    sim = {"url": base_url, "score": new_score, "verdict": verdict_of(new_score),
           "features": feats, "model": model_name, "shap": []}
    with right:
        st.plotly_chart(gauge(new_score, sim["verdict"]), use_container_width=True)
        d = new_score - base["score"]
        st.metric("Simulated score", f"{new_score}%", delta=f"{d:+.1f} pts vs the real URL")
        st.markdown(f"<div style='text-align:center'><span class='badge' style='background:{COLOR[sim['verdict']]}22;"
                    f"color:{COLOR[sim['verdict']]};border:1px solid {COLOR[sim['verdict']]}'>"
                    f"{EMOJI[sim['verdict']]} {sim['verdict']}</span></div>", unsafe_allow_html=True)
        st.plotly_chart(radar(sim), use_container_width=True)
    st.subheader("Single-feature sensitivity sweep")
    swept = st.selectbox("Sweep this feature", [k for k, *_ in knobs], format_func=lambda k: FEATURE_LABELS[k])
    lo_, hi_, step = next((a, b, c) for k, a, b, c in knobs if k == swept)
    xs = np.linspace(lo_, hi_, 40)
    ys = []
    for v in xs:
        f2 = dict(feats); f2[swept] = float(v); ys.append(score_features(f2, model_name))
    fig = px.line(x=xs, y=ys, labels={"x": FEATURE_LABELS[swept], "y": "risk score %"}, markers=False)
    fig.update_traces(line=dict(color="#38bdf8", width=3))
    fig.add_hline(y=st.session_state.get("thr_hi", 70), line_dash="dash", line_color=BAD)
    fig.add_hline(y=st.session_state.get("thr_lo", 40), line_dash="dash", line_color=WARN)
    fig.update_layout(height=380, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#c7d3ea")
    st.plotly_chart(fig, use_container_width=True)

# ───────────────────────────── I. Comparison ─────────────────────────────
elif page == "⚔️ URL Comparison":
    st.title("⚔️ Side-by-side URL Comparison")
    st.caption("Great for showing a legitimate domain next to its look-alike.")
    a, b = st.columns(2)
    ua = a.text_input("URL A", "https://www.paypal.com/signin")
    ub = b.text_input("URL B", "http://paypa1-secure-login.tk/verify?id=8823")
    st.button("🔄 Re-run comparison")
    if ua.strip() and ub.strip():
        ra, rb = retag(analyze(ua, model_name)), retag(analyze(ub, model_name))
        for col, r in ((a, ra), (b, rb)):
            with col:
                st.plotly_chart(gauge(r["score"], r["verdict"]), use_container_width=True)
                st.markdown(f"<div style='text-align:center'><span class='badge' style='background:{COLOR[r['verdict']]}22;"
                            f"color:{COLOR[r['verdict']]};border:1px solid {COLOR[r['verdict']]}'>"
                            f"{EMOJI[r['verdict']]} {r['verdict']} · {r['score']}%</span></div>", unsafe_allow_html=True)
                for x in top_reasons(r, 4):
                    st.markdown(f"- {x}")
        st.subheader("Feature diff")
        diff = pd.DataFrame({"Feature": [FEATURE_LABELS[k] for k in FEATURE_NAMES],
                             "A": [ra["features"][k] for k in FEATURE_NAMES],
                             "B": [rb["features"][k] for k in FEATURE_NAMES]})
        diff["Δ (B − A)"] = diff.B - diff.A
        diff = diff[diff["Δ (B − A)"] != 0].sort_values("Δ (B − A)", key=abs, ascending=False)
        st.dataframe(diff, use_container_width=True, hide_index=True, height=360)
        st.subheader("SHAP contribution overlay")
        ma = {s["label"]: s["shap"] for s in ra.get("shap", [])}
        mb = {s["label"]: s["shap"] for s in rb.get("shap", [])}
        labels = sorted(set(ma) | set(mb), key=lambda l: -abs(mb.get(l, 0) - ma.get(l, 0)))[:12][::-1]
        fig = go.Figure()
        fig.add_bar(y=labels, x=[ma.get(l, 0) for l in labels], name="A", orientation="h", marker_color="#38bdf8")
        fig.add_bar(y=labels, x=[mb.get(l, 0) for l in labels], name="B", orientation="h", marker_color="#f43f5e")
        fig.update_layout(barmode="group", height=470, paper_bgcolor="rgba(0,0,0,0)",
                          plot_bgcolor="rgba(0,0,0,0)", font_color="#c7d3ea")
        st.plotly_chart(fig, use_container_width=True)

# ───────────────────────────── J. Live feed ─────────────────────────────
elif page == "🔴 Live Threat Feed":
    st.title("🔴 Live Threat Feed")
    st.caption("A simulated real-time stream of inbound URLs being scored by the model — like a SOC console.")
    c1, c2, c3 = st.columns([1, 1, 2])
    running = c1.toggle("▶️ Stream", value=True)
    speed = c2.slider("URLs / refresh", 1, 5, 2)
    only_bad = c3.toggle("Show only Suspicious + Phishing", value=False)

    @st.fragment(run_every=2 if running else None)
    def feed_panel():
        import random
        from src.data import _phish, _legit
        rng = random.Random()
        if running:
            for _ in range(speed):
                u = _phish(rng) if rng.random() < .45 else _legit(rng)
                r = analyze(u, model_name, explain=False)
                st.session_state.feed.insert(0, {"Time": datetime.datetime.now().strftime("%H:%M:%S"),
                                                 "URL": u, "Risk score": r["score"],
                                                 "Verdict": verdict_of(r["score"])})
            st.session_state.feed = st.session_state.feed[:120]
        df = pd.DataFrame(st.session_state.feed)
        if df.empty:
            st.info("Turn the stream on to start receiving URLs.")
            return
        view = df[df.Verdict != "Safe"] if only_bad else df
        k = st.columns(4)
        k[0].metric("Events", len(df))
        k[1].metric("Phishing", int((df.Verdict == "Phishing").sum()))
        k[2].metric("Suspicious", int((df.Verdict == "Suspicious").sum()))
        k[3].metric("Avg risk", f"{df['Risk score'].mean():.1f}%")
        left, right = st.columns([1.7, 1])
        left.dataframe(view.head(40), use_container_width=True, hide_index=True, height=420)
        spark = df.iloc[::-1].reset_index(drop=True)
        fig = px.line(spark, y="Risk score", labels={"index": "event", "Risk score": "risk %"})
        fig.update_traces(line=dict(color="#38bdf8", width=2))
        fig.add_hline(y=st.session_state.get("thr_hi", 70), line_dash="dash", line_color=BAD)
        fig.update_layout(height=420, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#c7d3ea")
        right.plotly_chart(fig, use_container_width=True)

    feed_panel()
    if st.button("🧹 Clear feed"):
        st.session_state.feed = []; st.rerun()

# ───────────────────────────── K. Extension ─────────────────────────────
else:
    st.title("🌐 Chrome Extension Integration")
    api = st.text_input("Backend URL", "http://127.0.0.1:5000")
    online, info = False, {}
    try:
        import requests
        info = requests.get(f"{api}/health", timeout=2).json(); online = True
    except Exception:
        pass
    dot = SAFE if online else BAD
    st.markdown(f"<div class='card'><span class='dot' style='background:{dot}'></span>"
                f"<b>{'API online' if online else 'API offline'}</b> — {api}"
                f"{'  ·  model: ' + str(info.get('model', '')) if online else '  ·  start it with <code>python backend/api.py</code>'}"
                "</div>", unsafe_allow_html=True)
    st.subheader("Last 5 URLs checked via the extension")
    ext = db.history(5, source="extension")
    st.dataframe(ext if not ext.empty else pd.DataFrame({"info": ["No extension scans yet"]}),
                 use_container_width=True, hide_index=True)
    with st.expander("📦 How to install the extension"):
        st.markdown("""
1. Run the backend: `python backend/api.py` (listens on port 5000).
2. Open `chrome://extensions` and enable **Developer mode**.
3. Click **Load unpacked** and select the `extension/` folder from this project.
4. Browse any site — the toolbar badge shows the live risk score, and pages above 70% risk
   get a red warning banner injected at the top.
""")
    with st.expander("🔌 API reference"):
        st.code("""POST /predict   {"url": "..."}        -> score, verdict, shap, reasons
POST /batch     {"urls": [...]}       -> bulk results
GET  /history?limit=20                -> recent scans
GET  /health                          -> {"status":"ok","model":"xgboost"}""", language="text")
