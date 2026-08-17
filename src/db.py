"""SQLite scan logging shared by the dashboard, Flask API and Chrome extension."""
from __future__ import annotations
import os, sqlite3, datetime
import pandas as pd

DB_PATH = os.environ.get("PHISHGUARD_DB", os.path.join(os.path.dirname(__file__), "..", "data", "scans.db"))

def _conn():
    os.makedirs(os.path.dirname(os.path.abspath(DB_PATH)), exist_ok=True)
    c = sqlite3.connect(DB_PATH, check_same_thread=False)
    c.execute("""CREATE TABLE IF NOT EXISTS scans(
        id INTEGER PRIMARY KEY AUTOINCREMENT, url TEXT, ts TEXT, score REAL,
        verdict TEXT, source TEXT, top_features TEXT)""")
    return c

def log_scan(url, score, verdict, source="dashboard", top_features=""):
    c = _conn()
    c.execute("INSERT INTO scans(url,ts,score,verdict,source,top_features) VALUES(?,?,?,?,?,?)",
              (url, datetime.datetime.now().isoformat(timespec="seconds"), float(score), verdict, source, top_features))
    c.commit(); c.close()

def history(limit: int = 50, source: str | None = None) -> pd.DataFrame:
    c = _conn()
    q = "SELECT url,ts,score,verdict,source,top_features FROM scans"
    args: list = []
    if source: q += " WHERE source=?"; args.append(source)
    q += " ORDER BY id DESC LIMIT ?"; args.append(limit)
    df = pd.read_sql_query(q, c, params=args); c.close()
    return df

def stats() -> dict:
    df = history(100000)
    if df.empty: return {"total": 0, "phish_rate": 0.0, "today": 0, "yesterday": 0}
    today = datetime.date.today().isoformat()
    yday = (datetime.date.today() - datetime.timedelta(days=1)).isoformat()
    return {"total": len(df),
            "phish_rate": round(100 * (df.verdict == "Phishing").mean(), 1),
            "today": int(df.ts.str.startswith(today).sum()),
            "yesterday": int(df.ts.str.startswith(yday).sum())}
