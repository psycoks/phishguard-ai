"""URL + page feature extraction for PhishGuard."""
from __future__ import annotations
import math, re, socket
from urllib.parse import urlparse

SHORTENERS = {"bit.ly","tinyurl.com","goo.gl","t.co","ow.ly","is.gd","buff.ly",
              "cutt.ly","rebrand.ly","shorturl.at","tiny.cc","rb.gy"}
SUSPICIOUS_WORDS = ["login","verify","secure","account","update","bank","confirm",
                    "signin","password","wallet","invoice","billing","suspend",
                    "unlock","free","bonus","gift","recover","webscr","alert"]
POPULAR_BRANDS = ["google","paypal","apple","amazon","microsoft","facebook","netflix",
                  "instagram","whatsapp","linkedin","dropbox","adobe","chase","hdfc",
                  "sbi","icici","steam","binance","coinbase","outlook","yahoo"]
IP_RE = re.compile(r"^(\d{1,3}\.){3}\d{1,3}$")

FEATURE_NAMES = [
    "url_length","hostname_length","path_length","num_dots","num_hyphens","num_digits",
    "num_special_chars","num_subdomains","has_ip","is_shortener","uses_https","has_at_symbol",
    "double_slash_redirect","suspicious_word_count","brand_in_subdomain","typosquat_score",
    "domain_age_days","tld_risk","digit_ratio","entropy","num_params","port_in_url",
    "external_link_ratio","has_login_form","favicon_mismatch","redirect_count","meta_refresh",
]

def _entropy(s: str) -> float:
    if not s: return 0.0
    freq = {c: s.count(c) / len(s) for c in set(s)}
    return -sum(p * math.log2(p) for p in freq.values())

def _levenshtein(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]

def typosquat_score(hostname: str) -> float:
    """0 = no resemblance, 1 = near-identical to a popular brand but not the real one."""
    core = hostname.lower().split(":")[0]
    parts = [p for p in core.split(".") if p not in ("www",)]
    best = 0.0
    for label in parts:
        for brand in POPULAR_BRANDS:
            if label == brand:
                return 0.0
            d = _levenshtein(label, brand)
            if 0 < d <= 2 and abs(len(label) - len(brand)) <= 2:
                best = max(best, 1.0 - (d - 1) * 0.35)
    return round(best, 3)

RISKY_TLDS = {"tk","ml","ga","cf","gq","xyz","top","work","click","country","zip","review","fit"}

def domain_age_days(hostname: str, offline: bool = True) -> int:
    """WHOIS lookup for real domain age. Falls back to -1 (unknown) when offline."""
    if offline:
        return -1
    try:
        import whois, datetime
        w = whois.whois(hostname)
        created = w.creation_date
        if isinstance(created, list): created = created[0]
        if not created: return -1
        return (datetime.datetime.now() - created).days
    except Exception:
        return -1

def extract_features(url: str, page: dict | None = None, whois_lookup: bool = False) -> dict:
    url = url.strip()
    if not re.match(r"^[a-zA-Z]+://", url):
        url = "http://" + url
    p = urlparse(url)
    host = (p.hostname or "")
    page = page or {}
    specials = sum(url.count(c) for c in "@?=&%$!*,~+")
    labels = [l for l in host.split(".") if l]
    f = {
        "url_length": len(url),
        "hostname_length": len(host),
        "path_length": len(p.path or ""),
        "num_dots": url.count("."),
        "num_hyphens": url.count("-"),
        "num_digits": sum(c.isdigit() for c in url),
        "num_special_chars": specials,
        "num_subdomains": max(0, len(labels) - 2),
        "has_ip": int(bool(IP_RE.match(host))),
        "is_shortener": int(host.lower().replace("www.", "") in SHORTENERS),
        "uses_https": int(p.scheme == "https"),
        "has_at_symbol": int("@" in url),
        "double_slash_redirect": int(url.rfind("//") > 7),
        "suspicious_word_count": sum(w in url.lower() for w in SUSPICIOUS_WORDS),
        "brand_in_subdomain": int(any(b in ".".join(labels[:-2]).lower() for b in POPULAR_BRANDS)) if len(labels) > 2 else 0,
        "typosquat_score": typosquat_score(host),
        "domain_age_days": domain_age_days(host, offline=not whois_lookup),
        "tld_risk": int((labels[-1].lower() if labels else "") in RISKY_TLDS),
        "digit_ratio": round(sum(c.isdigit() for c in url) / max(len(url), 1), 3),
        "entropy": round(_entropy(host), 3),
        "num_params": len([x for x in (p.query or "").split("&") if x]),
        "port_in_url": int(bool(p.port)),
        # page-content features (supplied by crawler / defaults when unavailable)
        "external_link_ratio": float(page.get("external_link_ratio", 0.25)),
        "has_login_form": int(page.get("has_login_form", 0)),
        "favicon_mismatch": int(page.get("favicon_mismatch", 0)),
        "redirect_count": int(page.get("redirect_count", 0)),
        "meta_refresh": int(page.get("meta_refresh", 0)),
    }
    return {k: f[k] for k in FEATURE_NAMES}

FEATURE_LABELS = {
    "url_length": "URL length", "hostname_length": "Hostname length", "path_length": "Path length",
    "num_dots": "Number of dots", "num_hyphens": "Number of hyphens", "num_digits": "Digits in URL",
    "num_special_chars": "Special characters", "num_subdomains": "Subdomain count",
    "has_ip": "IP address used as host", "is_shortener": "URL shortener", "uses_https": "HTTPS enabled",
    "has_at_symbol": "'@' symbol in URL", "double_slash_redirect": "Double-slash redirect",
    "suspicious_word_count": "Suspicious keywords", "brand_in_subdomain": "Brand name in subdomain",
    "typosquat_score": "Typosquatting similarity", "domain_age_days": "Domain age (days)",
    "tld_risk": "High-risk TLD", "digit_ratio": "Digit ratio", "entropy": "Hostname entropy",
    "num_params": "Query parameters", "port_in_url": "Explicit port",
    "external_link_ratio": "External/internal link ratio", "has_login_form": "Login form present",
    "favicon_mismatch": "Favicon from other domain", "redirect_count": "Redirect count",
    "meta_refresh": "Meta refresh tag",
}
