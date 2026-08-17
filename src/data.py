"""Synthetic-but-realistic URL corpus generator (legitimate vs phishing)."""
from __future__ import annotations
import random
import pandas as pd
from .features import extract_features, POPULAR_BRANDS, SUSPICIOUS_WORDS, SHORTENERS

LEGIT_DOMAINS = ["google.com","paypal.com","apple.com","amazon.in","microsoft.com","github.com",
 "wikipedia.org","netflix.com","linkedin.com","stackoverflow.com","nptel.ac.in","irctc.co.in",
 "hdfcbank.com","sbi.co.in","icicibank.com","flipkart.com","zomato.com","bbc.co.uk","nytimes.com",
 "python.org","kaggle.com","openai.com","cloudflare.com","adobe.com","dropbox.com","reddit.com",
 "medium.com","coursera.org","udemy.com","gov.in","nic.in","iitb.ac.in","spotify.com","swiggy.com"]
LEGIT_PATHS = ["","/","/about","/pricing","/docs/getting-started","/blog/2026/03/model-cards",
 "/search?q=phishing","/user/profile","/products/laptops","/help/contact","/careers"]
TLD_BAD = ["tk","ml","ga","cf","xyz","top","click","work","gq","zip"]

def _legit(rng: random.Random) -> str:
    d = rng.choice(LEGIT_DOMAINS)
    sub = rng.choice(["", "", "", "www.", "docs.", "support.", "m."])
    return f"https://{sub}{d}{rng.choice(LEGIT_PATHS)}"

def _phish(rng: random.Random) -> str:
    brand = rng.choice(POPULAR_BRANDS)
    kind = rng.randint(0, 6)
    word = rng.choice(SUSPICIOUS_WORDS)
    if kind == 0:  # brand in subdomain of junk domain
        return f"http://{brand}.{word}-{rng.randint(10,999)}.{rng.choice(TLD_BAD)}/{word}.php?id={rng.randint(1000,99999)}"
    if kind == 1:  # raw IP host
        ip = ".".join(str(rng.randint(11, 240)) for _ in range(4))
        return f"http://{ip}/{brand}/{word}/index.html"
    if kind == 2:  # typosquat
        b = list(brand); i = rng.randrange(len(b))
        b[i] = rng.choice("01l3rn")
        return f"http://{''.join(b)}-{word}.com/{word}?session={rng.randint(10**6,10**8)}"
    if kind == 3:  # shortener
        return f"http://{rng.choice(list(SHORTENERS))}/{''.join(rng.choices('abcdefgHIJK123456', k=7))}"
    if kind == 4:  # hyphen soup / long
        return ("http://" + "-".join([brand, word, "account", str(rng.randint(100, 9999))]) +
                f".{rng.choice(TLD_BAD)}/{word}/{word}/secure-{rng.randint(1000,999999)}/login.html")
    if kind == 5:  # @ redirect trick
        return f"http://{word}.{rng.choice(TLD_BAD)}@{brand}.com.{word}{rng.randint(1,99)}.net/{word}"
    return (f"http://{brand}{rng.randint(1,99)}.{word}.{rng.choice(TLD_BAD)}:{rng.choice([8080,8000,4433])}"
            f"//{word}?redirect=http://{brand}.com&token={rng.randint(10**7,10**9)}")

def _page(label: int, rng: random.Random) -> dict:
    if label:
        return {"external_link_ratio": round(rng.uniform(0.55, 0.98), 3),
                "has_login_form": rng.random() < 0.82, "favicon_mismatch": rng.random() < 0.6,
                "redirect_count": rng.randint(1, 5), "meta_refresh": rng.random() < 0.35}
    return {"external_link_ratio": round(rng.uniform(0.02, 0.45), 3),
            "has_login_form": rng.random() < 0.25, "favicon_mismatch": rng.random() < 0.05,
            "redirect_count": rng.randint(0, 1), "meta_refresh": rng.random() < 0.03}

def _hard_legit(rng: random.Random) -> str:
    """Legitimate but noisy-looking URLs (long, param heavy, login pages)."""
    d = rng.choice(LEGIT_DOMAINS)
    return (f"https://secure-login.{d}/account/verify?session={rng.randint(10**8,10**10)}"
            f"&ref=update-billing-{rng.randint(100,9999)}")

def _hard_phish(rng: random.Random) -> str:
    """Well-disguised phishing: HTTPS, short, clean-looking domain."""
    brand = rng.choice(POPULAR_BRANDS)
    return f"https://{brand}-{rng.choice(['id','sso','my','portal'])}.com/{rng.choice(['login','signin'])}"

def build_dataset(n: int = 6000, seed: int = 42) -> pd.DataFrame:
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        label = int(i % 2 == 0)
        hard = rng.random() < 0.28          # realistic hard/ambiguous cases
        if label:
            url = _hard_phish(rng) if hard else _phish(rng)
        else:
            url = _hard_legit(rng) if hard else _legit(rng)
        page = _page(label if not hard else 1 - label, rng) if hard else _page(label, rng)
        f = extract_features(url, page)
        # simulated WHOIS ages: phishing domains are typically brand new
        if hard:
            f["domain_age_days"] = rng.randint(150, 900)
        else:
            f["domain_age_days"] = rng.randint(0, 120) if label else rng.randint(400, 9000)
        f["url"] = url; f["label"] = label
        rows.append(f)
    df = pd.DataFrame(rows)
    # small amount of label noise, as in real-world crowd-sourced blocklists
    flip = df.sample(frac=0.02, random_state=seed).index
    df.loc[flip, "label"] = 1 - df.loc[flip, "label"]
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)
