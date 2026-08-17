chrome.runtime.onMessage.addListener((msg) => {
  if (msg.type !== "PHISHGUARD_WARN" || document.getElementById("phishguard-banner")) return;
  const b = document.createElement("div");
  b.id = "phishguard-banner";
  b.style.cssText = "position:fixed;top:0;left:0;right:0;z-index:2147483647;background:#ef4444;color:#fff;" +
    "font:600 15px/1.4 system-ui,sans-serif;padding:14px 18px;display:flex;gap:12px;align-items:center;" +
    "box-shadow:0 4px 18px rgba(0,0,0,.35)";
  b.innerHTML = `<span style="font-size:20px">⚠️</span>
    <span>PhishGuard AI: this page scored <b>${msg.res.score}%</b> phishing risk — ${msg.res.reasons?.[0] || "multiple red flags"}. Do not enter passwords or payment details.</span>`;
  const x = document.createElement("button");
  x.textContent = "Dismiss";
  x.style.cssText = "margin-left:auto;background:#fff;color:#ef4444;border:0;border-radius:8px;padding:6px 14px;font-weight:700;cursor:pointer";
  x.onclick = () => b.remove();
  b.appendChild(x);
  document.documentElement.appendChild(b);
});
