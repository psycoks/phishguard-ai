const API = "http://127.0.0.1:5000";

async function scan(url) {
  const r = await fetch(`${API}/predict`, {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ url, source: "extension" })
  });
  if (!r.ok) throw new Error("API error");
  return r.json();
}

function badge(tabId, res) {
  const color = res.score >= 70 ? "#ef4444" : res.score >= 40 ? "#f59e0b" : "#22c55e";
  chrome.action.setBadgeText({ tabId, text: String(Math.round(res.score)) });
  chrome.action.setBadgeBackgroundColor({ tabId, color });
}

chrome.tabs.onUpdated.addListener(async (tabId, info, tab) => {
  if (info.status !== "complete" || !tab.url || !/^https?:/.test(tab.url)) return;
  try {
    const res = await scan(tab.url);
    badge(tabId, res);
    await chrome.storage.local.set({ ["r:" + tabId]: res, last: res });
    if (res.score >= 70) chrome.tabs.sendMessage(tabId, { type: "PHISHGUARD_WARN", res }).catch(() => {});
  } catch (e) {
    chrome.action.setBadgeText({ tabId, text: "?" });
    chrome.action.setBadgeBackgroundColor({ tabId, color: "#64748b" });
  }
});

chrome.runtime.onMessage.addListener((msg, _s, send) => {
  if (msg.type === "SCAN") { scan(msg.url).then(send).catch(e => send({ error: String(e) })); return true; }
});
