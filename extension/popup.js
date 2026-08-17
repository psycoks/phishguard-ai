const colors = { Safe: "#22c55e", Suspicious: "#f59e0b", Phishing: "#ef4444" };
function render(res) {
  if (!res || res.error) { document.getElementById("verdict").textContent = "backend offline"; return; }
  document.getElementById("score").textContent = res.score + "%";
  const v = document.getElementById("verdict");
  v.textContent = res.verdict;
  v.style.background = colors[res.verdict] + "22";
  v.style.color = colors[res.verdict];
  v.style.border = "1px solid " + colors[res.verdict];
  document.getElementById("url").textContent = res.url;
  document.getElementById("reasons").innerHTML =
    (res.reasons || []).slice(0, 3).map(r => `<li>${r}</li>`).join("") || "<li>No dominant signal</li>";
}
(async () => {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  const store = await chrome.storage.local.get(["r:" + tab.id]);
  const cached = store["r:" + tab.id];
  if (cached) render(cached);
  else chrome.runtime.sendMessage({ type: "SCAN", url: tab.url }, render);
})();
document.getElementById("go").onclick = () => {
  const url = document.getElementById("manual").value.trim();
  if (url) chrome.runtime.sendMessage({ type: "SCAN", url }, render);
};
