// Small helpers shared by every page: DOM, formatting, the tooltip, the API and jobs.

export const $ = (id) => document.getElementById(id);

export function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

export function css(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }

// "gemm_strided_batched" -> "gemm_stri…d_batched": the start and the end stay readable.
export function middleEllipsis(text, max = 20) {
  if (text.length <= max) return text;
  const tail = Math.floor((max - 1) / 2), head = max - 1 - tail;
  return text.slice(0, head) + "…" + text.slice(text.length - tail);
}

export function fmtMs(ms) {
  if (ms == null || !isFinite(ms)) return "–";
  if (ms < 0.001) return (ms * 1e6).toFixed(0) + " ns";
  if (ms < 1) return (ms * 1e3).toPrecision(3) + " µs";
  if (ms < 1000) return ms.toPrecision(3) + " ms";
  return (ms / 1000).toPrecision(3) + " s";
}
export const fmtUs = (us) => fmtMs(us / 1000);
export function fmtBytes(n) {
  return n < 1024 ? n + " B" : n < 1048576 ? (n / 1024).toFixed(1) + " KiB" : (n / 1048576).toFixed(2) + " MiB";
}
export function fmtSize(n) {
  if (n >= 1 << 20 && n % (1 << 20) === 0) return n / (1 << 20) + "M";
  if (n >= 1024 && n % 1024 === 0) return n / 1024 + "K";
  return String(n);
}
export const shapes = (list) => (list || []).map((s) => "[" + s.join("×") + "]").join(" ") || "–";
export function ago(iso) {
  if (!iso) return "";
  const s = (Date.now() - new Date(iso).getTime()) / 1000;
  if (s < 60) return "just now";
  if (s < 3600) return Math.floor(s / 60) + " min ago";
  if (s < 86400) return Math.floor(s / 3600) + " h ago";
  return Math.floor(s / 86400) + " d ago";
}

// Deterministic colours for names (spans in a trace, ops).
const PALETTE = ["#6ea8ff", "#f39a4a", "#c084fc", "#2dd4bf", "#facc15", "#f472b6", "#a3e635", "#fb7185", "#38bdf8", "#fdba74"];
export function nameColor(name) {
  let h = 0;
  for (const c of String(name)) h = (h * 31 + c.charCodeAt(0)) >>> 0;
  return PALETTE[h % PALETTE.length];
}
export function rankColors(totals) {
  const rank = Object.keys(totals).sort((a, b) => totals[b] - totals[a]);
  return (name) => PALETTE[Math.max(rank.indexOf(name), 0) % PALETTE.length];
}

// ---------- tooltip ----------
const tip = () => $("tip");
export function showTip(event, html) {
  const t = tip();
  t.innerHTML = html; t.style.display = "block";
  const x = Math.min(event.clientX + 14, window.innerWidth - t.offsetWidth - 8);
  const y = Math.min(event.clientY + 14, window.innerHeight - t.offsetHeight - 8);
  t.style.left = x + "px"; t.style.top = y + "px";
}
export function hideTip() { tip().style.display = "none"; }
// Any element with data-tip (HTML) shows it on hover.
export function bindTips(root) {
  root.querySelectorAll("[data-tip]").forEach((el) => {
    el.addEventListener("mousemove", (e) => showTip(e, el.dataset.tip));
    el.addEventListener("mouseleave", hideTip);
  });
}

// ---------- server ----------
export async function api(path, body) {
  const response = await fetch(path, body === undefined ? {} :
    { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const data = await response.json();
  if (data && data.fatal) throw new Error(data.fatal);
  return data;
}

// Submits a job and follows it over Server-Sent Events. onEvent gets every event; the promise
// resolves with the final status ("done", "failed", "cancelled").
export async function runJob(request, onEvent) {
  const job = await api("/api/jobs", request);
  jobListeners.forEach((f) => f());
  return new Promise((resolve) => {
    const source = new EventSource(`/api/jobs/${job.id}/events`);
    source.onmessage = (message) => {
      const event = JSON.parse(message.data);
      onEvent(event);
      if (event.type === "done") {
        source.close();
        jobListeners.forEach((f) => f());
        resolve(event.status);
      }
    };
    source.onerror = () => { source.close(); jobListeners.forEach((f) => f()); resolve("failed"); };
  });
}
const jobListeners = new Set();
export const onJobsChanged = (f) => jobListeners.add(f);
export const stopJobs = () => api("/api/jobs/stop", {});

// ---------- copy as Markdown ----------
export function tableMarkdown(table) {
  const rows = [...table.querySelectorAll("tr")].filter((tr) => !tr.classList.contains("group"))
    .map((tr) => [...tr.children].map((c) => c.innerText.replace(/\s+/g, " ").replace(/[▶]/g, "").trim()));
  if (!rows.length) return "";
  const width = Math.max(...rows.map((r) => r.length));
  const line = (r) => "| " + Array.from({ length: width }, (_, i) => (r[i] || "").replace(/\|/g, "\\|")).join(" | ") + " |";
  return [line(rows[0]), "|" + " --- |".repeat(width), ...rows.slice(1).map(line)].join("\n");
}
export async function copyTable(table, button) {
  await navigator.clipboard.writeText(tableMarkdown(table));
  if (button) { const old = button.textContent; button.textContent = "Copied"; setTimeout(() => (button.textContent = old), 1200); }
}

export const PLAY = '<svg viewBox="0 0 10 10"><path d="M2 1l7 4-7 4z"/></svg>';
