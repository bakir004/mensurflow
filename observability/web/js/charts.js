// SVG charts with no library: a line chart (time or numbers on x, optional log y) and a heatmap.

import { bindTips, esc } from "./util.js";

export function linTicks(a, b) {
  const step = Math.pow(10, Math.floor(Math.log10((b - a) / 4 || 1)));
  const m = [1, 2, 5, 10].find((k) => (b - a) / (k * step) <= 5) * step;
  const out = [];
  for (let v = Math.ceil(a / m) * m; v <= b; v += m) out.push(+v.toPrecision(10));
  return out;
}

function logTicks(a, b) {
  const out = [];
  for (let e = Math.floor(a); e <= Math.ceil(b); e++) for (const k of [1, 2, 5]) {
    const v = k * Math.pow(10, e);
    if (Math.log10(v) >= a && Math.log10(v) <= b) out.push(v);
  }
  return out.length >= 2 ? out : [Math.pow(10, a), Math.pow(10, b)];
}

// series: [{name, color, points: [[x, y, tipHtml?], ...]}]
// o: {fmtX, fmtY, ylog, height, xlabel}
export function lineChart(el, series, o) {
  const W = Math.max(el.clientWidth, 320), H = o.height || 220, R = 12, T = 10, B = 30;
  const pts = series.flatMap((s) => s.points).filter((p) => p[1] > 0 && isFinite(p[1]));
  if (!pts.length) { el.innerHTML = `<p class="note" style="padding:8px 0">${esc(o.empty || "No data yet.")}</p>`; return; }
  const ty = o.ylog ? Math.log10 : (v) => v;
  let x0 = Math.min(...pts.map((p) => p[0])), x1 = Math.max(...pts.map((p) => p[0]));
  let y0 = Math.min(...pts.map((p) => ty(p[1]))), y1 = Math.max(...pts.map((p) => ty(p[1])));
  if (!o.ylog) y0 = Math.min(0, y0);
  if (x0 === x1) { x0 -= 1; x1 += 1; }
  if (y0 === y1) { y0 -= 0.5; y1 += 0.5; }
  const pad = (y1 - y0) * 0.08; y1 += pad; if (o.ylog) y0 -= pad;
  const yticks = o.ylog ? logTicks(y0, y1) : linTicks(y0, y1);
  const L = Math.max(46, 10 + 6.2 * Math.max(...yticks.map((v) => String(o.fmtY(v)).length)));
  const X = (v) => L + (v - x0) / (x1 - x0) * (W - L - R);
  const Y = (v) => T + (1 - (ty(v) - y0) / (y1 - y0)) * (H - T - B);
  let svg = `<svg width="${W}" height="${H}">`;
  for (const v of yticks) svg += `<line class="grid" x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${L - 6}" y="${Y(v) + 3}" text-anchor="end">${esc(o.fmtY(v))}</text>`;
  const xticks = o.xticks ? o.xticks(x0, x1) : linTicks(x0, x1);
  for (const v of xticks) svg += `<text x="${X(v)}" y="${H - B + 15}" text-anchor="middle">${esc(o.fmtX(v))}</text>`;
  if (o.xlabel) svg += `<text x="${(L + W - R) / 2}" y="${H - 2}" text-anchor="middle">${esc(o.xlabel)}</text>`;
  for (const s of series) {
    const p = s.points.filter((q) => q[1] > 0 && isFinite(q[1])).sort((a, b) => a[0] - b[0]);
    if (!p.length) continue;
    if (!s.dotsOnly) svg += `<polyline fill="none" stroke="${s.color}" stroke-width="1.8" ${s.dash ? 'stroke-dasharray="5 4"' : ""} points="${p.map((q) => X(q[0]) + "," + Y(q[1])).join(" ")}"/>`;
    for (const q of p) {
      const tip = q[2] || `<b>${esc(s.name)}</b><br>${esc(o.fmtX(q[0]))}: ${esc(o.fmtY(q[1]))}`;
      svg += `<circle cx="${X(q[0])}" cy="${Y(q[1])}" r="${s.r || 3}" fill="${q[3] || s.color}" ${q[4] ? `fill-opacity="0" stroke="${s.color}"` : ""} data-tip="${esc(tip)}"/>`;
    }
  }
  if (o.hline) svg += `<line x1="${L}" x2="${W - R}" y1="${Y(o.hline.y)}" y2="${Y(o.hline.y)}" stroke="${o.hline.color}" stroke-dasharray="4 4"/><text x="${W - R}" y="${Y(o.hline.y) - 4}" text-anchor="end" style="fill:${o.hline.color}">${esc(o.hline.label)}</text>`;
  svg += "</svg>";
  el.innerHTML = svg + (series.length > 1 || o.legend ? '<div class="legend">' + series.map((s) => `<span><i style="background:${s.color}"></i>${esc(s.name)}</span>`).join("") + "</div>" : "");
  bindTips(el);
}

// A time axis: ticks at round days/hours.
export function timeTicks(a, b) {
  const span = b - a, n = 5;
  return Array.from({ length: n }, (_, i) => a + (span * i) / (n - 1));
}
export function fmtDate(t) {
  const d = new Date(t);
  return d.toLocaleDateString(undefined, { month: "short", day: "numeric" }) + " " + d.toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit" });
}

// Heatmap: xs, ys (axis values), value(x, y) -> number|null, colours from green (fast) to red (slow).
export function heatmap(el, xs, ys, value, o) {
  const vals = [];
  for (const y of ys) for (const x of xs) { const v = value(x, y); if (v != null && isFinite(v)) vals.push(v); }
  if (!vals.length) { el.innerHTML = '<p class="note">No measured points on these axes yet.</p>'; return; }
  const lo = Math.min(...vals), hi = Math.max(...vals);
  const color = (v) => {
    const t = hi > lo ? Math.log(v / lo) / Math.log(hi / lo) : 0; // log scale: 2x slower is the same step anywhere
    const hue = 160 - 160 * Math.min(1, t);
    return `hsl(${hue} 70% ${30 + 10 * (1 - t)}%)`;
  };
  let html = `<div class="heat" style="grid-template-columns: 46px repeat(${xs.length}, 46px)"><div class="ax">${esc(o.ylabel)}↓ ${esc(o.xlabel)}→</div>`;
  html += xs.map((x) => `<div class="ax">${x}</div>`).join("");
  for (const y of ys) {
    html += `<div class="ax">${y}</div>`;
    for (const x of xs) {
      const v = value(x, y);
      const best = v === lo;
      html += v == null ? `<div class="h empty">·</div>` :
        `<div class="h" style="background:${color(v)};${best ? "outline:2px solid #fff" : ""}" data-tip="${esc(`${o.xlabel}=${x}, ${o.ylabel}=${y}<br><b>${o.fmt(v)}</b>${best ? " (best)" : ""}<br><span class='mono'>best over the other parameters</span>`)}">${o.short(v)}</div>`;
    }
  }
  el.innerHTML = html + "</div>";
  bindTips(el);
}
