// Trace drawing, shared by the Programs page: a timeline (one lane per thread, plus the GPU's own
// timestamps on a lane of their own), per-span totals, data movement stats, and the source pane that
// lights up the spans a line produced.

import { linTicks } from "./charts.js";
import { $, esc, fmtBytes, fmtMs, fmtUs, hideTip, rankColors, shapes, showTip } from "./util.js";

export const onLane = (e) => !!e.args?.lane;

// Nests events (one thread) by time. Sets e._parent, e._depth, e._self (µs).
export function nest(events) {
  const sorted = [...events].sort((a, b) => a.ts - b.ts || b.dur - a.dur);
  const stack = [];
  for (const e of sorted) {
    while (stack.length && stack[stack.length - 1].ts + stack[stack.length - 1].dur < e.ts + e.dur - 1e-3) stack.pop();
    e._parent = stack[stack.length - 1] || null;
    e._depth = stack.length;
    e._self = e.dur;
    if (e._parent) e._parent._self -= e.dur;
    stack.push(e);
  }
  for (const e of sorted) e._self = Math.max(e._self, 0);
  return sorted;
}
function nestByThread(events) {
  const lanes = {};
  for (const e of events) (lanes[e.tid] = lanes[e.tid] || []).push(e);
  return Object.values(lanes).flatMap(nest);
}

// Which span names a source line calls: identifiers followed by "(" (template arguments allowed).
const CALL = /([A-Za-z_]\w*)\s*(?:<[^<>()]*>)?\s*\(/g;
const lineOps = (text) => [...text.matchAll(CALL)].map((m) => m[1]);
const CALL_SPAN = { to_vector: "copy_to_host", item: "copy_to_host" };
function callMatches(name, op) {
  const bare = name.replace(/^(Tensor::|gpu:)/, "");
  const want = CALL_SPAN[op] || op;
  return bare === want || bare.startsWith(want + "_");
}
function spanMatchesLine(e, ops) {
  for (let s = e; s; s = s._parent) if (ops.some((op) => callMatches(s.name, op))) return true;
  return false;
}

export function movementStats(ev) {
  const sum = (name) => ev.filter((e) => e.name === name).reduce((s, e) => s + (e.args?.bytes || 0), 0);
  const count = (name) => ev.filter((e) => e.name === name).length;
  const out = [];
  if (count("vk::upload")) out.push([fmtBytes(sum("vk::upload")) + " in " + count("vk::upload"), "host → GPU"]);
  if (count("vk::readback")) out.push([fmtBytes(sum("vk::readback")) + " in " + count("vk::readback"), "GPU → host"]);
  if (count("vk::copy")) out.push([fmtBytes(sum("vk::copy")), "GPU → GPU copies"]);
  if (count("vk::dispatch")) out.push([count("vk::dispatch") + " in " + count("vk::submit") + " submit" + (count("vk::submit") === 1 ? "" : "s"), "dispatches"]);
  if (count("vk::wait")) out.push([fmtUs(ev.filter((e) => e.name === "vk::wait").reduce((s, e) => s + e.dur, 0)), "host waiting on the GPU"]);
  const gpu = ev.filter(onLane);
  if (gpu.length) out.push([fmtUs(gpu.reduce((s, e) => s + e.dur, 0)), "GPU busy (timestamps)"]);
  // Overlap: per batch, the sum of the commands' GPU times over the batch's span on the GPU. Above
  // 1.0x, commands of one dependency level ran at the same time; 1.0x means they ran one by one.
  const batches = {};
  for (const e of gpu) {
    const m = /batch (\d+)/.exec(e.args?.detail || "");
    if (!m) continue;
    const b = (batches[m[1]] = batches[m[1]] || { lo: Infinity, hi: 0, busy: 0 });
    b.lo = Math.min(b.lo, e.ts); b.hi = Math.max(b.hi, e.ts + e.dur); b.busy += e.dur;
  }
  const list = Object.values(batches).filter((b) => b.hi > b.lo);
  if (list.length) {
    const busy = list.reduce((s, b) => s + b.busy, 0), span = list.reduce((s, b) => s + (b.hi - b.lo), 0);
    out.push([(busy / span).toFixed(2) + "×", "GPU overlap (busy ÷ batch span)"]);
  }
  return out;
}

// ids: {timeline, stats, agg, events, code, codeFile, zoom}
export function renderTrace(ids, rawEvents, meta) {
  const ev = (rawEvents || []).filter((e) => e.ph === "X" || e.dur != null);
  nestByThread(ev);
  const label = (e) => (e.name === "kernel" && e._parent ? e._parent.name + " · kernel" : e.name);
  const totals = {};
  for (const e of ev) totals[label(e)] = (totals[label(e)] || 0) + e._self;
  const color = rankColors(totals);
  renderSource(ids, ev, meta.source);
  if (!ev.length) {
    $(ids.timeline).innerHTML = `<p class="note" style="padding:14px">${esc(meta.empty || "No events yet.")}</p>`;
    $(ids.stats).innerHTML = meta.error ? `<div class="err">${esc(meta.error)}</div>` : "";
    $(ids.agg).innerHTML = ""; $(ids.events).innerHTML = "";
    return;
  }
  const t0 = Math.min(...ev.map((e) => e.ts)), t1 = Math.max(...ev.map((e) => e.ts + e.dur));
  const span = Math.max(t1 - t0, 1e-3);
  const byTid = {};
  for (const e of ev) {
    const lane = (byTid[e.tid] = byTid[e.tid] || { rows: 1, items: [] });
    lane.rows = Math.max(lane.rows, e._depth + 1); lane.items.push(e);
  }
  const zoom = Number($(ids.zoom)?.value || 1);
  const L = 74, rowH = 20, width = Math.max($(ids.timeline).clientWidth - 2, 400) * zoom;
  const X = (t) => L + (t - t0) / span * (width - L - 10);
  let y = 24, body = "";
  for (const tid of Object.keys(byTid).sort((a, b) => a - b)) {
    const lane = byTid[tid];
    const laneName = lane.items[0].args?.lane;
    body += `<text x="8" y="${y + 14}" style="fill:${laneName ? "var(--green)" : "var(--muted)"}">${laneName ? esc(laneName.split(" ")[0]) : "thread " + tid}</text>`;
    for (const e of lane.items) {
      const x = X(e.ts), w = Math.max(X(e.ts + e.dur) - x, 1), yy = y + e._depth * rowH;
      body += `<rect x="${x}" y="${yy + 2}" width="${w}" height="${rowH - 4}" rx="2" fill="${color(label(e))}" data-i="${ev.indexOf(e)}"/>`;
      if (w > 40) body += `<text x="${x + 4}" y="${yy + 14}" style="fill:#0c0d0d;pointer-events:none;font-weight:500">${esc(e.name.replace("Tensor::", "").slice(0, Math.floor(w / 6)))}</text>`;
    }
    y += lane.rows * rowH + 8;
  }
  let axis = "";
  for (const v of linTicks(0, span)) axis += `<line class="grid" x1="${X(t0 + v)}" x2="${X(t0 + v)}" y1="16" y2="${y}"/><text x="${X(t0 + v)}" y="12" text-anchor="middle">${fmtUs(v)}</text>`;
  $(ids.timeline).innerHTML = `<svg width="${width}" height="${y}">${axis}${body}</svg>`;
  $(ids.timeline).querySelectorAll("rect").forEach((r) => {
    const e = ev[Number(r.dataset.i)];
    r.addEventListener("mouseenter", () => markLine(ids, e));
    r.addEventListener("mouseleave", () => markLine(ids, null));
    r.addEventListener("mousemove", (m) => showTip(m, `<b>${esc(label(e))}</b> · ${fmtUs(e.dur)} (self ${fmtUs(e._self)})${e.args?.bytes != null ? " · " + fmtBytes(e.args.bytes) : ""}<br>${esc(e.args?.device || "")} ${esc(e.args?.dtype || "")}<br>${e.args?.detail ? `<span style="display:inline-block;max-width:460px">${esc(e.args.detail).replaceAll(" · ", "<br>")}</span><br>` : `<span class="mono">${shapes(e.args?.inputs)} → ${shapes(e.args?.outputs)}</span><br>`}at ${fmtUs(e.ts - t0)}`));
    r.addEventListener("mouseleave", hideTip);
  });

  const busy = ev.filter((e) => !e._parent && !onLane(e)).reduce((s, e) => s + e.dur, 0);
  const check = meta.check;
  $(ids.stats).innerHTML = [
    ...(meta.total_ms ? [[fmtMs(meta.total_ms), "program wall time"]] : []),
    ...(meta.iteration_ms ? [[fmtMs(meta.iteration_ms), "per iteration"]] : []),
    [ev.filter((e) => e.name === "kernel").length, "kernel calls"],
    [fmtUs(busy), "inside the library"],
    [(100 * busy / span).toFixed(0) + "%", "library share of the span"],
    ...movementStats(ev),
    ...(meta.metrics || []).map((m) => [Number.isInteger(m.value) ? m.label.startsWith("bytes") ? fmtBytes(m.value) : String(m.value) : m.value.toPrecision(3), m.label]),
    ...(check ? [[check.ok ? (check.max_abs_error === 0 ? "exact" : "ok · " + check.max_abs_error.toPrecision(2)) : "WRONG · " + check.max_abs_error.toPrecision(3), `result vs ${check.against}`]] : []),
  ].map(([v, l]) => `<div class="stat"><b>${esc(v)}</b><span>${esc(l)}</span></div>`).join("") +
    (meta.error ? `<div class="err" style="width:100%">${esc(meta.error)}</div>` : "");

  const agg = {};
  for (const e of ev) {
    const a = (agg[label(e)] = agg[label(e)] || { n: 0, total: 0, self: 0, max: 0, devices: new Set() });
    a.n++; a.total += e.dur; a.self += e._self; a.max = Math.max(a.max, e.dur);
    if (e.args?.device) a.devices.add(e.args.device);
    if (e.args?.bytes != null) a.bytes = (a.bytes || 0) + e.args.bytes;
  }
  $(ids.agg).innerHTML = '<thead><tr><th>span</th><th class="num">count</th><th class="num">self</th><th class="num">incl. inner</th><th class="num">mean</th><th class="num">max</th><th>share of self time</th><th class="num">bytes</th><th>devices</th></tr></thead><tbody>' +
    Object.entries(agg).sort((a, b) => b[1].self - a[1].self).map(([name, a]) =>
      `<tr><td class="mono"><span class="sw" style="background:${color(name)}"></span>${esc(name)}</td><td class="num">${a.n}</td><td class="num"><b>${fmtUs(a.self)}</b></td><td class="num">${fmtUs(a.total)}</td><td class="num">${fmtUs(a.total / a.n)}</td><td class="num">${fmtUs(a.max)}</td><td style="min-width:160px"><div style="display:flex;align-items:center;gap:8px"><div style="flex:1;background:var(--raised);border-radius:2px"><div style="background:${color(name)};height:7px;border-radius:2px;width:${Math.min(100, 100 * a.self / busy).toFixed(1)}%"></div></div><span class="note" style="width:42px;text-align:right">${(100 * a.self / busy).toFixed(1)}%</span></div></td><td class="num">${a.bytes != null ? fmtBytes(a.bytes) : ""}</td><td class="mono">${[...a.devices].join(", ")}</td></tr>`).join("") + "</tbody>";
  $(ids.events).innerHTML = '<thead><tr><th class="num">start</th><th class="num">duration</th><th>span</th><th>device</th><th>inputs</th><th>outputs</th><th class="num">bytes</th><th>what happened</th></tr></thead><tbody>' +
    ev.slice(0, 2000).map((e) => `<tr><td class="num">${fmtUs(e.ts - t0)}</td><td class="num">${fmtUs(e.dur)}</td><td class="mono">${"· ".repeat(e._depth)}${esc(label(e))}</td><td>${esc(e.args?.device || "")}</td><td class="mono">${shapes(e.args?.inputs)}</td><td class="mono">${shapes(e.args?.outputs)}</td><td class="num">${e.args?.bytes != null ? fmtBytes(e.args.bytes) : ""}</td><td class="note">${esc(e.args?.detail || "")}</td></tr>`).join("") + "</tbody>";
}

function renderSource(ids, ev, src) {
  const code = $(ids.code);
  if (!src) { code.innerHTML = '<div class="note" style="padding:8px 12px">No source.</div>'; return; }
  $(ids.codeFile).textContent = src.file;
  const names = new Set(ev.map((e) => e.name));
  code.innerHTML = src.lines.map((text, i) => {
    const trimmed = text.trim();
    const comment = trimmed.startsWith("//") || trimmed.startsWith("#include");
    const ops = comment ? [] : lineOps(text).filter((op) => [...names].some((n) => callMatches(n, op)));
    let html = esc(text);
    if (comment) html = `<span class="cm">${html}</span>`;
    else html = html.replace(/([A-Za-z_]\w*)(\s*(?:&lt;[^&]*&gt;)?\s*\()/g, (m, id, paren) => (ops.includes(id) ? `<b>${id}</b>${paren}` : m))
      .replace(/(\/\/.*)$/, '<span class="cm">$1</span>');
    return `<div class="${ops.length ? "hit" : ""}" data-ops="${ops.join(" ")}"><i>${src.first_line + i}</i>${html || " "}</div>`;
  }).join("");
  code.querySelectorAll("div.hit").forEach((line) => {
    const ops = line.dataset.ops.split(" ");
    line.addEventListener("mouseenter", () => {
      line.classList.add("on");
      $(ids.timeline).querySelectorAll("rect").forEach((r) => r.classList.toggle("dim", !spanMatchesLine(ev[Number(r.dataset.i)], ops)));
    });
    line.addEventListener("mouseleave", () => {
      line.classList.remove("on");
      $(ids.timeline).querySelectorAll("rect").forEach((r) => r.classList.remove("dim"));
    });
  });
}

function markLine(ids, e) {
  $(ids.code).querySelectorAll("div.hit").forEach((line) => line.classList.toggle("on", !!e && spanMatchesLine(e, line.dataset.ops.split(" "))));
}
