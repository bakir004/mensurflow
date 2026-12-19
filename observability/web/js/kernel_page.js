// One kernel's page (#kernel/<name>):
//   - its call as a signature: the inputs the user's program decides (blue) and the settings that can be
//     set by hand or auto-tuned (green);
//   - everyone's latest time per way of running it, and the history of those times;
//   - auto-tuning: a grid search over each tunable setting's fixed values, with live progress, a heatmap
//     of two settings, and every stored tune of this kernel.

import { fmtDate, heatmap, lineChart, timeTicks } from "./charts.js";
import { $, PLAY, ago, api, bindTips, esc, fmtMs, runJob, shapes, stopJobs } from "./util.js";
import { CPU_MODES, GPU_MODES, MODE_COLOR, MODE_DEVICE, MODE_LONG, cellRow, currentPerson, opByName, runSettings, state } from "./state.js";
import { run as runCells } from "./kernels.js";

const pages = {}; // per kernel: { spaces: {device: space}, device, tune: {points, ...}, history, tunes }

export function renderKernelPage(el, name) {
  const op = opByName(name);
  if (!op) { el.innerHTML = `<p class="note">No kernel named ${esc(name)}.</p>`; return; }
  const page = (pages[name] = pages[name] || { spaces: {}, device: null, tune: null, history: [], tunes: [], who: "me" });
  const doc = op.doc;
  const modes = [...CPU_MODES, ...GPU_MODES];
  el.innerHTML = `
    <div class="khead"><h1>${esc(op.name)}</h1><span class="tag">${esc(op.group)}</span><span class="note">size = ${esc(op.unit)}</span></div>
    ${doc ? `<div class="note" style="max-width:900px">${esc(doc.text)} <span class="mono">${esc(doc.file)}:${doc.line}</span></div>` : ""}
    <div class="sig" id="kp-sig"><span class="note">reading the kernel's parameters…</span></div>
    <div class="sig-legend"><span><i style="background:var(--blue)"></i>input parameters: set by your program (shapes, scalars)</span>
      <span><i style="background:var(--green)"></i>tunable parameters: set by hand or found by the auto-tuner (defaults shown)</span>
      <span>Tunable on <select id="kp-sig-device"></select></span></div>

    <div class="panel"><header><h3>Times</h3><span class="note">latest per person, ${esc(state.settings.size_label)} size</span>
      <button class="btn" id="kp-run">${PLAY.replace("<svg", '<svg width="9" height="9" style="fill:currentColor"')} Run every way</button></header>
      <div class="body flush table-wrap"><table id="kp-times"></table></div></div>

    <div class="panel"><header><h3>History</h3>
      <select id="kp-who"><option value="me">mine</option><option value="all">everyone</option>${state.config.people.map((p) => `<option>${esc(p)}</option>`).join("")}</select></header>
      <div class="body"><div id="kp-history"></div></div></div>

    <div class="panel"><header><h3>Auto-tune</h3>
      <label class="ctl">Device <select id="kp-tdev"></select></label>
      <label class="ctl">Search <select id="kp-search"><option value="grid">grid (every point)</option><option value="binary">binary sampling (fast)</option></select></label>
      <label class="ctl">Time per point <input id="kp-mintime" type="number" step="0.01" min="0.005" value="0.05">s</label>
      <button class="btn primary" id="kp-tune">Tune</button><button class="btn danger" id="kp-tstop" hidden>Stop</button></header>
      <div class="body" id="kp-tune-body"></div></div>
    <div class="panel"><header><h3>Stored tunes</h3><span class="note">everyone's, newest first; click to show</span></header>
      <div class="body flush table-wrap"><table id="kp-tunes"></table></div></div>`;

  $("kp-run").addEventListener("click", () => runCells(modes.filter((m) => op.modes[m] === "ok").map((mode) => ({ op: name, mode })), name).then(() => paintTimes(op)));
  $("kp-who").value = page.who;
  $("kp-who").addEventListener("change", () => { page.who = $("kp-who").value; paintHistory(op, page); });
  $("kp-tune").addEventListener("click", () => tune(op, page));
  $("kp-tstop").addEventListener("click", stopJobs);
  paintTimes(op);
  loadSpaces(op, page);
  api(`/api/kernel/${encodeURIComponent(name)}/history`).then((rows) => { page.history = rows; paintHistory(op, page); });
  loadTunes(op, page);
}

// ---------- signature ----------

function splitParams(text) {
  const out = []; let depth = 0, cur = "";
  for (const ch of text) {
    if ("<({[".includes(ch)) depth++;
    if (">)}]".includes(ch)) depth--;
    if (ch === "," && depth === 0) { out.push(cur.trim()); cur = ""; } else cur += ch;
  }
  if (cur.trim()) out.push(cur.trim());
  return out;
}

function paintSignature(op, page) {
  const device = page.device;
  const space = page.spaces[device];
  const inputs = space?.inputs || cellRow(op.name, "cpu_threaded", "best")?.shape || [];
  const sig = op.doc?.signature || `Tensor ${op.name}(…)`;
  const open = sig.indexOf("("), close = sig.lastIndexOf(")");
  const params = open >= 0 ? splitParams(sig.slice(open + 1, close > open ? close : undefined)) : [];
  let tensor = 0;
  const parts = params.map((p) => {
    const [decl, def] = p.split("=").map((s) => s.trim());
    const pname = decl.split(/[\s&*]+/).filter(Boolean).pop();
    const type = decl.slice(0, decl.lastIndexOf(pname)).replace(/const|&/g, "").trim();
    if (/^Tensor\b/.test(type) || type === "Tensor*") {
      const shape = inputs[tensor++];
      return `<span class="in" data-tip="${esc(type + " " + pname)}">${esc(pname)}: f32${shape ? "[" + shape.join("×") + "]" : ""}</span>`;
    }
    return `<span class="in" data-tip="${esc(p)}">${esc(pname)}${def ? "=" + esc(def) : ""}</span>`;
  });
  const call = space?.calls?.[0];
  let tunables = `<span class="pu">no tunable parameters${device ? " on " + esc(device) : ""}</span>`;
  if (call) {
    const key = call.key.split(" ").map((kv) => `<span class="in" data-tip="part of the call's key: tuned results are stored per key">${esc(kv)}</span>`).join(" ");
    const axes = {};
    for (const r of call.regions) for (const a of r.axes) (axes[a.param] = axes[a.param] || new Set()) && a.values.forEach((v) => axes[a.param].add(v));
    tunables = call.default.map(([k, v]) => {
      const values = axes[k] ? [...axes[k]].sort((a, b) => a - b) : null;
      const tip = `<b>${esc(k)}</b> · default ${v}<br>` + (values ? `values tried: ${values.join(", ")}` : "fixed per variant (the regions below)") +
        `<br><span class='mono'>${esc(call.op)} kernel on ${esc(call.device)}</span>`;
      return `<span class="tu" data-tip="${esc(tip)}">${esc(k)}=${v}</span>`;
    }).join(", ");
    parts.push(`<span class="sep">key</span>${key}`);
  }
  $("kp-sig").innerHTML = `<span class="fn">${esc(op.name)}</span>(${parts.join(", ")}<span class="sep">;</span>${tunables})`;
  bindTips($("kp-sig"));
}

async function loadSpaces(op, page) {
  const devices = (state.listing.devices || []).filter((d) => op.support[d] === "ok");
  await Promise.all(devices.filter((d) => !page.spaces[d]).map(async (d) => {
    page.spaces[d] = await api(`/api/space?op=${encodeURIComponent(op.name)}&device=${d}&size_label=${state.settings.size_label}`).catch(() => ({ calls: [] }));
  }));
  const tunable = devices.filter((d) => page.spaces[d]?.calls?.length);
  if (!page.device || !devices.includes(page.device)) page.device = tunable[0] || devices[0] || null;
  if (!$("kp-sig-device")) return;
  const opts = devices.map((d) => `<option value="${d}">${d}${page.spaces[d]?.calls?.length ? "" : " (none)"}</option>`).join("");
  $("kp-sig-device").innerHTML = opts;
  $("kp-sig-device").value = page.device || "";
  $("kp-sig-device").onchange = () => { page.device = $("kp-sig-device").value; paintSignature(op, page); };
  $("kp-tdev").innerHTML = tunable.map((d) => `<option>${d}</option>`).join("") || "<option value=''>nothing to tune</option>";
  if (tunable.includes(page.device)) $("kp-tdev").value = page.device;
  $("kp-tune").disabled = !tunable.length;
  paintSignature(op, page);
  paintTune(op, page);
}

// ---------- times + history ----------

function paintTimes(op) {
  const table = $("kp-times");
  if (!table) return;
  const modes = [...CPU_MODES, ...GPU_MODES].filter((m) => op.modes[m] === "ok" || state.measurements.some((r) => r.kernel === op.name && r.mode === m));
  const people = state.config.people;
  const best = {};
  for (const m of modes) {
    const rows = state.measurements.filter((r) => r.kernel === op.name && r.mode === m);
    if (rows.length) best[m] = Math.min(...rows.map((r) => r.median_ms));
  }
  table.innerHTML = `<thead><tr><th>person</th>${modes.map((m) => `<th class="num"><span class="sw" style="background:${MODE_COLOR[m]}"></span>${esc(MODE_LONG[m])}</th>`).join("")}</tr></thead><tbody>` +
    people.map((p) => `<tr><td>${esc(p)}${p === state.settings.person ? ' <span class="tag good">you</span>' : ""}</td>${modes.map((m) => {
      const r = cellRow(op.name, m, p);
      if (!r) return `<td class="num na">·</td>`;
      const tip = `${esc(r.machine || "")} · ${esc(r.machine_cpu || "")}<br>${r.samples} calls · p10 ${fmtMs(r.p10_ms)} · p90 ${fmtMs(r.p90_ms)}<br>${esc(r.git_commit || "")} · ${ago(r.created_at)}`;
      return `<td class="num mono" style="${r.median_ms === best[m] ? "color:var(--green);font-weight:600" : ""}" data-tip="${esc(tip)}">${fmtMs(r.median_ms)}${r.check_ok === false ? ' <span style="color:var(--red)">✕</span>' : ""}</td>`;
    }).join("")}</tr>`).join("") + "</tbody>";
  bindTips(table);
}

function paintHistory(op, page) {
  const el = $("kp-history");
  if (!el) return;
  const who = page.who === "me" ? state.settings.person : page.who;
  const rows = page.history.filter((r) => r.size_label === state.settings.size_label && (page.who === "all" || r.person === who));
  const byMode = {};
  for (const r of rows) (byMode[r.mode] = byMode[r.mode] || []).push([new Date(r.created_at).getTime(), r.median_ms,
    `<b>${esc(MODE_LONG[r.mode])}</b> · ${fmtMs(r.median_ms)}<br>${esc(r.person)} · ${esc(r.machine || "")}<br>${esc(r.git_commit || "")} · ${fmtDate(new Date(r.created_at).getTime())}`]);
  lineChart(el, Object.entries(byMode).map(([m, points]) => ({ name: MODE_LONG[m], color: getComputedStyle(document.documentElement).getPropertyValue(MODE_COLOR[m].replace(/var\((.*)\)/, "$1")).trim() || MODE_COLOR[m], points, dotsOnly: page.who === "all" })),
    { fmtX: fmtDate, fmtY: fmtMs, ylog: true, xticks: timeTicks, empty: "No runs at this size yet.", legend: true });
}

// ---------- auto-tune ----------

async function loadTunes(op, page) {
  page.tunes = await api(`/api/kernel/${encodeURIComponent(op.name)}/tunes`).catch(() => []);
  const table = $("kp-tunes");
  if (!table) return;
  table.innerHTML = "<thead><tr><th>who</th><th>device</th><th>inputs</th><th>search</th><th class='num'>default</th><th class='num'>tuned</th><th class='num'>speed-up</th><th>chosen settings</th><th>when</th></tr></thead><tbody>" +
    (page.tunes.map((t) => {
      const call = t.result?.calls?.[0];
      const changed = call ? call.best.filter(([k, v], i) => call.default[i]?.[1] !== v).map(([k, v]) => `${k}=${v}`).join(" ") || "default" : "";
      return `<tr data-id="${t.id}" style="cursor:pointer"><td>${esc(t.person)}<div class="note mono">${esc(t.machine || "")}</div></td><td class="mono">${esc(t.device)}</td><td class="mono">${shapes(t.inputs)}</td><td>${esc(t.search || "")}</td><td class="num">${fmtMs(t.default_ms)}</td><td class="num">${fmtMs(t.best_ms)}</td><td class="num">${t.best_ms ? (t.default_ms / t.best_ms).toFixed(2) + "×" : ""}</td><td class="mono" style="color:var(--green)">${esc(changed)}</td><td class="note">${ago(t.created_at)}</td></tr>`;
    }).join("") || `<tr><td colspan="9" class="note">No tunes stored for ${esc(op.name)} yet.</td></tr>`) + "</tbody>";
  table.querySelectorAll("tr[data-id]").forEach((tr) => tr.addEventListener("click", () => {
    const t = page.tunes.find((x) => x.id === Number(tr.dataset.id));
    const call = t.result?.calls?.[0];
    if (!call) return;
    page.tune = { device: t.device, call, points: call.points.map((p) => ({ ...p })), total: call.space_size, done: call.points.length,
      best_ms: call.best_ms, default_ms: call.default_ms, finished: true, result: t.result, started: null };
    paintTune(op, page);
  }));
}

async function tune(op, page) {
  let person;
  try { person = currentPerson(); } catch (e) { alert(e.message); return; }
  const device = $("kp-tdev").value;
  const space = page.spaces[device];
  page.tune = { device, call: space?.calls?.[0] || null, points: [], total: space?.calls?.[0]?.space_size || 0, done: 0, best_ms: null, default_ms: null, started: Date.now(), finished: false };
  $("kp-tune").disabled = true; $("kp-tstop").hidden = false;
  paintTune(op, page);
  let last = 0;
  await runJob({ kind: "tune", person, op: op.name, device, size_label: state.settings.size_label, search: $("kp-search").value,
    min_time: Number($("kp-mintime").value) || 0.05, threads: runSettings().threads }, (event) => {
    const t = page.tune;
    if (event.type === "progress") {
      t.points.push({ settings: event.settings, ms: event.ms, rejected: event.rejected, stopped: event.stopped });
      t.done = event.done; t.total = event.total; t.best_ms = event.best_ms;
      if (t.default_ms == null && event.ms != null) t.default_ms = event.ms; // the first point is the default
      if (Date.now() - last > 250) { last = Date.now(); paintTune(op, page); }
    }
    if (event.type === "result") {
      const call = event.tune.calls?.[0];
      Object.assign(t, { finished: true, result: event.tune, call: call ? { ...t.call, ...call } : t.call, best_ms: call?.best_ms ?? t.best_ms, default_ms: call?.default_ms ?? t.default_ms });
      loadTunes(op, page);
    }
    if (event.type === "error") t.error = event.message;
    if (event.type === "done") { t.finished = true; t.status = event.status; }
  });
  if ($("kp-tune")) { $("kp-tune").disabled = false; $("kp-tstop").hidden = true; }
  paintTune(op, page);
}

const settingsMap = (pairs) => Object.fromEntries(pairs || []);

function paintTune(op, page) {
  const body = $("kp-tune-body");
  if (!body) return;
  const t = page.tune;
  const device = t?.device || $("kp-tdev")?.value;
  const space = page.spaces[device]?.calls?.[0];
  const regions = t?.call?.regions || space?.regions || [];
  if (!t) {
    body.innerHTML = space ? `<p class="note">${esc(space.op)} on ${esc(space.device)}, call ${esc(space.key)}: ${space.space_size} allowed points in ${regions.length} variant(s). Each point is checked against the default's result, then timed.</p>` + regionsHtml(regions)
      : '<p class="note">This kernel has no tunable settings on this machine\'s devices.</p>';
    return;
  }
  const pct = t.total ? Math.min(100, (100 * t.done) / t.total) : 0;
  const elapsed = t.started ? (Date.now() - t.started) / 1000 : null;
  const eta = elapsed && t.done && !t.finished ? (elapsed / t.done) * Math.max(0, t.total - t.done) : null;
  // While running: the fastest point so far. Finished: the tuner's choice, confirmed by timing it again
  // next to the default (single points are noisy, so the fastest one can be luck).
  const fastest = t.points.filter((p) => p.ms != null).reduce((a, b) => (!a || b.ms < a.ms ? b : a), null);
  const best = t.finished && t.call?.best ? { ms: t.call.best_ms, settings: t.call.best } : fastest;
  const def = t.default_ms;
  body.innerHTML = `
    <div class="stats">
      <div class="stat"><b>${t.done} / ${t.total}</b><span>points measured${t.finished ? "" : " · running"}</span></div>
      <div class="stat"><b>${fmtMs(def)}</b><span>default settings</span></div>
      <div class="stat"><b style="color:var(--green)">${fmtMs(best?.ms ?? t.best_ms)}</b><span>${t.finished ? "chosen (confirmed)" : "best so far"}</span></div>
      <div class="stat"><b>${def && (best?.ms ?? t.best_ms) ? (def / (best?.ms ?? t.best_ms)).toFixed(2) + "×" : "–"}</b><span>speed-up</span></div>
      <div class="stat"><b>${eta != null ? Math.ceil(eta) + " s" : t.finished ? (t.status || "done") : "–"}</b><span>${eta != null ? "left (estimate)" : "status"}</span></div>
    </div>
    <div class="progress" style="margin-bottom:14px"><div style="width:${pct}%"></div></div>
    ${t.error ? `<div class="err">${esc(t.error)}</div>` : ""}
    ${best ? `<p>Best: <span class="mono" style="color:var(--green)">${best.settings.map(([k, v]) => `${k}=${v}`).join(" ")}</span></p>` : ""}
    <div class="split">
      <div><div class="toolbar"><b>Heatmap</b>
        <select id="kp-region">${regions.map((r, i) => `<option value="${i}">${esc(r.name)}</option>`).join("")}</select>
        x <select id="kp-hx"></select> y <select id="kp-hy"></select></div><div id="kp-heat" style="overflow:auto"></div></div>
      <div><b>Every point, in the order measured</b><div id="kp-trace"></div></div>
    </div>
    <details style="margin-top:8px"><summary>Search space</summary>${regionsHtml(regions)}</details>`;
  const pickAxes = () => {
    const r = regions[Number($("kp-region").value) || 0];
    const axes = r ? r.axes.map((a) => a.param) : [];
    const keep = (id, i) => { const old = $(id).value; $(id).innerHTML = axes.map((a) => `<option>${a}</option>`).join(""); $(id).value = axes.includes(old) ? old : axes[i] || axes[0] || ""; };
    keep("kp-hx", 0); keep("kp-hy", 1);
    drawHeat(t, r);
  };
  if (page.heat) { $("kp-region").value = page.heat.region; }
  $("kp-region").addEventListener("change", pickAxes);
  pickAxes();
  if (page.heat) { $("kp-hx").value = page.heat.x; $("kp-hy").value = page.heat.y; drawHeat(t, regions[Number($("kp-region").value) || 0]); }
  const remember = () => { page.heat = { region: $("kp-region").value, x: $("kp-hx").value, y: $("kp-hy").value }; drawHeat(t, regions[Number($("kp-region").value) || 0]); };
  $("kp-hx").addEventListener("change", remember); $("kp-hy").addEventListener("change", remember);
  lineChart($("kp-trace"), [{ name: "point", color: "#6ea8ff", dotsOnly: true, r: 2.5,
    points: t.points.map((p, i) => [i + 1, p.ms, `#${i + 1} · ${p.ms != null ? fmtMs(p.ms) : "rejected"}${p.stopped ? " (stopped early)" : ""}<br><span class='mono'>${p.settings.map(([k, v]) => k + "=" + v).join(" ")}</span>`, null, p.stopped]) }],
    { fmtX: (v) => "#" + Math.round(v), fmtY: fmtMs, ylog: true, height: 240, hline: def ? { y: def, color: "#f5b14c", label: "default" } : null });
}

function regionsHtml(regions) {
  return `<table style="margin-top:6px"><thead><tr><th>variant</th><th class="num">allowed points</th><th>settings that vary, and their values</th></tr></thead><tbody>` +
    regions.map((r) => `<tr><td class="mono">${esc(r.name)}</td><td class="num">${r.points}</td><td class="mono">${r.axes.map((a) => `<span style="color:var(--green)">${esc(a.param)}</span> ∈ {${a.values.join(", ")}}`).join("<br>") || "nothing (one point)"}</td></tr>`).join("") + "</tbody></table>";
}

// The time at each (x, y) of a region, taking the best over its other settings.
function drawHeat(t, region) {
  const el = $("kp-heat");
  if (!el || !region) { if (el) el.innerHTML = '<p class="note">No variant.</p>'; return; }
  const xParam = $("kp-hx").value, yParam = $("kp-hy").value;
  const axisOf = (p) => region.axes.find((a) => a.param === p);
  const free = new Set(region.axes.map((a) => a.param));
  const start = settingsMap(region.start);
  const inRegion = t.points.filter((p) => p.ms != null && p.settings.every(([k, v]) => free.has(k) || start[k] === v));
  const best = {};
  for (const p of inRegion) {
    const s = settingsMap(p.settings);
    const key = s[xParam] + "|" + s[yParam];
    if (best[key] == null || p.ms < best[key]) best[key] = p.ms;
  }
  const xs = axisOf(xParam)?.values || [0], ys = yParam === xParam ? [0] : axisOf(yParam)?.values || [0];
  heatmap(el, xs, ys, (x, y) => best[x + "|" + (yParam === xParam ? undefined : y)] ?? null,
    { xlabel: xParam, ylabel: yParam === xParam ? "-" : yParam, fmt: fmtMs, short: (v) => (v * 1000).toPrecision(3) });
  el.insertAdjacentHTML("beforeend", '<div class="note" style="margin-top:6px">µs per call, best over the variant\'s other settings; outlined: fastest.</div>');
}
