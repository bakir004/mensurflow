// The Kernels page: every kernel x every way of running it, one compact row per kernel.
//   column 1: name (middle ellipsis) and description (end ellipsis)
//   column 2: the three CPU versions stacked (sequential, SIMD, threaded SIMD)
//   then one column per GPU implementation (Metal, MPSGraph, CUDA, Vulkan), each can be hidden.
// Every cell, row and group has a play button; results go to the database under the chosen person.

import { $, PLAY, bindTips, copyTable, esc, fmtMs, ago, middleEllipsis, runJob, stopJobs } from "./util.js";
import {
  CPU_MODES, GPU_MODES, MODE_COLOR, MODE_LABEL, MODE_LONG, addMeasurement, cellRow, currentPerson, runSettings,
  saveSettings, state,
} from "./state.js";

let root = null;
let progress = "";
let filter = "";

export function renderKernels(el, onChanged) {
  root = el;
  const s = state.settings;
  const people = state.config.people;
  el.innerHTML = `
    <div class="toolbar">
      <span class="ctl">Showing
        <select id="k-show">
          <option value="me">My latest${s.person ? ` (${esc(s.person)})` : ""}</option>
          <option value="best">Team best</option>
          ${people.map((p) => `<option value="${esc(p)}">${esc(p)}</option>`).join("")}
        </select></span>
      <input id="k-filter" type="search" placeholder="Filter…" style="width:160px" value="${esc(filter)}">
      <span class="grow"></span>
      <span class="note" id="k-progress">${esc(progress)}</span>
      <button class="btn primary" id="k-run-all">${PLAY.replace("<svg", '<svg width="9" height="9" style="fill:currentColor"')} Run all</button>
      <button class="btn danger" id="k-stop">Stop</button>
      <div class="pop"><button class="btn" id="k-cols">Columns</button>
        <div class="pop-body" id="k-cols-body" hidden>
          ${[["cpu", "CPU (seq / SIMD / threaded)"], ...GPU_MODES.map((m) => [m, MODE_LONG[m]])].map(([k, label]) =>
            `<label><input type="checkbox" data-col="${k}" ${s.columns[k] !== false ? "checked" : ""}> ${esc(label)}</label>`).join("")}
        </div></div>
      <button class="btn ghost" id="k-copy">Copy as Markdown</button>
    </div>
    <div class="panel"><div class="body flush table-wrap"><table class="ktable" id="k-table"></table></div></div>
    <p class="note">Each time is the median per call at the <b>${esc(s.size_label)}</b> size, ${s.timing === "count" ? `over ${s.value} calls` : `over ${s.value} s of calls`}.
      Green: fastest way to run the kernel. Amber: more than 10% slower than the same person's previous run on the same machine.
      <span class="x">✕</span> the GPU result differs from the CPU's. Hover a time for details.</p>`;
  $("k-show").value = s.show;
  $("k-show").addEventListener("change", () => { s.show = $("k-show").value; saveSettings(); paint(); });
  $("k-filter").addEventListener("input", () => { filter = $("k-filter").value.trim().toLowerCase(); paint(); });
  $("k-run-all").addEventListener("click", () => run(visibleOps().flatMap((op) => cellsOf(op)), "all kernels", onChanged));
  $("k-stop").addEventListener("click", stopJobs);
  $("k-cols").addEventListener("click", () => ($("k-cols-body").hidden = !$("k-cols-body").hidden));
  $("k-cols-body").querySelectorAll("input").forEach((box) => box.addEventListener("change", () => {
    s.columns[box.dataset.col] = box.checked; saveSettings(); paint();
  }));
  $("k-copy").addEventListener("click", (e) => copyTable($("k-table"), e.target));
  paint(onChanged);
}

function visibleOps() {
  return state.ops.filter((op) => !filter || op.name.includes(filter) || op.group.includes(filter));
}

function shownModes() {
  const c = state.settings.columns;
  return [...(c.cpu !== false ? CPU_MODES : []), ...GPU_MODES.filter((m) => c[m] !== false)];
}

// The cells of an op that can run here, among the shown columns.
function cellsOf(op) {
  return shownModes().filter((m) => op.modes[m] === "ok").map((mode) => ({ op: op.name, mode }));
}

let changed = () => {};
function paint(onChanged) {
  if (onChanged) changed = onChanged;
  const table = $("k-table");
  if (!table) return;
  const c = state.settings.columns;
  const gpu = GPU_MODES.filter((m) => c[m] !== false);
  let html = `<thead><tr><th class="col-kernel">Kernel</th>${c.cpu !== false ? "<th>CPU</th>" : ""}${gpu.map((m) => `<th>${MODE_LABEL[m]}</th>`).join("")}</tr></thead><tbody>`;
  let group = "";
  for (const op of visibleOps()) {
    if (op.group !== group) {
      group = op.group;
      html += `<tr class="group"><td colspan="${1 + (c.cpu !== false ? 1 : 0) + gpu.length}"><span style="display:flex;align-items:center;gap:8px">
        <button class="play" data-group="${esc(group)}" title="Run every kernel of ${esc(group)}, every way">${PLAY}</button>
        <span class="gname">${esc(group)}</span></span></td></tr>`;
    }
    html += rowHtml(op, gpu);
  }
  table.innerHTML = html + "</tbody>";
  table.querySelectorAll("button[data-cell]").forEach((b) => b.addEventListener("click", () => {
    const [op, mode] = b.dataset.cell.split("|");
    run([{ op, mode }], `${op} ${MODE_LABEL[mode]}`);
  }));
  table.querySelectorAll("button[data-row]").forEach((b) => b.addEventListener("click", () => {
    const op = state.ops.find((o) => o.name === b.dataset.row);
    run(cellsOf(op), op.name);
  }));
  table.querySelectorAll("button[data-group]").forEach((b) => b.addEventListener("click", () => {
    run(visibleOps().filter((o) => o.group === b.dataset.group).flatMap(cellsOf), b.dataset.group);
  }));
  bindTips(table);
}

function rowHtml(op, gpu) {
  const c = state.settings.columns;
  const rows = Object.fromEntries([...CPU_MODES, ...GPU_MODES].map((m) => [m, cellRow(op.name, m)]));
  const shown = [...(c.cpu !== false ? CPU_MODES : []), ...gpu].filter((m) => rows[m]);
  const best = shown.length ? shown.reduce((a, b) => (rows[b].median_ms < rows[a].median_ms ? b : a)) : null;
  const summary = op.doc?.summary || op.unit;
  const docTip = op.doc ? `<span class="mono">${esc(op.doc.signature)}</span><br>${esc(op.doc.text)}<br><span class="mono">${esc(op.doc.file)}:${op.doc.line}</span>` : esc(op.name);
  let html = `<tr><td class="col-kernel"><div class="kname">
      <button class="play" data-row="${esc(op.name)}" title="Run ${esc(op.name)} every way" ${cellsOf(op).length ? "" : "disabled"}>${PLAY}</button>
      <div class="txt"><a href="#kernel/${encodeURIComponent(op.name)}" data-tip="${esc(docTip)}">${esc(middleEllipsis(op.name, 20))}</a>
      <div class="desc">${esc(summary)}</div></div></div></td>`;
  if (c.cpu !== false) {
    html += `<td><div class="cpu-lines">${CPU_MODES.map((m) => cellHtml(op, m, rows[m], best, true)).join("")}</div></td>`;
  }
  for (const m of gpu) html += `<td>${cellHtml(op, m, rows[m], best, false)}</td>`;
  return html + "</tr>";
}

function cellHtml(op, mode, row, best, labelled) {
  const status = op.modes[mode];
  const key = op.name + "|" + mode;
  const label = labelled ? `<span class="lbl">${MODE_LABEL[mode]}</span>` : "";
  if (status !== "ok" && !row) {
    const text = status === "no device" ? "n/a" : "—";
    const why = status === "no device" ? "this machine has no such device" : "not implemented";
    return `<div class="tcell">${label}<span class="t none" title="${why}">${text}</span></div>`;
  }
  const pending = state.pending.has(key);
  let t = `<span class="t none">·</span>`;
  if (row) {
    const regression = row.previous_ms && row.median_ms > row.previous_ms * 1.1;
    const cls = mode === best ? "best" : regression ? "reg" : "";
    const tip = `<b>${esc(op.name)}</b> · ${esc(MODE_LONG[mode])}<br>` +
      `median <b>${fmtMs(row.median_ms)}</b> · p10 ${fmtMs(row.p10_ms)} · p90 ${fmtMs(row.p90_ms)} · ${row.samples} calls<br>` +
      (row.kernel_ms != null ? `kernel span ${fmtMs(row.kernel_ms)}<br>` : "") +
      (row.gpu_ms != null ? `GPU timestamps ${fmtMs(row.gpu_ms)}<br>` : "") +
      (row.rate ? `${row.rate.toPrecision(3)} ${esc(row.rate_unit)}<br>` : "") +
      (row.previous_ms ? `previous ${fmtMs(row.previous_ms)} (${((row.median_ms / row.previous_ms - 1) * 100).toFixed(0)}%)<br>` : "") +
      (row.check_ok === false ? `<span style="color:var(--red)">differs from the CPU: max error ${row.max_abs_error}</span><br>` : row.check_ok ? "matches the CPU<br>" : "") +
      `<span class="mono">${esc(row.person)} · ${esc(row.machine || "")} · ${esc(row.machine_cpu || "")}<br>${row.threads ? row.threads + " threads · " : ""}${esc(row.git_commit || "")}${row.git_dirty ? "+" : ""} · ${ago(row.created_at)}</span>`;
    t = `<span class="t ${cls}" data-tip="${esc(tip)}">${fmtMs(row.median_ms)}</span>` +
      (row.check_ok === false ? `<span class="x" title="differs from the CPU">✕</span>` : "") +
      (state.settings.show !== "me" ? `<span class="who">${esc(row.person)}</span>` : "");
  }
  const button = status === "ok"
    ? (pending ? `<span class="play busy"><span class="spin"></span></span>` : `<button class="play" data-cell="${key}" title="Run ${esc(op.name)} · ${esc(MODE_LONG[mode])}">${PLAY}</button>`)
    : "";
  return `<div class="tcell">${label}${t}${button}</div>`;
}

export async function run(cells, what) {
  let person;
  try { person = currentPerson(); } catch (e) { alert(e.message); return; }
  cells = cells.filter((c) => !state.pending.has(c.op + "|" + c.mode));
  if (!cells.length) return;
  cells.forEach((c) => state.pending.add(c.op + "|" + c.mode));
  paint();
  const setProgress = (text) => { progress = text; if ($("k-progress")) $("k-progress").textContent = text; };
  setProgress(`${what}: queued`);
  let done = 0;
  const status = await runJob({ kind: "kernels", person, settings: runSettings(), cells }, (event) => {
    if (event.type === "task") setProgress(`${what}: ${event.index + 1}/${event.total} · ${event.op} ${MODE_LABEL[event.mode]}`);
    if (event.type === "result") {
      done++;
      state.pending.delete(event.op + "|" + event.mode);
      if (event.row) addMeasurement(event.row);
      else if (event.error) console.warn(event.op, event.mode, event.error);
      paint();
      changed();
    }
    if (event.type === "error") setProgress(`${what}: ${event.message}`);
  });
  cells.forEach((c) => state.pending.delete(c.op + "|" + c.mode));
  setProgress(status === "done" ? `${what}: ${done} done` : `${what}: ${status}`);
  paint();
  changed();
}

export function repaintKernels() { paint(); }
