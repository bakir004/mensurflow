// The Programs page: pick a demo program (observability/programs/*.cpp), run it on a device, and see
// its trace next to its source. Every run is stored, so anyone's earlier run can be reopened.

import { renderMemoryPlan } from "./memory.js";
import { renderTrace } from "./trace.js";
import { $, PLAY, ago, api, esc, fmtMs, runJob, stopJobs } from "./util.js";
import { currentPerson, state } from "./state.js";

const view = { program: null, data: null, runs: [] };
const IDS = { timeline: "timeline", stats: "p-stats", agg: "p-agg", events: "p-events", code: "p-code", codeFile: "p-code-file", zoom: "p-zoom" };

export function renderPrograms(el) {
  const programs = state.listing.programs || [];
  if (!view.program) view.program = programs[0]?.name;
  const devices = state.listing.devices || [];
  el.innerHTML = `
    <div class="toolbar">
      <select id="p-program" style="min-width:220px">${programs.map((p) => `<option value="${esc(p.name)}">${esc(p.name)}</option>`).join("")}</select>
      <span class="note" id="p-desc"></span>
      <span class="grow"></span>
      <label class="ctl">Device <select id="p-device">${devices.map((d) => `<option>${d}</option>`).join("")}</select></label>
      <label class="ctl">Execution <select id="p-exec"><option value="default">where the data is</option><option value="auto">auto</option><option value="cpu">cpu</option><option value="gpu">gpu</option></select></label>
      <label class="ctl">Iterations <input id="p-iter" type="number" min="1" value="3"></label>
      <button class="btn primary" id="p-run">${PLAY.replace("<svg", '<svg width="9" height="9" style="fill:currentColor"')} Trace</button>
      <button class="btn danger" id="p-stop" hidden>Stop</button>
      <label class="btn ghost" style="cursor:pointer">Open trace file<input id="p-file" type="file" accept=".json" hidden></label>
    </div>
    <div class="stats" id="p-stats"></div>
    <div class="panel"><header><h3>Timeline</h3><span class="note" id="p-label"></span>
      <label class="ctl">Zoom <input id="p-zoom" type="range" min="1" max="20" value="1" step="0.5"></label></header>
      <div class="body flush" id="timeline"></div></div>
    <div class="split">
      <div class="panel"><header><h3>Source</h3><span class="note mono" id="p-code-file"></span></header><div class="code" id="p-code"></div></div>
      <div class="panel"><header><h3>Runs</h3><span class="note">everyone's, newest first; click to open</span></header>
        <div class="body flush table-wrap" style="max-height:560px"><table id="p-runs"></table></div></div>
    </div>
    <div class="panel"><header><h3>Memory</h3><span class="note">tensor lifetimes, the fewest buffers they need, and one arena layout</span></header>
      <div class="body flush" id="p-memory"></div></div>
    <div class="panel"><header><h3>Time by span</h3></header><div class="body flush table-wrap"><table id="p-agg"></table></div></div>
    <div class="panel"><details><summary>All events</summary><div class="table-wrap" style="max-height:520px"><table id="p-events"></table></div></details></div>
    <p class="note">Add a program: drop a file in <code>observability/programs/</code> using <code>MF_PROGRAM(name, "description") { … }</code>
      (see <code>programs/registry.hpp</code>) and rebuild <code>observe</code>. A <code>programs/torch/&lt;name&gt;.py</code> twin lets the Benchmarks page race it against PyTorch.</p>`;
  $("p-program").value = view.program || "";
  const onProgram = () => {
    view.program = $("p-program").value;
    const p = programs.find((x) => x.name === view.program);
    $("p-desc").textContent = p ? p.description : "";
    if (p?.prefers) {
      const match = devices.find((d) => d.startsWith(p.prefers) || (p.prefers === "gpu" && !d.startsWith("cpu")));
      if (match) $("p-device").value = match;
    }
    loadRuns();
    if (!view.data || view.data.program !== view.program) showSource();
  };
  $("p-program").addEventListener("change", onProgram);
  $("p-zoom").addEventListener("input", draw);
  $("p-run").addEventListener("click", run);
  $("p-stop").addEventListener("click", stopJobs);
  $("p-file").addEventListener("change", openFile);
  onProgram();
  draw();
}

async function showSource() {
  const source = await api("/api/programs/source?name=" + encodeURIComponent(view.program)).catch(() => null);
  view.data = { program: view.program, traceEvents: [], source, empty: "Not traced yet: press Trace." };
  draw();
}

function draw() {
  if (!view.data || !$("timeline")) return;
  const d = view.data;
  $("p-label").textContent = d.device ? `${d.program} on ${d.device} (${d.execution || ""}) · ${d.person || ""} ${d.created_at ? "· " + ago(d.created_at) : ""}` : "";
  renderTrace(IDS, d.traceEvents, { total_ms: d.total_ms, iteration_ms: d.iteration_ms, check: d.check, metrics: d.metrics, error: d.error, source: d.source,
    empty: d.empty || (state.listing.tracing ? "No events." : "Tracing is off in this build: configure with -DMENSURFLOW_ENABLE_TRACING=ON.") });
  renderMemoryPlan($("p-memory"), d.memory_plan);
}

async function loadRuns() {
  view.runs = await api("/api/programs/runs?program=" + encodeURIComponent(view.program)).catch(() => []);
  const table = $("p-runs");
  if (!table) return;
  table.innerHTML = "<thead><tr><th>who</th><th>device</th><th class='num'>per iteration</th><th>when</th></tr></thead><tbody>" +
    (view.runs.map((r) => `<tr data-id="${r.id}" style="cursor:pointer"><td>${esc(r.person)}<div class="note mono">${esc(r.machine || "")}</div></td><td class="mono">${esc(r.device)}</td><td class="num">${fmtMs(r.iteration_ms)}</td><td class="note">${ago(r.created_at)}</td></tr>`).join("") ||
      `<tr><td colspan="4" class="note">No runs stored yet.</td></tr>`) + "</tbody>";
  table.querySelectorAll("tr[data-id]").forEach((tr) => tr.addEventListener("click", async () => {
    const run = view.runs.find((r) => r.id === Number(tr.dataset.id));
    const trace = await api(`/api/programs/runs/${run.id}/trace`);
    const source = await api("/api/programs/source?name=" + encodeURIComponent(run.program)).catch(() => null);
    view.data = { ...run, ...run.stats, traceEvents: trace.traceEvents, source };
    draw();
  }));
}

async function run() {
  let person;
  try { person = currentPerson(); } catch (e) { alert(e.message); return; }
  $("p-run").disabled = true; $("p-stop").hidden = false;
  $("p-label").textContent = "running…";
  await runJob({ kind: "program", person, program: view.program, device: $("p-device").value, execution: $("p-exec").value,
    iterations: Number($("p-iter").value) || 3, threads: Number(state.settings.threads) || null }, (event) => {
    if (event.type === "result") { view.data = event.program; draw(); loadRuns(); }
    if (event.type === "error") { $("p-label").textContent = event.message; }
  });
  if ($("p-run")) { $("p-run").disabled = false; $("p-stop").hidden = true; }
}

async function openFile(e) {
  const file = e.target.files[0];
  if (!file) return;
  try {
    const data = JSON.parse(await file.text());
    view.data = { program: file.name, traceEvents: Array.isArray(data) ? data : data.traceEvents, total_ms: data.total_ms, error: data.error, source: null };
    draw();
  } catch (err) { alert("could not read " + file.name + ": " + err.message); }
  e.target.value = "";
}
