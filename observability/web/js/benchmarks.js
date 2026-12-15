// The Benchmarks page: our kernels and programs against PyTorch's, on the same machine, the same
// shapes and the same thread count.
//   kernel time: ours from the library's own spans (op entry to return on the CPU; GPU timestamps on
//                Vulkan; the kernel span on Metal), PyTorch's from its profiler (CPU) or device events
//                (MPS, CUDA). No Python, no binding, no host sync inside.
//   wall time:   one synchronized call as a user sees it, each language included.

import { $, PLAY, ago, api, bindTips, copyTable, esc, fmtMs, runJob, stopJobs } from "./util.js";
import { currentPerson, runSettings, state } from "./state.js";

const view = { torch: null, rows: [], pending: new Set(), pair: null, progress: "" };

// Our device -> PyTorch's device for the same hardware.
function pairs() {
  const devices = state.listing.devices || [];
  const t = view.torch || {};
  const out = [];
  if (devices.includes("cpu:0")) out.push(["cpu:0", "cpu"]);
  if (devices.includes("metal:0") && t.mps) out.push(["metal:0", "mps"]);
  if (devices.includes("vulkan:0") && t.mps) out.push(["vulkan:0", "mps"]);
  if (devices.includes("vulkan:0") && t.cuda) out.push(["vulkan:0", "cuda"]);
  if (devices.includes("cuda:0") && t.cuda) out.push(["cuda:0", "cuda"]);
  return out;
}

export async function renderBenchmarks(el) {
  el.innerHTML = '<p class="note">Checking for PyTorch…</p>';
  if (!view.torch) view.torch = await api("/api/torch").catch((e) => ({ error: e.message }));
  view.rows = await api("/api/benchmarks").catch(() => []);
  const t = view.torch;
  if (t.error) {
    el.innerHTML = `<div class="banner warn">PyTorch is not available to the dashboard's Python (<code>${esc(t.python || "")}</code>).
      Install it with <code>observability/.venv/bin/pip install -r observability/requirements-bench.txt</code> and restart serve.py.</div>` + tablesHtml();
    paintTables(); return;
  }
  const ps = pairs();
  if (!view.pair || !ps.some(([a, b]) => a + ">" + b === view.pair)) view.pair = ps[0] ? ps[0].join(">") : null;
  el.innerHTML = `
    <div class="toolbar">
      <span class="pill"><span class="led ok"></span>PyTorch ${esc(t.version)}${t.mps ? " · MPS" : ""}${t.cuda ? " · CUDA" : ""}</span>
      <label class="ctl">Compare <select id="b-pair">${ps.map(([a, b]) => `<option value="${a}>${b}">mensurflow ${a}  vs  torch ${b}</option>`).join("")}</select></label>
      <label class="ctl">Show <select id="b-who"><option value="me">mine</option><option value="all">everyone</option></select></label>
      <span class="grow"></span><span class="note" id="b-progress">${esc(view.progress)}</span>
      <button class="btn primary" id="b-run-all">${PLAY.replace("<svg", '<svg width="9" height="9" style="fill:currentColor"')} Run all kernels</button>
      <button class="btn danger" id="b-stop">Stop</button>
    </div>
    <div class="banner">Fair by construction: same machine, shapes (f32), thread count and timing setting; inputs are on the device before timing.
      <b>Kernel</b> = the library's own time for the call (ours: op entry→return on the CPU, GPU timestamps on Vulkan, the kernel span on Metal;
      PyTorch: profiler time of the aten op on the CPU, device events on MPS/CUDA). <b>Wall</b> = one synchronized call including the language around it.</div>
    ${tablesHtml()}`;
  $("b-pair").value = view.pair || "";
  $("b-pair").addEventListener("change", () => { view.pair = $("b-pair").value; paintTables(); });
  $("b-who").value = view.who || "me";
  $("b-who").addEventListener("change", () => { view.who = $("b-who").value; paintTables(); });
  $("b-run-all").addEventListener("click", () => run(comparableOps().map((op) => kernelItem(op.name)), "all kernels"));
  $("b-stop").addEventListener("click", stopJobs);
  paintTables();
}

function tablesHtml() {
  return `
    <div class="panel"><header><h3>Kernels</h3><span class="note" id="b-size"></span><button class="btn ghost" id="b-copy">Copy as Markdown</button></header>
      <div class="body flush table-wrap"><table id="b-kernels"></table></div></div>
    <div class="panel"><header><h3>Programs</h3><span class="note">time per iteration of the whole program; untraced</span>
      <label class="ctl">Iterations <input id="b-iter" type="number" min="1" value="10"></label></header>
      <div class="body flush table-wrap"><table id="b-programs"></table></div></div>`;
}

function comparableOps() {
  const ops = new Set(view.torch?.ops || []);
  const [ours] = (view.pair || "cpu:0>cpu").split(">");
  return state.ops.filter((op) => ops.has(op.name) && op.support[ours] === "ok");
}

const kernelItem = (op) => { const [ours, torch] = view.pair.split(">"); return { kind: "kernel", op, ours_device: ours, torch_device: torch }; };

function latest(kind, name) {
  const [ours, torch] = (view.pair || ">").split(">");
  const size = kind === "kernel" ? state.ops.find((o) => o.name === name)?.sizes_by_label?.[state.settings.size_label] : null;
  const rows = view.rows.filter((r) => r.kind === kind && r.name === name && r.ours_device === ours && r.torch_device === torch &&
    (kind !== "kernel" || r.size === size) && (view.who === "all" || r.person === state.settings.person));
  return rows.reduce((a, b) => (!a || b.created_at > a.created_at ? b : a), null);
}

function ratioCell(ours, theirs) {
  if (ours == null || theirs == null) return `<td class="num na">·</td>`;
  const r = theirs / ours; // > 1: we are faster
  const cls = r >= 1 ? "good" : r > 0.5 ? "warn" : "bad";
  return `<td class="num"><span class="tag ${cls}">${r >= 1 ? r.toFixed(2) + "× faster" : (1 / r).toFixed(2) + "× slower"}</span></td>`;
}

function barCell(ours, theirs) {
  if (ours == null || theirs == null) return "<td></td>";
  const max = Math.max(ours, theirs);
  return `<td><div class="bar-pair" data-tip="${esc(`ours ${fmtMs(ours)} · PyTorch ${fmtMs(theirs)}`)}"><div style="width:${(100 * ours) / max}%;background:var(--green)"></div><div style="width:${(100 * theirs) / max}%;background:var(--torch)"></div></div></td>`;
}

function paintTables() {
  const kt = $("b-kernels"), pt = $("b-programs");
  if (!kt) return;
  if ($("b-size")) $("b-size").textContent = `${state.settings.size_label} size · ${state.settings.timing === "count" ? state.settings.value + " calls" : state.settings.value + " s"} per side`;
  const ops = view.torch?.error ? [] : comparableOps();
  kt.innerHTML = `<thead><tr><th></th><th>kernel</th><th>inputs</th><th class="num">ours kernel</th><th class="num">torch kernel</th><th></th><th>kernel ratio</th><th class="num">ours wall</th><th class="num">torch wall</th><th>wall ratio</th><th>who</th></tr></thead><tbody>` +
    (ops.map((op) => {
      const r = latest("kernel", op.name);
      const key = "kernel|" + op.name;
      const busy = view.pending.has(key);
      return `<tr><td>${busy ? '<span class="play busy"><span class="spin"></span></span>' : `<button class="play" data-op="${esc(op.name)}">${PLAY}</button>`}</td>
        <td class="mono"><a href="#kernel/${encodeURIComponent(op.name)}">${esc(op.name)}</a></td>
        <td class="mono note">${r?.shape ? r.shape.map((s) => "[" + s.join("×") + "]").join(" ") : ""}</td>
        <td class="num mono">${fmtMs(r?.ours_kernel_ms)}</td><td class="num mono">${fmtMs(r?.torch_kernel_ms)}</td>
        ${barCell(r?.ours_kernel_ms, r?.torch_kernel_ms)}${ratioCell(r?.ours_kernel_ms, r?.torch_kernel_ms).replace("<td", "<td style='text-align:left'")}
        <td class="num mono">${fmtMs(r?.ours_wall_ms)}</td><td class="num mono">${fmtMs(r?.torch_wall_ms)}</td>${ratioCell(r?.ours_wall_ms, r?.torch_wall_ms).replace("<td", "<td style='text-align:left'")}
        <td class="note">${r ? esc(r.person) + " · " + ago(r.created_at) : ""}</td></tr>`;
    }).join("") || `<tr><td colspan="11" class="note">No kernel can be compared on this device pair.</td></tr>`) + "</tbody>";
  const programs = (state.listing.programs || []);
  pt.innerHTML = `<thead><tr><th></th><th>program</th><th class="num">ours / iteration</th><th class="num">torch / iteration</th><th></th><th>ratio</th><th>who</th></tr></thead><tbody>` +
    programs.map((p) => {
      const r = latest("program", p.name);
      const busy = view.pending.has("program|" + p.name);
      const button = !p.torch_twin ? `<span class="note" title="add programs/torch/${esc(p.name)}.py">no twin</span>` :
        busy ? '<span class="play busy"><span class="spin"></span></span>' : `<button class="play" data-program="${esc(p.name)}">${PLAY}</button>`;
      return `<tr><td>${button}</td><td class="mono">${esc(p.name)}<div class="note">${esc(p.description)}</div></td>
        <td class="num mono">${fmtMs(r?.ours_wall_ms)}</td><td class="num mono">${fmtMs(r?.torch_wall_ms)}</td>${barCell(r?.ours_wall_ms, r?.torch_wall_ms)}
        ${ratioCell(r?.ours_wall_ms, r?.torch_wall_ms).replace("<td", "<td style='text-align:left'")}<td class="note">${r ? esc(r.person) + " · " + ago(r.created_at) : ""}</td></tr>`;
    }).join("") + "</tbody>";
  kt.querySelectorAll("button[data-op]").forEach((b) => b.addEventListener("click", () => run([kernelItem(b.dataset.op)], b.dataset.op)));
  pt.querySelectorAll("button[data-program]").forEach((b) => b.addEventListener("click", () => {
    const [ours, torch] = view.pair.split(">");
    run([{ kind: "program", name: b.dataset.program, ours_device: ours, torch_device: torch, iterations: Number($("b-iter").value) || 10 }], b.dataset.program);
  }));
  if ($("b-copy")) $("b-copy").onclick = (e) => copyTable(kt, e.target);
  bindTips(kt); bindTips(pt);
}

async function run(items, what) {
  let person;
  try { person = currentPerson(); } catch (e) { alert(e.message); return; }
  if (!view.pair) return;
  const keyOf = (i) => (i.kind === "kernel" ? "kernel|" + i.op : "program|" + i.name);
  items.forEach((i) => view.pending.add(keyOf(i)));
  paintTables();
  const setProgress = (text) => { view.progress = text; if ($("b-progress")) $("b-progress").textContent = text; };
  setProgress(`${what}: queued`);
  await runJob({ kind: "bench", person, settings: runSettings(), items }, (event) => {
    if (event.type === "task") setProgress(`${what}: ${event.index + 1}/${event.total} · ${event.item.op || event.item.name}`);
    if (event.type === "result") {
      view.pending.delete(keyOf(event.item));
      if (event.row) view.rows.push(event.row);
      if (event.error) setProgress(`${event.item.op || event.item.name}: ${event.error}`);
      paintTables();
    }
    if (event.type === "error") setProgress(event.message);
  });
  items.forEach((i) => view.pending.delete(keyOf(i)));
  if (!view.progress.includes(":") || view.progress.endsWith("queued")) setProgress(`${what}: done`);
  paintTables();
}
