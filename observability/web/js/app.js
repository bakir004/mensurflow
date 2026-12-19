// Boot, sidebar and routing. Pages: #kernels, #programs, #benchmarks, #kernel/<name>.

import { renderBenchmarks } from "./benchmarks.js";
import { renderKernelPage } from "./kernel_page.js";
import { renderKernels, repaintKernels } from "./kernels.js";
import { renderPrograms } from "./programs.js";
import { CPU_MODES, GPU_MODES, MODE_COLOR, MODE_LONG, bindTopBar, loadMeasurements, state } from "./state.js";
import { $, api, esc, middleEllipsis, onJobsChanged } from "./util.js";

function route() {
  const hash = decodeURIComponent(location.hash.slice(1)) || "kernels";
  if (hash.startsWith("kernel/")) return { page: "kernel", name: hash.slice(7) };
  return { page: ["programs", "benchmarks"].includes(hash) ? hash : "kernels" };
}

function render() {
  const r = route();
  document.querySelectorAll(".nav a").forEach((a) => a.classList.toggle("on", a.dataset.page === r.page || (r.page === "kernel" && a.dataset.page === "kernels")));
  const titles = { kernels: "Kernels", programs: "Programs", benchmarks: "Benchmarks vs PyTorch" };
  $("title").innerHTML = r.page === "kernel" ? `<a href="#kernels" class="crumb">Kernels</a><span class="crumb">/</span><span class="mono">${esc(r.name)}</span>` : esc(titles[r.page]);
  const el = $("content");
  el.scrollTop = 0;
  if (r.page === "kernels") renderKernels(el, renderSidebar);
  else if (r.page === "programs") renderPrograms(el);
  else if (r.page === "benchmarks") renderBenchmarks(el);
  else renderKernelPage(el, r.name);
  renderSidebar();
}

// The kernel list: one dot per way the kernel is implemented here (CPU, Metal, MPSGraph, CUDA, Vulkan).
function renderSidebar() {
  const filter = $("side-filter").value.trim().toLowerCase();
  const current = route();
  let html = "", group = "";
  for (const op of state.ops) {
    if (filter && !op.name.includes(filter) && !op.group.includes(filter)) continue;
    if (op.group !== group) { group = op.group; html += `<div class="side-group">${esc(group)}</div>`; }
    const impl = [];
    if (CPU_MODES.some((m) => op.modes[m] === "ok")) impl.push(["cpu", "var(--cpu)", "CPU"]);
    for (const m of GPU_MODES) if (op.modes[m] === "ok") impl.push([m, MODE_COLOR[m], MODE_LONG[m]]);
    const dots = impl.map(([, color, label]) => `<i style="background:${color}" title="${esc(label)}"></i>`).join("");
    const on = current.page === "kernel" && current.name === op.name;
    html += `<a class="side-op ${on ? "on" : ""}" href="#kernel/${encodeURIComponent(op.name)}" title="${esc(op.name)}"><span>${esc(middleEllipsis(op.name, 24))}</span><span class="dots">${dots}</span></a>`;
  }
  $("side-list").innerHTML = html || '<p class="note" style="margin:8px">No kernel matches.</p>';
}

async function renderFoot() {
  const jobs = await api("/api/jobs").catch(() => []);
  const m = state.config.machine || {};
  const running = jobs.filter((j) => j.status === "running").length, queued = jobs.length - running;
  $("side-foot").innerHTML =
    `<div>${jobs.length ? `<span class="spin" style="width:9px;height:9px;vertical-align:-1px"></span> ${running} running${queued ? `, ${queued} queued` : ""}` : "idle"}</div>` +
    `<div class="mono" title="${esc(m.os || "")}">${esc(m.hostname || "")}</div>` +
    `<div class="note" style="white-space:nowrap;overflow:hidden;text-overflow:ellipsis" title="${esc(m.cpu || "")}">${esc(m.cpu || "")}</div>` +
    `<div class="mono note">${(state.listing.devices || []).join(" · ")} · tracing ${state.listing.tracing ? "on" : "off"}</div>` +
    (state.config.git?.commit ? `<div class="mono note">${esc(state.config.git.commit)}${state.config.git.dirty ? " (modified)" : ""}</div>` : "");
}

async function boot() {
  try {
    [state.config, state.listing] = await Promise.all([api("/api/config"), api("/api/list")]);
  } catch (e) {
    $("content").innerHTML = `<div class="banner warn">The server could not list the kernels: ${esc(e.message)}</div>`;
    return;
  }
  state.ops = state.listing.ops || [];
  bindTopBar(async (what) => {
    if (what === "size") await loadMeasurements();
    render();
  });
  if (state.config.store === "neon" && !state.config.store_ready) {
    $("content").insertAdjacentHTML("beforebegin", '<div class="banner warn" style="margin:12px 22px 0">The Neon database has no tables yet: run <code>serve.py --migrate</code>.</div>');
  }
  await loadMeasurements().catch(() => {});
  $("side-filter").addEventListener("input", renderSidebar);
  window.addEventListener("hashchange", render);
  document.addEventListener("click", (e) => { // close popovers
    document.querySelectorAll(".pop-body").forEach((p) => { if (!p.parentElement.contains(e.target)) p.hidden = true; });
  });
  onJobsChanged(renderFoot);
  setInterval(renderFoot, 5000);
  renderFoot();
  render();
  // Others' results arrive in the shared database: refresh the table now and then when idle.
  setInterval(async () => {
    if (route().page !== "kernels" || state.pending.size) return;
    await loadMeasurements().catch(() => {});
    repaintKernels();
  }, 60000);
}

boot();
