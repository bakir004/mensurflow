// What every page shares: the server's config and op listing, the run settings in the top bar
// (kept in localStorage), the latest measurements, and which cells are running.

import { $, api } from "./util.js";

const saved = JSON.parse(localStorage.getItem("observe.settings") || "{}");

export const state = {
  config: null,      // /api/config
  listing: null,     // /api/list: devices, ops (with modes, support, doc), programs, tunable
  ops: [],
  measurements: [],  // /api/measurements rows for the current size label (every person)
  pending: new Set(),// "op|mode" cells queued or running
  settings: {
    person: saved.person || null,
    size_label: saved.size_label || "medium",
    threads: saved.threads || "",
    timing: saved.timing || "duration",
    value: saved.value ?? 1,
    columns: saved.columns || { cpu: true, metal: true, mps_graph: true, cuda: true, vulkan: true },
    show: saved.show || "me", // whose times: "me", "best", or a person's name
  },
};

export const GPU_MODES = ["metal", "mps_graph", "cuda", "vulkan"];
export const CPU_MODES = ["cpu_seq", "cpu_simd", "cpu_threaded"];
export const MODE_LABEL = { cpu_seq: "seq", cpu_simd: "SIMD", cpu_threaded: "thr", metal: "Metal", mps_graph: "MPSGraph", cuda: "CUDA", vulkan: "Vulkan" };
export const MODE_LONG = { cpu_seq: "sequential (1 thread, no SIMD)", cpu_simd: "SIMD (1 thread)", cpu_threaded: "threaded SIMD", metal: "Metal shaders", mps_graph: "MPSGraph", cuda: "CUDA", vulkan: "Vulkan" };
export const MODE_COLOR = { cpu_seq: "#9aa6c4", cpu_simd: "#82a9f0", cpu_threaded: "var(--cpu)", metal: "var(--metal)", mps_graph: "var(--mps_graph)", cuda: "var(--cuda)", vulkan: "var(--vulkan)" };
export const MODE_DEVICE = { cpu_seq: "cpu:0", cpu_simd: "cpu:0", cpu_threaded: "cpu:0", metal: "metal:0", mps_graph: "metal:0", cuda: "cuda:0", vulkan: "vulkan:0" };

export function saveSettings() {
  localStorage.setItem("observe.settings", JSON.stringify(state.settings));
}

// The settings a run request carries.
export function runSettings() {
  const s = state.settings;
  return { size_label: s.size_label, threads: Number(s.threads) || null, timing: s.timing, value: Number(s.value) || (s.timing === "count" ? 100 : 1) };
}

export async function loadMeasurements() {
  state.measurements = await api("/api/measurements?size=" + state.settings.size_label);
}

// The row a cell shows: the chosen person's newest, or the fastest of anyone's.
export function cellRow(op, mode, show = state.settings.show) {
  const rows = state.measurements.filter((r) => r.kernel === op && r.mode === mode);
  if (!rows.length) return null;
  if (show === "best") return rows.reduce((a, b) => (b.median_ms < a.median_ms ? b : a));
  const person = show === "me" ? state.settings.person : show;
  const mine = rows.filter((r) => r.person === person);
  return mine.length ? mine.reduce((a, b) => (b.created_at > a.created_at ? b : a)) : null;
}

export function addMeasurement(row) {
  state.measurements = state.measurements.filter((r) => !(r.kernel === row.kernel && r.mode === row.mode && r.person === row.person && r.machine_id === row.machine_id));
  state.measurements.push(row);
}

export function opByName(name) { return state.ops.find((o) => o.name === name); }

export function currentPerson() {
  if (!state.settings.person) throw new Error("Choose who you are in the top bar first.");
  return state.settings.person;
}

export function bindTopBar(onChange) {
  const s = state.settings;
  const people = state.config.people;
  if (!s.person && state.config.default_person && people.includes(state.config.default_person)) s.person = state.config.default_person;
  $("person").innerHTML = `<option value="">choose…</option>` + people.map((p) => `<option ${p === s.person ? "selected" : ""}>${p}</option>`).join("");
  $("size-label").value = s.size_label;
  $("threads").value = s.threads;
  $("timing-value").value = s.value;
  const paintTiming = () => {
    $("timing").querySelectorAll("button").forEach((b) => b.classList.toggle("on", b.dataset.v === s.timing));
    $("timing-unit").textContent = s.timing === "count" ? "calls" : "s";
    $("timing-value").step = s.timing === "count" ? "1" : "any";
  };
  paintTiming();
  $("person").addEventListener("change", () => { s.person = $("person").value || null; saveSettings(); onChange("person"); });
  $("size-label").addEventListener("change", () => { s.size_label = $("size-label").value; saveSettings(); onChange("size"); });
  $("threads").addEventListener("change", () => { s.threads = $("threads").value; saveSettings(); });
  $("timing-value").addEventListener("change", () => { s.value = Number($("timing-value").value) || null; saveSettings(); });
  $("timing").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => {
    if (s.timing === b.dataset.v) return;
    s.timing = b.dataset.v;
    s.value = s.timing === "count" ? 100 : 1;
    $("timing-value").value = s.value;
    paintTiming(); saveSettings();
  }));
  const pill = $("db-pill");
  const neon = state.config.store === "neon";
  pill.querySelector(".led").className = "led " + (neon && state.config.store_ready ? "ok" : "warn");
  pill.querySelector("span:last-child").textContent = neon ? (state.config.store_ready ? "Neon · shared" : "Neon · no tables") : "local only";
  pill.title = neon ? "Results go to the team's Neon database" : "Results stay on this computer: " + (state.config.store_note || "");
}
