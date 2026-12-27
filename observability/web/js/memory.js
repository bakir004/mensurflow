// The memory panel of the Programs page: the program's tensors as live intervals, the fewest buffers
// per size group (interval colouring) and one arena layout (docs/plan/MEMORY_REUSE.md).
// `plan` is observe's memory_plan: intervals are [start, end, group, buffer, offset, freed] in
// allocation-event positions, groups are [bytes, tensors, buffers].

import { esc, fmtBytes, hideTip, showTip } from "./util.js";

const MAX_LANES = 160;
// A colour per size group, in order, so neighbouring groups never share one.
const GROUP_COLORS = ["#00e599", "#6ea8fe", "#c792ea", "#f7b955", "#2dd4bf", "#ff7a90", "#a3e635", "#f472b6", "#38bdf8", "#fb923c"];

export function renderMemoryPlan(el, plan) {
  if (!el) return;
  if (!plan || !plan.tensors) {
    el.innerHTML = '<div class="note" style="padding:8px 12px">No tensors recorded on this device yet: press Trace.</div>';
    return;
  }
  const groups = plan.groups.map(([bytes, tensors, buffers], i) => ({ i, bytes, tensors, buffers, color: GROUP_COLORS[i % GROUP_COLORS.length] }));
  const stats = [
    [plan.tensors, "tensors allocated"],
    [plan.buffers, "buffers needed (by size)"],
    [fmtBytes(plan.allocated_bytes), "memory with no reuse"],
    [fmtBytes(plan.grouped_bytes), "with reuse per size group"],
    [fmtBytes(plan.arena_bytes), "in one arena"],
    [fmtBytes(plan.peak_bytes), "peak alive (lower bound)"],
  ];
  el.innerHTML = `
    <div class="stats">${stats.map(([v, l]) => `<div class="stat"><b>${esc(v)}</b><span>${esc(l)}</span></div>`).join("")}</div>
    <p class="note" style="margin:6px 12px">Each tensor lives from its allocation to its free (host order). Tensors of one size share a buffer when
      they are never alive together; the fewest buffers is the most of them alive at once (interval colouring), which a free-list pool reaches
      by itself. The arena puts every tensor at a byte offset of one block, so different sizes share space too.</p>
    <div class="split">
      <div><h4 style="margin:8px 12px">Buffers by size group <span class="note">a lane per buffer, a bar per tensor in it</span></h4><div id="mem-lanes" style="overflow-x:auto"></div></div>
      <div><h4 style="margin:8px 12px">Arena layout <span class="note">time across, byte offset down</span></h4><div id="mem-arena" style="overflow-x:auto"></div></div>
    </div>
    <div class="table-wrap"><table><thead><tr><th>size</th><th class="num">tensors</th><th class="num">buffers needed</th><th class="num">reserved</th><th class="num">saved by reuse</th></tr></thead><tbody>
      ${groups.map((g) => `<tr><td class="mono"><span class="sw" style="background:${g.color}"></span>${fmtBytes(g.bytes)}</td><td class="num">${g.tensors}</td><td class="num"><b>${g.buffers}</b></td><td class="num">${fmtBytes(g.bytes * g.buffers)}</td><td class="num">${fmtBytes(g.bytes * (g.tensors - g.buffers))}</td></tr>`).join("")}
    </tbody></table></div>`;

  const intervals = plan.intervals.map(([start, end, group, buffer, offset, freed]) => ({ start, end, group, buffer, offset, freed }));
  const span = Math.max(plan.events, 1);
  const width = Math.max(el.clientWidth / 2 - 24, 420);
  const left = 110;
  const X = (t) => left + (t / span) * (width - left - 8);

  // Lanes: one per (group, buffer).
  const lanes = [];
  for (const g of groups) for (let b = 0; b < g.buffers && lanes.length < MAX_LANES; b++) lanes.push({ g, b });
  const laneOf = new Map(lanes.map((l, i) => [l.g.i + ":" + l.b, i]));
  const rowH = 14;
  let body = "";
  lanes.forEach((l, i) => {
    if (l.b === 0) body += `<text x="6" y="${i * rowH + 11}" style="fill:var(--muted)">${esc(fmtBytes(l.g.bytes))}</text>`;
  });
  intervals.forEach((t, k) => {
    const lane = laneOf.get(t.group + ":" + t.buffer);
    if (lane == null) return;
    const g = groups[t.group];
    body += `<rect data-k="${k}" x="${X(t.start)}" y="${lane * rowH + 2}" width="${Math.max(X(t.end) - X(t.start), 2)}" height="${rowH - 4}" rx="2" fill="${g.color}" opacity="${t.freed ? 1 : 0.55}"/>`;
  });
  const lanesEl = el.querySelector("#mem-lanes");
  lanesEl.innerHTML = `<svg width="${width}" height="${lanes.length * rowH + 4}">${body}</svg>` +
    (lanes.length >= MAX_LANES ? `<div class="note" style="margin:4px 12px">first ${MAX_LANES} buffers shown</div>` : "");

  // Arena: x = time, y = offset.
  const height = 240;
  const Y = (o) => 4 + (o / Math.max(plan.arena_bytes, 1)) * (height - 8);
  const reachesPeak = plan.arena_bytes <= plan.peak_bytes;
  let arena = `<text x="6" y="12" style="fill:var(--muted)">offset 0</text>` +
    `<text x="6" y="${height - 4}" style="fill:var(--muted)">${esc(fmtBytes(plan.arena_bytes))}${reachesPeak ? " = peak" : ""}</text>`;
  if (!reachesPeak) {
    arena += `<line class="grid" x1="${left}" x2="${width}" y1="${Y(plan.peak_bytes)}" y2="${Y(plan.peak_bytes)}" stroke-dasharray="3 3"/>` +
      `<text x="6" y="${Y(plan.peak_bytes) + 4}" style="fill:var(--muted)">peak ${esc(fmtBytes(plan.peak_bytes))}</text>`;
  }
  intervals.forEach((t, k) => {
    const g = groups[t.group];
    arena += `<rect data-k="${k}" x="${X(t.start)}" y="${Y(t.offset)}" width="${Math.max(X(t.end) - X(t.start), 2)}" height="${Math.max(Y(t.offset + g.bytes) - Y(t.offset), 1)}" fill="${g.color}" opacity="${t.freed ? 0.9 : 0.5}" stroke="var(--bg)" stroke-width="0.5"/>`;
  });
  const arenaEl = el.querySelector("#mem-arena");
  arenaEl.innerHTML = `<svg width="${width}" height="${height}">${arena}</svg>`;

  for (const root of [lanesEl, arenaEl]) {
    root.querySelectorAll("rect[data-k]").forEach((r) => {
      const t = intervals[Number(r.dataset.k)];
      const g = groups[t.group];
      r.addEventListener("mousemove", (m) => showTip(m, `<b>${esc(fmtBytes(g.bytes))}</b> tensor · buffer ${t.buffer + 1} of ${g.buffers}<br>` +
        `alive from event ${t.start} to ${t.freed ? t.end : "the end (still alive)"}<br>arena offset ${esc(fmtBytes(t.offset))}`));
      r.addEventListener("mouseleave", hideTip);
    });
  }
}
