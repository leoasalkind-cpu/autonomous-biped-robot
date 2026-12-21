// Blue-Bot dashboard. Everything here is read-only except "Zero heading", which
// resets the IMU reference after confirmation, and the spoken-task card (Start Task /
// Finish Recording / Record again / Stop Task), whose loop runs on the Pi. Demo events never leave this tab.

import { createRobotView } from "./robot3d.js";

const $ = (id) => document.getElementById(id);
const SOURCES = [
  ["camera", "Camera"], ["lidar", "LiDAR"], ["imu", "IMU heading"], ["servos", "Servos"],
  ["pi", "Pi 4"], ["events", "Timeline feed"],
];
const STATE_TEXT = {
  live: "live", stale: "stale", disconnected: "disconnected", simulated: "simulated",
  awaiting: "awaiting integration", not_initialized: "not initialized", error: "error", starting: "starting",
  off: "off",
};
const STATE_COLOR = {
  live: "var(--green)", stale: "var(--amber)", disconnected: "var(--red)", simulated: "var(--violet)",
  awaiting: "var(--slate)", not_initialized: "var(--amber)", error: "var(--red)", starting: "var(--blue)",
  off: "var(--slate)",
};
const STALE_AFTER = { imu: 1.0, pi: 15, camera: 3, lidar: 2 };

let offset = 0;            // server_time - local time, seconds
let connected = false;
let status = null;
const serverNow = () => Date.now() / 1000 + offset;

// ------------------------------------------------------------------ formatting
function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text != null) node.textContent = text;
  return node;
}
function age(seconds) {
  if (seconds == null || !isFinite(seconds)) return "never";
  if (seconds < 0) seconds = 0;
  if (seconds < 1) return `${Math.round(seconds * 1000)} ms ago`;
  if (seconds < 90) return `${seconds.toFixed(seconds < 10 ? 1 : 0)} s ago`;
  if (seconds < 5400) return `${Math.round(seconds / 60)} min ago`;
  return `${(seconds / 3600).toFixed(1)} h ago`;
}
function clock(ts) {
  const d = new Date((ts - offset) * 1000);
  return d.toLocaleTimeString([], { hour12: false }) + "." + String(d.getMilliseconds()).padStart(3, "0");
}
function dur(s) { return s == null ? "" : s < 1 ? `${Math.round(s * 1000)} ms` : `${s.toFixed(2)} s`; }

// ------------------------------------------------------------------ status chips and views
function effectiveState(key, src) {
  if (!connected) return "disconnected";
  if (!src) return "disconnected";
  let state = src.state;
  const limit = STALE_AFTER[key];
  if (state === "live" && limit && src.last_update && serverNow() - src.last_update > limit) state = "stale";
  return state;
}

function renderChips() {
  const box = $("chips");
  box.replaceChildren();
  for (const [key, name] of SOURCES) {
    const src = status?.sources?.[key];
    const state = effectiveState(key, src);
    const chip = el("span", "chip");
    chip.title = (src?.error?.error || src?.error || src?.detail || "") + "";
    const dot = el("span", "dot");
    dot.style.background = STATE_COLOR[state] || "var(--slate)";
    chip.append(dot, `${name}: ${STATE_TEXT[state] || state}`);
    if (src?.last_update) chip.append(el("span", "age", "· " + age(serverNow() - src.last_update)));
    box.append(chip);
  }
  for (const tag of document.querySelectorAll(".state[data-src]")) {
    const key = tag.dataset.src;
    const src = status?.sources?.[key];
    const state = effectiveState(key, src);
    tag.replaceChildren();
    const dot = el("span", "dot");
    dot.style.background = STATE_COLOR[state];
    tag.append(dot, STATE_TEXT[state] || state);
    if (src?.last_update) tag.append(" · " + age(serverNow() - src.last_update));
  }
}

// Map: metres, x right, y up; bearings CCW from +x. Position is manually placed, never estimated here.
const mapView = { cx: 0, cy: 0, scale: 90, placing: false, drag: null, plan: null, planImg: null, centred: false,
  mode: sessionStorage.getItem("bluebot-map-mode") || "plan" };
// LiDAR map of the task shown in the timeline (Pi: agent_odometry.TaskMap). Its own pan/zoom; the floor plan keeps its own.
const lidarMap = { task: null, version: -1, data: null, loading: false, view: { cx: 0, cy: 0, scale: 120 }, showRaw: false };

// Task map with the traced path (Pi: agent_trace_map; hub status.trace_map = the newest one of a task step or a map test).
// The image is exactly what the model receives; the dashboard only shows it.
const traceMap = { version: null, url: null, img: null };

// LiDAR-only A→B test (Pi: lidar_ab.ABTest). Frame = scanner at A: +x its 0° mark, yaw counterclockwise.
const abTest = { version: -1, data: null, loading: false, polled: 0, fit: true, view: { cx: 0, cy: 0, scale: 120 } };

function mapToScreen(x, y, w, h) {
  const v = activeView();
  return [w / 2 + (x - v.cx) * v.scale, h / 2 - (y - v.cy) * v.scale];
}
function screenToMap(sx, sy, w, h) {
  const v = activeView();
  return [v.cx + (sx - w / 2) / v.scale, v.cy - (sy - h / 2) / v.scale];
}

function activeView() { return mapView.mode === "lidar" ? lidarMap.view : mapView.mode === "ab" ? abTest.view : mapView; }

function drawGrid(g, w, h) {
  // Grid: 0.5 m minor, 1 m major (coarser when zoomed out)
  const v = activeView();
  const [x0, y1] = screenToMap(0, 0, w, h), [x1, y0] = screenToMap(w, h, w, h);
  const major = v.scale < 25 ? 5 : v.scale > 250 ? 0.5 : 1, minor = major / 2;
  g.lineWidth = 1;
  const fmt = (m) => `${Math.abs(m) < 1e-9 ? 0 : +m.toFixed(1)} m`;
  for (let x = Math.floor(x0 / minor) * minor; x <= x1; x += minor) {
    const [sx] = mapToScreen(x, 0, w, h);
    const isMajor = Math.abs(x / major - Math.round(x / major)) < 1e-6;
    g.strokeStyle = isMajor ? "#26323f" : "#18212b";
    g.beginPath(); g.moveTo(sx, 0); g.lineTo(sx, h); g.stroke();
    if (isMajor) { g.fillStyle = "#5d6d80"; g.font = "10px system-ui"; g.fillText(fmt(x), sx + 2, h - 4); }
  }
  for (let y = Math.floor(y0 / minor) * minor; y <= y1; y += minor) {
    const [, sy] = mapToScreen(0, y, w, h);
    const isMajor = Math.abs(y / major - Math.round(y / major)) < 1e-6;
    g.strokeStyle = isMajor ? "#26323f" : "#18212b";
    g.beginPath(); g.moveTo(0, sy); g.lineTo(w, sy); g.stroke();
    if (isMajor) { g.fillStyle = "#5d6d80"; g.fillText(fmt(y), 3, sy - 2); }
  }
}

function arrow(g, x, y, t, len, color, width = 3) {
  const ex = x + Math.cos(t) * len, ey = y - Math.sin(t) * len;
  g.strokeStyle = color; g.fillStyle = color; g.lineWidth = width;
  g.beginPath(); g.moveTo(x, y); g.lineTo(ex, ey); g.stroke();
  g.beginPath(); g.moveTo(ex + Math.cos(t) * 10, ey - Math.sin(t) * 10);
  g.lineTo(ex + Math.cos(t + 2.4) * 10, ey - Math.sin(t + 2.4) * 10);
  g.lineTo(ex + Math.cos(t - 2.4) * 10, ey - Math.sin(t - 2.4) * 10); g.fill();
}

// LD19 mounting (hub status.lidar_mount, agent setting lidar_forward_offset_deg = raw LD19 bearing, clockwise, of the
// robot's front; null = not calibrated). Map frames stay the scanner's (+x = its 0° mark); only drawing changes.
function lidarFrontOffset() { const v = status?.lidar_mount?.forward_offset_deg; return typeof v === "number" ? v : null; }
// Heading to draw (radians, counterclockwise from +x) for a scanner yaw (degrees, counterclockwise): the robot's front
// is at raw bearing `offset` clockwise from the 0° mark, i.e. -offset counterclockwise.
function headingRad(yawDeg) { return (yawDeg - (lidarFrontOffset() ?? 0)) * Math.PI / 180; }
function headingWhat() {
  const off = lidarFrontOffset();
  return off == null ? "the LD19 0° mark (robot front not calibrated)" : `the robot's front (LD19 front at raw ${off}°)`;
}
// Where the LD19 0° mark points on the robot: clockwise angle from the front = 360 - offset.
function zeroMarkDir() {
  const off = lidarFrontOffset();
  if (off == null) return null;
  const cw = ((360 - off) % 360 + 360) % 360;
  return { 0: "robot front", 90: "robot right", 180: "robot back", 270: "robot left" }[cw] || `${cw}° clockwise from the robot front`;
}
function zeroMarkName() { const d = zeroMarkDir(); return d ? `LD19 0° mark = ${d}` : "LD19 0° mark"; }

const STOP_STYLE = {   // walker-driven vs hand-moved stops must be distinguishable
  baseline: { color: "#5fbf7f", shape: "circle", text: "baseline" },
  walker: { color: "#4c8ad4", shape: "circle", text: "walker-driven" },
  hand: { color: "#e0a43a", shape: "square", text: "moved by hand" },
  still: { color: "#9aa7b4", shape: "diamond", text: "not moved (operator)" },
  none: { color: "#9aa7b4", shape: "diamond", text: "no movement commanded" },
};
const SCAN_COLORS = ["#5fbf7f", "#4c8ad4", "#e0a43a", "#c678dd", "#56b6c2", "#d06a5f", "#b5c45a", "#e5c07b"];

function drawLidarMap(g, w, h) {
  const v = lidarMap.view;
  const data = lidarMap.data;
  drawGrid(g, w, h);
  if (!data?.stops?.length) {
    g.fillStyle = "#7b8794"; g.font = "13px system-ui";
    g.fillText(tl.task ? (lidarMap.loading ? "Loading the task's LiDAR map…" : "No LiDAR stops yet for this task.") :
      "No task. The LiDAR map starts with each task's baseline sweep S0.", 14, 24);
    return;
  }
  const stops = data.stops;
  const pt = Math.max(1.5, Math.min(3, v.scale / 80));
  // Scans: localized stops in the map frame; newest drawn last
  stops.forEach((s, i) => {
    if (!s.pose) return;
    g.fillStyle = SCAN_COLORS[i % SCAN_COLORS.length];
    g.globalAlpha = i === stops.length - 1 ? 0.95 : 0.55;
    for (const [x, y] of s.points) { const [sx, sy] = mapToScreen(x, y, w, h); g.fillRect(sx - pt / 2, sy - pt / 2, pt, pt); }
  });
  g.globalAlpha = 1;
  if (lidarMap.showRaw) {
    for (const s of stops) {
      if (s.pose) continue;
      g.fillStyle = "#6b7480"; g.globalAlpha = 0.6;
      for (const [x, y] of s.points) { const [sx, sy] = mapToScreen(x, y, w, h); g.fillRect(sx - 1, sy - 1, 2, 2); }
      g.globalAlpha = 1;
      g.fillStyle = "#9aa7b4"; g.font = "11px system-ui";
      const [ox, oy] = mapToScreen(0, 0, w, h); g.fillText(`S${s.k} raw scan, own frame (UNALIGNED)`, ox + 8, oy + 26 + 13 * s.k);
    }
  }
  // Route: only between successive stops whose alignment links them (a gap at unlocalized stops)
  let labelled = false;
  for (let i = 1; i < stops.length; i++) {
    const a = stops[i - 1], b = stops[i];
    if (!b.pose || !a.pose || !b.linked_to_previous) continue;
    const [ax, ay] = mapToScreen(a.pose.x, a.pose.y, w, h), [bx, by] = mapToScreen(b.pose.x, b.pose.y, w, h);
    g.strokeStyle = "#e6edf3"; g.lineWidth = 2.5; g.setLineDash(b.kind === "hand" ? [7, 5] : []);
    g.beginPath(); g.moveTo(ax, ay); g.lineTo(bx, by); g.stroke(); g.setLineDash([]);
    if (!labelled && Math.hypot(bx - ax, by - ay) > 30) {
      labelled = true;
      g.save(); g.translate((ax + bx) / 2, (ay + by) / 2);
      let t = Math.atan2(by - ay, bx - ax); if (t > Math.PI / 2 || t < -Math.PI / 2) t += Math.PI;
      g.rotate(t); g.fillStyle = "#e6edf3"; g.font = "11px system-ui"; g.textAlign = "center";
      g.fillText("estimated path between stops", 0, -6); g.restore(); g.textAlign = "left";
    }
  }
  // Stops (stops at the same spot, e.g. a turn in place, share one label: "S1·S2")
  const labels = [];
  for (const s of stops) {
    if (!s.pose) continue;
    const near = labels.find((l) => Math.hypot(l.x - s.pose.x, l.y - s.pose.y) < 0.04);
    if (near) near.text += `·S${s.k}`; else labels.push({ x: s.pose.x, y: s.pose.y, text: `S${s.k}` });
  }
  for (const s of stops) {
    if (!s.pose) continue;
    const st = STOP_STYLE[s.kind] || STOP_STYLE.none;
    const [sx, sy] = mapToScreen(s.pose.x, s.pose.y, w, h);
    g.fillStyle = st.color; g.strokeStyle = "#0c1116"; g.lineWidth = 2;
    g.beginPath();
    if (st.shape === "square") g.rect(sx - 6, sy - 6, 12, 12);
    else if (st.shape === "diamond") { g.moveTo(sx, sy - 7); g.lineTo(sx + 7, sy); g.lineTo(sx, sy + 7); g.lineTo(sx - 7, sy); g.closePath(); }
    else g.arc(sx, sy, 6, 0, Math.PI * 2);
    g.fill(); g.stroke();
  }
  for (const l of labels) {
    const [sx, sy] = mapToScreen(l.x, l.y, w, h);
    g.fillStyle = "#e6edf3"; g.font = "bold 11px system-ui"; g.fillText(l.text, sx + 9, sy + 16);
  }
  // Heading arrow at the latest localized stop: the robot's front (or the LD19 0° mark while not calibrated)
  const last = [...stops].reverse().find((s) => s.pose);
  if (last) {
    const [sx, sy] = mapToScreen(last.pose.x, last.pose.y, w, h);
    arrow(g, sx, sy, headingRad(last.pose.yaw_deg), Math.max(0.25 * v.scale, 30), "#f0f4f8");
  }
}

const AB_ACTIVE = ["capturing_a", "tracking", "capturing_b", "matching"];
const AB_STATE = { idle: "idle", capturing_a: "capturing A…", tracking: "A captured · tracking", capturing_b: "capturing B…",
  matching: "matching…", done: "done", error: "error" };
const fmtSigned = (v, d = 1) => (v >= 0 ? "+" : "") + v.toFixed(d);

function syncAbTest(force = false) {
  const st = status?.lidar_ab;
  if (!st || abTest.loading) return;
  const now = Date.now();
  const poll = st.state === "tracking" && now - abTest.polled > 1000;   // the tracked path grows while tracking
  if (!force && st.version === abTest.version && !poll) return;
  abTest.loading = true; abTest.polled = now;
  fetch("/api/lidar/ab").then((r) => (r.ok ? r.json() : null)).then((data) => {
    if (data) {
      if (data.id !== abTest.data?.id || (data.result && !abTest.data?.result)) abTest.fit = true;
      abTest.data = data; abTest.version = data.version;
    }
    if (mapView.mode === "ab") { renderAbPanel(); drawMap(); }
  }).catch(() => {}).finally(() => { abTest.loading = false; });
}

function renderAbPanel() {
  const st = status?.lidar_ab, d = abTest.data;
  const state = st?.state || "idle";
  $("map-label").textContent = `LiDAR A→B test · ${AB_STATE[state] || state}${st?.id ? ` · ${st.id}` : ""}`;
  $("ab-a").disabled = !connected || !!st?.busy_reason || AB_ACTIVE.includes(state) && state !== "tracking";
  $("ab-b").disabled = !connected || state !== "tracking";
  $("ab-reset").disabled = !connected || state === "idle";
  const msg = $("ab-msg");
  msg.className = "ab-msg small" + (state === "error" ? " warn" : "");
  msg.textContent = !connected ? "Hub disconnected." : st?.busy_reason && !AB_ACTIVE.includes(state)
    ? `Capture A unavailable: ${st.busy_reason}` : (st?.message || "Press Capture A with the robot still.");
  msg.hidden = connected && state === "done" && !!st?.result;          // the result block below says it in full
  const box = $("ab-result");
  box.replaceChildren();
  const tr = st?.tracking;
  if (tr && (state === "tracking" || state === "capturing_b" || state === "matching" || state === "done")) {
    box.append(el("div", "muted", `tracking: ${tr.seen} sweeps seen (#${tr.from_seq}→#${tr.to_seq}), ${tr.processed} matched at `
      + `${tr.rate_hz} Hz (p50 ${tr.match_ms_p50 ?? "–"} ms), ${tr.gaps} gap(s) / ${tr.gap_sweeps} missing sweep(s)`
      + `${tr.tracking?.lost ? " · LOST" : ""} · ${tr.tracking?.keyframes ?? 1} keyframe(s)`));
  }
  const r = st?.result;
  $("ab-tape").hidden = !r;
  if (!r) return;
  const rows = [];
  const row = (k, v) => rows.push([k, v]);
  if (r.status === "estimated") {
    box.append(el("div", "ok", "ACCEPTED"),
      el("div", "big", `${(100 * r.displacement_m).toFixed(1)} cm · yaw ${fmtSigned(r.yaw_deg_ccw)}°`));
    row("dx, dy", `${fmtSigned(100 * r.dx_m)} cm, ${fmtSigned(100 * r.dy_m)} cm (A's frame: +x = ${zeroMarkName()})`);
  } else {
    box.append(el("div", "no", "UNKNOWN — match rejected"));
    const f = r.failed;
    if (f) row("failed check", `${f.check}: ${f.value} (threshold ${f.threshold})`);
    else row("reason", r.reason || "?");
  }
  if (r.overlap_rev != null) row("overlap", `A→B ${r.overlap_rev.toFixed(2)} · B→A ${r.overlap_fwd.toFixed(2)} (needs ≥ 0.65 both)`);
  else if (d?.attempts?.length) {
    const near = [...d.attempts].sort((x, y) => x.score - y.score)[0];
    if (near?.overlap_rev != null) row("closest attempt", `${(100 * Math.hypot(near.dx_m, near.dy_m)).toFixed(1)} cm, yaw `
      + `${fmtSigned(near.yaw_deg_ccw)}°, overlap A→B ${near.overlap_rev.toFixed(2)} · B→A ${near.overlap_fwd.toFixed(2)} (not accepted)`);
  }
  row("method", r.method || "none");
  if (r.guess) row("tracked guess", `${(100 * r.guess.displacement_m).toFixed(1)} cm, yaw ${fmtSigned(r.guess.yaw_deg_ccw)}°`
    + (r.tracked_vs_final ? ` · differs from the result by ${(100 * r.tracked_vs_final.dt_m).toFixed(1)} cm, ${r.tracked_vs_final.dyaw_deg}°` : ""));
  const t = r.timing || {};
  row("Pi time", `verify ${t.verify_wall_s ?? "?"} s (CPU ${t.verify_cpu_s ?? "?"} s) · B sweep wait ${t.b_sweep_wait_s ?? "?"} s · `
    + `click→result ${t.click_to_result_s ?? "?"} s`);
  if (st.tape) row("tape (eval only)", `${st.tape.cm.toFixed(1)} cm` + (st.tape.error_cm != null ? ` · error ${fmtSigned(st.tape.error_cm)} cm` : ""));
  const table = el("table");
  for (const [k, v] of rows) { const tr2 = el("tr"); tr2.append(el("td", "", k), el("td", "", v)); table.append(tr2); }
  box.append(table);
  if (d?.files) {
    const links = el("div", "muted");
    for (const [name, url] of Object.entries(d.files)) { const a = el("a", "", name); a.href = url; a.target = "_blank"; links.append(a, " "); }
    box.append(links);
  }
  const legend = el("div", "ab-legend muted");
  legend.innerHTML = r.status === "estimated" ? "<i style='background:#4c8ad4'></i>A <i style='background:#e0a43a'></i>B aligned"
    + " <i style='background:#e6edf3'></i>tracked path · arrows = " + headingWhat() : "<i style='background:#4c8ad4'></i>A <i style='background:#6b7480'></i>B raw (own frame, NOT aligned)";
  box.append(legend);
}

function drawAbTest(g, w, h) {
  const v = abTest.view, d = abTest.data;
  drawGrid(g, w, h);
  if (!d?.points?.a?.length) {
    g.fillStyle = "#7b8794"; g.font = "13px system-ui";
    g.fillText("LiDAR A→B: press Capture A with the robot still. No walker command, no model call.", 14, 24);
    return;
  }
  if (abTest.fit) {            // centre on the scanner (A..B), zoom to the near structure, right of the panel
    abTest.fit = false;
    const bp = d.b_pose || { x: 0, y: 0 };
    const r = d.points.a.map((p) => Math.hypot(p[0], p[1])).sort((x, y) => x - y);
    const reach = Math.min(6, Math.max(0.8, r[Math.round(0.7 * (r.length - 1))] || 2)) + Math.hypot(bp.x, bp.y) / 2;
    const panel = $("ab-panel").offsetWidth + 16, free = Math.max(120, w - panel);
    v.scale = Math.max(8, Math.min(1500, 0.95 * Math.min(free, h - 40) / (2 * reach)));
    v.cx = bp.x / 2 - (panel / 2) / v.scale;
    v.cy = bp.y / 2 - 15 / v.scale;
  }
  const pt = Math.max(1.5, Math.min(3, v.scale / 80));
  const dots = (pts, color, alpha, size = pt) => {
    g.fillStyle = color; g.globalAlpha = alpha;
    for (const [x, y] of pts) { const [sx, sy] = mapToScreen(x, y, w, h); g.fillRect(sx - size / 2, sy - size / 2, size, size); }
    g.globalAlpha = 1;
  };
  const accepted = d.result?.status === "estimated";
  if (d.points.b_raw?.length && !accepted) dots(d.points.b_raw, "#6b7480", 0.7);
  dots(d.points.a, "#4c8ad4", 0.9, pt * 2.2);          // larger: aligned B (on top) leaves a blue rim where they agree
  if (accepted && d.points.b_aligned) dots(d.points.b_aligned, "#e0a43a", 0.85);
  if (d.path?.length) {
    g.strokeStyle = "#e6edf3"; g.lineWidth = 1.5; g.setLineDash([4, 4]); g.beginPath();
    const [x0, y0] = mapToScreen(0, 0, w, h); g.moveTo(x0, y0);
    for (const p of d.path) { if (!p.ok) continue; const [sx, sy] = mapToScreen(p.x, p.y, w, h); g.lineTo(sx, sy); }
    g.stroke(); g.setLineDash([]);
  }
  const len = Math.max(0.2 * v.scale, 26);
  const [ax, ay] = mapToScreen(0, 0, w, h);
  arrow(g, ax, ay, headingRad(0), len, "#4c8ad4");
  g.fillStyle = "#4c8ad4"; g.font = "11px system-ui"; g.fillText("A", ax + 6, ay + 14);
  if (accepted && d.b_pose) {
    const [bx, by] = mapToScreen(d.b_pose.x, d.b_pose.y, w, h);
    arrow(g, bx, by, headingRad(d.b_pose.yaw_deg), len, "#e0a43a");
    g.fillStyle = "#e0a43a"; g.fillText("B", bx + 6, by + 14);
  } else if (d.result) {
    g.fillStyle = "#e0a43a"; g.font = "12px system-ui";
    g.fillText("Match rejected: B is drawn raw in its own frame (not aligned).", 14, 24);
  }
}

function drawMap() {
  const canvas = $("map-canvas");
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (!w || !h) return;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
  }
  const g = canvas.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, w, h);
  if (mapView.mode === "lidar") { drawLidarMap(g, w, h); return; }
  if (mapView.mode === "ab") { drawAbTest(g, w, h); return; }
  if (mapView.mode === "trace") { drawTraceMap(g, w, h); return; }
  const map = status?.map;
  const plan = map?.plan;
  // Floor plan underlay
  if (plan?.url) {
    if (mapView.plan !== plan.url) { mapView.plan = plan.url; mapView.planImg = new Image(); mapView.planImg.onload = drawMap; mapView.planImg.src = plan.url; }
    const img = mapView.planImg;
    if (img?.complete && img.naturalWidth) {
      const [ox, oy] = mapToScreen(0, 0, w, h);
      const k = plan.meters_per_pixel * mapView.scale, r = -plan.rotation_deg * Math.PI / 180;
      g.save(); g.translate(ox, oy); g.rotate(r); g.globalAlpha = 0.85;
      g.drawImage(img, -plan.origin_px[0] * k, -plan.origin_px[1] * k, img.naturalWidth * k, img.naturalHeight * k);
      g.restore();
    }
  }
  drawGrid(g, w, h);
  // Origin axes
  const [ox, oy] = mapToScreen(0, 0, w, h);
  const axis = (dx, dy, color, label) => {
    const [ex, ey] = mapToScreen(dx * 0.5, dy * 0.5, w, h);
    g.strokeStyle = color; g.lineWidth = 2; g.beginPath(); g.moveTo(ox, oy); g.lineTo(ex, ey); g.stroke();
    g.fillStyle = color; g.font = "11px system-ui"; g.fillText(label, ex + 3, ey - 3);
  };
  axis(1, 0, "#d06a5f", "+x"); axis(0, 1, "#5fbf7f", "+y");
  g.fillStyle = "#cfd8e2"; g.beginPath(); g.arc(ox, oy, 3, 0, Math.PI * 2); g.fill();
  g.fillText("origin", ox + 5, oy + 13);
  // Robot
  const pose = map?.pose;
  if (pose) {
    const [rx, ry] = mapToScreen(pose.x, pose.y, w, h);
    const t = pose.bearing_deg * Math.PI / 180;
    const len = Math.max(0.35 * mapView.scale, 28);
    const ex = rx + Math.cos(t) * len, ey = ry - Math.sin(t) * len;
    const live = pose.heading_valid && connected;
    g.strokeStyle = live ? "#4c8ad4" : "#7b8794"; g.lineWidth = 3;
    g.setLineDash(live ? [] : [6, 5]);
    g.beginPath(); g.moveTo(rx, ry); g.lineTo(ex, ey); g.stroke();
    g.setLineDash([]);
    g.fillStyle = g.strokeStyle;
    g.beginPath(); g.moveTo(ex + Math.cos(t) * 10, ey - Math.sin(t) * 10);
    g.lineTo(ex + Math.cos(t + 2.4) * 10, ey - Math.sin(t + 2.4) * 10);
    g.lineTo(ex + Math.cos(t - 2.4) * 10, ey - Math.sin(t - 2.4) * 10); g.fill();
    g.beginPath(); g.arc(rx, ry, Math.max(0.09 * mapView.scale, 7), 0, Math.PI * 2);
    g.fillStyle = "#e0a43a"; g.fill(); g.strokeStyle = "#0c1116"; g.lineWidth = 2; g.stroke();
    if (pose.heading_note) { g.fillStyle = "#e0a43a"; g.font = "12px system-ui"; g.fillText(pose.heading_note, rx + 14, ry + 22); }
  }
}

function syncTraceMap() {
  const tm = status?.trace_map;
  if (!tm?.url) return;
  if (tm.version === traceMap.version) return;
  const first = traceMap.version === null;
  traceMap.version = tm.version; traceMap.url = tm.url;
  const img = new Image();
  img.onload = () => { traceMap.img = img; if (mapView.mode === "trace") renderMap(); };
  img.src = `${tm.url}?v=${tm.version}`;
  // a NEW map since this page loaded (or a map test is running): show it
  const live = ["capturing", "tracking", "matching"].includes(status?.map_test?.state);
  if ((!first || live) && mapView.mode !== "trace") setMapMode("trace");
}

function drawTraceMap(g, w, h) {
  const img = traceMap.img;
  if (!img) {
    g.fillStyle = "#8a96a3"; g.font = "13px system-ui";
    g.fillText("No traced map yet: it appears at the first stop of a task or of agent_map_sim.py.", 14, 28);
    return;
  }
  const k = Math.min(w / img.naturalWidth, h / img.naturalHeight);
  const dw = img.naturalWidth * k, dh = img.naturalHeight * k;
  g.drawImage(img, (w - dw) / 2, (h - dh) / 2, dw, dh);
}

function renderTraceOverlay(overlay) {
  const tm = status?.trace_map, mt = status?.map_test;
  $("map-label").textContent = tm ? `Traced path · ${tm.source}` : "Traced path · none yet";
  if (mt && mt.state !== "idle") overlay.append(`Map test ${mt.id}: ${mt.state} · ${mt.stops} stop(s)` + (mt.tracking ? " · LiDAR tracking the move" : ""));
  else if (tm) overlay.append(`${tm.source} · ${age(serverNow() - tm.at)}`);
  if (tm?.url) {
    const a = el("a", "small"); a.href = `${tm.url}?v=${tm.version}`; a.target = "_blank"; a.textContent = " · open full size";
    overlay.append(a);
  }
}

function setMapMode(mode) {
  mapView.mode = mode;
  sessionStorage.setItem("bluebot-map-mode", mode);
  $("map-mode-plan").classList.toggle("active", mode === "plan");
  $("map-mode-lidar").classList.toggle("active", mode === "lidar");
  $("map-mode-ab").classList.toggle("active", mode === "ab");
  $("map-mode-trace").classList.toggle("active", mode === "trace");
  $("ab-panel").hidden = mode !== "ab";
  $("place-mode").hidden = mode !== "plan";
  if (mode !== "plan") { $("place-form").hidden = true; mapView.placing = false; $("map-body").classList.remove("placing"); }
  renderMap();
}

function syncLidarMap() {
  const task = status?.agent?.task;
  const want = tl.task;
  const version = task && task.task_id === want ? task.odometry?.map_version : null;
  if (want !== lidarMap.task) { lidarMap.task = want; lidarMap.data = null; lidarMap.version = -1; lidarMap.centred = false; }
  if (!want || lidarMap.loading) return;
  if (lidarMap.data && (version == null || version === lidarMap.version)) return;
  lidarMap.loading = true;
  fetch(`/api/robot/task/${encodeURIComponent(want)}/map`).then((r) => (r.ok ? r.json() : null)).then((data) => {
    if (lidarMap.task !== want) return;
    lidarMap.data = data || { stops: [] };
    lidarMap.version = data?.version ?? version ?? 0;
    const last = data && [...data.stops].reverse().find((s) => s.pose);
    if (last && !lidarMap.centred) { lidarMap.view.cx = last.pose.x / 2; lidarMap.view.cy = last.pose.y / 2; lidarMap.centred = true; }
    if (mapView.mode === "lidar") renderMap();
  }).catch(() => {}).finally(() => { lidarMap.loading = false; });
}

function renderLidarOverlay(overlay) {
  const data = lidarMap.data;
  $("map-label").textContent = lidarMap.task ? `LiDAR map · task ${lidarMap.task} · scanner frame at S0` : "LiDAR map · no task";
  if (!data?.stops?.length) { overlay.append(lidarMap.task ? "Waiting for the baseline sweep S0." : "Start a task: its baseline sweep S0 defines (0, 0), 0°."); return; }
  const lines = el("div", "small");
  for (const s of data.stops) {
    const st = STOP_STYLE[s.kind] || STOP_STYLE.none;
    const row = el("div", s.pose ? "" : "warn");
    row.append(el("span", "", `S${s.k} `), el("span", "muted", `${st.text}${s.action && s.kind !== "hand" ? ` (${s.action})` : ""} · `));
    row.append(s.pose ? `(${s.pose.x.toFixed(2)}, ${s.pose.y.toFixed(2)}) m, ${s.pose.yaw_deg >= 0 ? "+" : ""}${s.pose.yaw_deg.toFixed(1)}°`
      + (s.localized_via?.includes("relocalized") ? " · relocalized (gap)" : "") : `UNLOCALIZED — ${s.reason || "?"}`);
    if (!s.pose && s.csv_url) { const a = el("a", "", " raw scan CSV ↗"); a.href = s.csv_url; a.target = "_blank"; row.append(a); }
    if (s.note) row.append(el("span", "muted", ` · “${s.note}”`));
    lines.append(row);
  }
  overlay.append(lines);
  if (data.stops.some((s) => !s.pose)) {
    const label = el("label", "small muted");
    const box = el("input"); box.type = "checkbox"; box.checked = lidarMap.showRaw;
    box.onchange = () => { lidarMap.showRaw = box.checked; drawMap(); };
    label.append(box, " show unlocalized raw scans (own frame, unaligned)");
    overlay.append(label);
  }
  const note = el("div", "muted small", "ⓘ scanner poses by scan matching · S0 = (0, 0), 0° · solid = walker, dashed = by hand");
  note.title = "Poses are the LiDAR scanner's, from scan matching between stationary stops (S0 = (0, 0), 0°). The arrow is " +
    headingWhat() + " at the latest stop; positions are the LiDAR's rotation centre. Route: solid = walker-driven, dashed = moved by hand; " +
    "no line across an unlocalized stop. Markers: circle = walker, square = by hand, diamond = no move.";
  overlay.append(note);
}

function renderMap() {
  const map = status?.map;
  const pose = map?.pose;
  const overlay = $("map-overlay");
  overlay.replaceChildren();
  overlay.classList.toggle("lidar", mapView.mode === "lidar");
  overlay.hidden = mapView.mode === "ab";
  if (mapView.mode === "lidar") { syncLidarMap(); renderLidarOverlay(overlay); drawMap(); return; }
  if (mapView.mode === "ab") { syncAbTest(); renderAbPanel(); drawMap(); return; }
  if (mapView.mode === "trace") { syncTraceMap(); renderTraceOverlay(overlay); drawMap(); return; }
  if (!connected || !pose) { overlay.textContent = "Hub disconnected."; drawMap(); return; }
  if (!mapView.centred) { mapView.cx = pose.x; mapView.cy = pose.y; mapView.centred = true; }
  $("map-label").textContent = `Position: ${pose.position_source}`;
  const imu = status.sources.imu;
  let head;
  if (pose.heading_valid || imu.state === "stale") {
    head = `Heading ${pose.bearing_deg.toFixed(1)}° map = placed ${pose.placed_bearing_deg.toFixed(0)}° ` +
      `${pose.turned_deg >= 0 ? "+" : "−"} ${Math.abs(pose.turned_deg).toFixed(1)}° IMU turn`;
  } else {
    head = `${pose.heading_note}. Arrow shows the placed bearing ${pose.placed_bearing_deg.toFixed(0)}°.`;
  }
  overlay.append(`(${pose.x.toFixed(2)}, ${pose.y.toFixed(2)}) m${pose.default_placement ? " (default, not yet placed)" : ""} · ${head}`);
  overlay.append(el("br"));
  const detail = el("span", "muted small");
  if (imu.state === "ok" || imu.state === "stale") {
    detail.textContent = `${pose.heading_source}. IMU reference age ${Math.round(imu.reference_age_s)} s, sample ` +
      `${Math.round((imu.sample_age_s || 0) * 1000)} ms old, longest gyro gap ${(imu.longest_gap_s * 1000).toFixed(0)} ms (limit 50). ` +
      `Drifts over time. IMU sign and forward axis not yet verified.`;
  } else if (imu.state === "off") {
    detail.textContent = `${imu.error}. The arrow shows the placed bearing only; Zero heading is refused.`;
  } else if (imu.state === "error") {
    detail.textContent = `IMU error: ${imu.error} Click Zero heading with the robot still.`;
    detail.className = "warn small";
  } else {
    detail.textContent = "Call Get_Direction_from_IMU() or click Zero heading while the robot is still.";
  }
  overlay.append(detail);
  if (map.plan?.error) { overlay.append(el("br"), el("span", "warn small", map.plan.error)); }
  drawMap();
}

// Map interactions: drag to pan, wheel to zoom, click to place while in place mode.
{
  const canvas = $("map-canvas");
  canvas.addEventListener("mousedown", (e) => { const v = activeView(); mapView.drag = { x: e.clientX, y: e.clientY, cx: v.cx, cy: v.cy, moved: false }; });
  window.addEventListener("mousemove", (e) => {
    const d = mapView.drag; if (!d) return;
    if (Math.abs(e.clientX - d.x) + Math.abs(e.clientY - d.y) > 3) d.moved = true;
    const v = activeView();
    v.cx = d.cx - (e.clientX - d.x) / v.scale;
    v.cy = d.cy + (e.clientY - d.y) / v.scale;
    drawMap();
  });
  window.addEventListener("mouseup", (e) => {
    const d = mapView.drag; mapView.drag = null;
    if (d && !d.moved && mapView.placing) {
      const r = canvas.getBoundingClientRect();
      const [x, y] = screenToMap(e.clientX - r.left, e.clientY - r.top, r.width, r.height);
      $("place-x").value = x.toFixed(2); $("place-y").value = y.toFixed(2);
    }
  });
  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    const v = activeView();
    v.scale = Math.min(1500, Math.max(8, v.scale * (e.deltaY > 0 ? 0.85 : 1.18)));
    drawMap();
  }, { passive: false });
  const setPlacing = (on) => {
    mapView.placing = on;
    $("map-body").classList.toggle("placing", on);
    $("place-form").hidden = !on;
    if (on && status?.map?.pose) {
      const p = status.map.pose;
      $("place-x").value = p.x.toFixed(2); $("place-y").value = p.y.toFixed(2); $("place-b").value = Math.round(p.placed_bearing_deg);
    }
  };
  $("place-mode").onclick = () => setPlacing(!mapView.placing);
  $("place-cancel").onclick = () => setPlacing(false);
  $("map-center").onclick = () => {
    if (mapView.mode === "ab") { abTest.fit = true; drawMap(); return; }
    if (mapView.mode === "lidar") {
      const last = lidarMap.data && [...lidarMap.data.stops].reverse().find((s) => s.pose);
      if (last) { lidarMap.view.cx = last.pose.x; lidarMap.view.cy = last.pose.y; drawMap(); }
      return;
    }
    const p = status?.map?.pose; if (p) { mapView.cx = p.x; mapView.cy = p.y; drawMap(); }
  };
  $("map-mode-plan").onclick = () => setMapMode("plan");
  $("map-mode-lidar").onclick = () => setMapMode("lidar");
  $("map-mode-ab").onclick = () => setMapMode("ab");
  $("map-mode-trace").onclick = () => setMapMode("trace");
  const abPost = (body) => control("/api/lidar/ab/capture", body).then(() => syncAbTest(true))
    .catch((err) => { $("ab-msg").textContent = String(err.message || err); $("ab-msg").className = "ab-msg small warn"; });
  $("ab-a").onclick = () => abPost({ which: "A" });
  $("ab-b").onclick = () => abPost({ which: "B" });
  $("ab-reset").onclick = () => abPost({ which: "reset" });
  $("ab-tape").onsubmit = (e) => {
    e.preventDefault();
    control("/api/lidar/ab/tape", { cm: parseFloat($("ab-tape-cm").value) }).then(() => syncAbTest(true))
      .catch((err) => { $("ab-msg").textContent = String(err.message || err); });
  };
  $("place-form").onsubmit = async (e) => {
    e.preventDefault();
    const body = { x: parseFloat($("place-x").value), y: parseFloat($("place-y").value), bearing_deg: parseFloat($("place-b").value), source: "Dashboard (browser)" };
    const reply = await fetch("/api/map/place", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const data = await reply.json();
    if (!reply.ok) { alert("Placement failed:\n" + data.error); return; }
    setPlacing(false);
  };
  window.addEventListener("resize", drawMap);
}

// Live preview: binary JPEG frames over /ws/camera. Closed while the tab is hidden.
const video = { ws: null, url: null, times: [], lastFrame: 0, wanted: true };

function openVideo() {
  if (video.ws || document.hidden) return;
  const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws/camera`);
  ws.binaryType = "blob";
  video.ws = ws;
  ws.onmessage = (msg) => {
    const img = $("camera-img");
    const url = URL.createObjectURL(msg.data);
    const old = video.url;
    video.url = url;
    img.onload = () => { if (old) URL.revokeObjectURL(old); };
    img.src = url;
    img.hidden = false;
    const now = performance.now();
    video.lastFrame = now;
    video.times.push(now);
    while (video.times.length && now - video.times[0] > 3000) video.times.shift();
  };
  ws.onclose = () => {
    video.ws = null;
    if (!document.hidden) setTimeout(openVideo, 1000);
  };
  ws.onerror = () => ws.close();
}
document.addEventListener("visibilitychange", () => {
  if (document.hidden) { video.ws?.close(); } else { openVideo(); }
});

function receivedFps() {
  const t = video.times;
  if (t.length < 3 || performance.now() - t[t.length - 1] > 1500) return 0;
  return (t.length - 1) / ((t[t.length - 1] - t[0]) / 1000);
}

function renderCamera() {
  const cam = status?.sources?.camera;
  const overlay = $("camera-overlay");
  const still = cam?.last_still;
  const rx = receivedFps();
  overlay.classList.toggle("capturing", !!cam?.capturing);
  overlay.replaceChildren();
  if (!connected || !cam) {
    overlay.textContent = "Hub disconnected. Showing the last frame received.";
  } else if (cam.capturing) {
    overlay.textContent = "Capturing photo… holding the last preview frame";
  } else if (cam.state === "error") {
    overlay.textContent = "Camera error: " + (cam.error?.error || "unknown") + " Retrying every 5 s.";
  } else if (cam.state === "starting") {
    overlay.textContent = "Starting camera…";
  } else {
    const frozen = video.lastFrame && performance.now() - video.lastFrame > 1500;
    overlay.append(`${frozen ? "FROZEN · " : "Live · "}camera ${cam.fps.toFixed(1)} fps · this tab ${rx.toFixed(1)} fps · ` +
      `${cam.preview_size[0]}×${cam.preview_size[1]}`);
    if (cam.last_pause_s != null) overlay.append(` · last still paused video ${cam.last_pause_s.toFixed(2)} s`);
  }
  if (still?.url) {
    const link = el("a", "", ` · last still ${clock(still.ts)} ↗`);
    link.href = still.url; link.target = "_blank";
    overlay.append(link);
  }
  $("camera-label").textContent = "IMX519 · 1024×768 preview of full 4656×3496 view" + (cam?.rotation ? ` · rotated ${cam.rotation}°` : "");
}

// Live LiDAR: newest sweep as JSON over /ws/lidar, drawn top-down in the sensor's own frame.
// 0° (the sensor's zero mark) points up; angles are drawn clockwise as viewed from above (LD19 convention).
const scan = { ws: null, sweep: null, prev: null, times: [], range: 3 };
const RANGES = [1, 2, 3, 5, 8, 12];

function openScan() {
  if (scan.ws || document.hidden) return;
  const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws/lidar`);
  scan.ws = ws;
  ws.onmessage = (msg) => {
    scan.prev = scan.sweep;
    scan.sweep = JSON.parse(msg.data);
    const now = performance.now();
    scan.times.push(now);
    while (scan.times.length && now - scan.times[0] > 3000) scan.times.shift();
    requestAnimationFrame(drawScan);
  };
  ws.onclose = () => { scan.ws = null; if (!document.hidden) setTimeout(openScan, 1000); };
  ws.onerror = () => ws.close();
}
document.addEventListener("visibilitychange", () => { if (document.hidden) scan.ws?.close(); else openScan(); });

function buildRangeButtons() {
  const box = $("lidar-range");
  box.replaceChildren();
  for (const r of RANGES) {
    const b = el("button", r === scan.range ? "on" : "", `${r} m`);
    b.onclick = () => { scan.range = r; buildRangeButtons(); drawScan(); };
    box.append(b);
  }
}
$("lidar-body").addEventListener("wheel", (e) => {
  e.preventDefault();
  const i = RANGES.indexOf(scan.range) + (e.deltaY > 0 ? 1 : -1);
  scan.range = RANGES[Math.max(0, Math.min(RANGES.length - 1, i))];
  buildRangeButtons(); drawScan();
}, { passive: false });

function drawScan() {
  const canvas = $("lidar-canvas");
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
  }
  const g = canvas.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, w, h);
  const cx = w / 2, cy = h / 2;
  const radius = Math.min(w, h) / 2 - 18;
  const px = radius / scan.range;                       // pixels per metre
  const step = scan.range <= 2 ? 0.5 : scan.range <= 5 ? 1 : 2;
  g.font = "10px system-ui"; g.textAlign = "left"; g.textBaseline = "bottom";
  for (let r = step; r <= scan.range + 1e-9; r += step) {
    g.beginPath(); g.arc(cx, cy, r * px, 0, Math.PI * 2);
    g.strokeStyle = "#243040"; g.lineWidth = 1; g.stroke();
    g.fillStyle = "#6f7f91"; g.fillText(`${r} m`, cx + 3, cy - r * px - 1);
  }
  // Screen angle (clockwise from up) = raw LD19 bearing - offset: robot front up, robot right to the right once the
  // mounting offset is set. Labels are the RAW bearings at the place they are plotted (as in the CSVs).
  const off = lidarFrontOffset() ?? 0, calibrated = lidarFrontOffset() != null;
  g.textAlign = "center"; g.textBaseline = "middle";
  for (let deg = 0; deg < 360; deg += 30) {
    const t = deg * Math.PI / 180;                       // screen, clockwise from up
    const x = Math.sin(t), y = -Math.cos(t);
    const raw = ((deg + off) % 360 + 360) % 360;
    g.beginPath(); g.moveTo(cx, cy); g.lineTo(cx + x * radius, cy + y * radius);
    g.strokeStyle = raw === 0 ? "#3a5f8f" : "#1b2531"; g.stroke();
    g.fillStyle = raw === 0 ? "#8fbaf0" : "#56667a";
    g.fillText(`${Math.round(raw)}°`, cx + x * (radius + 10), cy + y * (radius + 10));
  }
  if (calibrated) {
    const tag = (text, x, y, align) => {
      g.font = "bold 10px system-ui"; g.textAlign = align; g.textBaseline = "middle";
      const wd = g.measureText(text).width, x0 = align === "right" ? x - wd : x - wd / 2;
      g.fillStyle = "rgba(12,17,22,.8)"; g.fillRect(x0 - 3, y - 7, wd + 6, 14);
      g.fillStyle = "#e6edf3"; g.fillText(text, x, y);
    };
    tag("Robot front", cx, cy - radius + 11, "center");
    tag("Robot right", cx + radius - 4, cy + 12, "right");
    g.font = "10px system-ui";
  }
  const plot = (sw, alpha) => {
    if (!sw) return;
    for (let k = 0; k < sw.a.length; k++) {
      const d = sw.d[k] / 1000;
      if (!d || d > scan.range) continue;
      const t = (sw.a[k] - off) * Math.PI / 180;
      const lum = Math.min(1, sw.i[k] / 200);
      g.fillStyle = `hsla(${200 - 160 * lum}, 85%, ${45 + 20 * lum}%, ${alpha})`;
      g.fillRect(cx + Math.sin(t) * d * px - 1.5, cy - Math.cos(t) * d * px - 1.5, 3, 3);
    }
  };
  plot(scan.prev, 0.25);
  plot(scan.sweep, 1);
  g.beginPath(); g.arc(cx, cy, 5, 0, Math.PI * 2); g.fillStyle = "#e0a43a"; g.fill();
  if (calibrated) {                                     // small robot-front tick at the centre
    g.beginPath(); g.moveTo(cx, cy - 13); g.lineTo(cx - 4, cy - 6); g.lineTo(cx + 4, cy - 6); g.closePath(); g.fill();
  }
  const label = $("lidar-frame-label");
  if (label) {
    label.textContent = calibrated ? "Robot frame · front up · raw LD19 °" : "LiDAR frame · 0° = sensor zero mark";
    label.title = calibrated ? `Turned so the robot's front is up (lidar_forward_offset_deg ${off}: LD19 0° mark → ${zeroMarkDir()}). ` +
      "Bearing labels are the LD19's raw angles, as in the CSVs, placed where those points are drawn."
      : "Bearings are the sensor's own angles. They are not robot-forward bearings until the mounting direction is calibrated.";
  }
}
window.addEventListener("resize", () => drawScan());

function renderScanOverlay() {
  const src = status?.sources?.lidar;
  const overlay = $("lidar-overlay");
  overlay.replaceChildren();
  if (!connected || !src) { overlay.textContent = "Hub disconnected. Showing the last sweep received."; return; }
  if (src.state === "error") { overlay.textContent = "LiDAR error: " + (src.error?.error || "unknown") + " Retrying every 2 s."; return; }
  if (src.state === "starting") { overlay.textContent = "Starting LiDAR…"; return; }
  const t = scan.times;
  const rx = t.length > 2 && performance.now() - t[t.length - 1] < 1500 ? (t.length - 1) / ((t[t.length - 1] - t[0]) / 1000) : 0;
  const gap = src.longest_gap_10s;
  overlay.append(`${src.state === "stale" ? "STALE · " : ""}sweep ${src.sweep_hz.toFixed(1)} Hz` +
    (src.speed_deg_s ? ` (sensor reports ${(src.speed_deg_s / 360).toFixed(1)} rev/s)` : "") +
    ` · ${scan.sweep ? scan.sweep.points : 0} points · this tab ${rx.toFixed(1)} sweeps/s · ` +
    `longest packet gap (10 s) ${gap == null ? "—" : Math.round(gap * 1000) + " ms"}`);
  if (src.recording) overlay.append(" · ", el("span", "rec", "● Record_Lidar saving from this stream"));
  if (src.last_scan?.url) {
    const link = el("a", "", ` · last CSV ↗`);
    link.href = src.last_scan.url; link.target = "_blank";
    overlay.append(link);
  }
  if (gap != null && gap > 0.2) overlay.style.borderColor = "var(--amber)"; else overlay.style.borderColor = "";
}
buildRangeButtons();

function cell(row, text, notMeasured, title) {
  const td = el("td", notMeasured ? "nm" : "", text);
  if (title) td.title = title;
  row.append(td);
}

// Raspberry Pi 4 SoC temperature levels. Raspberry Pi documentation ("Frequency management and thermal control"):
// the firmware throttles the ARM cores from 80 °C, and the ARM cores and the GPU from 85 °C. Yellow starts 10 °C earlier.
const PI_TEMP = { warm_c: 70, throttle_c: 80, hard_c: 85 };
const NM = "Not measured";

function piTempEval(pi) {
  if (!pi || pi.temperature_c == null) return { level: "gray", value: null, label: "no SoC temperature reading" };
  const a = Math.max(0, serverNow() - pi.ts), v = pi.temperature_c;
  const ev = { value: v, age_s: Math.round(a * 10) / 10 };
  if (!(a <= STALE_AFTER.pi)) return { ...ev, level: "gray", label: `stale: last reading ${Math.round(a)} s ago`, threshold: `older than ${STALE_AFTER.pi} s` };
  if (v >= PI_TEMP.hard_c) return { ...ev, level: "red", label: `critical: ≥ ${PI_TEMP.hard_c} °C, ARM + GPU throttled`, threshold: `≥ ${PI_TEMP.hard_c} °C` };
  if (v >= PI_TEMP.throttle_c) return { ...ev, level: "red", label: `throttling: ≥ ${PI_TEMP.throttle_c} °C firmware limit`, threshold: `≥ ${PI_TEMP.throttle_c} °C` };
  if (v >= PI_TEMP.warm_c) return { ...ev, level: "yellow", label: `warm: ≥ ${PI_TEMP.warm_c} °C; throttling at ${PI_TEMP.throttle_c} °C`, threshold: `≥ ${PI_TEMP.warm_c} °C` };
  return { ...ev, level: "green", label: `normal: below ${PI_TEMP.warm_c} °C` };
}

function sampleAge(t) {
  if (!t) return "never";
  const a = Math.max(0, serverNow() - t);
  return `${a < 10 ? a.toFixed(1) : Math.round(a)} s`;
}

function renderHealth() {
  const body = $("health-rows");
  body.replaceChildren();
  const pi = status?.health?.pi;
  const tr = el("tr", "pi-row");
  cell(tr, "Raspberry Pi 4", false, "Raspberry Pi 4 Model B: SoC temperature, SoC core voltage and firmware throttle flags");
  levelCell(tr, piTempEval(pi), (v) => `${Number(v).toFixed(1)} °C`);
  levelCell(tr, { level: "gray", value: null, label: "no 5 V supply sensor; undervoltage is a flag in Status" });
  cell(tr, NM, true, "The Pi 4 has no current sensor.");
  cell(tr, NM, true);
  const st = el("td");
  if (pi) {
    const statusText = { ok: "OK", warning: "Warning", alert: "ACTIVE", error: "Error" }[pi.status] || pi.status;
    const strong = el("strong", "", statusText + " ");
    strong.style.color = { ok: "var(--green)", warning: "var(--amber)", alert: "var(--red)" }[pi.status] || "";
    const num = (v, unit) => (v == null ? NM : `${v}${unit}`);
    st.append(strong, pi.detail || "",
      el("span", "pi-core", ` · SoC core voltage ${num(pi.core_voltage_v, " V")} (not the supply)`),
      ` · load ${num(pi.load_1m, "")} · ${num(pi.mem_available_mb, " MB")} free`);
    st.title = `get_throttled=${pi.throttled_raw ?? NM}`;
  } else {
    st.append(el("strong", "", "Waiting "), "for the first Pi reading from the hub");
  }
  tr.append(st);
  cell(tr, pi ? `°C · core V · flags ${sampleAge(pi.ts)}` : "never", !pi, "sample age of the Pi readings (one sample every few seconds)");
  body.append(tr);
  for (const s of status?.health?.servos || []) {
    const row = el("tr");
    cell(row, `${s.physical_name || s.physical_joint || "?"} · ID ${s.id}`, false,
      `${s.device} · model joint ${s.mujoco_joint || "?"} · source ${s.source || "none yet"}`);
    levelCell(row, s.eval?.temperature, (v) => `${Number(v).toFixed(0)} °C`);
    levelCell(row, s.eval?.voltage, (v) => `${Number(v).toFixed(2)} V`);
    cell(row, NM, true, "The HTD-35H bus protocol has no current reading.");
    cell(row, NM, true);
    const td = el("td");
    const label = { ok: "OK", stale: "Stale", no_response: "No response", error: "Bus error", starting: "Starting",
      disabled: "Not configured", busy: "Bus busy" }[s.status] || s.status;
    const strong = el("strong", "", label + " ");
    strong.style.color = { ok: "var(--green)", stale: "var(--amber)", no_response: "var(--red)", error: "var(--red)" }[s.status] || "";
    td.append(strong);
    if (s.raw != null) {
      td.append(`raw ${s.raw} = ${s.measured_deg.toFixed(1)}°`);
      if (s.angle_rad != null) {
        td.append(` → ${(s.angle_rad * 180 / Math.PI).toFixed(1)}° model`);
        if (s.dashboard_correction_rad) td.append(` (calibrated ${(s.calibrated_angle_rad * 180 / Math.PI).toFixed(1)}° − display correction ${(s.dashboard_correction_rad * 180 / Math.PI).toFixed(2)}°)`);
      }
    }
    const flag = el("span", s.calibration === "verified" ? "muted" : "warn", ` · ${s.calibration}${s.animate ? " · drives 3D" : ""}`);
    td.append(flag);
    if (s.detail) td.title = s.detail;
    row.append(td);
    cell(row, `°C ${sampleAge(s.temperature_ts)} · V ${sampleAge(s.voltage_ts)} · pos ${sampleAge(s.ts)}`, !s.health_ts && !s.ts,
      "sample age of each measurement: temperature, supply voltage, position");
    body.append(row);
  }
  renderServoMeta();
  renderPiLegend();
  renderServoAlert();
  renderHealthDot();
}

function renderHealthDot() {   // a dot on the Hardware Health tab: red / amber when something there needs a look
  const dot = $("tab-health-dot");
  const body = $("health-rows");
  const red = (status?.health?.servo_alerts || []).length || body.querySelector("td.lv-red") || status?.health?.pi?.status === "alert";
  const amber = body.querySelector("td.lv-yellow") || ["warning", "error"].includes(status?.health?.pi?.status);
  dot.hidden = !red && !amber;
  dot.classList.toggle("red", !!red);
  dot.title = red ? "Critical reading or active Pi throttling" : amber ? "Warning on Hardware Health" : "";
}

// ------------------------------------------------------------------ servo health: levels, banner, alert sound
const LV_COLOR = { green: "var(--green)", yellow: "var(--amber)", blue: "#6fa8ff", red: "var(--red)", gray: "var(--slate)" };

function levelCell(row, ev, fmt) {
  const td = el("td", `lv lv-${ev?.level || "gray"}`);
  if (!ev || ev.value == null) {
    td.append(el("b", "", NM), el("span", "why", ev?.label || "missing: no reading"));
  } else {
    td.append(el("b", "", fmt(ev.value)), el("span", "why", ev.label));
  }
  td.title = [ev?.label, ev?.threshold && `threshold ${ev.threshold}`, ev?.age_s != null && `sample age ${ev.age_s} s`]
    .filter(Boolean).join(" · ");
  row.append(td);
}

function renderServoMeta() {
  const h = status?.health || {};
  const bus = h.servo_bus;
  const busEl = $("servo-bus");
  if (busEl) {
    let t = bus ? `Servo bus: ${bus.owner || "not read"}` : "";
    if (bus?.handover?.closed_in_s != null) t += ` · last hand-over to the walker: hub port closed in ${bus.handover.closed_in_s} s`;
    busEl.textContent = t;
  }
  const lim = h.servo_limits, legend = $("servo-legend");
  if (!legend || !lim) return;
  const sv = Object.entries(lim.servo || {});
  const base = sv.find(([, l]) => !l.override)?.[1] || {};
  const strict = sv.filter(([, l]) => l.override).map(([id, l]) => `ID ${id}: warn ${l.temp_warn_c} / fault ${l.temp_fault_c} °C`);
  const v = lim.voltage || {};
  const sw = (lv) => { const x = el("span", "sw"); x.style.background = LV_COLOR[lv]; return x; };
  legend.replaceChildren(
    el("strong", "", "Temperature "), sw("green"), `< ${base.temp_warm_c ?? "?"} °C`, sw("yellow"),
    `≥ ${base.temp_warm_c ?? "?"} warm, ≥ ${base.temp_warn_c ?? "?"} controller warning`, sw("red"),
    `≥ ${base.temp_fault_c ?? "?"} controller fault${strict.length ? ` (${strict.join("; ")})` : ""}.  `,
    el("strong", "", "Supply "), sw("red"), `< ${v.crit_low_v ?? "?"} V`, sw("yellow"), `< ${v.approach_low_v ?? "?"}`,
    sw("blue"), `< ${v.rated_v} rated`, sw("green"), `${v.rated_v}–${v.doc_max_v}`, sw("yellow"), `> ${v.doc_max_v}`,
    sw("red"), `> ${v.crit_high_v ?? "?"} V.  `, sw("gray"), `missing or older than ${lim.stale_s} s.  `,
    el("span", "warn", `Missing thresholds: ${(lim.missing || []).join("; ") || "none"}.  `),
    "Sources: deployed controller settings · walker motor_test.py · HTD-35H documentation (hover for files).");
  legend.title = (lim.sources || []).map((x) => x.text + (x.path ? ` — ${x.path}` : "")).join("\n");
}

function renderPiLegend() {   // static: shown even before the servo limits arrive
  const pl = $("pi-legend");
  if (!pl || pl.childElementCount) return;
  const sw = (lv) => { const x = el("span", "sw"); x.style.background = LV_COLOR[lv]; return x; };
  pl.replaceChildren(
    el("strong", "", "Pi 4 SoC temperature "), sw("green"), `< ${PI_TEMP.warm_c} °C`, sw("yellow"), `≥ ${PI_TEMP.warm_c} warm`,
    sw("red"), `≥ ${PI_TEMP.throttle_c} firmware throttles the ARM cores (≥ ${PI_TEMP.hard_c} also the GPU)`, sw("gray"),
    `older than ${STALE_AFTER.pi} s.  `, el("strong", "", "Pi voltages "),
    "the 5 V supply is not measured (undervoltage is a firmware flag in Status); SoC core voltage is the chip's internal rail, not the supply.  ",
    "Source: Raspberry Pi documentation, frequency management and thermal control.");
}

const servoSound = { on: false, ctx: null, lastBeep: 0,
  acked: new Set(JSON.parse(sessionStorage.getItem("bluebot-servo-acked") || "[]")) };
window.__servoBeeps = 0;

function beep() {
  window.__servoBeeps += 1;
  const ctx = servoSound.ctx;
  if (!ctx) return;
  const t0 = ctx.currentTime;
  for (let i = 0; i < 3; i++) {
    const o = ctx.createOscillator(), g = ctx.createGain();
    o.type = "square"; o.frequency.value = 880;
    g.gain.setValueAtTime(0.0001, t0 + i * 0.25);
    g.gain.exponentialRampToValueAtTime(0.25, t0 + i * 0.25 + 0.02);
    g.gain.exponentialRampToValueAtTime(0.0001, t0 + i * 0.25 + 0.18);
    o.connect(g).connect(ctx.destination);
    o.start(t0 + i * 0.25); o.stop(t0 + i * 0.25 + 0.2);
  }
}

function enableSound() {
  try {
    servoSound.ctx = servoSound.ctx || new (window.AudioContext || window.webkitAudioContext)();
    servoSound.ctx.resume();
    servoSound.on = true;
    beep();                               // one confirmation beep, so the operator hears it works
  } catch (e) {
    servoSound.on = false;
  }
  renderServoAlert();
}

function ackServoAlerts() {
  for (const a of status?.health?.servo_alerts || []) servoSound.acked.add(a.key);
  sessionStorage.setItem("bluebot-servo-acked", JSON.stringify([...servoSound.acked].slice(-50)));
  renderServoAlert();
}

function renderServoAlert() {
  const box = $("servo-alert"), btn = $("sound-btn");
  if (btn) {
    btn.textContent = servoSound.on ? "Alert sound on" : "Enable alert sound";
    btn.classList.toggle("active", servoSound.on);
  }
  if (!box) return;
  const alerts = status?.health?.servo_alerts || [];
  box.hidden = alerts.length === 0;
  if (alerts.length) {
    const list = el("ul");
    for (const a of alerts) {
      const li = el("li");
      li.append(el("strong", "", `SERVO CRITICAL: ${a.joint} (ID ${a.id}) ${a.measure} ${a.value} ${a.unit}`),
        ` — crossed ${a.threshold} · since ${new Date(a.since * 1000).toLocaleTimeString()}`);
      if (a.lost) li.append(" ", el("span", "lost", `TELEMETRY LOST: last reading ${a.age_s ?? "?"} s ago; stays red until a fresh reading confirms recovery`));
      list.append(li);
    }
    const unacked = alerts.filter((a) => !servoSound.acked.has(a.key));
    const ack = el("button", "btn small", unacked.length ? "Acknowledge sound" : "Sound acknowledged");
    ack.disabled = !unacked.length;
    ack.onclick = ackServoAlerts;
    box.replaceChildren(list, ack);
    if (unacked.length && servoSound.on && Date.now() - servoSound.lastBeep > 5000) {
      servoSound.lastBeep = Date.now();
      beep();
    }
  }
  fitLayout();
}

function fitLayout() {
  const layout = document.querySelector(".layout");
  if (!layout) return;
  const top = [...document.querySelectorAll(".top, .tabs, #servo-alert, #banner")]
    .filter((x) => !x.hidden).reduce((sum, x) => sum + x.offsetHeight, 0);
  layout.style.height = `calc(100vh - ${top}px)`;
}

function renderAll() {
  renderChips();
  renderMap();
  renderCamera();
  renderHealth();
  $("stage").textContent = status ? `stage ${status.stage}` : "stage —";
  const replay = connected && status?.replay;
  $("banner").hidden = connected && !replay;
  $("banner").classList.toggle("replay", !!replay);
  if (!connected) $("banner").textContent = "Disconnected from the hub on the Pi. Reconnecting… Sensor acquisition on the Pi is unaffected.";
  else if (replay) $("banner").textContent = "REPLAY: camera, LiDAR and audio come from recorded fixtures, the walker is a labelled mock and the model may be a mock. Nothing moves.";
  renderAgent();
  renderTabTask();
  fitLayout();
}

// ------------------------------------------------------------------ view tabs: Robot Dashboard | Hardware Health
// Switching only changes what is visible. The hub WebSocket, operator ping, camera / LiDAR / servo feeds, the task
// and the timeline are untouched: the robot panels and the timeline stay laid out (hidden, inert) under Hardware Health,
// so nothing is resized, re-created or scrolled, and no alert logic (or beep) runs on a switch. Same URL; no history entry.
const viewTabs = { current: "robot" };
function setView(name) {
  if (name === viewTabs.current) return;
  viewTabs.current = name;
  const health = name === "health";
  document.querySelector(".layout").classList.toggle("show-health", health);
  $("health-view").hidden = !health;
  $("views").inert = health;
  $("sidebar").inert = health;
  for (const [id, v] of [["tab-robot", "robot"], ["tab-health", "health"]]) {
    $(id).classList.toggle("on", v === name);
    $(id).setAttribute("aria-selected", String(v === name));
    $(id).tabIndex = v === name ? 0 : -1;
  }
  renderTabTask();
}
function renderTabTask() {   // Stop Task stays one click away while the timeline is hidden
  const t = status?.agent?.task;
  const active = !!t && !TERMINAL.includes(t.state);
  $("tab-task").hidden = !(active && viewTabs.current === "health");
  if (active) $("tab-task-state").textContent = ASTATE[t.state] || t.state;
  $("tab-task-stop").disabled = $("task-stop").disabled;
}
$("tab-robot").onclick = () => setView("robot");
$("tab-health").onclick = () => setView("health");
$("tabs").addEventListener("keydown", (e) => {
  if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
  const next = viewTabs.current === "robot" ? "health" : "robot";
  setView(next);
  $(`tab-${next}`).focus();
});
$("tab-task-stop").onclick = () => $("task-stop").click();
$("tab-health").tabIndex = -1;

// ------------------------------------------------------------------ timeline
const nodes = new Map();   // action_id -> node
let lastTopRun = undefined;
const list = $("timeline");

function nearBottom() { return list.scrollHeight - list.scrollTop - list.clientHeight < 60; }
// Follow the newest event, but keep the latest Model_Decision() readable while it is the newest result: when only its
// Proposal() echo follows it and the list is too short for both, its top (not the echo's end) stays in view.
let autoTop = null;                // scrollTop last set by followLatest (still "following" when the user has not scrolled)
function following() { return nearBottom() || (autoTop != null && Math.abs(list.scrollTop - autoTop) < 4); }
function followLatest() {
  list.scrollTop = list.scrollHeight;
  autoTop = list.scrollTop;
  const items = [...list.querySelectorAll(".item")];
  const proc = (i) => i.querySelector(":scope > .row .proc, .proc")?.textContent;
  let k = items.length - 1;
  while (k >= 0 && proc(items[k]) !== "Model_Decision()") k--;
  if (k < 0 || items.slice(k + 1).some((i) => proc(i) !== "Proposal()")) return;
  const top = items[k].getBoundingClientRect().top - list.getBoundingClientRect().top;
  if (top < 0) list.scrollTop += top - 6;
  autoTop = list.scrollTop;
}

function ingest(ev) {
  let node = nodes.get(ev.action_id);
  const stick = following();
  if (!node) {
    node = {
      id: ev.action_id, procedure: ev.procedure, source: ev.source, run: ev.run_id, parent: ev.parent_id,
      demo: !!ev.demo, replay: !!ev.replay, start: ev.status === "started" ? ev.ts : ev.ts - (ev.duration_s || 0),
      status: "running", children: [],
    };
    nodes.set(node.id, node);
    build(node);
  }
  if (ev.reason) node.reason = ev.reason;
  if (ev.status !== "started") {
    node.status = ev.status;
    node.summary = ev.summary;
    node.error = ev.error;
    node.duration = ev.duration_s;
    node.artifacts = ev.artifacts || [];
    node.end = ev.ts;
  }
  update(node);
  $("timeline").querySelector(".tl-empty")?.remove();
  if (stick) followLatest();
  else $("jump").hidden = false;
}

function build(node) {
  node.el = el("div", "item" + (node.demo ? " demo" : "") + (node.replay ? " replay" : ""));
  const row = el("div", "row1");
  if (node.parent) row.append(el("span", "child-mark", "↳"));
  if (node.demo) row.append(el("span", "tag-demo", "DEMO"));
  if (node.replay) row.append(el("span", "tag-replay", "REPLAY"));
  node.procEl = el("span", "proc", node.procedure + "()");
  node.pillEl = el("span", "pill");
  row.append(node.procEl, node.pillEl);
  node.metaEl = el("div", "meta");
  node.reasonEl = el("div", "reason");
  node.summaryEl = el("div", "summary");
  node.errorEl = el("div", "error");
  node.artEl = el("div", "artifacts");
  node.childEl = el("div", "children");
  node.el.append(row, node.metaEl, node.reasonEl, node.summaryEl, node.errorEl, node.artEl, node.childEl);
  const parent = node.parent && nodes.get(node.parent);
  if (parent) {
    parent.children.push(node);
    parent.childEl.append(node.el);
    return;
  }
  const runKey = node.run || null;
  if (runKey && runKey !== lastTopRun) {
    const head = el("div", "run-head", (node.demo ? "Demo run " : "Run ") + runKey);
    list.append(head);
  } else if (!runKey && lastTopRun) {
    list.append(el("div", "run-head", "Outside a run"));
  }
  lastTopRun = runKey;
  list.append(node.el);
}

function update(node) {
  node.el.classList.remove("running", "succeeded", "failed", "info");
  node.el.classList.add(node.status);
  node.pillEl.className = "pill " + node.status;
  node.pillEl.textContent = { running: "running…", succeeded: "succeeded", failed: "failed", info: "info" }[node.status];
  const length = node.status === "running" ? serverNow() - node.start : node.duration;
  node.metaEl.textContent = `${clock(node.start)} · ${node.status === "running" ? "running " : ""}${dur(length)} · ${node.source}`;
  node.reasonEl.textContent = node.reason || "";
  node.reasonEl.hidden = !node.reason;
  node.summaryEl.textContent = node.summary || "";
  node.summaryEl.hidden = !node.summary;
  node.errorEl.textContent = node.error || "";
  node.errorEl.hidden = !node.error;
  node.childEl.hidden = node.children.length === 0;
  if (node.artifacts && !node.artRendered) {
    node.artRendered = true;
    for (const art of node.artifacts) node.artEl.append(artifact(art, node.demo));
  }
  node.artEl.hidden = !node.artEl.childElementCount;
}

function artifact(art, demo) {
  const wrap = el("span");
  const name = art.path.split("/").pop();
  if (demo || !art.url) {
    wrap.append(el("span", "muted small", `${art.label || art.kind}: ${demo ? "simulated, no file" : name}`));
    return wrap;
  }
  if (art.kind === "image") {
    const link = el("a");
    link.href = art.url;
    link.target = "_blank";
    link.title = `Open ${art.label || "image"} ${name}`;
    const img = el("img");
    img.loading = "lazy";
    img.src = "/thumb/" + art.url.slice("/files/".length) + "?w=240";
    img.alt = art.label || "image";
    link.append(img);
    const text = el("a", "", `${art.label || "image"} ↗`);
    text.href = art.url; text.target = "_blank";
    wrap.style.display = "inline-flex"; wrap.style.flexDirection = "column"; wrap.style.gap = "2px";
    wrap.append(link, text);
  } else if (art.kind === "audio") {
    const audio = el("audio");
    audio.controls = true; audio.preload = "none"; audio.src = art.url;
    const text = el("a", "", "WAV ↗"); text.href = art.url; text.target = "_blank";
    wrap.style.display = "inline-flex"; wrap.style.gap = "6px"; wrap.style.alignItems = "center";
    wrap.append(audio, text);
  } else {
    const text = el("a", "", `${art.label || art.kind}: ${name} ↗`);
    text.href = art.url; text.target = "_blank";
    wrap.append(text);
  }
  return wrap;
}

list.addEventListener("scroll", () => { if (following()) $("jump").hidden = true; });
$("jump").onclick = () => { followLatest(); $("jump").hidden = true; };
{ // the list changes height (window size, sidebar drag, task block growing): keep following if we were
  let wasFollowing = true;
  list.addEventListener("scroll", () => { wasFollowing = following(); });
  new ResizeObserver(() => { if (wasFollowing) followLatest(); }).observe(list);
}

// The timeline follows ONE agent task: the Pi's task ID (run_id) and its child events. Everything else is still
// written to captures/events/events.jsonl by the Pi; it is only not shown here. A fresh visit with no active task
// shows nothing; a new task (from any tab) replaces the shown one; a finished task stays until the next start;
// a refresh restores the task this tab was following (or the active one) from the Pi's event log.
const TL_KEY = "bluebot-timeline-task";
const tl = { task: null, hidden: 0, loading: null, buffer: [] };

function clearTimeline() {
  nodes.clear();            // demo events are discarded too
  list.replaceChildren();
  $("clear-demo").hidden = true;
  lastTopRun = undefined;
}

function renderTlNote() {
  $("tl-note").textContent = (tl.task ? `Showing task ${tl.task} only (its recording, steps and outcome).` :
    "No task shown. Press Start Task or Start Observation Test to follow it here.") +
    ` Other calls are still logged on the Pi (events.jsonl) but hidden here${tl.hidden ? ` (${tl.hidden} since this page opened)` : ""}.` +
    " Demo events exist only in this tab; replay events carry a REPLAY tag.";
}

function belongs(ev) {
  if (ev.demo) return true;                                     // pressed in this tab, browser-only
  if (!tl.task) return false;
  if (ev.run_id === tl.task || ev.action_id === tl.task) return true;
  const parent = ev.parent_id && nodes.get(ev.parent_id);
  return !!parent && !parent.demo;
}

function showEmpty() {
  if (!list.childElementCount) list.append(el("div", "tl-empty", tl.task ? `Loading task ${tl.task}…` :
    "No task yet. Start Task or Start Observation Test, and its events appear here."));
}

async function followTask(taskId) {
  const isNew = !!taskId && taskId !== sessionStorage.getItem(TL_KEY);
  if (taskId) sessionStorage.setItem(TL_KEY, taskId); else sessionStorage.removeItem(TL_KEY);
  if (isNew && mapView.mode !== "lidar") setMapMode("lidar");     // a fresh map per task; Floor plan is one click away
  tl.task = taskId || null;
  clearTimeline();
  renderTlNote();
  showEmpty();
  if (!tl.task) return;
  const token = tl.loading = {};
  tl.buffer = [];
  let past = [];
  try {
    const reply = await fetch(`/api/robot/task/${encodeURIComponent(tl.task)}/events`);
    if (reply.ok) past = await reply.json();
  } catch { /* the live events still arrive */ }
  if (tl.loading !== token) return;                             // another task was chosen meanwhile
  tl.loading = null;
  const seen = new Set();
  const all = [...past, ...tl.buffer].filter((ev) => {
    const key = ev.event_id || `${ev.action_id}|${ev.status}|${ev.ts}`;
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  }).sort((a, b) => a.ts - b.ts);
  tl.buffer = [];
  list.querySelector(".tl-empty")?.remove();
  for (const ev of all) ingest(ev);
  if (!all.length) list.append(el("div", "tl-empty", `Task ${tl.task}: no events found in the Pi's log.`));
  followLatest();
}

function offerEvent(ev) {
  if (!ev.demo && ev.procedure === "Agent_Task" && ev.status === "started" && !ev.parent_id && ev.run_id
      && ev.run_id !== tl.task) {
    followTask(ev.run_id);                                       // a new task started (any tab): show only it
  }
  if (!belongs(ev)) { tl.hidden += 1; renderTlNote(); return; }
  if (tl.loading && !ev.demo) { tl.buffer.push(ev); return; }    // merged in time order when the log read returns
  ingest(ev);
}

function timelineOnHello(data) {
  const cur = data.agent?.task;
  const pick = cur && !TERMINAL.includes(cur.state) ? cur.task_id : sessionStorage.getItem(TL_KEY);
  tl.hidden = (data.events || []).filter((ev) => !pick || (ev.run_id !== pick && ev.action_id !== pick)).length;
  followTask(pick || null);
}

function timelineOnStatus(data) {
  const cur = data.agent?.task;
  if (cur && !TERMINAL.includes(cur.state) && cur.task_id !== tl.task && !tl.loading) followTask(cur.task_id);
}

// ------------------------------------------------------------------ demo (browser only)
let demoRunning = false;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const rid = (p) => `${p}-${Math.random().toString(16).slice(2, 10)}`;

async function demoStep(procedure, { run, parent = null, reason = null, summary = null, error = null,
  artifacts = [], ms = 650, source = "Demo: simulated agent" } = {}) {
  const id = rid("demo");
  const start = serverNow();
  const base = { action_id: id, parent_id: parent, run_id: run, procedure, source, reason, demo: true };
  ingest({ ...base, ts: start, status: "started" });
  await sleep(ms);
  ingest({ ...base, ts: serverNow(), status: error ? "failed" : "succeeded", summary, error,
    duration_s: serverNow() - start, artifacts });
  return id;
}

async function demoNested(procedure, run, reason, children) {
  const id = rid("demo");
  const start = serverNow();
  const base = { action_id: id, parent_id: null, run_id: run, procedure, source: "Demo: simulated agent", reason, demo: true };
  ingest({ ...base, ts: start, status: "started" });
  let failed = false;
  for (const [name, opts] of children) {
    await demoStep(name, { run, parent: id, ...opts });
    failed ||= !!opts.error;
  }
  ingest({ ...base, ts: serverNow(), status: failed ? "failed" : "succeeded", duration_s: serverNow() - start,
    summary: failed ? "One child failed; agent is told and decides next" : "All child procedures finished",
    error: failed ? "1 of " + children.length + " child procedures failed" : null });
}

async function runDemo() {
  if (demoRunning) return;
  demoRunning = true;
  $("demo").disabled = true;
  const run = rid("demo-run");
  const obs = "task_recording, prompt, imu_tracking, servo_tracking, lidar_recording, imu_direction, camera_image";
  const loop = async (n, reason, children, goal) => {
    await demoStep("Send_Information_To_Agent", { run, summary: `Observation set ${n}: ${obs}` });
    await demoNested("Execute_Action_From_Agent", run, reason, children);
    await demoStep("Action_Complete", { run, ms: 250 });
    if (goal) {
      await demoStep("Goal_Reached", { run, summary: "Run ended", ms: 250 });
    } else {
      await demoStep("Goal_Not_Reached", { run, summary: "Doorway not yet reached", ms: 250 });
      await demoStep("Loop_To_Agent", { run, summary: "Repeat with updated observations", ms: 250 });
    }
  };
  try {
    await demoStep("Start_Operating", { run, source: "Demo: operator", summary: "Placeholder. Servos stay unpowered." });
    await demoStep("Record_Task", { run, ms: 1200, summary: "5 s, “walk to the doorway”",
      artifacts: [{ kind: "audio", path: "simulated.wav", label: "WAV" }] });
    await loop(1, "Something is close ahead; look before moving", [
      ["Take_Image", { summary: "4656×3496 JPEG", artifacts: [{ kind: "image", path: "simulated.jpg", label: "original" }] }],
      ["Record_Lidar", { ms: 900, error: "Simulated failure: No valid LD19 packets at 230400 baud." }],
    ]);
    await loop(2, "Wall within 0.4 m ahead; open space to the right", [
      ["Turn_Right", { ms: 1100, summary: "Placeholder walking-policy call, about 90° right" }],
    ]);
    await loop(3, "Doorway straight ahead, 1.2 m", [
      ["Walk_Forward", { ms: 1300, summary: "Placeholder walking-policy call, 4 steps" }],
    ], true);
  } finally {
    demoRunning = false;
    $("demo").disabled = false;
    $("clear-demo").hidden = false;
  }
}

$("demo").onclick = runDemo;
$("clear-demo").onclick = () => {
  for (const [id, node] of nodes) if (node.demo) { node.el.remove(); nodes.delete(id); }
  for (const head of [...list.querySelectorAll(".run-head")]) {
    if (head.textContent.startsWith("Demo run")) head.remove();
  }
  lastTopRun = undefined;
  $("clear-demo").hidden = true;
};

// ------------------------------------------------------------------ controls
$("zero").onclick = async () => {
  if (!confirm("Zero the heading now?\n\nThe robot must be still. Its current front becomes 0°. " +
    "This replaces any existing reference.")) return;
  $("zero").disabled = true;
  try {
    const reply = await fetch("/api/heading/zero", { method: "POST" });
    const data = await reply.json();
    if (!reply.ok) alert("Zero heading failed:\n" + data.error);
  } catch (err) {
    alert("Zero heading failed: " + err);
  } finally {
    $("zero").disabled = false;
  }
};

$("history-btn").onclick = async () => {
  const body = $("history-body");
  body.textContent = "Loading…";
  $("history").showModal();
  try {
    const rows = await (await fetch("/api/health/history?minutes=720")).json();
    const table = el("table");
    const head = el("tr");
    for (const h of ["Time", "Temp", "Core V", "get_throttled", "Status", "Load", "Free MB"]) head.append(el("th", "", h));
    table.append(head);
    for (const r of rows.reverse()) {
      const tr = el("tr");
      tr.append(el("td", "", new Date(r.ts * 1000).toLocaleString()), el("td", "", r.temperature_c + " °C"),
        el("td", "", r.core_voltage_v + " V"), el("td", "", r.throttled_raw), el("td", "", r.detail),
        el("td", "", r.load_1m), el("td", "", r.mem_available_mb));
      table.append(tr);
    }
    body.replaceChildren(rows.length ? table : el("p", "muted", "No history yet."));
  } catch (err) {
    body.textContent = "Could not load history: " + err;
  }
};
$("history-close").onclick = () => $("history").close();

// ------------------------------------------------------------------ spoken-task agent (the loop runs on the Pi)
// This tab's identity survives a refresh (sessionStorage), so a reload keeps the operator role.
const CLIENT_ID = sessionStorage.getItem("bluebot-client") || (() => {
  const id = "c" + Math.random().toString(16).slice(2, 10);
  sessionStorage.setItem("bluebot-client", id);
  return id;
})();
const TERMINAL = ["completed", "stopped", "failed", "needs_help"];
const ASTATE = {
  starting: "starting", recording: "● Recording", transcribing: "Transcribing…", needs_recording: "Needs another recording",
  preparing: "Preparing standing hold", observing: "Observing", deciding: "Waiting for the model", received: "Command submitted",
  accepted: "Accepted by walker", acting: "Acting", braking: "Braking", standing: "Standing (confirmed)", stopping: "Stopping…",
  completed: "Completed", stopped: "Stopped", failed: "Failed", needs_help: "Needs help",
  awaiting_observe: "Proposed — waiting for Observe",
};
const agentUi = { pending: false, startRequest: null };

async function control(path, body = {}) {
  const reply = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json", "X-Bluebot-Client": CLIENT_ID },
    body: JSON.stringify({ client_id: CLIENT_ID, ...body }) });
  let data = {};
  try { data = await reply.json(); } catch { /* empty */ }
  if (!reply.ok) throw new Error(data.error || `HTTP ${reply.status}`);
  return data;
}

function renderAgent() {
  const ag = status?.agent, task = ag?.task, caps = ag?.capabilities;
  const active = !!task && !TERMINAL.includes(task.state);
  const state = $("agent-state");
  state.textContent = task ? `${ASTATE[task.state] || task.state}` : "no task";
  state.title = task ? `${task.task_id} · ${ASTATE[task.state] || task.state}` : "";
  state.className = "astate " + (!task ? "idle" : task.state === "recording" ? "recording" : TERMINAL.includes(task.state) ? task.state : "active");
  $("agent-replay").hidden = !(ag?.replay || caps?.walker?.mock || caps?.model?.mock);
  $("task-start").disabled = $("task-propose").disabled = !connected || !ag || active || agentUi.pending;
  $("task-start").hidden = $("task-propose").hidden = active;          // keeps the controls on one row during a task
  $("agent-status").classList.toggle("one-line", task?.mode === "propose" && active);   // the panel below has the details
  $("task-stop").textContent = task?.mode === "propose" && active ? "End test" : "Stop Task";
  $("task-finish").hidden = task?.state !== "recording";
  $("task-again").hidden = task?.state !== "needs_recording";
  $("task-stop").disabled = !connected || !active;
  $("task-report").disabled = !connected || !reportTaskId();
  const goal = $("agent-goal");
  goal.hidden = !task;
  if (task) goal.title = task.goal?.text || "";
  if (task) goal.textContent = task.goal ? `Goal (exact transcript${/FIXTURE/.test(task.goal.transcript_source) ? ", FIXTURE" : ", Vosk"}): “${task.goal.text}”` :
    task.state === "recording" ? `Recording on the Pi microphone… ${Math.max(0, Math.round((task.recording_started_at || serverNow()) + 10 - serverNow()))} s left (or Finish Recording)` :
    "Goal not yet bound";
  const detail = $("agent-detail");
  detail.replaceChildren();
  const statusLine = $("agent-status");
  statusLine.replaceChildren();
  if (!ag) { detail.append(el("span", "muted", connected ? "Agent not available on this hub." : "")); }
  if (task) {
    if (TERMINAL.includes(task.state) && task.outcome) {
      const o = task.outcome;
      statusLine.append(el("span", o.kind === "completed" ? "" : o.kind === "failed" ? "bad" : "warn",
        `${o.kind.replace("_", " ").toUpperCase()}: ${o.message}` + (o.safety ? " · SAFETY STOP — not retried" : "")));
      statusLine.title = o.message;
    } else if (task.state_detail) {
      statusLine.textContent = task.state_detail;
      statusLine.title = task.state_detail;
    }
    const last = task.steps?.[task.steps.length - 1];
    if (task.mode !== "propose" && last?.decision) {
      const d = last.decision;
      detail.append(el("div", "muted", `Step ${last.n}: ${d.action}${d.seconds ? `(${d.seconds} s)` : "()"} — ${d.reason}`));
    }
    if (last?.command_line) detail.append(el("div", "muted", `Pi command: ${last.command_line} · ${last.state}`));
    const odoStep = [...(task.steps || [])].reverse().find((s) => s.odometry);
    const base = task.odometry?.baseline;
    if (odoStep) {
      const o = odoStep.odometry, ok = o.segment.status === "estimated";
      detail.append(el("div", ok ? "" : "warn", `Step ${odoStep.n}: ${o.text}`));
      const t = o.totals;
      detail.append(el("div", "muted", (o.pose ? `S${o.segment.segment.split("→")[1].slice(1)} map pose (${o.pose.x.toFixed(2)}, ${o.pose.y.toFixed(2)}) m, ${o.pose.yaw_deg.toFixed(1)}°`
        : `this stop UNLOCALIZED: ${o.pose_why}`) + ` · path so far ${t.path_total_m != null ? t.path_total_m.toFixed(2) + " m" : "unknown"}`));
    } else if (base) {
      detail.append(el("div", base.captured ? "muted" : "warn", base.captured
        ? `LiDAR baseline captured: S0 = sweep #${base.sweep.seq} (task map origin)` : `LiDAR baseline not captured: ${base.why}`));
    }
    const mine = task.operator === CLIENT_ID;
    detail.append(el("div", task.operator_connected === false && active ? "warn" : "muted",
      (mine ? "This tab is the operator" : `Operator: another tab (${String(task.operator).slice(0, 6)})`) +
      (active ? (task.operator_connected === false ? " · NOT CONNECTED" : " · connected") + " · any tab can Stop" : "")));
  }
  renderPropose(task, active);
  const capsBox = $("agent-caps");
  capsBox.replaceChildren();
  if (caps) {
    const pm = caps.propose_model;
    const models = pm && pm.label !== caps.model.label
      ? `Model: Start Task ${caps.model.label} · Observation Test ${pm.label}` : `Model: ${caps.model.label}`;
    capsBox.append(el("div", caps.model.ok ? "muted" : "warn", models + (caps.model.ok ? "" : ` — ${caps.model.why}`)));
    const w = caps.walker;
    capsBox.append(el("div", w.available ? "muted" : "warn", w.available
      ? `Walker: ${w.walker}${w.mock ? " (MOCK)" : w.fake ? " (simulated hardware)" : ""} · ${w.phase} · ${w.session_remaining_s ?? "?"} s of session left`
      : `Walker dispatch unavailable: ${w.why}`));
  }
}

const fmtS = (v) => (v == null ? "—" : `${Number(v).toFixed(2)} s`);
const fmtM = (v) => (v == null ? "no return" : `${Number(v).toFixed(2)} m`);

function renderPropose(task, active) {
  const box = $("agent-propose");
  box.hidden = task?.mode !== "propose";
  if (box.hidden) return;
  const step = [...(task.steps || [])].reverse().find((s) => s.panel) || null;
  const last = task.steps?.[task.steps.length - 1];
  const waiting = task.state === "awaiting_observe";
  $("pp-moved").disabled = $("pp-still").disabled = !connected || !waiting || agentUi.observing;
  const failed = !last?.decision && last?.model_error;
  $("pp-retry").hidden = !(failed && active);
  $("pp-retry").disabled = !connected || !waiting || agentUi.observing;
  const prop = $("pp-proposal");
  prop.replaceChildren();
  if (failed) {
    const me = last.model_error;
    const why = { timeout: "timed out", model_unavailable: me.http_status ? `HTTP ${me.http_status} (model unavailable)` : "model unavailable",
      rate_limited: "rate limited (HTTP 429)", network: "network error", bad_reply: "unreadable reply" }[me.kind] || me.kind;
    prop.append(el("div", "pp-noprop", `No proposal received — Step ${last.n}: Gemini ${why}`),
      el("div", "muted", `${me.message}${me.latency_s != null ? ` · after ${me.latency_s} s` : ""}`));
    if (waiting) prop.append(el("div", "", "Retry Gemini: one fresh observation and one request with the same goal. Nothing moves."));
  } else if (last?.decision) {
    const d = last.decision;
    prop.append(el("span", "pp-tag", "Proposed — not executed"),
      el("strong", "", `Step ${last.n}: ${d.action}${d.action === "walk_forward" ? `(${d.seconds} s)` : "()"}`),
      el("div", "", d.reason),
      ...(d.evidence ? [el("div", "muted", `evidence: ${d.evidence}`)] : []),
      el("div", "muted", `${task.model} · ${d.latency_s} s`));
  } else if (last?.problem) {
    prop.append(el("div", "bad", `Step ${last.n}: no proposal — ${last.problem}`));
  } else if (last) {
    prop.append(el("div", "muted", `Step ${last.n}: ${ASTATE[task.state] || task.state}…`));
  }
  const p = step?.panel;
  const img = $("pp-img");
  $("pp-thumb").hidden = !p?.image_url;
  if (p?.image_url && img.dataset.src !== p.image_url) {
    img.dataset.src = p.image_url;
    img.src = p.image_url;
    $("pp-thumb").dataset.full = p.full_image_url || p.image_url;
    $("pp-thumb").dataset.step = step.n;
  }
  $("pp-img-note").textContent = p ? `Thumbnail: the exact ${p.image_px?.join("×") || ""} JPEG sent to the model (step ${step.n}); ` +
    `click it to enlarge. Source: ${p.image_source || "?"}` : "";
  const sensors = $("pp-sensors");
  sensors.replaceChildren();
  if (p) {
    const at = p.lidar_sweep_at ? new Date(p.lidar_sweep_at * 1000).toLocaleTimeString([], { hour12: false }) + "." +
      String(Math.round((p.lidar_sweep_at % 1) * 1000)).padStart(3, "0") : "—";
    sensors.append(
      el("div", "", `Ages at observation: camera ${fmtS(p.camera_age_s)} · LiDAR ${fmtS(p.lidar_age_s)} (sweep #${p.lidar_sweep_seq ?? "—"}, completed ${at})`),
      el("div", "warn", `Heading: ${p.heading}`),
      el("div", "warn", `Walker state: ${p.walker}`));
  }
  const dist = $("pp-dist");
  dist.replaceChildren();
  if (p?.distances) {
    const d = p.distances;
    dist.append(el("div", "", `Measured: ${d.measured.what}` + (d.measured.measured_from ? `, from ${d.measured.measured_from}.` : "")));
    if (d.measured.frame) dist.append(el("div", "muted", d.measured.frame));
    if (p.lidar_sectors?.length) {
      const grid = el("div", "pp-sectors");
      for (const s of p.lidar_sectors) grid.append(el("span", "", `${s.label}: ${fmtM(s.nearest_m)}`));
      dist.append(grid);
    }
    if (p.lidar_csv_url) {
      const a = el("a", "", "full timestamped sweep (CSV)");
      a.href = p.lidar_csv_url; a.target = "_blank";
      dist.append(a);
    }
    dist.append(
      ...distanceTraveledLines(d.distance_traveled),
      el("div", "warn", `Distance remaining to the door: UNVERIFIED — ${d.distance_remaining_to_target.why}`),
      el("div", "muted", `Camera: ${d.camera}`));
  }
  const moves = task.manual_repositions?.length || 0;
  dist.append(el("div", "muted", `Manual repositions logged: ${moves} (by hand; not measured) · walker-confirmed movement: none`));
}

function distanceTraveledLines(t) {
  if (!t) return [];
  const seg = t.previous_segment;
  const out = [];
  if (seg.status === "none") out.push(el("div", "", "Distance traveled: 0 m so far (this is the baseline stop S0)."));
  else if (seg.status === "estimated") {
    out.push(el("div", "", `Distance traveled — ${seg.label}: estimated ${seg.displacement_m.toFixed(2)} m between stops, ` +
      `yaw ${seg.yaw_deg_ccw >= 0 ? "+" : ""}${seg.yaw_deg_ccw.toFixed(1)}° (sweeps #${seg.from_sweep.seq} → #${seg.to_sweep.seq}, overlap ${seg.overlap_fraction})`));
  } else out.push(el("div", "warn", `Distance traveled — ${seg.label}: UNKNOWN — ${seg.reason}`));
  out.push(el("div", "muted", `Path so far: ${t.path_total_m != null ? t.path_total_m.toFixed(2) + " m" : "unknown — " + t.path_total_why}` +
    ` · net from S0: ${t.net_from_baseline_m != null ? t.net_from_baseline_m.toFixed(2) + " m" : t.net_from_baseline_status}`));
  return out;
}

async function observeAgain(moved) {
  if (agentUi.observing) return;
  agentUi.observing = true;
  renderAgent();
  try {
    await control("/api/robot/task/observe", { task_id: status?.agent?.task?.task_id, moved, note: $("pp-note").value });
    $("pp-note").value = "";
  } catch (err) {
    alert("Observe failed:\n" + err.message);
  } finally {
    agentUi.observing = false;
    renderAgent();
  }
}
async function retryModel() {
  if (agentUi.observing) return;                     // one click = one request (the Pi also accepts it only once)
  agentUi.observing = true;
  renderAgent();
  try {
    await control("/api/robot/task/retry_model", { task_id: status?.agent?.task?.task_id });
  } catch (err) {
    alert("Retry Gemini failed:\n" + err.message);
  } finally {
    agentUi.observing = false;
    renderAgent();
  }
}
$("pp-retry").onclick = retryModel;
$("pp-thumb").onclick = () => {
  const t = $("pp-thumb");
  $("pp-dialog-img").src = $("pp-img").src;
  $("pp-full").href = t.dataset.full || $("pp-img").src;
  $("pp-dialog-title").textContent = `Image sent to the model · step ${t.dataset.step || "?"}`;
  $("pp-dialog").showModal();
};
$("pp-dialog-close").onclick = () => $("pp-dialog").close();
$("pp-dialog").addEventListener("click", (e) => { if (e.target === $("pp-dialog")) $("pp-dialog").close(); });
// Sidebar width: drag its left edge (stored per browser); the views redraw at the new size.
{
  const KEY = "bluebot-sidebar-w", grip = $("sidebar-grip");
  const apply = (px) => {
    const w = Math.round(Math.max(320, Math.min(px, window.innerWidth * 0.75)));
    document.documentElement.style.setProperty("--sidebar-w", w + "px");
    return w;
  };
  const saved = parseFloat(localStorage.getItem(KEY));
  if (saved) apply(saved);
  let drag = null;
  grip.addEventListener("pointerdown", (e) => {
    drag = { x: e.clientX, w: $("sidebar").getBoundingClientRect().width };
    grip.setPointerCapture(e.pointerId); grip.classList.add("dragging"); document.body.classList.add("resizing");
  });
  grip.addEventListener("pointermove", (e) => { if (drag) apply(drag.w + (drag.x - e.clientX)); });
  const end = () => {
    if (!drag) return;
    drag = null; grip.classList.remove("dragging"); document.body.classList.remove("resizing");
    localStorage.setItem(KEY, $("sidebar").getBoundingClientRect().width);
    window.dispatchEvent(new Event("resize"));
  };
  grip.addEventListener("pointerup", end);
  grip.addEventListener("pointercancel", end);
  grip.addEventListener("dblclick", () => { localStorage.removeItem(KEY); document.documentElement.style.removeProperty("--sidebar-w");
    window.dispatchEvent(new Event("resize")); });
}
$("pp-moved").onclick = () => observeAgain(true);
$("pp-still").onclick = () => observeAgain(false);

async function startTask(mode) {
  if (agentUi.pending) return;                                       // double-click guard; the Pi also de-duplicates
  agentUi.pending = true;
  agentUi.startRequest ??= "r" + Math.random().toString(16).slice(2, 12);
  renderAgent();
  try {
    const started = await control("/api/robot/task/start", { request_id: agentUi.startRequest, mode });
    if (started?.task_id && started.task_id !== tl.task) followTask(started.task_id);
    agentUi.startRequest = null;
  } catch (err) {
    agentUi.startRequest = null;
    alert("Start failed:\n" + err.message);
  } finally {
    agentUi.pending = false;
    renderAgent();
  }
}
$("task-start").onclick = () => startTask("run");
$("task-propose").onclick = () => startTask("propose");
$("task-finish").onclick = () => control("/api/robot/task/finish_recording", { task_id: status?.agent?.task?.task_id })
  .catch((err) => alert("Finish Recording failed:\n" + err.message));
$("task-again").onclick = () => control("/api/robot/task/record_again", { task_id: status?.agent?.task?.task_id })
  .catch((err) => alert("Record again failed:\n" + err.message));
$("task-stop").onclick = () => control("/api/robot/task/stop", { task_id: status?.agent?.task?.task_id })
  .catch((err) => alert("Stop Task failed:\n" + err.message));

function reportTaskId() {
  return status?.agent?.task?.task_id || sessionStorage.getItem(TL_KEY) || null;
}
$("task-report").onclick = async () => {
  const id = reportTaskId();
  if (!id) { alert("No task yet: run a task first."); return; }
  try {
    const r = await fetch(`/api/robot/task/${encodeURIComponent(id)}/report`, { cache: "no-store" });
    if (!r.ok) throw new Error(`${r.status} ${(await r.text()).slice(0, 200)}`);
    const m = /filename="([^"]+)"/.exec(r.headers.get("Content-Disposition") || "");
    const name = m ? m[1] : `agent_test_description_${id}.md`;
    const url = URL.createObjectURL(await r.blob());
    const a = document.createElement("a");
    a.href = url; a.download = name;
    document.body.append(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 5000);
  } catch (err) {
    alert("Test report failed:\n" + err.message);
  }
};

// ------------------------------------------------------------------ connection
let retry = 500;
let mainWs = null;
function ping() {
  if (mainWs?.readyState === WebSocket.OPEN) mainWs.send(JSON.stringify({ type: "ping", client_id: CLIENT_ID }));
}
setInterval(ping, 1000);
function connect() {
  const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  mainWs = ws;
  ws.onopen = ping;
  ws.onmessage = (msg) => {
    const data = JSON.parse(msg.data);
    if (data.server_time) offset = data.server_time - Date.now() / 1000;
    if (data.type === "hello") {
      connected = true;
      retry = 500;
      status = data;
      timelineOnHello(data);
      renderAll();
    } else if (data.type === "status") {
      status = data;
      timelineOnStatus(data);
      syncTraceMap();
      applyBodyTilt();
    } else if (data.type === "event") {
      offerEvent(data.event);
    }
  };
  ws.onclose = () => {
    connected = false;
    renderAll();
    setTimeout(connect, retry);
    retry = Math.min(retry * 2, 5000);
  };
  ws.onerror = () => ws.close();
}

setInterval(() => {
  renderAll();
  renderScanOverlay();
  openVideo();
  openScan();
  for (const node of nodes.values()) if (node.status === "running") update(node);
}, 500);
$("sound-btn").onclick = enableSound;
setMapMode(mapView.mode);
connect();


// ------------------------------------------------------------------ 3D robot + live servo angles
// The servo feed and the 3D model load independently. The newest snapshot (by seq, then server_time)
// is kept and applied as soon as both exist, in either arrival order, and on every later update.
const pose3d = { view: null, modelError: null, snap: null, ws: null, base: "", lastReport: 0,
  loadedAt: Date.now(), modelReadyAt: null, firstDataAt: null, firstAppliedAt: null, clientId: Math.random().toString(16).slice(2, 10) };

function newer(a, b) {
  if (!b) return true;
  if (a.run_id !== b.run_id) return a.run_id > b.run_id;   // a newer hub run always wins; seq restarts per run
  if (a.seq !== b.seq) return a.seq > b.seq;
  return a.server_time >= b.server_time;
}

function openServos() {
  if (pose3d.ws || document.hidden) return;
  const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws/servos`);
  pose3d.ws = ws;
  ws.onmessage = (msg) => {
    const snap = JSON.parse(msg.data);
    if (!newer(snap, pose3d.snap)) return;
    pose3d.snap = snap;
    pose3d.firstDataAt ??= Date.now();
    applyPose();
  };
  ws.onclose = () => { pose3d.ws = null; if (!document.hidden) setTimeout(openServos, 1000); };
  ws.onerror = () => ws.close();
}
document.addEventListener("visibilitychange", () => {
  if (document.hidden) pose3d.ws?.close(); else if (!delayServos || pose3d.snap) openServos();
});

function setRobotText(title, detail, color = "") {
  $("robot-label").textContent = title;
  $("robot-label").style.borderColor = color;
  const overlay = $("robot-overlay");
  pose3d.base = `${title} · ${detail}`;
  overlay.textContent = pose3d.base + (overlay.dataset.hover ? ` · ${overlay.dataset.hover}` : "");
}

function applyPose() {
  const view = pose3d.view, snap = pose3d.snap;
  if (pose3d.modelError) return;
  if (!view) { setRobotText("Loading model", snap ? "servo data received; waiting for the 3D model" : "waiting for the 3D model and servo data"); return; }
  if (!snap) { setRobotText("Reference pose (waiting for servo data)", "all joints at 0 rad until the first servo snapshot arrives"); return; }
  for (const r of snap.rows) {
    if (r.mujoco_joint && r.physical_joint) {
      const [side, ...rest] = r.physical_joint.split("_");
      view.setJointLabel(r.mujoco_joint, `${side === "right" ? "R" : "L"} ${rest.join(" ")} · ID ${r.id} (${r.mujoco_joint})`);
    }
  }
  if (snap.frame?.forward) view.setFront(snap.frame.forward);
  const angles = {};
  for (const name of view.jointNames) {
    const j = snap.joints[name];
    if (j) { angles[name] = j.angle_rad; view.setJointState(name, j.status === "ok" ? "live" : "stale"); }
    else view.setJointState(name, "reference");
  }
  view.setJointAngles(angles);           // redraws now; stale joints keep their last measured angle
  if (bodyUi.estimate) applyBodyTilt();  // the feet estimate follows the joint angles
  view.reveal();                         // first visible frame already shows the measured pose
  pose3d.firstAppliedAt ??= Date.now();
  const names = Object.keys(snap.joints);
  const live = names.filter((n) => snap.joints[n].status === "ok");
  const stale = names.filter((n) => snap.joints[n].status !== "ok");
  if (snap.pose === "measured") {
    setRobotText("Measured pose", `all 8 joints live from servos (${snap.cycle_hz} Hz)`, "var(--green)");
  } else if (names.length) {
    setRobotText("Partially measured", `measured: ${live.join(", ") || "none"}` +
      `${stale.length ? ` · STALE (last angle held): ${stale.join(", ")}` : ""} · other joints at reference 0 · ` +
      `calibration provisional, not from the controller's calibration`, "var(--amber)");
  } else {
    setRobotText("Reference pose", snap.state === "no_response" ? "no servo replies (servo power off?)" : "no calibrated joints enabled");
  }
  reportRendered();
}

// Whole-body orientation (hub status.body): measured IMU pitch / roll when fresh; otherwise UNKNOWN and drawn upright,
// or, only when asked, a clearly-labelled estimate that puts both soles flat. The model's height always follows the
// lowest sole so it stands on the floor. Measured ankle and other joint angles are never changed by this.
const bodyUi = { estimate: false, shown: null };
function signed(v, digits = 1) { return `${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(digits)}°`; }
function tiltWords(p, r) {
  const pw = Math.abs(p) < 0.5 ? "upright" : p > 0 ? "leaning forward" : "leaning back";
  const rw = Math.abs(r) < 0.5 ? "level" : r > 0 ? "right side down" : "left side down";
  return `Body pitch ${signed(p)} (${pw}) · roll ${signed(r)} (${rw})`;
}
function applyBodyTilt() {
  const box = $("robot-tilt");
  if (!box) return;
  const view = pose3d.view, b = status?.body;
  const measured = b && b.fresh && Number.isFinite(b.pitch_deg);
  const est = $("robot-estimate");
  est.hidden = measured || !view;
  est.classList.toggle("on", bodyUi.estimate);
  est.textContent = bodyUi.estimate ? "Estimate from feet: ON" : "Estimate from feet";
  let tilt = null, text, src, kind;
  if (measured) {
    tilt = { pitch_deg: b.pitch_deg, roll_deg: b.roll_deg ?? 0 };
    kind = "measured";
    text = tiltWords(tilt.pitch_deg, tilt.roll_deg);
    src = [`Source: ${b.source}${b.age_s != null ? ` · ${b.age_s.toFixed(1)} s old` : ""}`,
      b.still === false ? { warn: " · robot moving: accelerometer tilt unreliable" } : "",
      b.calibration ? ` · calibration ${b.calibration}` : ""];
  } else if (bodyUi.estimate && view) {
    const e = view.estimateFromFeet();
    if (e) {
      tilt = e;
      kind = "estimated";
      text = `ESTIMATED from feet · ${tiltWords(e.pitch_deg, e.roll_deg)}`;
      src = [`Assumes a stationary pose with both soles flat on the floor; not measured. Soles disagree by ` +
        `${e.disagreement_deg.toFixed(1)}°`,
        e.disagreement_deg > 3 ? { warn: " — the soles cannot both be flat; estimate unreliable" } : "",
        `. Body IMU: ${b?.why || "unavailable"}`];
    }
  }
  if (!kind) {
    kind = "unknown";
    text = "Body pitch UNKNOWN — drawn upright";
    src = [b ? `Body orientation unavailable: ${b.why || b.state || "no data"}` : "Waiting for the hub status"];
  }
  box.className = `tilt-badge ${kind}`;
  box.dataset.kind = kind;
  box.dataset.pitch = tilt ? tilt.pitch_deg.toFixed(2) : "";
  $("robot-tilt-text").textContent = text;
  $("robot-tilt-src").replaceChildren(...src.filter(Boolean).map((part) => {
    if (typeof part === "string") return document.createTextNode(part);
    const span = document.createElement("span");
    span.className = "warn";
    span.textContent = part.warn;
    return span;
  }));
  view?.setBodyTilt(tilt);
}

// Tell the hub what this tab actually rendered, so refresh behaviour can be checked from the Pi.
function reportRendered(force = false) {
  const now = Date.now();
  if (!force && now - pose3d.lastReport < 1000) return;
  pose3d.lastReport = now;
  const snap = pose3d.snap, view = pose3d.view;
  if (!snap || !view) return;
  const body = { client_id: pose3d.clientId, page_loaded_at: pose3d.loadedAt / 1000, model_ready_at: pose3d.modelReadyAt / 1000,
    first_data_at: pose3d.firstDataAt / 1000, first_applied_at: pose3d.firstAppliedAt / 1000,
    snapshot_seq: snap.seq, snapshot_server_time: snap.server_time, label: $("robot-label").textContent, test: pose3d.test,
    raw: Object.fromEntries(snap.rows.map((r) => [r.id, r.raw])), rendered_rad: view.renderedAngles() };
  fetch("/api/debug/rendered_pose", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }).catch(() => {});
}

async function startRobotView() {
  const overlay = $("robot-overlay");
  overlay.addEventListener("hover", () => {
    overlay.textContent = pose3d.base + (overlay.dataset.hover ? ` · ${overlay.dataset.hover}` : "");
  });
  applyPose();
  try {
    const view = await createRobotView($("robot-body"), overlay);
    const toggle = (id, fn) => {
      const b = $(id);
      b.onclick = () => { b.classList.toggle("on"); fn(b.classList.contains("on")); };
    };
    toggle("robot-axes", (on) => view.showAxes(on));
    toggle("robot-labels", (on) => view.showLabels(on));
    $("robot-home").onclick = () => view.home();
    $("robot-front").onclick = () => view.frontView();
    $("robot-side").onclick = () => view.sideView();
    $("robot-estimate").onclick = () => { bodyUi.estimate = !bodyUi.estimate; applyBodyTilt(); };
    pose3d.view = view;
    pose3d.modelReadyAt = Date.now();
    window.blueBotRobot = view;
    applyPose();                         // applies any snapshot that arrived while the model loaded
    applyBodyTilt();
    reportRendered(true);
    setTimeout(() => {                   // no servo data yet: show the reference pose, clearly labelled
      if (!pose3d.snap) { view.reveal(); applyPose(); }
    }, 2500);
  } catch (err) {
    pose3d.modelError = err.message;
    overlay.textContent = "3D model could not be shown: " + err.message;
    overlay.classList.add("capturing");
  }
}
// Test aids: ?delay_model=ms or ?delay_servos=ms force one arrival order.
const params = new URLSearchParams(location.search);
const delayModel = Math.min(10000, Number(params.get("delay_model")) || 0);
const delayServos = Math.min(10000, Number(params.get("delay_servos")) || 0);
pose3d.test = delayModel ? `delay_model=${delayModel}` : delayServos ? `delay_servos=${delayServos}` : null;
setTimeout(() => { openServos(); setInterval(() => { openServos(); reportRendered(); }, 1000); }, delayServos);
setTimeout(startRobotView, delayModel);
