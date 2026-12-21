"""The task map as a picture of the path traced so far, for the spoken-task agent's model (and the operator).

Built only from the per-task LiDAR map (agent_odometry.TaskMap): the verified scan-match pose of every stop, the
stop's own sweep, and (when the live tracker ran between stops) the tracked intermediate poses. Each segment
S(k-1)→S(k) is drawn from those, never from commanded speed × time:
  - tracked     the tracker's intermediate poses (the actual motion), drift spread along the segment so the line ends
                exactly at the verified stop pose;
  - straight    yaw change < TURN_MIN_DEG: a straight line between the two stop poses (walk forward: "I");
  - arc         yaw change >= TURN_MIN_DEG and the scanner moved: the circular-arc-like curve that leaves the first
                stop along the robot's front and arrives along the robot's front at the second (a quarter circle for a
                clean 90° turn: "r", then "L" after the next walk). It is interpolated between the two stop poses;
  - turn in place  yaw change >= TURN_MIN_DEG but the scanner moved < IN_PLACE_M: a rotation mark at the stop.
A segment whose stop is unlocalized (failed match), or that was only relocalized against an older stop, has no measured
length: it is drawn as a dashed gap and the traced total is unknown (never counted as zero).

The LiDAR map (one colour) is built from every localized stop's own sweep plus, for each tracked segment, the
keyframe sweeps the live tracker took while the robot moved (every ~12 cm / 12°), each placed at its tracked pose with
the same drift correction as the path (keyframe returns within KF_NEAR_M of the scanner left out), so the map gets denser and more complete with every step. cfg map_cloud =
"current" draws only the latest localized stop's sweep instead.

Frames: poses are the LiDAR scanner's (task map = the scanner frame at S0, yaw counterclockwise). The robot's front in
that frame is -lidar_forward_offset_deg (the offset is a raw, clockwise LD19 bearing). The picture is rotated so that
the robot's front at S0 points up. Diagnostics/model input only: nothing here commands motion.
"""
import io
import math

TURN_MIN_DEG = 25.0      # yaw change from which a segment is drawn as a turn
IN_PLACE_M = 0.06        # a turn whose scanner moved less than this is drawn as a turn in place
TRACK_STEP_M = 0.02      # tracked poses closer than this to the last kept one are dropped (LiDAR jitter of a still robot
                         # would otherwise add up along the polyline: a still stop read 0.02 m of "path")
GRID_M = 0.5
CONTEXT_M = 1.5          # LiDAR returns within this distance of the path set the view (farther ones may be cut off)
MIN_SPAN_M = 2.0         # smallest view (an agent walk is ~7.5 cm: 3 s at 0.025 m/s)
SIZE = (1000, 1000)
HEADER_PX, FOOTER_PX = 92, 150
BG, GRID, AXIS, TEXT, DIM = (18, 21, 27), (40, 46, 56), (70, 78, 92), (225, 230, 238), (150, 158, 170)
PATH, GAP, NOW, PAST = (255, 255, 255), (150, 150, 150), (232, 163, 61), (190, 196, 208)
MAP_RGB = (95, 155, 235)  # one colour for every LiDAR return on the map (brighter = more scans saw that cell)
CELL_M = 0.02             # map cells: returns of all scans are merged per 2 cm cell
CELL_SAT = 6              # hits at which a cell is drawn at full brightness
KF_NEAR_M = 0.45          # keyframes taken while moving: returns closer than this to the scanner are left out of the
                          # picture (a person carrying/escorting the robot; the robot itself returns nothing that close).
                          # Stop sweeps are drawn whole, so a near wall still shows from the stop. Drawing only: the
                          # matcher and the recorded sweeps keep every return.
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def _wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def _dir(deg):
    r = math.radians(deg)
    return math.cos(r), math.sin(r)


def _length(pts):
    return sum(math.dist(a, b) for a, b in zip(pts, pts[1:]))


def forward_ccw_deg(cfg):
    """Robot front in the scanner's counterclockwise frame, or None when lidar_forward_offset_deg is not calibrated."""
    off = (cfg or {}).get("lidar_forward_offset_deg")
    return None if off is None else _wrap(-float(off))


def _tracked(p0, p1, rows):
    """Tracked poses (relative to the previous stop's scanner frame) -> map points ending exactly at p1."""
    th = math.radians(p0["yaw_deg"])
    c, s = math.cos(th), math.sin(th)
    pts = [(p0["x"], p0["y"])]
    for r in rows:
        if not r.get("ok") or r.get("dx_m") is None:
            continue
        q = (p0["x"] + c * r["dx_m"] - s * r["dy_m"], p0["y"] + s * r["dx_m"] + c * r["dy_m"])
        if math.dist(q, pts[-1]) >= TRACK_STEP_M:
            pts.append(q)
    end = (p1["x"], p1["y"])
    while len(pts) > 1 and math.dist(pts[-1], end) < TRACK_STEP_M:
        pts.pop()                                       # the verified stop pose ends the line
    if len(pts) < 3:
        return None
    ex, ey = end[0] - pts[-1][0], end[1] - pts[-1][1]
    cum = [0.0]
    for a, b in zip(pts, pts[1:]):
        cum.append(cum[-1] + math.dist(a, b))
    total = cum[-1] or 1.0
    out = [(x + ex * d / total, y + ey * d / total) for (x, y), d in zip(pts, cum)]
    out.append(end)
    return out


def segment_clouds(p0, p1, track_rows, clouds):
    """Keyframe point sets of a tracked segment -> map-frame point lists, drift-corrected like _tracked: the tracked
    end pose is pulled onto the verified stop pose p1, the correction spread along the tracked path length."""
    if not clouds:
        return []
    th0 = math.radians(p0["yaw_deg"])
    c0, s0 = math.cos(th0), math.sin(th0)

    def place(dx, dy):
        return p0["x"] + c0 * dx - s0 * dy, p0["y"] + s0 * dx + c0 * dy

    rows = [r for r in (track_rows or []) if r.get("ok") and r.get("dx_m") is not None]
    cum, run, last = [], 0.0, (0.0, 0.0)                # path length from the stop, as in _tracked
    for r in rows:
        q = (r["dx_m"], r["dy_m"])
        run += math.dist(q, last)
        last = q
        cum.append((r.get("seq"), run))
    end_q = rows[-1] if rows else {"dx_m": clouds[-1]["dx_m"], "dy_m": clouds[-1]["dy_m"],
                                   "yaw_deg_ccw": clouds[-1]["yaw_deg_ccw"]}
    ex, ey = place(end_q["dx_m"], end_q["dy_m"])
    ex, ey = p1["x"] - ex, p1["y"] - ey
    eyaw = _wrap(p1["yaw_deg"] - (p0["yaw_deg"] + end_q["yaw_deg_ccw"]))
    total = run or 1.0
    out = []
    for kf in clouds:
        f = 1.0
        if cum and kf.get("seq") is not None:
            f = next((d for sq, d in reversed(cum) if sq is not None and sq <= kf["seq"]), 0.0) / total
        x, y = place(kf["dx_m"], kf["dy_m"])
        x, y = x + ex * f, y + ey * f
        th = math.radians(p0["yaw_deg"] + kf["yaw_deg_ccw"] + eyaw * f)
        c, sn = math.cos(th), math.sin(th)
        out.append([(x + c * px_ - sn * py_, y + sn * px_ + c * py_) for px_, py_ in kf["points"]
                    if px_ * px_ + py_ * py_ >= KF_NEAR_M * KF_NEAR_M])
    return out


def map_clouds(stops, cfg=None):
    """Point lists (task-map frame) that make up the map picture's LiDAR layer: every localized stop's sweep and the
    keyframes of every tracked segment; or, with cfg map_cloud = "current", only the latest localized stop's sweep."""
    loc = [s for s in stops if s.get("pose") is not None]
    if not loc:
        return []

    def own(s):
        th = math.radians(s["pose"]["yaw_deg"])
        c, sn = math.cos(th), math.sin(th)
        return [(s["pose"]["x"] + c * x - sn * y, s["pose"]["y"] + sn * x + c * y) for x, y in s.get("points_own") or []]

    if (cfg or {}).get("map_cloud") == "current":
        return [own(loc[-1])]
    out = [own(s) for s in loc]
    for prev, s in zip(stops, stops[1:]):
        if s.get("_track_clouds") and s.get("linked_to_previous") and prev.get("pose") and s.get("pose"):
            out.extend(segment_clouds(prev["pose"], s["pose"], s.get("_track_path"), s["_track_clouds"]))
    return out


def segment_trace(p0, p1, fwd_deg, track_rows=None):
    """-> {'points': [(x, y)], 'shape', 'traced_m', 'chord_m', 'yaw_deg_ccw'} in the task map frame."""
    dyaw = _wrap(p1["yaw_deg"] - p0["yaw_deg"])
    a, b = (p0["x"], p0["y"]), (p1["x"], p1["y"])
    chord = math.dist(a, b)
    out = {"chord_m": round(chord, 3), "yaw_deg_ccw": round(dyaw, 1)}
    if track_rows:
        pts = _tracked(p0, p1, track_rows)
        if pts is not None:
            return {**out, "points": pts, "shape": "tracked", "traced_m": round(_length(pts), 3)}
    if abs(dyaw) < TURN_MIN_DEG:
        return {**out, "points": [a, b], "shape": "straight", "traced_m": round(chord, 3)}
    if chord < IN_PLACE_M:
        return {**out, "points": [a, b], "shape": "turn in place", "traced_m": round(chord, 3)}
    if fwd_deg is None:
        return {**out, "points": [a, b], "shape": "straight (robot front uncalibrated)", "traced_m": round(chord, 3)}
    u0, u1 = _dir(p0["yaw_deg"] + fwd_deg), _dir(p1["yaw_deg"] + fwd_deg)
    cx, cy = (b[0] - a[0]) / chord, (b[1] - a[1]) / chord
    mx, my = u0[0] + u1[0], u0[1] + u1[1]
    mn = math.hypot(mx, my)
    if mn < 1e-6 or (cx * mx + cy * my) / mn < math.cos(math.radians(70)):
        # the scanner did not move along the robot's front (e.g. a backward or sideways displacement): no arc fits
        return {**out, "points": [a, b], "shape": "straight (no arc fits the stop poses)", "traced_m": round(chord, 3)}
    th = math.radians(min(abs(dyaw), 170.0))
    h = chord * (4.0 / 3.0) * math.tan(th / 4.0) / (2.0 * math.sin(th / 2.0))   # Bezier handle of a circular arc
    c1 = (a[0] + h * u0[0], a[1] + h * u0[1])
    c2 = (b[0] - h * u1[0], b[1] - h * u1[1])
    pts = []
    for i in range(33):
        t = i / 32.0
        m = 1 - t
        pts.append((m ** 3 * a[0] + 3 * m * m * t * c1[0] + 3 * m * t * t * c2[0] + t ** 3 * b[0],
                    m ** 3 * a[1] + 3 * m * m * t * c1[1] + 3 * m * t * t * c2[1] + t ** 3 * b[1]))
    return {**out, "points": pts, "shape": "arc", "traced_m": round(_length(pts), 3)}


def _stop_name(s):
    return s["id"].rsplit("-", 1)[-1]


def _move_name(s):
    return s.get("action") or {"baseline": "baseline", "hand": "moved by hand", "still": "not moved"}.get(s.get("kind"), s.get("kind") or "?")


def trace(stops, cfg):
    """The traced path of a task's stops (TaskMap.stops order). -> (segments, summary dict for the model)."""
    fwd = forward_ccw_deg(cfg)
    segs, missing = [], []
    for prev, s in zip(stops, stops[1:]):
        name = f"{_stop_name(prev)}→{_stop_name(s)}"
        base = {"segment": name, "action": _move_name(s), "label": s.get("label")}
        if s.get("pose") is None or prev.get("pose") is None or not s.get("linked_to_previous"):
            why = (s.get("reason") or "unlocalized") if s.get("pose") is None else (
                f"{_stop_name(s)} relocalized against {str(s.get('localized_via') or 'an older stop').split(' ')[0].rsplit('-', 1)[-1]}; "
                "not measured"
                if s.get("pose") is not None and not s.get("linked_to_previous") else f"{_stop_name(prev)} is unlocalized")
            segs.append({**base, "shape": "unknown", "traced_m": None, "why": why})
            missing.append(name)
            continue
        t = segment_trace(prev["pose"], s["pose"], fwd, s.get("_track_path"))
        segs.append({**base, **t})
    known = [g["traced_m"] for g in segs if g["traced_m"] is not None]
    total = None if missing or not segs else round(sum(known), 3)
    summary = {
        "segments": [{k: v for k, v in g.items() if k != "points"} for g in segs],
        "traced_path_total_m": 0.0 if not segs else total,
        "traced_path_status": "estimated" if not missing else "unknown",
        **({"traced_path_why": "segment " + ", ".join(missing) + " not measured; a missing segment is never counted as zero"}
           if missing else {}),
        "known_segments_sum_m": round(sum(known), 3),
        "current_stop": _stop_name(stops[-1]) if stops else None,
        "robot_front_calibrated": fwd is not None,
    }
    return segs, summary


def _fonts():
    from PIL import ImageFont
    try:
        return {k: ImageFont.truetype(FONT_B if k == "h" else FONT, n) for k, n in (("h", 22), ("m", 17), ("s", 14), ("xs", 12))}
    except OSError:
        f = ImageFont.load_default()
        return {"h": f, "m": f, "s": f, "xs": f}


def render(task_map, cfg, png_path=None, jpeg_quality=85):
    """Draw the task map with the traced path. -> {'jpeg': bytes, 'png_path', 'summary'}. Raises only on a PIL error."""
    from PIL import Image, ImageDraw
    with task_map.lock:
        stops = [dict(s) for s in task_map.stops]
    segs, summary = trace(stops, cfg)
    fwd = forward_ccw_deg(cfg)
    rot = math.radians(90.0 - (fwd if fwd is not None else 90.0))     # robot front at S0 -> up
    cr, sr = math.cos(rot), math.sin(rot)

    def r(p):
        return cr * p[0] - sr * p[1], sr * p[0] + cr * p[1]

    loc = [s for s in stops if s.get("pose") is not None]
    now_on_map = bool(loc) and loc[-1] is stops[-1]        # the current stop is unlocalized: no "now" marker
    path_pts = [r(p) for g in segs for p in g.get("points", [])] + [r((s["pose"]["x"], s["pose"]["y"])) for s in loc]
    if not path_pts:
        path_pts = [(0.0, 0.0)]
    x0, x1 = min(p[0] for p in path_pts), max(p[0] for p in path_pts)
    y0, y1 = min(p[1] for p in path_pts), max(p[1] for p in path_pts)
    cells = {}
    for pts in map_clouds(stops, cfg):
        for p in pts:
            q = r(p)
            key = (round(q[0] / CELL_M), round(q[1] / CELL_M))
            cells[key] = cells.get(key, 0) + 1
    map_pts = [((kx * CELL_M, ky * CELL_M), n) for (kx, ky), n in cells.items()]
    near = [p for p, _ in map_pts if x0 - CONTEXT_M <= p[0] <= x1 + CONTEXT_M and y0 - CONTEXT_M <= p[1] <= y1 + CONTEXT_M]
    if near:
        x0, x1 = min(x0, min(p[0] for p in near)), max(x1, max(p[0] for p in near))
        y0, y1 = min(y0, min(p[1] for p in near)), max(y1, max(p[1] for p in near))
    span = max(x1 - x0, y1 - y0, MIN_SPAN_M) * 1.08
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    W, H = SIZE
    top, bot = HEADER_PX, H - FOOTER_PX
    scale = min(W - 40, bot - top - 20) / span
    pcx, pcy = W / 2, (top + bot) / 2

    def px(p):
        return pcx + (p[0] - cx) * scale, pcy - (p[1] - cy) * scale

    img = Image.new("RGB", SIZE, BG)
    d = ImageDraw.Draw(img)
    F = _fonts()
    # grid (0.5 m), axes through S0
    lo_x, hi_x = cx - (W / 2) / scale, cx + (W / 2) / scale
    lo_y, hi_y = cy - (bot - pcy) / scale, cy + (pcy - top) / scale
    g = math.floor(lo_x / GRID_M) * GRID_M
    while g <= hi_x:
        X = px((g, 0))[0]
        d.line([(X, top), (X, bot)], fill=AXIS if abs(g) < 1e-6 else GRID, width=1)
        if abs(g / 1.0 - round(g)) < 1e-6:
            d.text((X + 3, bot - 16), f"{g:+.0f} m" if g else "0", font=F["xs"], fill=DIM)
        g += GRID_M
    g = math.floor(lo_y / GRID_M) * GRID_M
    while g <= hi_y:
        Y = px((0, g))[1]
        d.line([(0, Y), (W, Y)], fill=AXIS if abs(g) < 1e-6 else GRID, width=1)
        if abs(g - round(g)) < 1e-6 and g:
            d.text((4, Y - 15), f"{g:+.0f} m", font=F["xs"], fill=DIM)
        g += GRID_M
    # the LiDAR map: one colour, brightness = how many scans hit the cell (a wall seen all along the path is bright)
    half = max(1.5, CELL_M * scale / 2)
    for p, n in sorted(map_pts, key=lambda e: e[1]):
        X, Y = px(p)
        if top <= Y <= bot:
            k = 0.45 + 0.55 * min(1.0, math.log1p(n) / math.log1p(CELL_SAT))
            d.rectangle([X - half, Y - half, X + half, Y + half], fill=tuple(int(c * k) for c in MAP_RGB))
    placed = []

    def label_at(x, y, text, font, fill, box=True, centred=False):
        """text near (x, y), moved down until it overlaps no earlier label, stop dot or arrow"""
        tw = d.textlength(text, font=font)
        hgt = 20
        if centred:
            x -= (tw + 6) / 2
        for _ in range(12):
            rect = (x, y - hgt / 2, x + tw + 6, y + hgt / 2)
            if not any(rect[0] < q[2] and q[0] < rect[2] and rect[1] < q[3] and q[1] < rect[3] for q in placed):
                break
            y += hgt + 2
        placed.append(rect)
        if box:
            d.rectangle(rect, fill=(30, 34, 42))
        d.text((x + 3, y - hgt / 2 + 1), text, font=font, fill=fill)

    def overlaps(rect):
        return any(rect[0] < q[2] and q[0] < rect[2] and rect[1] < q[3] and q[1] < rect[3] for q in placed)

    def label_beside(mid, normal, text, font, fill):
        """a boxed label next to the path: perpendicular to it at `mid`, either side, nearest free spot first"""
        tw, hgt = d.textlength(text, font=font) + 6, 20
        rect = None
        for dist in (14, 26, 42, 60):
            for sgn in (1, -1):
                nx, ny = normal[0] * sgn, normal[1] * sgn
                x, y = mid[0] + nx * dist, mid[1] + ny * dist
                left = x if nx >= -0.3 else x - tw                  # grow away from the path
                if abs(nx) <= 0.3:
                    left = x - tw / 2
                top_ = y - hgt / 2 if abs(ny) <= 0.7 else (y if ny > 0 else y - hgt)
                cand = (left, top_, left + tw, top_ + hgt)
                if rect is None:
                    rect = cand
                if not overlaps(cand):
                    rect = cand
                    break
            else:
                continue
            break
        placed.append(rect)
        d.rectangle(rect, fill=(30, 34, 42))
        d.text((rect[0] + 3, rect[1] + 1), text, font=font, fill=fill)

    def along(line, frac=0.5):
        """the point at `frac` of the polyline's length (tracked paths dwell at the stops: not the middle sample)"""
        total = sum(math.dist(a, b) for a, b in zip(line, line[1:]))
        want, run = total * frac, 0.0
        for a, b in zip(line, line[1:]):
            dd = math.dist(a, b)
            if run + dd >= want and dd > 0:
                t = (want - run) / dd
                return a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t
            run += dd
        return line[-1]

    seg_labels = []
    # traced path
    last_loc = stops[0] if stops and stops[0].get("pose") is not None else None
    for gseg, (prev, s) in zip(segs, zip(stops, stops[1:])):
        if gseg["traced_m"] is None:
            if last_loc is not None and s.get("pose") is not None:      # dashed: from the last localized stop
                a, b = px(r((last_loc["pose"]["x"], last_loc["pose"]["y"]))), px(r((s["pose"]["x"], s["pose"]["y"])))
                n = max(2, int(math.dist(a, b) / 10))
                for k in range(0, n, 2):
                    d.line([(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n),
                            (a[0] + (b[0] - a[0]) * (k + 1) / n, a[1] + (b[1] - a[1]) * (k + 1) / n)], fill=GAP, width=3)
            if s.get("pose") is not None:
                last_loc = s
            continue
        last_loc = s
        line = [px(r(p)) for p in gseg["points"]]
        d.line(line, fill=PATH, width=5, joint="curve")
        mid = along(line)
        a, b = along(line, 0.45), along(line, 0.55)
        tl = math.dist(a, b) or 1.0
        normal = ((b[1] - a[1]) / tl, -(b[0] - a[0]) / tl)          # perpendicular to the path at its midpoint
        turn = f"{'left' if gseg['yaw_deg_ccw'] > 0 else 'right'} {abs(gseg['yaw_deg_ccw']):.0f}°"
        if abs(gseg["yaw_deg_ccw"]) < TURN_MIN_DEG:
            label = f"{gseg['segment']} {gseg['traced_m']:.2f} m"
        elif gseg["chord_m"] < IN_PLACE_M:
            label = f"{gseg['segment']} turn {turn} in place"
        else:
            label = f"{gseg['segment']} {gseg['traced_m']:.2f} m · {turn}"
        if gseg["shape"] in ("arc", "tracked") and abs(gseg["yaw_deg_ccw"]) >= TURN_MIN_DEG and len(line) > 2:
            ctr = ((line[0][0] + line[-1][0]) / 2, (line[0][1] + line[-1][1]) / 2)   # outside of the curve
            if (mid[0] - ctr[0]) * normal[0] + (mid[1] - ctr[1]) * normal[1] < 0:
                normal = (-normal[0], -normal[1])
        seg_labels.append((mid, normal, label))
    # stops: dot, robot-front arrow; one name label per group of stops drawn at (nearly) the same place
    groups = []
    for i, s in enumerate(loc):
        P = px(r((s["pose"]["x"], s["pose"]["y"])))
        for gr in groups:
            if math.dist(gr["P"], P) < 18:
                gr["names"].append(s)
                break
        else:
            groups.append({"P": P, "names": [s]})
    for i, s in enumerate(loc):
        P = px(r((s["pose"]["x"], s["pose"]["y"])))
        cur = s is loc[-1] and now_on_map
        col = NOW if cur and len(loc) > 1 else PAST
        if fwd is not None:
            u = r(_dir(s["pose"]["yaw_deg"] + fwd))
            tip = (P[0] + u[0] * 34, P[1] - u[1] * 34)
            d.line([P, tip], fill=col, width=4)
            nx, ny = -u[1], -u[0]
            d.polygon([(tip[0] + u[0] * 12, tip[1] - u[1] * 12), (tip[0] + nx * 7, tip[1] + ny * 7),
                       (tip[0] - nx * 7, tip[1] - ny * 7)], fill=col)
            ends = [P, (tip[0] + u[0] * 12, tip[1] - u[1] * 12)]
            placed.append((min(e[0] for e in ends) - 8, min(e[1] for e in ends) - 8,
                           max(e[0] for e in ends) + 8, max(e[1] for e in ends) + 8))
        placed.append((P[0] - 9, P[1] - 9, P[0] + 9, P[1] + 9))
        d.ellipse([P[0] - 7, P[1] - 7, P[0] + 7, P[1] + 7], fill=col, outline=BG, width=2)
    for mid, normal, label in seg_labels:
        label_beside(mid, normal, label, F["s"], PATH)
    for gr in groups:
        last = gr["names"][-1] is loc[-1] and len(loc) > 1
        cur = last and now_on_map
        name = " · ".join(_stop_name(s) for s in gr["names"]) + (" (now)" if cur else " (last localized)" if last else "")
        col = NOW if cur else PAST
        label_at(gr["P"][0] - 18 - d.textlength(name, font=F["m"]), gr["P"][1] + 12, name, F["m"], col, box=False)
    # header / footer
    d.rectangle([0, 0, W, top], fill=(26, 30, 38))
    tot = summary["traced_path_total_m"]
    head = (f"LiDAR task map · path the robot took {_stop_name(stops[0])}→{summary['current_stop']}: "
            + (f"{tot:.2f} m" if tot is not None else f"unknown (known parts {summary['known_segments_sum_m']:.2f} m)")
            if stops else "LiDAR task map · no stop yet")
    d.text((14, 10), head, font=F["h"], fill=TEXT)
    d.text((14, 42), ("Up = robot front at S0" if fwd is not None else "Robot front NOT calibrated: scanner frame, no arrows")
           + f" · grid {GRID_M:g} m · white = path traced (LiDAR scan matching between stops)", font=F["s"], fill=DIM)
    d.text((14, 64), ("arrows = robot front (orange = now) · " if fwd is not None else "orange = now · ")
           + ("blue = LiDAR map from all scans so far (brighter = seen more)" if (cfg or {}).get("map_cloud") != "current"
              else "blue = LiDAR returns of the current stop") + " · dashed = not measured", font=F["s"], fill=DIM)
    d.rectangle([0, bot, W, H], fill=(26, 30, 38))
    y = bot + 8
    for gseg in summary["segments"][-6:]:
        if gseg["traced_m"] is None:
            txt = f"{gseg['segment']}  {gseg['action']}: distance unknown — {gseg.get('why')}"
        else:
            txt = (f"{gseg['segment']}  {gseg['action']}: {gseg['shape']}, {gseg['traced_m']:.2f} m"
                   f" (straight-line {gseg['chord_m']:.2f} m, yaw {gseg['yaw_deg_ccw']:+.0f}°)")
        d.text((14, y), txt[:118], font=F["s"], fill=TEXT)
        y += 20
    unloc = [_stop_name(s) for s in stops if s.get("pose") is None]
    if unloc:
        d.text((14, H - 22), "Not on the map (unlocalized): " + ", ".join(unloc), font=F["s"], fill=(230, 120, 120))
    if png_path is not None:
        img.save(png_path)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=jpeg_quality)
    return {"jpeg": buf.getvalue(), "png_path": None if png_path is None else str(png_path), "summary": summary}


MODEL_CAPTION = ("The next image is the LiDAR task map, redrawn by the Pi at every step from LiDAR scan matching (not a camera "
                 "image and not the hallway layout). It is the reference for the path the real robot actually took in the space: "
                 "top-down, metres, grid 0.5 m; S0 = where the robot started, up = the direction the robot faced at S0. The white "
                 "line is the path traced so far with its measured lengths (walks straight, turns as arcs); the orange arrow is the "
                 "robot now (position and front), grey arrows are earlier stops; blue dots are walls and obstacles the LiDAR saw, "
                 "merged from every scan so far (brighter = seen by more scans). A dashed segment was not measured. Lengths are the "
                 "same estimates as lidar_odometry.map_image. If a hallway layout map with dimensions is also attached, that one "
                 "shows the space itself (walls, doors, rooms and their sizes): lay this traced path onto it from the robot's start "
                 "position and starting heading to see where the real robot is in the hallway now.")


def low_priority(fn, *args):
    """fn(*args) in a worker thread at nice 10 (Linux: per thread), waited for. Drawing the map costs ~0.5 s of CPU on the
    Pi while the walker holds its standing pose; at nice 10 the walker's ticks always win the CPU (the scan matcher runs
    the same way, agent_odometry.start_match). Exceptions are re-raised in the caller."""
    import os
    import threading
    box = {}

    def work():
        try:
            os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 10)
        except (AttributeError, OSError):
            pass
        try:
            box["out"] = fn(*args)
        except BaseException as exc:  # noqa: BLE001 - handed back to the caller
            box["exc"] = exc
    t = threading.Thread(target=work, name="map-draw", daemon=True)
    t.start()
    t.join()
    if "exc" in box:
        raise box["exc"]
    return box["out"]


def for_model(task_map, cfg, png_path):
    """render() for the model request: -> (extra_images list, map_image summary) or ([], {'status': 'unavailable', ...})
    on any failure (the map picture is optional; a failure never blocks the step)."""
    try:
        out = low_priority(render, task_map, cfg, png_path)
    except Exception as exc:  # noqa: BLE001 - optional input
        return [], {"status": "unavailable", "why": f"map image not drawn: {type(exc).__name__}: {exc}"}
    return [(MODEL_CAPTION, out["jpeg"])], {"status": "attached as an image captioned 'LiDAR task map'", "file": out["png_path"], **out["summary"]}
