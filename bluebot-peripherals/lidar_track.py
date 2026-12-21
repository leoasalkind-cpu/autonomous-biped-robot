"""Incremental LD19 tracking between stops and verified endpoint matching (uses lidar_odometry's primitives).

lidar_odometry.estimate(previous, current) is unchanged and still available. This module adds:

  refine(ref, cur, guess)    one ICP from a guess, with the same quality checks and thresholds as estimate(); every
                             rejection names the check, its measured value and its threshold.
  coarse_search(ref, cur)    bounded grid search over x, y and yaw (distance transform), returning distinct candidates.
  Tracker                    keyframe tracking of selected intermediate sweeps: each sweep is matched to the current
                             KEYFRAME (not to the previous sweep), from the last pose as the guess. While the robot is
                             stationary the pose relative to the keyframe stays at the measurement noise and never
                             accumulates; a new keyframe is taken only after a real move (>= KEYFRAME_T_M / _YAW_DEG).
  verify_endpoint(...)       the stationary sweep at the next stop against the previous stop: refine from the tracked
                             pose, plus the refined coarse-search candidates; the best passing candidate is accepted only
                             if no distinct candidate scores within the ambiguity margin. If none passes against the
                             previous stop (e.g. too little overlap after a long move), the sweep is matched against the
                             latest tracking keyframe (the recent local map) and composed with the tracked keyframe pose.
                             Otherwise unknown, with every attempt's failed check.

Pose convention (as lidar_odometry): the current scanner's pose in the reference scanner's frame; +x = LD19 0° mark,
+y and yaw counterclockwise: current_points @ R(yaw).T + t  ~  reference_points.
"""
import math
import time

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from lidar_odometry import angle_difference, points, rotation

# Same quality thresholds as lidar_odometry.estimate (kept equal on purpose; see that module).
TH = {"min_rays": 40, "min_smooth": 35, "gate_early_m": 0.65, "gate_m": 0.20, "early_iters": 6, "min_corr": 30,
      "max_iter": 35, "converged": 0.0005, "min_inliers": 35, "min_sv_ratio": 0.055, "min_overlap": 0.65,
      "overlap_m": 0.10, "ambiguity_score_m": 0.010, "ambiguity_t_m": 0.08, "ambiguity_yaw_deg": 8.0,
      "max_translation_m": 1.0}
KEYFRAME_T_M = 0.12            # tracking: new keyframe after this much translation from the current keyframe ...
KEYFRAME_YAW_DEG = 12.0        # ... or this much rotation, or when overlap with the keyframe drops below:
KEYFRAME_OVERLAP = 0.85
KEYFRAME_CLOUDS_MAX = 300      # keyframe point sets kept per segment for the map picture (~450 points each)
LOST_AFTER = 5                 # consecutive failed tracking matches -> "lost" (until a later sweep matches again)
COARSE = {"t_step_m": 0.06, "yaw_step_deg": 5.0, "grid_m": 0.02, "rays": 120, "candidates": 6,
          "distinct_t_m": 0.15, "distinct_yaw_deg": 15.0}


def as_pose(yaw, t):
    return {"dx_m": float(t[0]), "dy_m": float(t[1]), "yaw_deg_ccw": math.degrees(angle_difference(float(yaw), 0.0)),
            "displacement_m": float(np.hypot(*t))}


def compose(a, b):
    """(yaw, t) of b expressed in a's reference: a then b."""
    ya, ta = a
    yb, tb = b
    return ya + yb, np.asarray(ta, float) + rotation(ya) @ np.asarray(tb, float)


def inverse(p):
    y, t = p
    return -y, -(rotation(-y) @ np.asarray(t, float))


class Reference:
    """A reference sweep prepared once (line normals over continuous surfaces, k-d trees)."""

    def __init__(self, sweep_or_points, seq=None):
        pts = sweep_or_points if isinstance(sweep_or_points, np.ndarray) else points(sweep_or_points)
        self.seq = seq if seq is not None else (None if isinstance(sweep_or_points, np.ndarray) else sweep_or_points.get("seq"))
        self.pts = pts
        left = pts - np.roll(pts, 1, axis=0)
        right = np.roll(pts, -1, axis=0) - pts
        ls, rs = np.linalg.norm(left, axis=1), np.linalg.norm(right, axis=1)
        self.smooth = (ls < 0.30) & (rs < 0.30) & ((left * right).sum(axis=1) > 0.75 * ls * rs)
        line = (left + right)[self.smooth]
        n = np.linalg.norm(line, axis=1)[:, None] if len(line) else np.ones((0, 1))
        self.normals = np.column_stack((-line[:, 1], line[:, 0])) / np.maximum(n, 1e-12) if len(line) else np.zeros((0, 2))
        self.target = pts[self.smooth]
        self.tree = cKDTree(self.target) if len(self.target) else None
        self.all_tree = cKDTree(pts) if len(pts) else None
        self._dt = None

    def usable(self):
        if len(self.pts) < TH["min_rays"]:
            return {"check": "valid rays in the reference sweep", "value": int(len(self.pts)), "threshold": f">= {TH['min_rays']}"}
        if int(self.smooth.sum()) < TH["min_smooth"]:
            return {"check": "continuous-surface rays in the reference sweep", "value": int(self.smooth.sum()),
                    "threshold": f">= {TH['min_smooth']}"}
        return None

    def distance_field(self, margin=1.6):
        if self._dt is None:
            g = COARSE["grid_m"]
            lo = self.pts.min(0) - margin
            shape = (np.ceil((self.pts.max(0) + margin - lo) / g).astype(int) + 1)
            occ = np.ones(shape, bool)
            ij = np.round((self.pts - lo) / g).astype(int)
            occ[ij[:, 0], ij[:, 1]] = False
            self._dt = (lo, g, np.minimum(ndimage.distance_transform_edt(occ) * g, 0.20).astype(np.float32))
        return self._dt


def overlap_score(ref, cur, yaw, t):
    rot = rotation(yaw)
    fwd = ref.all_tree.query(cur @ rot.T + t)[0]
    rev = cKDTree(cur).query((ref.pts - t) @ rot)[0]
    of, orv = float(np.mean(fwd < TH["overlap_m"])), float(np.mean(rev < TH["overlap_m"]))
    score = float(np.mean([np.minimum(d, 0.20).mean() for d in (fwd, rev)]))
    return of, orv, score


def refine(ref, cur, yaw0=0.0, t0=(0.0, 0.0), max_translation_m=None):
    """One ICP (point-to-line) from (yaw0, t0). Returns a dict: ok, pose, quality, and on rejection 'failed'
    = {check, value, threshold} (the first check that failed) plus the pose reached and its overlap/score."""
    max_t = TH["max_translation_m"] if max_translation_m is None else max_translation_m
    t_start = time.perf_counter()
    yaw, trans = float(yaw0), np.array(t0, dtype=float)
    out = {"seed": {"yaw_deg": round(math.degrees(yaw0), 2), "dx_m": round(float(t0[0]), 3), "dy_m": round(float(t0[1]), 3)}}

    def done(failed=None, **extra):
        of, orv, score = overlap_score(ref, cur, yaw, trans)
        out.update(ok=failed is None, failed=failed, yaw=yaw, t=trans.copy(), overlap_fwd=round(of, 3),
                   overlap_rev=round(orv, 3), overlap=round(min(of, orv), 3), score=round(score, 4),
                   pose=as_pose(yaw, trans), ms=round(1000 * (time.perf_counter() - t_start), 1), **extra)
        return out
    bad = ref.usable()
    if bad:
        return done(bad)
    if len(cur) < TH["min_rays"]:
        return done({"check": "valid rays in the current sweep", "value": int(len(cur)), "threshold": f">= {TH['min_rays']}"})
    dist = residual = good = r = jac = None
    it = 0
    delta = np.zeros(3)
    for it in range(TH["max_iter"]):
        rotated = cur @ rotation(yaw).T
        moved = rotated + trans
        dist, idx = ref.tree.query(moved)
        gate = TH["gate_early_m"] if it < TH["early_iters"] else TH["gate_m"]
        good = dist < gate
        if good.sum() < TH["min_corr"]:
            return done({"check": f"correspondences within the {gate:g} m gate", "value": int(good.sum()),
                         "threshold": f">= {TH['min_corr']}"}, iterations=it + 1)
        n = ref.normals[idx[good]]
        r = rotated[good]
        residual = ((moved[good] - ref.target[idx[good]]) * n).sum(axis=1)
        jac = np.column_stack((n, r[:, 0] * n[:, 1] - r[:, 1] * n[:, 0]))
        weight = np.sqrt(np.minimum(1.0, 0.04 / np.maximum(np.abs(residual), 1e-9)))
        delta, _, rank, _ = np.linalg.lstsq(jac * weight[:, None], -residual * weight, rcond=None)
        if rank < 3:
            return done({"check": "ICP Jacobian rank", "value": int(rank), "threshold": ">= 3"}, iterations=it + 1)
        trans += delta[:2]
        yaw += delta[2]
        if np.linalg.norm(trans) > max_t + 0.5:
            return done({"check": "translation during ICP (m)", "value": round(float(np.linalg.norm(trans)), 3),
                         "threshold": f"<= {max_t + 0.5:g}"}, iterations=it + 1)
        if it >= TH["early_iters"] and np.linalg.norm(delta) < TH["converged"]:
            break
    else:
        return done({"check": f"ICP convergence within {TH['max_iter']} iterations (last step size)",
                     "value": round(float(np.linalg.norm(delta)), 5), "threshold": f"< {TH['converged']}"},
                    iterations=TH["max_iter"])
    if np.linalg.norm(trans) > max_t:
        return done({"check": "translation (m)", "value": round(float(np.linalg.norm(trans)), 3),
                     "threshold": f"<= {max_t:g}"}, iterations=it + 1)
    inlier = (dist[good] < 0.10) & (np.abs(residual) < 0.05)
    if inlier.sum() < TH["min_inliers"]:
        return done({"check": "near-surface inliers", "value": int(inlier.sum()), "threshold": f">= {TH['min_inliers']}"},
                    iterations=it + 1)
    j = jac[inlier].copy()
    j[:, 2] /= max(0.1, float(np.median(np.linalg.norm(r[inlier], axis=1))))
    sv = np.linalg.svd(j, compute_uv=False)
    ratio = float(sv[-1] / sv[0])
    if ratio < TH["min_sv_ratio"]:
        return done({"check": "geometry constraint (smallest / largest singular value)", "value": round(ratio, 4),
                     "threshold": f">= {TH['min_sv_ratio']}"}, iterations=it + 1, sv_ratio=round(ratio, 4))
    of, orv, _ = overlap_score(ref, cur, yaw, trans)
    if min(of, orv) < TH["min_overlap"]:
        return done({"check": "overlap min(forward, reverse) within 0.10 m", "value": round(min(of, orv), 3),
                     "threshold": f">= {TH['min_overlap']}"}, iterations=it + 1, sv_ratio=round(ratio, 4))
    return done(None, iterations=it + 1, sv_ratio=round(ratio, 4), inliers=int(inlier.sum()))


def coarse_search(ref, cur, max_translation_m=None):
    """Bounded grid search (|t| <= max_translation, all yaws) on a truncated distance field of the reference.
    Returns distinct candidate seeds [(score, yaw, t)], best first, and the search time."""
    t_start = time.perf_counter()
    max_t = TH["max_translation_m"] if max_translation_m is None else max_translation_m
    lo, g, dt = ref.distance_field(margin=max_t + 0.6)
    step = max(1, len(cur) // COARSE["rays"])
    c = cur[::step]
    ts = np.arange(-max_t, max_t + 1e-9, COARSE["t_step_m"])
    tx, ty = np.meshgrid(ts, ts, indexing="ij")
    keep = np.hypot(tx, ty) <= max_t + 1e-9
    tx, ty = tx[keep], ty[keep]
    found = []
    for yd in np.arange(-180.0, 180.0, COARSE["yaw_step_deg"]):
        p = c @ rotation(math.radians(yd)).T
        qx = np.clip(np.round((p[None, :, 0] + tx[:, None] - lo[0]) / g).astype(np.int32), 0, dt.shape[0] - 1)
        qy = np.clip(np.round((p[None, :, 1] + ty[:, None] - lo[1]) / g).astype(np.int32), 0, dt.shape[1] - 1)
        s = dt[qx, qy].mean(axis=1)
        for k in np.argsort(s)[:3]:
            found.append((float(s[k]), math.radians(yd), np.array([tx[k], ty[k]])))
    found.sort(key=lambda f: f[0])
    distinct = []
    for f in found:
        if all(np.linalg.norm(f[2] - d[2]) > COARSE["distinct_t_m"] or
               abs(math.degrees(angle_difference(f[1], d[1]))) > COARSE["distinct_yaw_deg"] for d in distinct):
            distinct.append(f)
        if len(distinct) >= COARSE["candidates"]:
            break
    return distinct, round(1000 * (time.perf_counter() - t_start), 1)


def _summary(r):
    return {"seed": r["seed"], "ok": r["ok"], "failed": r["failed"], "pose": {k: round(v, 4) for k, v in r["pose"].items()},
            "overlap_fwd": r["overlap_fwd"], "overlap_rev": r["overlap_rev"], "score": r["score"], "ms": r["ms"]}


def _pick(cands):
    """Best passing candidate, or (None, ambiguity failure) if a distinct one scores within the margin."""
    ok = sorted([c for c in cands if c["ok"]], key=lambda c: c["score"])
    if not ok:
        return None, None
    best = ok[0]
    for other in ok[1:]:
        if other["score"] > best["score"] + TH["ambiguity_score_m"]:
            break
        dt = float(np.linalg.norm(best["t"] - other["t"]))
        dy = abs(math.degrees(angle_difference(best["yaw"], other["yaw"])))
        if dt > TH["ambiguity_t_m"] or dy > TH["ambiguity_yaw_deg"]:
            return None, {"check": "multiple plausible alignments (score difference of a distinct candidate)",
                          "value": round(other["score"] - best["score"], 4),
                          "threshold": f"> {TH['ambiguity_score_m']} m when candidates differ by > {TH['ambiguity_t_m']} m "
                                       f"or > {TH['ambiguity_yaw_deg']:g}° (here {dt:.3f} m, {dy:.1f}°)"}
    return best, None


def match(ref, cur, guess=None, max_translation_m=None):
    """Refine from the guess (if any) and from every distinct coarse candidate; accept the best passing one unless
    ambiguous. -> dict(status, pose, attempts, failed, coarse_ms, ms)."""
    t_start = time.perf_counter()
    attempts = []
    if guess is not None:
        r = refine(ref, cur, guess[0], guess[1], max_translation_m)
        r["source"] = "tracked guess"
        attempts.append(r)
    cands, coarse_ms = coarse_search(ref, cur, max_translation_m)
    for score, yaw, t in cands:
        if guess is not None and attempts[0]["ok"] and np.linalg.norm(t - attempts[0]["t"]) < 0.05 and \
                abs(math.degrees(angle_difference(yaw, attempts[0]["yaw"]))) < 5:
            continue                                   # same basin as the tracked guess
        r = refine(ref, cur, yaw, t, max_translation_m)
        r["source"] = f"coarse candidate (grid score {score:.3f} m)"
        attempts.append(r)
    best, amb = _pick(attempts)
    out = {"attempts": [dict(_summary(a), source=a["source"]) for a in attempts], "coarse_ms": coarse_ms,
           "ms": round(1000 * (time.perf_counter() - t_start), 1), "reference_seq": ref.seq}
    if best is not None:
        out.update(status="estimated", best=best, **best["pose"], overlap_fwd=best["overlap_fwd"],
                   overlap_rev=best["overlap_rev"], overlap_fraction=best["overlap"], match_error_m=best["score"],
                   source=best["source"])
        return out
    if amb is not None:
        out.update(status="unknown", failed=amb, reason=f"{amb['check']}: {amb['value']} ({amb['threshold']})")
        return out
    # nothing passed: report the attempt that came closest (lowest score) and the check that rejected it
    near = min(attempts, key=lambda a: a["score"]) if attempts else None
    f = near["failed"] if near else {"check": "no candidates", "value": None, "threshold": None}
    out.update(status="unknown", failed=f, closest=_summary(near) if near else None,
               reason=f"{f['check']}: {f['value']} (needs {f['threshold']})")
    return out


class Tracker:
    """Keyframe tracking from a stop sweep. step(sweep) is cheap (one ICP from the last pose)."""

    def __init__(self, stop_sweep):
        self.stop_seq = stop_sweep.get("seq")
        self.kf = Reference(stop_sweep)
        self.kf_pose = (0.0, np.zeros(2))        # keyframe pose in the stop frame
        self.rel = (0.0, np.zeros(2))            # latest sweep pose in the keyframe frame
        self.pose = (0.0, np.zeros(2))           # latest tracked pose in the stop frame
        self.keyframes = [{"seq": self.stop_seq, "pose": as_pose(0.0, np.zeros(2))}]
        self.fails = 0
        self.lost = False
        self.lost_events = 0
        self.processed = self.ok = 0
        self.last_ok_seq = self.stop_seq
        self.kf_sweep = stop_sweep
        self.kf_clouds = []                      # (seq, pose in the stop frame, points) of every keyframe after the stop

    def step(self, sweep):
        cur = points(sweep)
        r = refine(self.kf, cur, self.rel[0], self.rel[1])
        self.processed += 1
        row = {"seq": sweep.get("seq"), "ms": r["ms"], "ok": r["ok"], "failed": r["failed"],
               "overlap_fwd": r["overlap_fwd"], "overlap_rev": r["overlap_rev"], "keyframe_seq": self.kf.seq}
        if r["ok"]:
            self.ok += 1
            self.fails = 0
            if self.lost:
                row["recovered"] = True
            self.lost = False
            self.rel = (r["yaw"], r["t"])
            self.pose = compose(self.kf_pose, self.rel)
            self.last_ok_seq = sweep.get("seq")
            if (np.linalg.norm(r["t"]) > KEYFRAME_T_M or abs(math.degrees(r["yaw"])) > KEYFRAME_YAW_DEG
                    or r["overlap"] < KEYFRAME_OVERLAP):
                self.kf, self.kf_pose, self.rel, self.kf_sweep = Reference(cur, sweep.get("seq")), self.pose, (0.0, np.zeros(2)), sweep
                self.keyframes.append({"seq": sweep.get("seq"), "pose": as_pose(*self.pose)})
                if len(self.kf_clouds) < KEYFRAME_CLOUDS_MAX:   # already computed: kept for the task-map picture
                    self.kf_clouds.append((sweep.get("seq"), self.pose, cur))
                row["new_keyframe"] = True
        else:
            self.fails += 1
            if self.fails >= LOST_AFTER and not self.lost:
                self.lost = True
                self.lost_events += 1
        row["pose"] = {k: round(v, 4) for k, v in as_pose(*self.pose).items()}
        row["lost"] = self.lost
        return row

    def keyframe_clouds(self):
        """The tracking keyframes' points, each with its tracked pose in the stop's frame (the map picture fuses them).
        -> [{'seq', 'dx_m', 'dy_m', 'yaw_deg_ccw', 'points': (N, 2) array in the keyframe sweep's own frame}]"""
        return [{"seq": seq, **as_pose(*pose), "points": pts} for seq, pose, pts in list(self.kf_clouds)]

    def state(self):
        return {"pose": as_pose(*self.pose), "lost": self.lost, "lost_events": self.lost_events,
                "processed": self.processed, "ok": self.ok, "keyframes": len(self.keyframes),
                "last_ok_seq": self.last_ok_seq, "keyframe_seq": self.kf.seq}


def verify_endpoint(prev_sweep, final_sweep, tracker=None, max_translation_m=None):
    """The final stationary sweep against the previous stop (tracked pose as the guess), else against the latest
    tracking keyframe composed with its tracked pose. -> result dict (status estimated|unknown, method, attempts)."""
    t_start = time.perf_counter()
    cur = points(final_sweep)
    guess = None
    tstate = tracker.state() if tracker is not None else None
    if tracker is not None and tracker.ok > 0 and not tracker.lost:
        guess = tracker.pose
    direct = match(Reference(prev_sweep), cur, guess, max_translation_m)
    result = {"tracking": tstate, "guess": None if guess is None else as_pose(*guess), "direct": _strip(direct)}
    if direct["status"] == "estimated":
        result.update(_pose_fields(direct), status="estimated", method="direct: final sweep vs previous stop"
                      + (" (from the tracked guess)" if direct["source"] == "tracked guess" else " (coarse search)"))
        _agreement(result, guess)
        result["ms"] = round(1000 * (time.perf_counter() - t_start), 1)
        return result
    if tracker is not None and tracker.ok > 0 and not tracker.lost and tracker.kf.seq != tracker.stop_seq:
        local = match(tracker.kf, cur, tracker.rel, max_translation_m)
        result["local"] = _strip(local)
        if local["status"] == "estimated":
            yaw, t = compose(tracker.kf_pose, (local["best"]["yaw"], local["best"]["t"]))
            p = as_pose(yaw, t)
            result.update(status="estimated", method=f"via the local map: final sweep vs tracking keyframe #{tracker.kf.seq}, "
                          f"composed with its tracked pose ({len(tracker.keyframes) - 1} keyframe(s) from the stop)",
                          **p, overlap_fwd=local["overlap_fwd"], overlap_rev=local["overlap_rev"],
                          overlap_fraction=local["overlap_fraction"], match_error_m=local["match_error_m"],
                          direct_failed=direct.get("failed"))
            _agreement(result, guess)
            result["ms"] = round(1000 * (time.perf_counter() - t_start), 1)
            return result
    why = direct.get("reason") or "no match"
    if tracker is None:
        why_t = "no intermediate tracking"
    elif tracker.lost:
        why_t = f"tracking lost ({tracker.fails} consecutive failed matches)"
    elif tracker.ok == 0:
        why_t = "no tracked intermediate sweep"
    else:
        why_t = "tracked"
    result.update(status="unknown", method="none", failed=direct.get("failed"),
                  reason=f"{why} [{why_t}]", displacement_m=None, dx_m=None, dy_m=None, yaw_deg_ccw=None)
    result["ms"] = round(1000 * (time.perf_counter() - t_start), 1)
    return result


def _strip(m):
    return {k: v for k, v in m.items() if k != "best"}


def _pose_fields(m):
    return {k: m[k] for k in ("dx_m", "dy_m", "yaw_deg_ccw", "displacement_m", "overlap_fwd", "overlap_rev",
                              "overlap_fraction", "match_error_m")}


def _agreement(result, guess):
    if guess is None:
        return
    g = as_pose(*guess)
    result["tracked_vs_final"] = {"dt_m": round(math.hypot(result["dx_m"] - g["dx_m"], result["dy_m"] - g["dy_m"]), 4),
                                  "dyaw_deg": round(abs(((result["yaw_deg_ccw"] - g["yaw_deg_ccw"]) + 180) % 360 - 180), 2)}
