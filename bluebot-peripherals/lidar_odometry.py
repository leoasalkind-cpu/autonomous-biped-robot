"""Compare two stationary BlueBot LD19 sweeps. Requires NumPy and SciPy.

estimate(previous, current) accepts the hub's {seq, ts, a, d} dictionaries.
CLI: python lidar_odometry.py PREVIOUS-lidar.csv CURRENT-lidar.csv
Output is the pose change of the scanner in the previous scanner's frame:
+x is its zero bearing, +y and positive yaw are counterclockwise. A displaced
mount can translate during a turn in place. This module never commands motion.
The search and quality thresholds are starting values for indoor trials.
"""
import argparse
import csv
import json
import math

import numpy as np
from scipy.spatial import cKDTree


def read_sweep(path):
    with open(path, newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("empty CSV")
    ids = {(row["sweep_seq"], row["sweep_completed_unix_s"]) for row in rows}
    if len(ids) != 1:
        raise ValueError("expected exactly one sweep per CSV")
    seq, ts = ids.pop()
    return {"seq": int(seq), "ts": float(ts),
            "a": [float(row["angle_deg_sensor_frame"]) for row in rows],
            "d": [float(row["distance_mm"]) for row in rows]}


def points(sweep):
    angles = np.asarray(sweep["a"], dtype=float)
    ranges = np.asarray(sweep["d"], dtype=float) / 1000.0
    if angles.ndim != 1 or angles.shape != ranges.shape:
        raise ValueError("angle and range arrays must be aligned")
    valid = np.isfinite(angles) & np.isfinite(ranges) & (ranges >= 0.08) & (ranges <= 12)
    angles = angles[valid] % 360
    ranges = ranges[valid]
    # One ray per degree keeps dense patches from dominating the alignment.
    bins = np.floor(angles).astype(int)
    _, idx = np.unique(bins, return_index=True)
    angle = -np.deg2rad(angles[idx])  # LD19 bearings increase clockwise.
    return ranges[idx, None] * np.column_stack((np.cos(angle), np.sin(angle)))


def rotation(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]])


def angle_difference(a, b):
    return math.atan2(math.sin(a - b), math.cos(a - b))


def unknown(reason, **quality):
    return {"status": "unknown", "reason": reason, "displacement_m": None,
            "dx_m": None, "dy_m": None, "yaw_deg_ccw": None, **quality}


def estimate(previous, current, *, max_translation_m=1.0):
    """Return a JSON-safe estimate or unknown. Match current into previous.

    Each input must be one full sweep captured while standing. Caller owns
    task identity, scan freshness, mounting calibration, and stop timing.
    max_translation_m bounds plausible displacement between adjacent stops.
    """
    try:
        times = [float(s["ts"]) for s in (previous, current)]
        if not all(map(math.isfinite, times)) or times[1] <= times[0]:
            return unknown("missing or unordered sweep times")
        if int(current["seq"]) <= int(previous["seq"]):
            return unknown("duplicate, reset or unordered sweep IDs")
        ref, cur = points(previous), points(current)
    except (ValueError, TypeError, KeyError, OverflowError) as exc:
        return unknown(f"invalid sweep: {exc}")
    if min(len(ref), len(cur)) < 40:
        return unknown("too few valid rays")

    # Use local line normals only across continuous surfaces. Reject jumps at
    # foreground edges and sharp corners, where a single tangent misleads ICP.
    left = ref - np.roll(ref, 1, axis=0)
    right = np.roll(ref, -1, axis=0) - ref
    lsize = np.linalg.norm(left, axis=1)
    rsize = np.linalg.norm(right, axis=1)
    smooth = ((lsize < 0.30) & (rsize < 0.30) &
              ((left * right).sum(axis=1) > 0.75 * lsize * rsize))
    if smooth.sum() < 35:
        return unknown("too few continuous surfaces")
    line = (left + right)[smooth]
    normals = np.column_stack((-line[:, 1], line[:, 0])) / np.linalg.norm(line, axis=1)[:, None]
    target = ref[smooth]
    tree = cKDTree(target)
    cur_tree = cKDTree(cur)
    ref_tree = cKDTree(ref)

    def fit(seed):
        yaw = seed
        trans = np.zeros(2)
        for iteration in range(35):
            rotated = cur @ rotation(yaw).T
            moved = rotated + trans
            dist, idx = tree.query(moved)
            good = dist < (0.65 if iteration < 6 else 0.20)
            if good.sum() < 30:
                return None
            n = normals[idx[good]]
            r = rotated[good]
            residual = ((moved[good] - target[idx[good]]) * n).sum(axis=1)
            jac = np.column_stack((n, r[:, 0] * n[:, 1] - r[:, 1] * n[:, 0]))
            weight = np.sqrt(np.minimum(1.0, 0.04 / np.maximum(np.abs(residual), 1e-9)))
            delta, _, rank, _ = np.linalg.lstsq(jac * weight[:, None], -residual * weight, rcond=None)
            if rank < 3:
                return None
            trans += delta[:2]
            yaw += delta[2]
            if np.linalg.norm(trans) > max_translation_m + 0.5:
                return None
            if iteration >= 6 and np.linalg.norm(delta) < 0.0005:
                break
        else:
            return None
        if np.linalg.norm(trans) > max_translation_m:
            return None
        # Constrain all three degrees of freedom using near surface matches.
        inlier = (dist[good] < 0.10) & (np.abs(residual) < 0.05)
        if inlier.sum() < 35:
            return None
        j = jac[inlier].copy()
        # Set the rotation column scale by scene radius for dimensionless conditioning.
        j[:, 2] /= max(0.1, float(np.median(np.linalg.norm(r[inlier], axis=1))))
        sv = np.linalg.svd(j, compute_uv=False)
        if sv[-1] < 0.055 * sv[0]:
            return None
        rot = rotation(yaw)
        forward = ref_tree.query(cur @ rot.T + trans)[0]
        reverse = cur_tree.query((ref - trans) @ rot)[0]
        overlap = min(float(np.mean(d < 0.10)) for d in (forward, reverse))
        if overlap < 0.65:
            return None
        # Symmetric truncated score penalizes unmatched parts of either sweep.
        score = float(np.mean([np.minimum(d, 0.20).mean() for d in (forward, reverse)]))
        return score, overlap, yaw, trans

    candidates = [candidate for seed in np.deg2rad(np.arange(-180, 180, 15))
                  if (candidate := fit(seed)) is not None]
    if not candidates:
        return unknown("low overlap, weak geometry, or motion outside search range")
    candidates.sort(key=lambda c: c[0])
    score, overlap, yaw, trans = candidates[0]
    quality = {"overlap_fraction": round(overlap, 3), "match_error_m": round(score, 4)}
    for other_score, _, other_yaw, other_trans in candidates[1:]:
        if other_score > score + 0.010:
            break
        if (np.linalg.norm(trans - other_trans) > 0.08 or
                abs(angle_difference(yaw, other_yaw)) > math.radians(8)):
            return unknown("multiple plausible alignments", **quality)
    return {"status": "estimated", "frame": "previous_lidar",
            "dx_m": float(trans[0]), "dy_m": float(trans[1]),
            "displacement_m": float(np.linalg.norm(trans)),
            "yaw_deg_ccw": math.degrees(angle_difference(yaw, 0)), **quality}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous_csv")
    parser.add_argument("current_csv")
    args = parser.parse_args()
    try:
        result = estimate(read_sweep(args.previous_csv), read_sweep(args.current_csv))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        result = unknown(f"could not read sweep: {exc}")
    print(json.dumps(result, indent=2, allow_nan=False))
