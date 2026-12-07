"""turn_compare_v1 shared simulation pieces (SIMULATION ONLY; never talks to the robot).

* PLANT: turn_in_place_v1's TurnPlant, imported read-only (level floor, the six grip / servo cells, Pi IMU-yaw model, heading guard
  anchored to the start, every existing stop rule). The same plant runs all three candidates, so a (cell, seed) is the same robot,
  floor and IMU error for A, B and C.
* SEED BLOCKS (new, disjoint from every earlier block - TIP_TRAIN ends at 103.9M):
    CMP_DEV     probes, scripted calibration, A1 checkpoint re-check                        300.0M
    CMP_SELECT  B / C training gates and checkpoint selection                               301.0M
    CMP_FINAL   the fresh held-out comparison of A1 / B1 / C1 (and later A2 / B2 / C2)       302.0M   (reserved; nothing else reads it)
    ARC_TRAIN   B / C training episodes                                                     310.0M - 400.0M
* GEOMETRY: the intended arc, path deviation, endpoint error; the floor area the WHOLE robot sweeps (union of the top-down
  shadows of all 13 robot collision boxes, rasterised on a 2 mm grid in the start frame).
"""
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
PKG = EXP.parents[1]
TIP = PKG / 'experiments' / 'turn_in_place_v1'
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(TIP / 'tip') not in sys.path:
    sys.path.append(str(TIP / 'tip'))              # read-only turn_in_place_v1 modules, after this folder's own
import tip_sim as TSIM  # noqa: E402

TurnPlant = TSIM.TurnPlant
CELL_NAMES = TSIM.CELL_NAMES
CELLS = TSIM.CELLS
SEEDS = {'CMP_DEV': 300_000_000, 'CMP_SELECT': 301_000_000, 'CMP_FINAL': 302_000_000, 'ARC_TRAIN': 310_000_000}
TRAIN_SPAN = 90_000_000
RADII = {'B': 0.20, 'C': 0.30}
GRID_M = 0.002
wrap = TSIM.wrap


def seed_list(name, cell, n, offset=0):
    base = SEEDS[name] + 1000 * CELL_NAMES.index(cell) + offset
    return list(range(base, base + n))


# ---------------------------------------------------------------------- intended arc (start frame: x forward, y left)
def arc_point(R, phi):
    """torso position on the arc after turning phi (signed, rad)."""
    s = 1.0 if phi >= 0 else -1.0
    return np.array([R * math.sin(abs(phi)), s * R * (1.0 - math.cos(abs(phi)))])


def arc_polyline(R, A, n=200):
    return np.array([arc_point(R, A * i / (n - 1)) for i in range(n)])


def dist_to_polyline(p, poly):
    a, b = poly[:-1], poly[1:]
    ab = b - a
    t = np.clip(np.einsum('ij,ij->i', p - a, ab) / np.maximum(np.einsum('ij,ij->i', ab, ab), 1e-18), 0.0, 1.0)
    q = a + t[:, None] * ab
    return float(np.min(np.linalg.norm(q - p, axis=1)))


def to_start_frame(xy, xy0, yaw0):
    c, s = math.cos(yaw0), math.sin(yaw0)
    d = np.asarray(xy, float) - xy0
    return np.array([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]]).T


# ---------------------------------------------------------------------- swept floor area
class Sweep:
    """union of the top-down shadow of every robot box geom, start frame, 2 mm cells. add() every few ticks."""
    HALF = 0.70                                         # grid half-width [m] (robot + any arc up to 90 deg at 30 cm)

    def __init__(self, plant, xy0, yaw0):
        from PIL import Image, ImageDraw
        m = plant.env.model
        self.geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] != 0]
        self.size = m.geom_size[self.geoms].copy()
        self.n = int(round(2 * self.HALF / GRID_M))
        self.img = Image.new('1', (self.n, self.n), 0)
        self.draw = ImageDraw.Draw(self.img)
        self.xy0, self.yaw0, self.plant = np.asarray(xy0, float), float(yaw0), plant
        self.corner = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
        self.first = None

    def _px(self, P):
        return [((x + self.HALF) / GRID_M, (self.HALF - y) / GRID_M) for x, y in P]

    def add(self):
        d = self.plant.env.data
        for k, g in enumerate(self.geoms):
            R = d.geom_xmat[g].reshape(3, 3)
            w = d.geom_xpos[g] + (self.corner * self.size[k]) @ R.T
            P = to_start_frame(w[:, :2], self.xy0, self.yaw0)
            hull = _hull(P)
            self.draw.polygon(self._px(hull), fill=1, outline=1)
        if self.first is None:
            self.first = self.area_mm2()

    def mask(self):
        return np.asarray(self.img, bool)

    def area_mm2(self):
        return float(self.mask().sum()) * (1000 * GRID_M) ** 2

    def stats(self):
        M = self.mask()
        iy, ix = np.nonzero(M)
        if len(ix) == 0:
            return {}
        x = ix * GRID_M - self.HALF + GRID_M / 2
        y = self.HALF - iy * GRID_M - GRID_M / 2
        return {'swept_area_cm2': float(M.sum()) * (100 * GRID_M) ** 2, 'robot_area_cm2': (self.first or 0.0) / 100.0,
                'clearance_radius_mm': 1000 * float(np.max(np.hypot(x, y))),
                'extent_fwd_mm': 1000 * float(x.max()), 'extent_back_mm': -1000 * float(x.min()),
                'extent_left_mm': 1000 * float(y.max()), 'extent_right_mm': -1000 * float(y.min())}


def _hull(P):
    P = sorted(map(tuple, np.round(P, 6)))
    if len(P) <= 2:
        return P

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, hi = [], []
    for p in P:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(P):
        while len(hi) >= 2 and cross(hi[-2], hi[-1], p) <= 0:
            hi.pop()
        hi.append(p)
    return lo[:-1] + hi[:-1]
