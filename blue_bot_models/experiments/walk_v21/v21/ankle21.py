"""Measured ankle intervals for V21 simulations (SIMULATION ONLY).

Source: the two files written on the Pi by ankle_clearance_recorder.py (logs/ankle_clearance/ankle_clearance_left_id5_*.json and
..._right_id1_*.json; copy them to experiments/walk_v21/ankle_intervals/). Each file's proposed_interval.proposed_usable_rad (= the most
restrictive hand-measured repeat with the inward margin, intersected with the deployed controller limits and permitted counts) is applied to
the FINAL ankle target, i.e. the simulator's clip of q_ref + 0.25 * res_f (reference + learned residual / correction already combined),
by narrowing joint_lo / joint_hi of the physical-order ankle indices (3 = left ankle ID 5, 7 = right ankle ID 1; same indices in the
simulator and on the Pi). The other six joints keep their limits. The Pi's per-tick target-step limit (0.12 rad on all eight joints) is a
separate check and is not affected.
"""
import json
import math
from pathlib import Path

import numpy as np

ANKLE_IDX = {'left': 3, 'right': 7}
SERVO_ID = {'left': 5, 'right': 1}


def load_intervals(left_json, right_json):
    out = {}
    for side, p in (('left', left_json), ('right', right_json)):
        d = json.loads(Path(p).read_text())
        if int(d['servo_id']) != SERVO_ID[side] or int(d['physical_index']) != ANKLE_IDX[side]:
            raise ValueError(f'{p}: expected the {side} ankle (servo ID {SERVO_ID[side]}, index {ANKLE_IDX[side]}), got ID {d["servo_id"]}')
        P = d['proposed_interval']
        if not P.get('valid'):
            raise ValueError(f'{p}: proposed interval is empty')
        lo, hi = P['proposed_usable_rad']
        out[ANKLE_IDX[side]] = (float(lo), float(hi))
    return out


def latest_files(folder):
    f = Path(folder)
    L = sorted(f.glob('ankle_clearance_left_id5_*.json'))
    R = sorted(f.glob('ankle_clearance_right_id1_*.json'))
    return (L[-1], R[-1]) if L and R else (None, None)


class AnkleClamp:
    """install(env) narrows the inner env's ankle limits; per tick, record() logs the unconstrained target (q_ref + residual, before any clip),
    the commanded target (after the clip, = what the servo gets) and the achieved joint angle."""

    def __init__(self, intervals):
        self.iv = dict(intervals)
        self.orig = None

    def install(self, e):
        if self.orig is None:
            self.orig = (e.joint_lo.copy(), e.joint_hi.copy())
        lo, hi = self.orig[0].copy(), self.orig[1].copy()
        for i, (a, b) in self.iv.items():
            lo[i], hi[i] = max(lo[i], a), min(hi[i], b)
        e.joint_lo[:], e.joint_hi[:] = lo, hi
        self.reset()

    def uninstall(self, e):
        if self.orig is not None:
            e.joint_lo[:], e.joint_hi[:] = self.orig

    def reset(self):
        self.st = {i: {'raw': [], 'cmd': [], 'ach': []} for i in self.iv}

    def record(self, e):
        raw = np.asarray(e.v2.q_ref, float) + float(e.cfg2.residual.residual_scale) * np.asarray(e.v2.res_f, float)
        cmd = np.asarray(e.episode.target_buf[-1], float) if e.episode.target_buf else None
        ach = e.data.qpos[e.qpos_idx] - e.servo.joint_offset
        for i in self.iv:
            self.st[i]['raw'].append(float(raw[i]))
            if cmd is not None:
                self.st[i]['cmd'].append(float(cmd[i]))
            self.st[i]['ach'].append(float(ach[i]))

    def summary(self):
        out = {}
        for i, (lo, hi) in self.iv.items():
            S = self.st[i]
            raw, cmd, ach = (np.array(S[k]) for k in ('raw', 'cmd', 'ach'))
            if raw.size == 0:
                continue
            deg = math.degrees
            out['left' if i == 3 else 'right'] = {
                'interval_deg': [deg(lo), deg(hi)],
                'commanded_min_max_deg': [deg(cmd.min()), deg(cmd.max())] if cmd.size else None,
                'achieved_min_max_deg': [deg(ach.min()), deg(ach.max())],
                'unconstrained_min_max_deg': [deg(raw.min()), deg(raw.max())],
                'closest_to_lower_deg': {'commanded': deg(cmd.min() - lo) if cmd.size else None, 'achieved': deg(ach.min() - lo)},
                'closest_to_upper_deg': {'commanded': deg(hi - cmd.max()) if cmd.size else None, 'achieved': deg(hi - ach.max())},
                'unconstrained_ticks_beyond': {'lower': int((raw < lo).sum()), 'upper': int((raw > hi).sum()), 'ticks': int(raw.size)},
                'achieved_ticks_beyond': {'lower': int((ach < lo - 1e-9).sum()), 'upper': int((ach > hi + 1e-9).sum())}}
        return out
