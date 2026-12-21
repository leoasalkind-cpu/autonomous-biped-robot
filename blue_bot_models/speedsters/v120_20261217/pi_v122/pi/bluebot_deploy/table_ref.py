"""V122 run walker (2026-12-17): the teacher's joint table as the reference of the 50 Hz WalkController. NumPy only, no hardware.

V122 (speedsters/v120_20261217, train_v120.py) learned to copy teacher A7 (a 45 cm/s run built from the Muybridge photo) in the
simulator RunImitEnv (imit120.py), which differs from the walkers' training env in exactly one place: the reference is the teacher's
joint table at the gait phase + 80 ms (ExpertReference) instead of SteppingReference, and the gait clock runs at the teacher's period
(0.7 s). Observation, actor, residual filter (0.6), residual scale (0.25) and the TRAINING-limit clip are the deployed pipeline
(controller.WalkController), unchanged. Only the knee upper limit is wider (85 deg, as trained; the user's 12-17 knee recording:
left 104.2 / right 113.0 deg by hand).

A walker folder holding run_table.json is a 'table walker'. It runs only through ppo_run_v122.py; ppo_suspended_test.py does not list it.
    run_table.json: q (bins x 8, rad, controller joint order), period_s, lead_s, knee_hi_deg, knee_permitted_deg {left, right},
                    command_mps, command_step, phase0, actor_sha256, source
"""
import copy
import dataclasses
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .controller import WalkController

TABLE_FILE = 'run_table.json'
KNEES = (('left', 2), ('right', 6))                 # physical order index of each knee


def is_table_bundle(walker_dir):
    return (Path(walker_dir) / TABLE_FILE).exists()


def load_table(walker_dir):
    d = Path(walker_dir)
    T = json.loads((d / TABLE_FILE).read_text())
    T['q'] = np.asarray(T['q'], float)
    if T['q'].ndim != 2 or T['q'].shape[1] != 8 or T['q'].shape[0] < 16 or not np.all(np.isfinite(T['q'])):
        raise SystemExit(f'{d / TABLE_FILE}: q must be a finite (bins >= 16) x 8 table')
    if not 0.2 <= float(T['period_s']) <= 2.0 or not 0.0 <= float(T['lead_s']) <= 0.2:
        raise SystemExit(f'{d / TABLE_FILE}: period_s / lead_s out of range')
    sha = hashlib.sha256((d / 'actor.npz').read_bytes()).hexdigest()
    if sha != T['actor_sha256']:
        raise SystemExit(f'{d}: actor.npz sha256 {sha[:12]} does not match run_table.json ({T["actor_sha256"][:12]}): refused')
    return T


def at(A, phase):
    """the simulator's interpolation (imit120.at): linear between bin centres, periodic"""
    nb = A.shape[0]
    x = (phase % 1.0) * nb - 0.5
    i0 = int(math.floor(x))
    f = x - i0
    return (1.0 - f) * A[i0 % nb] + f * A[(i0 + 1) % nb]


class TableReference:
    """stands in for SteppingReference (imit120.ExpertReference): targets = teacher q at phase + lead / period"""

    def __init__(self, T):
        self.q = np.asarray(T['q'], float)
        self.period = float(T['period_s'])
        self.lead = float(T['lead_s'])

    def targets(self, phase, speed=None, t=0.0, amplitude=1.0):
        return at(self.q, phase + self.lead / self.period).copy()


class TableWalkController(WalkController):
    """WalkController with the teacher table as the reference and the teacher's period as the gait clock."""

    def __init__(self, cfg, actor, T):
        super().__init__(cfg, actor)
        self.table = T
        self.ref = TableReference(T)
        self.params = dataclasses.replace(self.params, period=float(T['period_s']))
        self.ref_amp = float(T['ref_amp_obs'])      # the observation's ref_amp entry as trained (1.0); the table ignores amplitude


def widen_cfg(cfg, T):
    """this walker's controller config: knee upper limit = the trained knee limit (training + controller limits). Copy; the shared
    deploy_config.json is not touched."""
    c = copy.deepcopy(cfg)
    kh = math.radians(float(T['knee_hi_deg']))
    for key in ('training_limits_rad', 'controller_limits_rad'):
        if key in c:
            for _, j in KNEES:
                c[key][j][1] = max(float(c[key][j][1]), kh)
    return c


def widen_hardware(sm, win, T):
    """THIS RUN ONLY, in memory: the two knees' servo-map training limit, permitted counts and motion window, so a knee target up to
    knee_hi_deg reaches the servo. The permitted counts are widened to the user's measured bend minus margin (knee_permitted_deg),
    never past the servo command range 0..1000. Returns a record for the log."""
    kh_deg = float(T['knee_hi_deg'])
    rec = {'knee_hi_deg': kh_deg, 'knees': {}}
    for side, j in KNEES:
        sid = int(sm.ids[j])
        perm_deg = float(T['knee_permitted_deg'][side])
        if perm_deg < kh_deg:
            raise SystemExit(f'{side} knee: permitted {perm_deg} deg is below the trained knee limit {kh_deg} deg (refused)')

        def counts_at(deg):
            q = np.zeros(8)
            q[j] = math.radians(deg)
            return float(sm.rad_to_counts(q)[j])
        before = {'training_hi_deg': math.degrees(float(sm.hi[j])), 'permitted_counts': [int(x) for x in sm.perm_counts[j]],
                  'window_counts': list(win.by_id[sid])}
        sm.hi[j] = max(float(sm.hi[j]), math.radians(kh_deg))
        c_perm = int(np.clip(round(counts_at(perm_deg)), 0, 1000))
        c_bend_side = int(np.argmax([sm.sign[j] * (c - sm.neutral[j]) for c in sm.perm_counts[j]]))   # the endpoint with the larger angle
        pc = sm.perm_counts[j].copy()
        if sm.sign[j] * (c_perm - pc[c_bend_side]) > 0:
            pc[c_bend_side] = c_perm
        sm.perm_counts[j] = pc
        c_kh = counts_at(kh_deg)
        lo, hi = win.by_id[sid]
        pmin, pmax = float(pc.min()), float(pc.max())
        if sm.sign[j] > 0:
            hi = int(math.floor(min(max(hi, c_kh), pmax)))
        else:
            lo = int(math.ceil(max(min(lo, c_kh), pmin)))
        win.by_id[sid] = (lo, hi)
        after = {'training_hi_deg': math.degrees(float(sm.hi[j])), 'permitted_counts': [int(x) for x in sm.perm_counts[j]],
                 'window_counts': list(win.by_id[sid])}
        rec['knees'][side] = {'servo_id': sid, 'before': before, 'after': after, 'measured_minus_margin_deg': perm_deg}
    return rec
