"""Three-hour campaign 2026-12-09 (SIMULATION ONLY, Mac): shared pieces for the two training branches.

Diagnosis (overnight FINAL / DEV rows at 1.839 kg, diag_c3.json):
  V13.2 7000k  extra stress stops = HEADING watchdog during STEADY walking (3-10 s), under delay / grip / IMU roll; pitch gain is real.
  V19.2 kids   extra TILT stops = combined roll ~11 deg + pitch ~11-12 deg, mostly in the FIRST SECOND of the initial walk (Pi ramp start);
               braking fine, restart-from-standing failures rare (none in its first second).
  symmetry     step-length L-R predicts final heading (r -0.66..-0.76, all 4 models); lift L-R predicts signed lateral offset (r +0.25..+0.52);
               stance-time share weak / inconsistent (the overnight w_sym target); no asymmetry measure is larger before failures.

Training physics: the measured 1.839 kg robot = V7 placement at 1.76 kg (x0.98-1.02 as before) + the 79 g converter block merged into the
torso. The converter position is ESTIMATED (CAD torso CoM); training jitters it per episode (+-15 mm forward, +-10 mm lateral, +-40 mm
vertical) so no policy relies on the exact estimate, and the lateral jitter is symmetric (no fixed steering bias).
Pi protections: the env's own stops (15 deg total tilt <= the Pi rule's 15.0-15.5 boundary, rotation 3 rad/s, heading 20 deg, joint lag,
target step) stay exactly as before; the Pi rule's margin is additionally shaped (V19 branch). Evaluation uses the exact Pi rule.
Stress randomization (per episode, p_stress): IMU mounting roll +-(0.5-2.5) deg (both signs), IMU pitch +(0.5-2.5) deg, +10-25 ms bus dead time.
Shaping (all direction-neutral: absolute values only, no fixed steering correction):
  heading   w_head * c2(|heading|, 6, 18 deg) per tick (V13 branch: the extra stops are slow steady-walk heading growth)
  margin    w_margin * c2(4 - Pi-rule margin, 0, 4) per tick, x early_x during the first 2 s (V19 branch: first-second roll+pitch tilt)
  step sym  w_step * c2(|L-R| / mean step, 0.15, 0.6) at each touchdown after 1.5 s (mild; supported by r -0.7 with heading)
  lift sym  w_lift * c2(|L-R| / mean lift, 0.2, 0.7) at each touchdown after 1.5 s (mild; supported by r +0.3..+0.5 with lateral offset)
"""
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PKG = HERE.parents[1]
OVN = PKG / 'experiments' / 'overnight_20261208'
for p in (str(OVN), str(PKG / 'experiments' / 'walk_v22' / 'v22'), str(PKG / 'experiments' / 'walk_v13_2' / 'v132'),
          str(PKG / 'experiments' / 'walk_v19_2' / 'v192'), str(PKG / 'experiments' / 'walk_v16' / 'v16')):
    if p not in sys.path:
        sys.path.insert(0, p)

RUNS = HERE / 'runs'
RES = HERE / 'results'
CONV_JITTER_M = (0.015, 0.010, 0.040)          # +- per axis (forward, lateral, up): the estimate's uncertainty, made explicit
STRESS_P = 0.5
BRANCHES = {
    'v13_3_robust': {'family': 'v13', 'parent': PKG / 'experiments/walk_v13_2/runs/v132_strait_improved/best/v13_2_strait_improved_7000k',
                     'parent_label': 'v13.2_strait_improved@7000k', 'ref_label': 'v13_cl_str_4000k',
                     'shape': {'w_head': 0.05, 'w_margin': 0.03, 'early_x': 1.0, 'w_step': 0.05, 'w_lift': 0.03}, 'seed': 28300000},
    'v19_4_startup': {'family': 'v19', 'parent': PKG / 'experiments/walk_v19_2/runs/v192_straiter_sym/best/v19_2_straiter_sym_3000k',
                      'parent_label': 'v19.2_straiter_sym@3000k', 'ref_label': 'v19_sess_w6000k',
                      'shape': {'w_head': 0.02, 'w_margin': 0.10, 'early_x': 2.5, 'w_step': 0.05, 'w_lift': 0.03}, 'seed': 28310000},
}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def dumps(o):
    return json.dumps(o, indent=1, default=float)


def c2(x, free, full):
    return min(1.0, (max(0.0, x - free) / max(full - free, 1e-9)) ** 2)


def _apply_at(E, MV, inner, env, name, target_kg):
    """V7 placement, then the 79 g converter block at E.CONV['pos_robot_m'] (same arithmetic as evalc.install_converter)."""
    import mujoco
    from blue_bot_rl import robot as R
    info = MV._c3_inner_v7(env, name, target_kg)        # the V7 placement (1.76 kg target, then x0.98-1.02)
    if name not in E.PLACEMENTS:
        return info
    m, d, root = env.model, env.data, env.root
    pos_b = R.BODY_FROM_ROBOT @ np.asarray(E.CONV['pos_robot_m'])
    sz = E.CONV['size_m']
    size_b = np.abs(R.BODY_FROM_ROBOT @ np.array([sz[0], sz[1], sz[2]]))
    MV._merge(m, root, [(E.CONV['kg'], pos_b, size_b)])
    mujoco.mj_setConst(m, d)
    old_w = env.weight
    env.weight = float(m.body_subtreemass[root] * -m.opt.gravity[2])
    kk = env.weight / old_w
    tr = env.tracker
    tr.unload, tr.load, tr.slip_load = tr.unload * kk, tr.load * kk, tr.slip_load * kk
    env.nominal.update({'mass': m.body_mass.copy(), 'inertia': m.body_inertia.copy(), 'ipos': m.body_ipos.copy()})
    mujoco.mj_forward(m, d)
    return dict(info, mass_kg=float(m.body_subtreemass[root]), converter_kg=E.CONV['kg'], converter_pos_robot_m=list(E.CONV['pos_robot_m']))


def install_1839():
    """converter (jittered) on top of the V7 placement, in this process. Idempotent."""
    import evalc as E
    import mass_variants as MV
    if getattr(MV, '_c3_installed', False):
        return MV
    if not hasattr(MV, '_c3_inner_v7'):
        MV._c3_inner_v7 = MV.apply if not getattr(MV, '_conv_installed', False) else None
    if MV._c3_inner_v7 is None:
        raise RuntimeError('evalc converter already installed in this process; install_1839 must run first')

    def apply(env, name, target_kg=MV.TARGET_KG):
        rng = getattr(env, 'np_random', None)
        base = (0.0117, -0.0001, 0.3592)
        if rng is not None:
            E.CONV['pos_robot_m'] = tuple(b + float(rng.uniform(-s, s)) for b, s in zip(base, CONV_JITTER_M))
        try:
            return _apply_at(E, MV, None, env, name, target_kg)
        finally:
            E.CONV['pos_robot_m'] = base
    MV.apply = apply
    MV._c3_installed = True
    return MV


class C3Mixin:
    """per-tick measurement (evalc.Meter: Pi rule, per-foot touchdowns) + stress randomization + direction-neutral shaping."""

    def _c3_init(self, shape):
        self.c3_shape = dict(shape)

    def _c3_reset(self):
        import evalc as E
        e = self.env
        rng = self.np_random
        self.c3_stress = 'none'
        if rng.uniform() < STRESS_P:
            k = int(rng.integers(3))
            if k == 0:
                v = float(rng.uniform(0.5, 2.5)) * (1 if rng.uniform() < 0.5 else -1)
                E.apply_stress(e, {'imu_roll': v})
                self.c3_stress = f'imu_roll{v:+.1f}'
            elif k == 1:
                v = float(rng.uniform(0.5, 2.5))
                E.apply_stress(e, {'imu_pitch': v})
                self.c3_stress = f'imu_pitch{v:+.1f}'
            else:
                v = float(rng.uniform(0.010, 0.025))
                E.apply_stress(e, {'dead_s': v})
                self.c3_stress = f'dead+{1000 * v:.0f}ms'
        self.c3_M = E.Meter(e)
        self.c3_n = 0
        self.c3_cost = {'head': 0.0, 'margin': 0.0, 'step': 0.0, 'lift': 0.0}
        self.c3_nsteps = [0, 0]

    def _c3_step(self):
        S, M = self.c3_shape, self.c3_M
        self.c3_n += 1
        t = self.c3_n * 0.02
        M.tick(t)
        T = M.T
        extra = 0.0
        h = abs(T['h'][-1])
        p = S['w_head'] * c2(h, 6.0, 18.0)
        margin = T['bound'][-1] - T['tilt'][-1]
        q = S['w_margin'] * c2(4.0 - margin, 0.0, 4.0) * (S['early_x'] if t < 2.0 else 1.0)
        self.c3_cost['head'] += p
        self.c3_cost['margin'] += q
        extra -= p + q
        for leg in (0, 1):
            if len(M.steps[leg]) > self.c3_nsteps[leg]:              # new touchdown of this leg
                self.c3_nsteps[leg] = len(M.steps[leg])
                if t > 1.5 and M.steps[1 - leg] and M.lift[1 - leg]:
                    a, b = M.steps[leg][-1], M.steps[1 - leg][-1]
                    sa = abs(a - b) / max(0.5 * (abs(a) + abs(b)), 0.01)
                    la, lb = M.lift[leg][-1], M.lift[1 - leg][-1]
                    sl = abs(la - lb) / max(0.5 * (abs(la) + abs(lb)), 0.004)
                    ps = S['w_step'] * c2(sa, 0.15, 0.6)
                    pl = S['w_lift'] * c2(sl, 0.2, 0.7)
                    self.c3_cost['step'] += ps
                    self.c3_cost['lift'] += pl
                    extra -= ps + pl
        return extra

    def _c3_info(self):
        M = self.c3_M
        s = M.summary(self.c3_n * 0.02)
        return {'stress': self.c3_stress, 'cost': dict(self.c3_cost), 'dist_m': s['dist_m'], 'lat_m': s['lat_end_m'], 'head_deg': s['head_end_deg'],
                'above_adj': s['above_s'], 'rule_fault': M.rule_fault is not None, 'margin_min': s['rule_margin_min_deg'], 'foot': s['foot'],
                'mass_kg': float(self.env.model.body_subtreemass[self.env.root]),
                'conv_pos_m': (getattr(self.env, 'mass_info', {}) or {}).get('converter_pos_robot_m')}
