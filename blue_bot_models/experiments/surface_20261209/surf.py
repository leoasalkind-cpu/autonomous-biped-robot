"""Surface campaign 2026-12-09 (SIMULATION ONLY, Mac): parquet / medium grip / high grip / rug for children of v19_sess_w6000k.

Contact model as built (inspected 2026-12-09, results/contact_inspection.json): ground plane, both soles and both shoes all condim 3
(MuJoCo: sliding friction ONLY - the torsional 0.005 m and rolling 1e-4 coefficients exist but are INACTIVE at condim 3), solref (0.02 s, 1.0),
solimp (0.9, 0.95, 0.001 m), margin 0. The contact uses the larger coefficient of the two geoms. Episode sliding friction comes from the
env's randomization range (training default 0.5-1.2) or the evaluation's fixed mu (parquet 0.40-0.50, "mat" 0.725-1.2 in the overnight
harness). NO coefficient is measured: every surface value below is an ESTIMATE in simulator units.

What the simulator can represent (and how), applied identically to the ground and the four foot geoms:
  sliding grip          geom_friction[:,0] = mu (dimensionless)
  pivot resistance      condim 4 + geom_friction[:,1] = torsional coefficient (m; max torsional moment = coefficient x normal force)
  sole sinking / pile   softer contact: solref timeconst (s) larger + solimp width (m) wider -> the sole sinks a few mm under load
  pile height / toe catch  geom_margin on the ground (m): contact (and friction) begins this far ABOVE the floor, so a low-swinging toe
                        meets resistance before the nominal surface (a uniform pile; no individual fibres, loops or uneven tufts)
NOT representable here: fibre loops snagging a toe edge, direction-dependent pile, rug creep / bunching, compliant rug thickness variation.
"""
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PKG = HERE.parents[1]
OVN = PKG / 'experiments' / 'overnight_20261208'
C3D = PKG / 'experiments' / 'campaign_20261209'
for p in (str(OVN), str(C3D), str(PKG / 'experiments' / 'walk_v22' / 'v22'), str(PKG / 'experiments' / 'walk_v19_2' / 'v192'),
          str(PKG / 'experiments' / 'walk_v16' / 'v16')):
    if p not in sys.path:
        sys.path.insert(0, p)

RES = HERE / 'results'
RUNS = HERE / 'runs'
PARENT = PKG / 'experiments/night_v19/runs/w19_20261206/C_L125/checkpoints/checkpoint_6000k'      # = v19_sess_w6000k walk policy
PARENT_LABEL = 'v19_sess_w6000k'
DEFAULT = {'condim': 3, 'torsion': 0.005, 'solref': (0.02, 1.0), 'solimp_width': 0.001, 'margin': 0.0}
STALL_DIST_M = 0.10            # a 10 s walk that ends upright, unstopped, with < 10 cm forward progress = STALL (counted apart from falls / watchdog)
RESTART_STALL_M = 0.05         # 5 s restart walk with < 5 cm


def spec(name, mu, condim=3, torsion=0.005, solref_t=0.02, solimp_w=0.001, margin=0.0):
    return {'name': name, 'mu': list(mu) if isinstance(mu, (list, tuple)) else [mu, mu], 'condim': int(condim), 'torsion': float(torsion),
            'solref_t': float(solref_t), 'solimp_w': float(solimp_w), 'margin': float(margin)}


PARQUET = spec('parquet', (0.40, 0.50))
# parent sweep (estimates; chosen to step sliding grip first, then pivot resistance, then pile / sinking)
SWEEP = [PARQUET,
         spec('slide_0.8', (0.75, 0.85)), spec('slide_1.2', (1.15, 1.25)), spec('slide_1.6', (1.55, 1.65)), spec('slide_2.0', (1.95, 2.05)),
         spec('pivot_1.2_t0.01', (1.15, 1.25), 4, 0.01), spec('pivot_1.2_t0.03', (1.15, 1.25), 4, 0.03), spec('pivot_1.6_t0.03', (1.55, 1.65), 4, 0.03),
         spec('pivot_1.6_t0.06', (1.55, 1.65), 4, 0.06),
         spec('mat_soft_a', (1.15, 1.25), 4, 0.03, 0.03, 0.002, 0.0), spec('mat_soft_b', (1.55, 1.65), 4, 0.03, 0.04, 0.003, 0.0),
         spec('mat_soft_c', (1.55, 1.65), 4, 0.04, 0.06, 0.005, 0.0),
         spec('rug_soft', (1.55, 1.65), 4, 0.03, 0.05, 0.004, 0.0), spec('rug_pile3', (1.55, 1.65), 4, 0.03, 0.05, 0.004, 0.003),
         spec('rug_pile6', (1.95, 2.05), 4, 0.05, 0.06, 0.006, 0.006)]


def geoms(e):
    import mujoco
    m = e.model
    gid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, 'ground')]
    for leg in range(2):
        gid += list(e.foot_geoms[leg])
    return [g for g in gid if g >= 0]


def apply_surface(e, s):
    """BEFORE reset: contact dimension, torsion (in the env's nominal friction so the per-episode restore keeps it), softness, pile margin.
    Sliding mu is set by the caller through the randomization range / evaluation mu (the env rescales column 0 at reset)."""
    m = e.model
    G = geoms(e)
    for g in G:
        m.geom_condim[g] = s['condim']
        e.nominal['friction'][g, 1] = s['torsion']
        base = getattr(e, '_base', None)                  # the mass wrapper restores nominal from this copy at every reset
        if base is not None and 'friction' in base.get('nominal', {}):
            base['nominal']['friction'][g, 1] = s['torsion']
        m.geom_friction[g, 1] = s['torsion']
        m.geom_solref[g] = (s['solref_t'], 1.0)
        m.geom_solimp[g, 2] = s['solimp_w']
    m.geom_margin[G[0]] = s['margin']                      # ground only: pile height above the nominal floor


def draw_mu(s, seed):
    lo, hi = s['mu']
    return float(np.random.default_rng([int(seed), 222, int(1000 * lo)]).uniform(lo, hi))


# ------------------------------------------------------------------ measurement (evalc.Meter + surface / startup / toe / pivot extras)
def meter_class():
    import evalc as E

    class MeterS(E.Meter):
        def __init__(self, e):
            super().__init__(e)
            import mujoco
            self.k = {'early_pitch': -90.0, 'early_roll': 0.0, 'early_tilt': 0.0, 'early_margin': 99.0, 'apex_mm': [[], []], 'cur': [None, None],
                      'scuff_events': [0, 0], 'pivot_deg': [0.0, 0.0], 'stance_s': [0.0, 0.0],
                      'yaw_prev': [None, None], 'x_hist': []}
            self._mj = mujoco
            self.margin = float(e.model.geom_margin[geoms(e)[0]])

        def _foot_yaw(self, leg):
            R = self.e.data.xmat[self.e.foot_bodies[leg]].reshape(3, 3)
            return math.atan2(R[1, 0], R[0, 0])

        def tick(self, t):
            super().tick(t)
            e, K, T = self.e, self.k, self.T
            if t <= 2.0 + 1e-9:
                K['early_pitch'] = max(K['early_pitch'], T['pitch'][-1])
                K['early_roll'] = max(K['early_roll'], abs(T['roll'][-1]))
                K['early_tilt'] = max(K['early_tilt'], T['tilt'][-1])
                K['early_margin'] = min(K['early_margin'], T['bound'][-1] - T['tilt'][-1])
            pts, _ = e.soles()
            loads = e.foot_forces() / max(float(e.weight), 1e-6)
            for leg in (0, 1):
                z = 1000 * (float(pts[leg][2]) - self.margin)                       # lowest sole point, mm above the pile top (= floor without pile)
                if loads[leg] <= 0.05:                                                # unloaded: swing
                    c = K['cur'][leg]
                    K['cur'][leg] = [1, z] if c is None else [c[0] + 1, max(c[1], z)]
                    K['yaw_prev'][leg] = None
                else:
                    c = K['cur'][leg]
                    if c is not None and c[0] >= 3 and t > 0.5:                      # a swing of >= 60 ms just ended
                        K['apex_mm'][leg].append(c[1])
                        K['scuff_events'][leg] += int(c[1] < 3.0)                     # never cleared 3 mm: dragged / caught step
                    K['cur'][leg] = None
                    if loads[leg] > 0.3:
                        y = self._foot_yaw(leg)
                        if K['yaw_prev'][leg] is not None:
                            K['pivot_deg'][leg] += abs(math.degrees((y - K['yaw_prev'][leg] + math.pi) % (2 * math.pi) - math.pi))
                        K['yaw_prev'][leg] = y
                        K['stance_s'][leg] += 0.02

        def summary(self, t_end):
            out = super().summary(t_end)
            K, T = self.k, self.T
            med = lambda v: float(np.median(v)) if v else None  # noqa: E731
            x = T['x']
            out['surf'] = {'early_2s': {'peak_pitch_deg': K['early_pitch'], 'peak_abs_roll_deg': K['early_roll'], 'peak_tilt_deg': K['early_tilt'],
                                        'min_rule_margin_deg': K['early_margin'], 'dist_m': self.at('x', 2.0)},
                           'swing_apex_clear_mm': {nm: med(K['apex_mm'][leg]) for leg, nm in ((0, 'phys_left'), (1, 'phys_right'))},
                           'swings': {nm: len(K['apex_mm'][leg]) for leg, nm in ((0, 'phys_left'), (1, 'phys_right'))},
                           'scuff_events': {nm: K['scuff_events'][leg] for leg, nm in ((0, 'phys_left'), (1, 'phys_right'))},
                           'pivot_deg_per_stance_s': {nm: (K['pivot_deg'][leg] / K['stance_s'][leg] if K['stance_s'][leg] > 0 else None)
                                                      for leg, nm in ((0, 'phys_left'), (1, 'phys_right'))},
                           'dist_2_to_10_m': (x[-1] - (self.at('x', 2.0) or 0.0)) if x else None}
            return out
    return MeterS


def run_surf(task):
    """one evalc V19 session (walk 10 s -> brake -> hold 3 s -> Walk_Forward 5 s -> brake -> hold 2 s) on the task's surface."""
    import torch as th
    th.set_num_threads(1)
    import evalc as E
    s = task['surf']
    E.Meter = meter_class() if not getattr(E.Meter, '_surf', False) else E.Meter
    E.Meter._surf = True
    E.mu_for = lambda surface, seed, scale=1.0: scale * draw_mu(s, seed)
    env = E._env19()
    apply_surface(env.env, s)
    row = E.run19(task)
    walk_ok = not (row['stop'] and row['stop_t'] <= E.WALK_S + 0.02 + 1e-9)
    row['stall'] = bool(walk_ok and row['dist_m'] < STALL_DIST_M)
    rs = row.get('restart') or {}
    row['restart_stall'] = bool(row.get('restart_reached') and rs.get('walk_completed') and (rs.get('dist_m') or 0) < RESTART_STALL_M)
    row['surf_spec'] = s
    return row
