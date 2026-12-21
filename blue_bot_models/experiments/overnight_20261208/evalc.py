#!/usr/bin/env python3
"""Overnight campaign 2026-12-08 - shared matched evaluation (SIMULATION ONLY, Mac).

Families (each child is compared only with its own parent, in the same harness, on the same starts):
  v13  V13 policies (v13_cl_str_4000k, v13.2_strait_improved): eval22 harness = V22Env eval mode, V13 stepping pattern, 1.76 kg, both cover
       placements, measured ankle window, Pi servo / bus / IMU model, every Pi protection (rotation 3 rad/s, heading 20 deg, joint lag 6 deg /
       0.6 s, target step 0.12 rad) + C13.push_state (the saved state V13 trained under). Walk = the first 10 s from the start of the Pi ramp.
  v19  V19 session walkers (v19_sess_w6000k walk policy = C_L125 6000k, v19.2_straiter): seq4 harness = the V19 session simulation
       (Pres4Env): walk 10 s at 0.025 m/s from the ramp start, then scripted Stop_and_Stand -> the frozen V17 S_hybrid_res stop (0.8 s handoff,
       k_post 0.15) -> hold 3 s; every protective stop; braking and standing scored separately from walking.
Both: the Pi's floor tilt rule (bluebot_deploy/tilt_rule.py copied read-only from the Pi, sha256 e7f5aa74...: boundary 15.0 deg + 0.5 deg x forward
share, cap 15.5) applied every tick on the simulated gravity vector (the env's own uniform tilt stop is raised to the 15.5 cap so the Pi rule
decides). 0.025 m/s command, Pi ramp 0.01 m/s^2. Nominal and stress conditions are reported separately.

Per walk: completed (no stop in the 10 s walk), stop reason + time (sim falls / broken hardware vs Pi watchdog reasons), forward distance at 10 s
(or at the stop) along the start line, signed lateral offset (+ = left of the start line) at 10 s and its max |.|, |offset| at gait-cycle ends,
heading (+ = left) at 1.5 s / 3 s / 10 s (= braking onset for v19), forward pitch raw (Pi formula) and offset-adjusted (+3.2 deg), median /
p95 / max, time above 13 / 14 / 15 deg (raw and offset-adjusted), total tilt max and Pi-rule margin, per physical foot: stance share, mean step
length at touchdown, foot-lift peak per swing (foot body above its lift-off height), stance slip speed. v19 adds braking: standing reached,
latency, request -> standing time, stopping distance, the V15 hold checks.
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PKG = HERE.parents[1]
for p in (str(PKG / 'experiments' / 'walk_v22' / 'v22'), str(PKG / 'experiments' / 'walk_v13_2' / 'v132'), str(PKG / 'experiments' / 'walk_v13_2' / 'pi_rule'),
          str(PKG / 'experiments' / 'turn_models' / 'turn_90_v4' / 't4')):
    if p not in sys.path:
        sys.path.insert(0, p)
from tilt_rule import TiltRule  # noqa: E402

RULE = TiltRule(15.0, 15.5)                    # floor_limits.json on the Pi (sha256 8e452059...): max_tilt_deg 15.0, max_forward_tilt_deg 15.5
OFFSET = 3.2                                   # measured standing offset robot vs sim (V13.2 shaping; reported separately)
WALK_S = 10.0
SURF = {'parquet': (0.4, 0.5), 'mat': (0.725, 1.2)}
PLACEMENTS = ('v7_shell', 'v7_cad')
STRESS = {'nominal': {}, 'grip_x0.8': {'mu_scale': 0.8}, 'delay_+20ms': {'dead_s': 0.02}, 'imu_roll_+2': {'imu_roll': 2.0},
          'imu_roll_-2': {'imu_roll': -2.0}, 'imu_pitch_+2': {'imu_pitch': 2.0}}


# ------------------------------------------------------------------ hardware mass model (2026-12-09 update)
# Measured walking configuration 1,839 g (user, 2026-12-09). The simulator's assembled robot was verified at 1.760 kg (torso subtree after the
# v7_shell / v7_cad placement, both families, both placements; per-seed randomization x0.95-1.05 per body, +-2 % total / torso acts on top).
# Difference 79 g = the converter replacement, modelled as ONE block merged into the torso at the controller shelf (no shelf geometry exists in
# the CAD model; position ESTIMATED = the CAD torso centre of mass, where the project's electronics have always been lumped):
CONV = {'kg': 0.079,
        'pos_robot_m': (0.0117, -0.0001, 0.3592),           # ESTIMATED (fwd, left, up) in the torso frame; = CAD torso CoM
        'size_m': (0.060, 0.040, 0.025),                   # ESTIMATED block (fwd, lateral, height)
        'estimated': ['pos_robot_m (all three coordinates)', 'size_m'],
        'measured': ['total 1.839 kg walking configuration (user, 2026-12-09)']}
MASSES = {'1.839': {'base_kg': 1.76, 'converter': True},       # PRIMARY: the current robot
          '1.760': {'base_kg': 1.76, 'converter': False}}      # original simulator mass (paired comparison, same seeds)
PRIMARY = '1.839'
_CONV = {'on': False}


def install_converter():
    """wraps mass_variants.apply (the V7 placements) IN MEMORY: when _CONV['on'], the 79 g converter block is merged into the torso after the
    placement, mass / inertia / CoM consistently (parallel-axis), and the env's weight-scaled contact thresholds follow (as V7's apply does)."""
    import mujoco
    import mass_variants as MV
    if getattr(MV, '_conv_installed', False):
        return MV
    from blue_bot_rl import robot as R
    inner = MV.apply
    pos_b = R.BODY_FROM_ROBOT @ np.asarray(CONV['pos_robot_m'])
    sz = CONV['size_m']
    size_b = np.abs(R.BODY_FROM_ROBOT @ np.array([sz[0], sz[1], sz[2]]))

    def apply(env, name, target_kg=MV.TARGET_KG):
        info = inner(env, name, target_kg)
        if not _CONV['on'] or name not in PLACEMENTS:
            return info
        m, d, root = env.model, env.data, env.root
        MV._merge(m, root, [(CONV['kg'], pos_b, size_b)])
        mujoco.mj_setConst(m, d)
        old_w = env.weight
        env.weight = float(m.body_subtreemass[root] * -m.opt.gravity[2])
        kk = env.weight / old_w
        tr = env.tracker
        tr.unload, tr.load, tr.slip_load = tr.unload * kk, tr.load * kk, tr.slip_load * kk
        env.nominal.update({'mass': m.body_mass.copy(), 'inertia': m.body_inertia.copy(), 'ipos': m.body_ipos.copy()})
        mujoco.mj_forward(m, d)
        whole = R.BODY_FROM_ROBOT.T @ (d.subtree_com[root] - d.xpos[root])
        return dict(info, mass_kg=float(m.body_subtreemass[root]), torso_kg=float(m.body_mass[root]), converter_kg=CONV['kg'],
                    whole_com_robot_mm=(1000 * whole).round(1).tolist())

    MV.apply = apply
    MV._conv_installed = True
    return MV


def set_mass(key):
    install_converter()
    _CONV['on'] = bool(MASSES[key]['converter'])
    return MASSES[key]['base_kg']


def mu_for(surface, seed, scale=1.0):
    lo, hi = SURF[surface]
    return scale * float(np.random.default_rng([int(seed), 111, list(SURF).index(surface)]).uniform(lo, hi))


def rot(axis, deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    if axis == 'x':
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def apply_stress(e, spec):
    """after reset: extra action delay (ticks), IMU mounting rotation (observation only)."""
    if spec.get('dead_s') and getattr(e, 'bus', None):           # bus dead time (the sim's command -> servo delay; Pi measured 70-90 ms response)
        e.bus = dict(e.bus, dead=float(e.bus['dead']) + float(spec['dead_s']))
    R = np.eye(3)
    if spec.get('imu_roll'):
        R = R @ rot('x', spec['imu_roll'])
    if spec.get('imu_pitch'):
        R = R @ rot('y', spec['imu_pitch'])
    if not np.allclose(R, np.eye(3)):
        e.domain.imu_tilt = R


class Meter:
    """per-tick measurements on the BlueBot env `e` (simulation truth + the Pi formulas on the simulated gravity vector)."""

    def __init__(self, e):
        self.e = e
        self.yaw0 = float(e.yaw())
        self.xy0 = e.data.qpos[0:2].copy()
        self.fwd = np.array([math.cos(self.yaw0), math.sin(self.yaw0)])
        self.lat = np.array([-self.fwd[1], self.fwd[0]])
        self.n = 0
        self.T = {k: [] for k in ('t', 'x', 'y', 'h', 'pitch', 'tilt', 'bound', 'roll')}
        self.stance = [0, 0]
        self.air = [None, None]
        self.lift = [[], []]
        self.steps = [[], []]
        self.slip = [[], []]
        self.fxy_prev = None
        self.ph_prev = None
        self.cyc_y = []
        self.rule_fault = None

    def tick(self, t):
        e = self.e
        self.n += 1
        d = e.data.qpos[0:2] - self.xy0
        x, y = float(d @ self.fwd), float(d @ self.lat)
        h = math.degrees((float(e.yaw()) - self.yaw0 + math.pi) % (2 * math.pi) - math.pi)
        g = e.gravity_robot()
        ev = RULE.evaluate(g)
        T = self.T
        for k, v in (('t', t), ('x', x), ('y', y), ('h', h), ('pitch', ev['pitch_deg']), ('tilt', ev['tilt_deg']), ('bound', ev['boundary_deg']), ('roll', ev['roll_deg'])):
            T[k].append(v)
        if self.rule_fault is None and ev['tilt_deg'] > ev['boundary_deg']:
            self.rule_fault = (t, ev['tilt_deg'], ev['boundary_deg'], ev['pitch_deg'], ev['roll_deg'])
        loads = e.foot_forces() / max(float(e.weight), 1e-6)
        fb = e.foot_bodies
        fxy = np.array([e.data.xpos[b][:2] for b in fb])
        fz = [float(e.data.xpos[b][2]) for b in fb]
        for leg in (0, 1):                                   # leg 0 = MJCF right chain = PHYSICAL LEFT
            on = loads[leg] > 0.05
            if on:
                self.stance[leg] += 1
                if self.fxy_prev is not None and loads[leg] > 0.3:
                    self.slip[leg].append(float(np.linalg.norm(fxy[leg] - self.fxy_prev[leg])) / 0.02)
                if self.air[leg] is not None:                 # touchdown
                    z0, zmax = self.air[leg]
                    self.lift[leg].append(zmax - z0)
                    self.steps[leg].append(float((fxy[leg] - fxy[1 - leg]) @ self.fwd))
                    self.air[leg] = None
            else:
                if self.air[leg] is None:
                    self.air[leg] = [fz[leg], fz[leg]]
                else:
                    self.air[leg][1] = max(self.air[leg][1], fz[leg])
        self.fxy_prev = fxy
        try:
            ph = float(e.phase()) % 1.0
            if self.ph_prev is not None and ph < self.ph_prev - 0.5 and t > 1.0:
                self.cyc_y.append(abs(y))
            self.ph_prev = ph
        except Exception:                                    # noqa: BLE001
            pass

    def at(self, k, ts):
        T = self.T
        if not T['t']:
            return None
        i = int(np.searchsorted(T['t'], ts - 1e-9))
        if i >= len(T['t']):
            return None
        return T[k][i]

    def summary(self, t_end):
        T = self.T
        p = np.asarray(T['pitch'])
        pa = p + OFFSET
        tl = np.asarray(T['tilt'])
        nt = max(len(p), 1)
        med = lambda a: float(np.median(a)) if len(a) else None  # noqa: E731
        foot = {}
        for leg, nm in ((0, 'phys_left'), (1, 'phys_right')):
            foot[nm] = {'stance_share': self.stance[leg] / nt, 'step_mm': (1000 * float(np.mean(self.steps[leg]))) if self.steps[leg] else None,
                        'lift_mm': (1000 * med(self.lift[leg])) if self.lift[leg] else None, 'n_steps': len(self.steps[leg]),
                        'slip_mmps': (1000 * float(np.mean(self.slip[leg]))) if self.slip[leg] else None}
        out = {'t_end': t_end, 'dist_m': T['x'][-1] if T['x'] else 0.0, 'lat_end_m': T['y'][-1] if T['y'] else 0.0,
               'lat_abs_max_m': float(np.max(np.abs(T['y']))) if T['y'] else 0.0, 'cycle_lat_abs_mean_m': float(np.mean(self.cyc_y)) if self.cyc_y else None,
               'head_1p5_deg': self.at('h', 1.5), 'head_3_deg': self.at('h', 3.0), 'head_end_deg': T['h'][-1] if T['h'] else None,
               'pitch_raw': {'median': med(p), 'p95': float(np.percentile(p, 95)) if len(p) else None, 'max': float(p.max()) if len(p) else None},
               'pitch_adj': {'median': med(pa), 'p95': float(np.percentile(pa, 95)) if len(pa) else None, 'max': float(pa.max()) if len(pa) else None},
               'above_s': {f'raw_{k}': 0.02 * int((p > k).sum()) for k in (13, 14, 15)} | {f'adj_{k}': 0.02 * int((pa > k).sum()) for k in (13, 14, 15)},
               'tilt_max': float(tl.max()) if len(tl) else None, 'rule_margin_min_deg': float(np.min(np.asarray(T['bound']) - tl)) if len(tl) else None,
               'roll_abs_max': float(np.max(np.abs(T['roll']))) if T['roll'] else None,
               'roll_signed_extremes': [float(np.min(T['roll'])), float(np.max(T['roll']))] if T['roll'] else None,
               'foot': foot}
        return out


def _classify(stop):
    if not stop:
        return None
    s = str(stop)
    return 'sim fall / broken' if s in ('fell', 'broke') or 'fell' in s else 'watchdog: ' + s


# ------------------------------------------------------------------ v13 family (eval22 harness, 10 s)
_E = {}


def _env13():
    if 'e13' not in _E:
        import common22 as C22
        C22.PI['tilt_deg'] = 15.5                            # env's uniform stop at the cap; the Pi rule (below) decides
        import eval22
        E = eval22.env()
        import common13 as C13
        C13.push_state(E)
        _E['e13'] = E
        _E['eval22'] = eval22
    return _E['e13']


def run13(task):
    E = _env13()
    ev22 = _E['eval22']
    P = ev22.pol(task['zip'])
    E.set_pattern('V13')
    E.set_eval_cmd(0.025)
    spec = STRESS[task['cond']]
    kg = set_mass(task.get('mass', '1.760'))
    E.set_eval(task['placement'], kg, 'pi', mu_for(task['surface'], task['seed'], spec.get('mu_scale', 1.0)), trace=False)
    o, _ = E.reset(seed=int(task['seed']))
    mass_real = float(E.env.model.body_mass[1:].sum())
    apply_stress(E.env, spec)
    M = Meter(E.env)
    stop, t = None, 0.0
    for k in range(int(round(WALK_S / 0.02))):
        a = P.predict(o[None], deterministic=True)[0][0]
        o, r, term, trunc, info = E.step(a)
        t = (k + 1) * 0.02
        M.tick(t)
        if M.rule_fault is not None:
            stop = 'tilt (Pi rule)'
            break
        if term or trunc:
            stop = E.m.get('stop') or ((info.get('v22') or {}).get('stop')) or 'ended'
            break
    out = {k: task[k] for k in ('label', 'family', 'seed', 'surface', 'placement', 'cond', 'set', 'zip')}
    out.update({'mass': task.get('mass', '1.760'), 'mass_kg_episode': mass_real, 'mass_info': dict(E.env.mass_info),
                'completed': stop is None, 'stop': stop, 'stop_class': _classify(stop), 'stop_t': None if stop is None else t,
                'rule_fault': M.rule_fault, **M.summary(t)})
    out['toe_apex_mm'] = {nm: (1000 * float(np.median(E.m['apex'][leg])) if E.m['apex'][leg] else None) for leg, nm in ((0, 'phys_left'), (1, 'phys_right'))}
    return out


# ------------------------------------------------------------------ v19 family (seq4 harness: walk 10 s -> Stop_and_Stand -> hold 3 s)
def _env19():
    if 'e19' not in _E:
        import seq4
        env = seq4.env_for('P50', 0.025)
        env.env.g['stop_tilt_deg'] = 15.5                    # env's uniform stop at the cap; the Pi rule (below) decides
        _E['e19'] = env
        _E['seq4'] = seq4
    return _E['e19']


RESTART = {'walk_s': 5.0, 'hold_s': 2.0}         # V19: after the 3 s standing hold, a fresh walk command from standing (seq4 soft restart = a new Pi
                                                 # WalkController from a standing hold), 5 s walk, Stop_and_Stand, 2 s hold


def run19(task):
    """walk 10 s -> Stop_and_Stand -> hold 3 s -> RESTART from the standing hold (walk 5 s) -> Stop_and_Stand -> hold 2 s, one continuous state.
    The first walk + braking are measured exactly as before (the restart only adds time after the first hold); the restart is scored separately."""
    import copy
    env = _env19()
    seq4 = _E['seq4']
    seq4.POLS['WCHILD'] = task['zip']
    seq = [{'kind': 'walkstop', 'v': 0.025, 't_stop': WALK_S, 'hold': 3.0, 'walk_drv': 'WCHILD', 'stop_drv': 'S17'},
           {'kind': 'walkstop', 'v': 0.025, 't_stop': RESTART['walk_s'], 'hold': RESTART['hold_s'], 'walk_drv': 'WCHILD', 'stop_drv': 'S17'}]
    spec = STRESS[task['cond']]
    c15 = seq4.C4.C17.cfg15()
    assert abs(float(c15['robot']['mass_kg']) - 1.76) < 1e-9, c15['robot']['mass_kg']
    kg = set_mass(task.get('mass', '1.760'))
    env.set_eval(task['placement'], kg, 'pi', mu_for(task['surface'], task['seed'], spec.get('mu_scale', 1.0)), trace=False)
    env.set_cmd(0.025)
    env.set_push(None)
    env.set_sequence(copy.deepcopy(seq))
    obs, _ = env.reset(seed=int(task['seed']))
    mass_real = float(env.env.model.body_mass[1:].sum())
    env.env.g['stop_tilt_deg'] = 15.5
    apply_stress(env.env, spec)
    M = Meter(env.env)
    M2 = None
    stop, t, info, phase = None, 0.0, {}, 'walk'
    walk_sum, req_head = None, None
    pk = {'stop': [0.0, -90.0], 'rwalk': [0.0, -90.0], 'rstop': [0.0, -90.0]}       # [max |roll|, max pitch] per phase
    t_r0, r_walk_sum = None, None
    while True:
        d = env.driver()
        k = 'walker' if d in ('W', 'W_STR', 'WCHILD') else ('stop' if d == 'S17' else 'turn')
        si = int(env.si)
        if si == 1 and k == 'walker' and M2 is None:
            M2 = Meter(env.env)                                  # restart line = position + heading at the restart (the Pi anchors heading there)
            t_r0 = env.t_off + float(env.env.episode.t)
            phase = 'rwalk'
        a = seq4.pol(d).predict(env.view(obs, k)[None], deterministic=True)[0][0]
        obs, _, term, trunc, info = env.step(a)
        t = env.t_off + float(env.env.episode.t)
        if phase == 'walk' and k == 'stop':
            phase = 'stop'
            walk_sum = M.summary(t)
            req_head = M.T['h'][-1] if M.T['h'] else None
        if phase == 'rwalk' and k == 'stop':
            phase = 'rstop'
            r_walk_sum = M2.summary(t - t_r0)
        if phase == 'walk':
            M.tick(t)
        elif phase in ('rwalk', 'rstop'):
            M2.tick(t - t_r0)
            if M.rule_fault is None and M2.rule_fault is not None:
                M.rule_fault = (t_r0 + M2.rule_fault[0],) + tuple(M2.rule_fault[1:])
        else:
            g = env.env.gravity_robot()
            ev = RULE.evaluate(g)
            if M.rule_fault is None and ev['tilt_deg'] > ev['boundary_deg']:
                M.rule_fault = (t, ev['tilt_deg'], ev['boundary_deg'], ev['pitch_deg'], ev['roll_deg'])
        if phase in pk:
            ev = RULE.evaluate(env.env.gravity_robot())
            pk[phase][0] = max(pk[phase][0], abs(ev['roll_deg']))
            pk[phase][1] = max(pk[phase][1], ev['pitch_deg'])
        if M.rule_fault is not None:
            stop = 'tilt (Pi rule)'
            break
        if term or trunc:
            break
        if t > WALK_S + 3.0 + RESTART['walk_s'] + RESTART['hold_s'] + 14.0:     # safety bound
            break
    end_phase = phase
    S = (info.get('seq4') or {}).get('segs') or []
    seg = S[0] if S else {}
    seg2 = S[1] if len(S) > 1 else {}
    if stop is None:
        if end_phase in ('walk', 'stop') and seg.get('stop'):
            stop = seg['stop']
        elif end_phase in ('rwalk', 'rstop') and seg2.get('stop'):
            stop = seg2['stop']
    # first walk completed = the stop driver took over; a stop on the very handoff tick still counts against the walk (as before)
    walk_ok = end_phase != 'walk' and not (stop and end_phase == 'stop' and t <= WALK_S + 0.02 + 1e-9)
    if walk_sum is None:
        walk_sum = M.summary(t)
    out = {k: task[k] for k in ('label', 'family', 'seed', 'surface', 'placement', 'cond', 'set', 'zip')}
    ck = seg.get('stop_checks') or {}
    brake = None
    stop1 = stop if end_phase == 'stop' else None                 # protective stop during the first braking / hold
    if walk_ok:
        brake = {'protective_during_stop': bool(stop1), 'stop_reason': stop1, 'standing': bool(seg.get('standing')), 'brake_latency_s': seg.get('brake_latency_s'),
                 'settle_s': seg.get('settle_s'), 'steps_after': seg.get('steps_after'), 'stop_dist_m': seg.get('travel_req_to_standing_m'),
                 'hold_ok': bool(all(ck.get(x, False) for x in ('standing_within_limit', 'hold_completed', 'both_feet_loaded', 'no_liftoffs', 'drift', 'tilt_change'))) and not stop1,
                 'strict': bool(seg.get('stop_success')) and not stop1, 'checks': ck, 'heading_at_request_deg': req_head,
                 'peak_roll_abs_deg': pk['stop'][0], 'peak_pitch_deg': pk['stop'][1]}
    restart = None
    if M2 is not None:
        r_ok = end_phase == 'rstop'
        r_stop = stop if end_phase in ('rwalk', 'rstop') else None
        walk_failed = end_phase == 'rwalk'
        rs = r_walk_sum or M2.summary(t - t_r0)
        ck2 = seg2.get('stop_checks') or {}
        restart = {'walk_completed': (end_phase == 'rstop') and not walk_failed, 'stop': r_stop if walk_failed else None,
                   'stop_class': _classify(r_stop) if walk_failed else None, 'stop_t_rel': round(t - t_r0, 2) if walk_failed else None,
                   'protective_during_stop': bool(r_stop) and end_phase == 'rstop',
                   'standing': bool(seg2.get('standing')) and not r_stop, 'hold_ok': bool(all(ck2.get(x, False) for x in ('standing_within_limit', 'hold_completed', 'both_feet_loaded', 'no_liftoffs', 'drift', 'tilt_change'))) and not r_stop,
                   'dist_m': rs['dist_m'], 'lat_end_m': rs['lat_end_m'], 'lat_abs_max_m': rs['lat_abs_max_m'], 'head_end_deg': rs['head_end_deg'],
                   'walk_peak_roll_abs_deg': pk['rwalk'][0], 'walk_peak_pitch_deg': pk['rwalk'][1], 'walk_tilt_max': rs['tilt_max'],
                   'first_1s_peak_roll_abs_deg': float(np.max(np.abs(M2.T['roll'][:50]))) if M2.T['roll'] else None,
                   'first_1s_peak_pitch_deg': float(np.max(M2.T['pitch'][:50])) if M2.T['pitch'] else None,
                   'stop_peak_roll_abs_deg': pk['rstop'][0], 'stop_peak_pitch_deg': pk['rstop'][1], 'ok': bool(r_ok)}
    out.update({'mass': task.get('mass', '1.760'), 'mass_kg_episode': mass_real, 'mass_info': dict(env.env.mass_info),
                'completed': bool(walk_ok), 'stop': None if walk_ok else stop, 'stop_class': None if walk_ok else _classify(stop),
                'stop_t': None if walk_ok else t, 'rule_fault': M.rule_fault, **walk_sum, 'brake': brake, 'restart': restart,
                'restart_reached': M2 is not None})
    return out


# ------------------------------------------------------------------ tasks / pool / summary
SEEDS = {'DEV': 27100000, 'FINAL': 27500000}      # fresh blocks; DEV = checkpoint selection only, FINAL = held-out comparison only


def tasks(models, family, block, n_seeds, conds=('nominal',), offset=0, masses=(PRIMARY,)):
    T = []
    for mass in masses:
        for label, z in models:
            for cond in conds:
                for surface in SURF:
                    for pl in PLACEMENTS:
                        for i in range(n_seeds):
                            T.append({'label': label, 'zip': str(z), 'family': family, 'seed': SEEDS[block] + offset + i, 'surface': surface,
                                      'placement': pl, 'cond': cond, 'set': block, 'mass': mass})
    return T


def ckey(cond, mass):
    """summary key part: condition @ evaluation mass (e.g. 'nominal@1.839')."""
    return f'{cond}@{mass}'


def run(task):
    import torch as th
    th.set_num_threads(1)
    return (run13 if task['family'] == 'v13' else run19)(task)


def pool(T, workers, progress=None):
    import multiprocessing as mp
    rows = []
    with mp.get_context('spawn').Pool(workers, maxtasksperchild=40) as p:
        for i, r in enumerate(p.imap_unordered(run, T, chunksize=1)):
            rows.append(r)
            if progress and ((i + 1) % 40 == 0 or i + 1 == len(T)):
                progress(i + 1, len(T))
    return rows


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def summarize(rows):
    """per (label, cond, surface in {parquet, mat, all})."""
    out = {}
    keys = sorted({(r['label'], r['cond'], r.get('mass', '1.760')) for r in rows})
    for lbl, cond, mass in keys:
        for sf in ('parquet', 'mat', 'all'):
            R = [r for r in rows if r['label'] == lbl and r['cond'] == cond and r.get('mass', '1.760') == mass and (sf == 'all' or r['surface'] == sf)]
            if not R:
                continue
            n = len(R)
            done = [r for r in R if r['completed']]
            fails = [r for r in R if not r['completed']]
            med = lambda a: float(np.median([x for x in a if x is not None])) if any(x is not None for x in a) else None  # noqa: E731
            mean = lambda a: float(np.mean([x for x in a if x is not None])) if any(x is not None for x in a) else None  # noqa: E731
            reasons = {}
            for r in fails:
                reasons[r['stop']] = reasons.get(r['stop'], 0) + 1
            s = {'n': n, 'completed': len(done), 'failures': len(fails), 'failure_rate': len(fails) / n, 'failure_ci95': wilson(len(fails), n),
                 'sim_falls': sum(1 for r in fails if r['stop_class'] == 'sim fall / broken'), 'watchdog': reasons,
                 'early_failures': [{'stop': r['stop'], 't': round(r['stop_t'], 2), 'dist_m': round(r['dist_m'], 3), 'seed': r['seed'], 'placement': r['placement']}
                                    for r in sorted(fails, key=lambda r: r['stop_t'])][:12],
                 'dist_m_med_all': med([r['dist_m'] for r in R]), 'dist_m_med_completed': med([r['dist_m'] for r in done]),
                 'lat_end_m_signed_mean': mean([r['lat_end_m'] for r in done]), 'lat_end_abs_med': med([abs(r['lat_end_m']) for r in done]),
                 'lat_abs_max_med': med([r['lat_abs_max_m'] for r in done]), 'cycle_lat_abs_mean': mean([r['cycle_lat_abs_mean_m'] for r in done]),
                 'head_1p5_signed_mean': mean([r['head_1p5_deg'] for r in R]), 'head_1p5_abs_med': med([abs(r['head_1p5_deg']) for r in R if r['head_1p5_deg'] is not None]),
                 'head_3_signed_mean': mean([r['head_3_deg'] for r in R]), 'head_3_abs_med': med([abs(r['head_3_deg']) for r in R if r['head_3_deg'] is not None]),
                 'head_end_signed_mean': mean([r['head_end_deg'] for r in done]),
                 'pitch_raw_median': med([r['pitch_raw']['median'] for r in R]), 'pitch_raw_max_med': med([r['pitch_raw']['max'] for r in R]),
                 'pitch_adj_median': med([r['pitch_adj']['median'] for r in R]), 'pitch_adj_max_med': med([r['pitch_adj']['max'] for r in R]),
                 'above_s_mean': {k: mean([r['above_s'][k] for r in R]) for k in R[0]['above_s']},
                 'tilt_max_med': med([r['tilt_max'] for r in R]),
                 'foot': {nm: {m: mean([(r['foot'][nm] or {}).get(m) for r in done]) for m in ('stance_share', 'step_mm', 'lift_mm', 'slip_mmps')}
                          for nm in ('phys_left', 'phys_right')}}
            if R[0]['family'] == 'v13':
                s['toe_apex_worse_mm_med'] = med([min([v for v in r['toe_apex_mm'].values() if v is not None] or [None]) if any(v is not None for v in r['toe_apex_mm'].values()) else None for r in R])
            else:
                B = [r['brake'] for r in done]
                s['brake'] = {'n_walks_completed': len(B), 'standing': sum(1 for b in B if b['standing'] and not b['protective_during_stop']),
                              'hold_ok': sum(1 for b in B if b['hold_ok']), 'strict': sum(1 for b in B if b['strict']),
                              'protective_during_stop': sum(1 for b in B if b['protective_during_stop']),
                              'latency_s_med': med([b['brake_latency_s'] for b in B]), 'settle_s_med': med([b['settle_s'] for b in B]),
                              'stop_dist_m_med': med([b['stop_dist_m'] for b in B]), 'head_at_request_signed_mean': mean([b['heading_at_request_deg'] for b in B])}
                X = [r for r in R if r.get('restart_reached')]
                RR = [r['restart'] for r in X]
                rf = [x for x in RR if not x['walk_completed']]
                rreas = {}
                for x in rf:
                    rreas[x['stop']] = rreas.get(x['stop'], 0) + 1
                s['restart'] = {'n_reached': len(RR), 'walk_completed': len(RR) - len(rf), 'failures': len(rf), 'failure_ci95': wilson(len(rf), len(RR)) if RR else None,
                                'sim_falls': sum(1 for x in rf if x['stop_class'] == 'sim fall / broken'), 'watchdog': rreas,
                                'early_failures': sorted([{'stop': x['stop'], 't_rel': x['stop_t_rel'], 'seed': r['seed'], 'placement': r['placement']}
                                                          for r, x in zip(X, RR) if not x['walk_completed']], key=lambda z: z['t_rel'] or 0)[:8],
                                'standing': sum(1 for x in RR if x['walk_completed'] and x['standing']), 'hold_ok': sum(1 for x in RR if x['walk_completed'] and x['hold_ok']),
                                'dist_m_med': med([x['dist_m'] for x in RR]), 'lat_end_m_signed_mean': mean([x['lat_end_m'] for x in RR if x['walk_completed']]),
                                'lat_end_abs_med': med([abs(x['lat_end_m']) for x in RR if x['walk_completed']]),
                                'peak_roll_abs_med': med([x['walk_peak_roll_abs_deg'] for x in RR]), 'peak_roll_abs_max': max([x['walk_peak_roll_abs_deg'] for x in RR], default=None),
                                'peak_pitch_med': med([x['walk_peak_pitch_deg'] for x in RR]), 'peak_pitch_max': max([x['walk_peak_pitch_deg'] for x in RR], default=None),
                                'first_1s_peak_roll_med': med([x['first_1s_peak_roll_abs_deg'] for x in RR]),
                                'first_1s_peak_pitch_med': med([x['first_1s_peak_pitch_deg'] for x in RR])}
                s['session_ok'] = sum(1 for r in R if r['completed'] and r['brake']['hold_ok'] and r.get('restart') and r['restart']['walk_completed'] and r['restart']['hold_ok'])
                s['brake']['peak_roll_abs_med'] = med([b.get('peak_roll_abs_deg') for b in B])
                s['brake']['peak_pitch_med'] = med([b.get('peak_pitch_deg') for b in B])
            s['mass'] = mass
            s['mass_kg_episode_med'] = med([r.get('mass_kg_episode') for r in R])
            s['roll_abs_max_med'] = med([r.get('roll_abs_max') for r in R])
            s['roll_abs_max_max'] = max([r.get('roll_abs_max') or 0 for r in R])
            s['pitch_raw_max_max'] = max([r['pitch_raw']['max'] or -90 for r in R])
            out[f'{lbl}|{ckey(cond, mass)}|{sf}'] = s
    return out


def paired(rows, a_mass=PRIMARY, b_mass='1.760'):
    """same model, condition, surface, placement and seed at two masses: discordant failures and per-walk differences (a - b)."""
    key = lambda r: (r['label'], r['cond'], r['surface'], r['placement'], r['seed'])  # noqa: E731
    A = {key(r): r for r in rows if r.get('mass') == a_mass}
    B = {key(r): r for r in rows if r.get('mass') == b_mass}
    out = {}
    for lbl, cond in sorted({(k[0], k[1]) for k in A if k in B}):
        ks = [k for k in A if k in B and k[0] == lbl and k[1] == cond]
        fa = sum(1 for k in ks if not A[k]['completed'])
        fb = sum(1 for k in ks if not B[k]['completed'])
        only_a = sum(1 for k in ks if not A[k]['completed'] and B[k]['completed'])
        only_b = sum(1 for k in ks if A[k]['completed'] and not B[k]['completed'])

        def dif(f, done_only=True):
            v = [f(A[k]) - f(B[k]) for k in ks if (not done_only or (A[k]['completed'] and B[k]['completed'])) and f(A[k]) is not None and f(B[k]) is not None]
            if not v:
                return None
            v = np.asarray(v, float)
            se = float(v.std(ddof=1) / math.sqrt(len(v))) if len(v) > 1 else float('nan')
            return {'n': len(v), 'mean': float(v.mean()), 'ci95': [float(v.mean() - 1.96 * se), float(v.mean() + 1.96 * se)]}
        rec = {'n_pairs': len(ks), f'failures@{a_mass}': fa, f'failures@{b_mass}': fb, f'fail_only@{a_mass}': only_a, f'fail_only@{b_mass}': only_b,
               'd_roll_abs_max_deg': dif(lambda r: r.get('roll_abs_max'), False), 'd_pitch_raw_max_deg': dif(lambda r: r['pitch_raw']['max'], False),
               'd_lat_end_cm': dif(lambda r: 100 * r['lat_end_m']), 'd_lat_abs_end_cm': dif(lambda r: 100 * abs(r['lat_end_m'])),
               'd_dist_m': dif(lambda r: r['dist_m'], False)}
        if A[ks[0]]['family'] == 'v19':
            rk = [k for k in ks if A[k].get('restart') and B[k].get('restart')]
            rec['restart'] = {'n_pairs_both_reached': len(rk),
                              f'reached@{a_mass}': sum(1 for k in ks if A[k].get('restart')), f'reached@{b_mass}': sum(1 for k in ks if B[k].get('restart')),
                              f'restart_failures@{a_mass}': sum(1 for k in ks if A[k].get('restart') and not A[k]['restart']['walk_completed']),
                              f'restart_failures@{b_mass}': sum(1 for k in ks if B[k].get('restart') and not B[k]['restart']['walk_completed'])}
            for nm, f in (('d_peak_roll_deg', lambda x: x['walk_peak_roll_abs_deg']), ('d_peak_pitch_deg', lambda x: x['walk_peak_pitch_deg']),
                          ('d_first_1s_roll_deg', lambda x: x['first_1s_peak_roll_abs_deg']), ('d_first_1s_pitch_deg', lambda x: x['first_1s_peak_pitch_deg']),
                          ('d_lat_end_cm', lambda x: 100 * x['lat_end_m']), ('d_lat_abs_end_cm', lambda x: 100 * abs(x['lat_end_m']))):
                v = [f(A[k]['restart']) - f(B[k]['restart']) for k in rk if f(A[k]['restart']) is not None and f(B[k]['restart']) is not None]
                if v:
                    v = np.asarray(v, float)
                    se = float(v.std(ddof=1) / math.sqrt(len(v))) if len(v) > 1 else float('nan')
                    rec['restart'][nm] = {'n': len(v), 'mean': float(v.mean()), 'ci95': [float(v.mean() - 1.96 * se), float(v.mean() + 1.96 * se)]}
        out[f'{lbl}|{cond}'] = rec
    return out


def dumps(o):
    return json.dumps(o, indent=1, default=float)


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', action='append', required=True, help='label=path.zip')
    ap.add_argument('--family', required=True, choices=('v13', 'v19'))
    ap.add_argument('--block', default='DEV')
    ap.add_argument('--seeds', type=int, default=10)
    ap.add_argument('--conds', default='nominal')
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    models = [tuple(m.split('=', 1)) for m in a.model]
    T = tasks(models, a.family, a.block, a.seeds, tuple(a.conds.split(',')))
    t0 = time.time()
    rows = pool(T, a.workers, lambda i, n: print(f'{time.strftime("%H:%M:%S")} {i}/{n}', flush=True))
    Path(a.out).write_text(dumps({'models': models, 'family': a.family, 'block': a.block, 'rows': rows}))
    S = summarize(rows)
    Path(a.out.replace('.json', '_summary.json')).write_text(dumps(S))
    print(f'{(time.time() - t0) / 60:.1f} min')
    for k, s in S.items():
        print(k, json.dumps({x: s.get(x) for x in ('n', 'completed', 'watchdog', 'dist_m_med_all', 'lat_end_m_signed_mean', 'lat_end_abs_med', 'head_1p5_signed_mean',
                                                    'head_3_signed_mean', 'head_end_signed_mean', 'pitch_raw_median', 'pitch_raw_max_med', 'foot', 'brake')}, default=float))
