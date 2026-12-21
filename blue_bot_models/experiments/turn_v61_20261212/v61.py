"""V61 left-turn models, 12-12 afternoon (SIMULATION ONLY, Mac). Shared definitions.

User 12-12 ~14:35: "Use the existing V3 Late turning policy from v19_sess_w6000k as the parent for three improved left-turning models:
V61.1 minimum forward pitch 6, maximum 13; V61.2 8 / 13; V61.3 10 / 13. The physical rug test demonstrated promising turning and foot-lifting
behavior before aborting due to excessive forward pitch of 20.6 deg. Longitudinal stability was insufficient. Implement the same momentum
regulation and pitch stability improvements as in V60. Preserve the existing turning mechanism and foot-lifting behavior, improve rug
compatibility, penalize foot dragging, and prevent excessive forward acceleration and yaw-rate overshoot. The objective is a smooth,
autonomous 90 deg left turn on the rug without human assistance, followed by stable standing." + shared: "the minimum forward pitch is a soft
training objective during active locomotion, not a fixed target angle or a termination condition. Allow natural gait oscillations and
disable the minimum during braking and standing. Preserve the 13 deg maximum total tilt training constraint and all existing safety watchdogs."

PARENT = the turn network of v19_sess_w6000k = turn_90_v3 child ckpt_15418k (export_session_walker V3_ZIP, profile LATE in the session).
ENV = its own training env (turn_90_v3/t3/train3.py: env3.Turn3Env, V17 walking stack, P50 heading profile, physical plan watchdog 20 deg,
K3 closed-loop finish, ONE policy through walk -> turn -> finish -> brake (0.8 s handoff) -> stand, its reward incl. the strict-success bonus),
imported and wrapped here (V3 code never edited), with:
  * LEFT turns only (+90 deg; 10 % plain walks kept), 1.839 kg (converter, as every current run)
  * SURFACES per episode: 50 % simulated rug (randomised rug range) / 25 % friction level 4 / 6 / 8 / 10 / 25 % V3's own training grips
    (the parent fails every rug / high-friction turn in sim: heading watchdog, turn lags the plan; the original grips keep the skill)
  * HARD 13 deg total-tilt stop (hypot(sim pitch + 3.2, roll); protective stop with the env's own termination penalty) + barrier from 11.5;
    realistic start (<= 6 deg); every existing watchdog / protective stop unchanged
  * PITCH MINIMUM (soft, the only difference between the arms): per gait cycle in WALK / TURN / FINISH (not in braking or standing; from 2 s
    after the start), cycle-mean est pitch below [min, 13]: scale x (5 e + 5 e^2 + 2 e^3) (as V60)
  * LONGITUDINAL STABILITY (V60 terms, excess over normal stepping only): pitch rate (0.1 s low-passed) > 45 deg/s, forward acceleration
    > 2.5 m/s^2 (speed along the current heading), per cycle speed overshoot > 1.15 x running cycle speed, cycle-to-cycle speed / pitch
    change > 0.025 m/s / 2 deg (x1.5 on reversal); overshoot / oscillation only while walking or turning
  * YAW-RATE OVERSHOOT: during TURN / FINISH, |gyro z low-passed 0.25 s| (half a gait cycle: the step-to-step yaw wobble of normal stepping,
    peaks ~36 deg/s in the parent, is not charged) above 1.3 x the plan's rate + 5 deg/s: per tick 0.5 x (excess / 5)^2; heading past the
    90 deg target by more than 3 deg: per tick 0.5 x ((over - 3) / 2)^2
  * FOOT DRAGGING: a foot carrying < 5 % body weight (swing) with its sole within 4 mm of the floor (+ rug pile) moving > 5 cm/s horizontally:
    per tick 0.05 x mm dragged
  * KL anchor to the parent at fixed weight 0.01 (as V60), PPO = V3 / V60 settings, 51,200-step critic warm-up, start with the parent's
    reward normaliser.
  Scale = 1 unless measure_v61.py finds the turn env's reward per gait cycle far larger than the V50 env's (then x ratio, as V60)."""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
T3 = EXP / 'turn_models/turn_90_v3/t3'
for p in (str(T3), str(EXP / 'friction_v50_20261212')):
    if p not in sys.path:
        sys.path.insert(0, p)
import v50 as V5  # noqa: E402  (level(), tilt_est(), line.L: surfaces + install_1839)

L = V5.L
RUNS = Path(os.environ.get('V61_RUNS', str(HERE / 'runs')))
RES = HERE / 'results'
LEVELS = (4, 6, 8, 10)
P_RUG, P_LEVEL = 0.5, 0.25                                               # rest (25 %): V3's own grips (keeps the turn skill)
WALK_S = 30.0
TILT = dict(V5.TILT)
PITCH = {'k1': 5.0, 'k2': 5.0, 'k3': 2.0, 'start_s': 2.0, 'hi': 13.0}
STAB = {'w_tau': 0.10, 'w_free': 45.0, 'w_unit': 10.0, 'w_k': 0.5, 'v_tau': 0.10, 'a_free': 2.5, 'a_unit': 0.5, 'a_k': 0.5,
        'os_rel': 1.15, 'os_abs': 0.005, 'os_unit': 0.01, 'os_k': 2.0, 'ref_alpha': 0.3, 'ref_min_cyc': 3,
        'dv_free': 0.025, 'dv_unit': 0.01, 'dv_k': 2.0, 'dp_free': 2.0, 'dp_unit': 0.5, 'dp_k': 2.0, 'rev_x': 1.5}
YAW = {'tau_s': 0.25, 'rel': 1.3, 'abs_dps': 5.0, 'unit_dps': 5.0, 'k': 0.5, 'over_free_deg': 3.0, 'over_unit_deg': 2.0, 'over_k': 0.5}
DRAG = {'load_frac': 0.05, 'z_m': 0.004, 'v_min': 0.05, 'k_per_mm': 0.05}
BETA = 0.01
START = EXP / 'turn_models/turn_90_v3/runs/v3_20261205/best/ckpt_15418k'
_SC = json.loads((RES / 'scale_v61.json').read_text()) if (RES / 'scale_v61.json').exists() else {}
SCALE = float(_SC.get('scale', 1.0))
ARMS = {
    'v61_1_pitch_6_13': {'band': (6.0, 13.0), 'seed': 61100000},
    'v61_2_pitch_8_13': {'band': (8.0, 13.0), 'seed': 61200000},
    'v61_3_pitch_10_13': {'band': (10.0, 13.0), 'seed': 61300000},
}
for _a in ARMS.values():
    _a.update(beta=BETA, scale=SCALE, start=str(START), anchor_ref=str(START), family='v3turn', share='fixed 0.01', gait_k=0.0)
FAM = {'v3turn': {'start': START, 'label': 'parent V3 turn ckpt_15418k', 'bundle': 'v19_sess_w6000k (turn net)'}}
ANCHOR = {'fixed': True, 'rad_per_unit': V5.ANCHOR['rad_per_unit']}
PARENT = START
LOCO = ('walk', 'turn', 'finish')


def band_err(p, band):
    return max(0.0, band[0] - p) + max(0.0, p - band[1])


def pitch_cost(e, scale):
    return -scale * (PITCH['k1'] * e + PITCH['k2'] * e * e + PITCH['k3'] * e ** 3)


def gait_ref(arm):
    return None


def cfg_d(arm=None):
    import train3 as TR3
    return TR3.cfg_d(0.5)


def rug_spec(rng):
    r = L.ranges()['rug']
    u = lambda v: float(rng.uniform(v[0], v[1])) if isinstance(v, (list, tuple)) else float(v)  # noqa: E731
    return L.S.spec('rug', (r['mu'][0], r['mu'][1]), int(r['condim']), u(r['torsion']), u(r['solref_t']), u(r['solimp_w']), u(r['margin']))


def tilt_est(e):
    g = e.gravity_robot()
    p = math.degrees(math.atan2(g[0], -g[2])) + TILT['offset_deg']
    r = math.degrees(math.atan2(-g[1], -g[2]))
    return math.hypot(p, r), p, r


def make_env(cd, arm, rank, seed, ref=None, training=True, stop_kind='k1'):
    B = ARMS[arm]

    def _init():
        import copy
        import torch as th
        th.set_num_threads(1)
        import common3 as C3_
        import train3 as TR3
        from env3 import Turn3Env
        from stable_baselines3.common.monitor import Monitor
        V5.L.C3.install_1839()                                           # 1.839 kg (converter on the V7 placement)

        class V61(Turn3Env):
            def _judge17(self, stop):                                    # V3 training rule: bonus only for a strict success
                res = super()._judge17(stop)
                return dict(res, success=bool(res['success'] and res['strict_hold_success']))

            def _draw_plan(self):                                        # LEFT turns only
                out = super()._draw_plan()
                if self.tplan is not None and training:
                    self.tplan['angle_deg'] = abs(float(self.tplan['angle_deg']))
                return out

            def _surface(self):
                fk = getattr(self, 'force_kind', None)                   # evaluation: fixed surface kind ('rug' or a level)
                if fk == 'rug':
                    return 'rug', rug_spec(self.srng)
                if fk == 'orig':
                    return 'orig', None
                if fk is not None:
                    return int(fk), V5.level(int(fk))
                u = self.srng.uniform()
                if u < P_RUG:
                    return 'rug', rug_spec(self.srng)
                if u < P_RUG + P_LEVEL:
                    lv = int(LEVELS[int(self.srng.integers(len(LEVELS)))])
                    return lv, V5.level(lv)
                return 'orig', None

            def _restore(self):                                          # V3's own contact model (undo a previous rug / level episode)
                e = self.env
                if not hasattr(self, '_nom'):
                    G = L.S.geoms(e)
                    self._nom = {'G': G, 'condim': e.model.geom_condim[G].copy(), 'solref': e.model.geom_solref[G].copy(),
                                 'solimp': e.model.geom_solimp[G].copy(), 'margin': float(e.model.geom_margin[G[0]]), 'tors': e.model.geom_friction[G, 1].copy(),
                                 'nom_tors': e.nominal['friction'][G, 1].copy()}
                N = self._nom
                e.model.geom_condim[N['G']] = N['condim']
                e.model.geom_solref[N['G']] = N['solref']
                e.model.geom_solimp[N['G']] = N['solimp']
                e.model.geom_margin[N['G'][0]] = N['margin']
                e.model.geom_friction[N['G'], 1] = N['tors']
                e.nominal['friction'][N['G'], 1] = N['nom_tors']

            def _apply(self, sp):
                if sp is None:
                    self._mu = None
                    return
                e = self.env
                L.S.apply_surface(e, sp)
                mu = float(self.srng.uniform(sp['mu'][0], sp['mu'][1]))
                for g in L.S.geoms(e):
                    e.model.geom_friction[g, 0] = mu
                self._mu = mu

            def reset(self, *a, **k):
                if not hasattr(self, 'srng'):
                    self.srng = np.random.default_rng(seed + 7919 * (rank + 1))
                self.lvl, sp = self._surface()
                self._restore()
                if sp is not None:
                    L.S.apply_surface(self.env, sp)
                obs, info = super().reset(*a, **k)
                self._apply(sp)
                n = 0
                while tilt_est(self.env)[0] > TILT['start_max_deg'] and n < 8:   # realistic start (robot stands ~2.7 deg)
                    n += 1
                    obs, info = super().reset()
                    self._apply(sp)
                self.n_redraw = n
                self.G = {'n': 0, 'tilt_max': 0.0, 'pitch_max': -90.0, 'roll_max': 0.0, 'above13_ticks': 0, 'tilt13': False, 'cost_barrier': 0.0,
                          'extra': 0.0, 'x0': self.env.data.qpos[0:2].copy()}
                self.PT = {'acc': [], 'cyc': [], 'cost': 0.0, 'all': []}
                self.SB = {'w': 0.0, 'vf': None, 'vprev': None, 'av': [], 'v_ref': None, 'cyc': [], 'dv_prev': 0.0, 'dp_prev': 0.0,
                           'c_w': 0.0, 'c_a': 0.0, 'c_os': 0.0, 'c_osc': 0.0, 'w_max': 0.0, 'a_max': 0.0}
                self.YW = {'c_rate': 0.0, 'c_over': 0.0, 'rate_max': 0.0, 'over_max': 0.0, 'wf': 0.0}
                self.DG = {'mm': 0.0, 'cost': 0.0, 'prev': None}
                self.ph_prev = None
                return obs, info

            def _plan_rate_dps(self, t):
                P = getattr(self, 'plan3', None)
                if P is None:
                    return 0.0
                s0, s1 = (t - 0.01 - P['t0']) / P['T'], (t + 0.01 - P['t0']) / P['T']
                if s1 <= 0.0 or s0 >= 1.0:
                    return 0.0
                return math.degrees(abs(self.planned(t + 0.01) - self.planned(t - 0.01)) / 0.02)

            def step(self, action):
                obs, r, term, trunc, info = super().step(action)
                e, G, sc = self.env, self.G, float(B['scale'])
                G['n'] += 1
                t = 0.02 * G['n']
                phase = self._phase3()
                loco = phase in LOCO
                ti, pe, ro = tilt_est(e)
                G['tilt_max'], G['pitch_max'], G['roll_max'] = max(G['tilt_max'], ti), max(G['pitch_max'], pe), max(G['roll_max'], abs(ro))
                G['above13_ticks'] += int(ti > TILT['limit_deg'])
                cst = 0.0
                if ti > TILT['barrier_from_deg']:
                    cb = -sc * TILT['barrier_k'] * (ti - TILT['barrier_from_deg']) ** 2
                    G['cost_barrier'] += cb
                    cst += cb
                # ---- longitudinal stability (per tick)
                SB, Q = self.SB, STAB
                wsig = math.degrees(float(e.data.qvel[4]))
                SB['w'] += (0.02 / Q['w_tau']) * (wsig - SB['w'])
                yaw = float(e.yaw())
                v = float(e.data.qvel[0] * math.cos(yaw) + e.data.qvel[1] * math.sin(yaw))     # forward speed along the current heading
                SB['vf'] = v if SB['vf'] is None else SB['vf'] + (0.02 / Q['v_tau']) * (v - SB['vf'])
                acc = 0.0 if SB['vprev'] is None else (SB['vf'] - SB['vprev']) / 0.02
                SB['vprev'] = SB['vf']
                if t >= PITCH['start_s']:
                    SB['w_max'], SB['a_max'] = max(SB['w_max'], abs(SB['w'])), max(SB['a_max'], abs(acc))
                    cw = -sc * Q['w_k'] * (max(0.0, abs(SB['w']) - Q['w_free']) / Q['w_unit']) ** 2
                    ca = -sc * Q['a_k'] * (max(0.0, abs(acc) - Q['a_free']) / Q['a_unit']) ** 2
                    SB['c_w'] += cw
                    SB['c_a'] += ca
                    cst += cw + ca
                # ---- yaw-rate overshoot + heading overshoot (turn / finish)
                tr = self.turn
                self.YW['wf'] += (0.02 / YAW['tau_s']) * (math.degrees(float(e.gyro_robot()[2])) - self.YW['wf'])
                if tr is not None and phase in ('turn', 'finish'):
                    wz = abs(self.YW['wf'])
                    lim = YAW['rel'] * self._plan_rate_dps(float(e.episode.t)) + YAW['abs_dps']
                    ex = max(0.0, wz - lim)
                    self.YW['rate_max'] = max(self.YW['rate_max'], wz)
                    cy = -sc * YAW['k'] * (ex / YAW['unit_dps']) ** 2
                    prog = tr['sgn'] * math.degrees(math.atan2(math.sin(yaw - tr['h_start']), math.cos(yaw - tr['h_start'])))
                    over = prog - abs(math.degrees(tr['delta']))
                    self.YW['over_max'] = max(self.YW['over_max'], over)
                    co = -sc * YAW['over_k'] * (max(0.0, over - YAW['over_free_deg']) / YAW['over_unit_deg']) ** 2
                    self.YW['c_rate'] += cy
                    self.YW['c_over'] += co
                    cst += cy + co
                # ---- foot dragging (swing foot low and sliding)
                try:
                    ld = e.foot_forces() / max(float(e.weight), 1e-6)
                    pts, _ = e.soles()
                    xy = [e.data.xpos[e.foot_bodies[f]][:2].copy() for f in (0, 1)]
                    zf = float(e.model.geom_margin[L.S.geoms(e)[0]])
                    if self.DG['prev'] is not None and loco:
                        for f in (0, 1):
                            sp_ = float(np.linalg.norm(xy[f] - self.DG['prev'][f])) / 0.02
                            if ld[f] < DRAG['load_frac'] and float(pts[f][2]) < DRAG['z_m'] + zf and sp_ > DRAG['v_min']:
                                mm = 1000.0 * sp_ * 0.02
                                self.DG['mm'] += mm
                                cd_ = -sc * DRAG['k_per_mm'] * mm
                                self.DG['cost'] += cd_
                                cst += cd_
                    self.DG['prev'] = xy
                except Exception:                                        # noqa: BLE001  (never break training on a measurement)
                    pass
                # ---- pitch minimum + per-cycle stability (gait cycles while walking / turning)
                P = self.PT
                ph = float(e.phase()) % 1.0 if hasattr(e, 'phase') else None
                if loco and t >= PITCH['start_s']:
                    P['acc'].append(pe)
                    P['all'].append(pe)
                    SB['av'].append(v)
                if ph is not None and self.ph_prev is not None and ph < self.ph_prev - 0.5:
                    if loco and P['acc'] and SB['av']:
                        pm, vc = float(np.mean(P['acc'])), float(np.mean(SB['av']))
                        eb = band_err(pm, B['band'])
                        c = pitch_cost(eb, sc)
                        P['cyc'].append((pm, eb))
                        P['cost'] += c
                        cst += c
                        if SB['cyc']:
                            dv, dp = vc - SB['cyc'][-1][0], pm - SB['cyc'][-1][1]
                            rv = Q['rev_x'] if dv * SB['dv_prev'] < 0 else 1.0
                            rp = Q['rev_x'] if dp * SB['dp_prev'] < 0 else 1.0
                            co = -sc * (rv * Q['dv_k'] * (max(0.0, abs(dv) - Q['dv_free']) / Q['dv_unit']) ** 2 +
                                        rp * Q['dp_k'] * (max(0.0, abs(dp) - Q['dp_free']) / Q['dp_unit']) ** 2)
                            SB['dv_prev'], SB['dp_prev'] = dv, dp
                            SB['c_osc'] += co
                            cst += co
                        if SB['v_ref'] is not None and len(SB['cyc']) >= Q['ref_min_cyc']:
                            ov = max(0.0, vc - Q['os_rel'] * SB['v_ref'] - Q['os_abs'])
                            cv = -sc * Q['os_k'] * (ov / Q['os_unit']) ** 2
                            SB['c_os'] += cv
                            cst += cv
                        SB['v_ref'] = vc if SB['v_ref'] is None else SB['v_ref'] + Q['ref_alpha'] * (vc - SB['v_ref'])
                        SB['cyc'].append((vc, pm))
                    P['acc'], SB['av'] = [], []
                self.ph_prev = ph
                # ---- hard 13 deg total-tilt stop (a protective stop; the env's own termination penalty)
                stop13 = False
                if not (term or trunc) and ti > TILT['limit_deg']:
                    stop13 = True
                    G['tilt13'] = True
                    e.goal['stop'] = 'tilt13'
                    term = True
                    r = float(r) + float(e.cfg2.rewards.termination)
                G['extra'] += cst
                r = float(r) + cst
                if term or trunc:
                    info = dict(info)
                    v9 = info.get('v9') or {}
                    T17 = v9.get('t17') or {}
                    res = T17.get('result') or {}
                    d = e.data.qpos[0:2] - G['x0']
                    cy_ = P['cyc']
                    stop = 'tilt13' if stop13 else (v9.get('stop') or '')
                    info['line'] = {'stop': stop, 't': t, 'dist_m': float(np.linalg.norm(d)), 'lat_m': 0.0,
                                    'v50': {'level': self.lvl, 'tilt_max': G['tilt_max'], 'pitch_est_max': G['pitch_max'], 'roll_max': G['roll_max'],
                                            'above13_s': 0.02 * G['above13_ticks'], 'tilt13': G['tilt13'], 'redraws': self.n_redraw, 'cost_gait': self.DG['cost'],
                                            'cost_barrier': G['cost_barrier'], 'cost_stop': 0.0, 'n_cyc': len(cy_), 'step_m': None, 'lift_m': [None, None], 'z_m': None},
                                    'v60': {'band': list(B['band']), 'pitch_walk_mean': float(np.mean(P['all'])) if P['all'] else None,
                                            'pitch_cyc_mean': float(np.mean([c[0] for c in cy_])) if cy_ else None,
                                            'in_band_share': float(np.mean([c[1] == 0.0 for c in cy_])) if cy_ else None,
                                            'band_err_mean': float(np.mean([c[1] for c in cy_])) if cy_ else None, 'cost_pitch': P['cost'],
                                            'surface': self.lvl, 'cost_stab': SB['c_w'] + SB['c_a'] + SB['c_os'] + SB['c_osc'],
                                            'stab': {'c_w': SB['c_w'], 'c_a': SB['c_a'], 'c_os': SB['c_os'], 'c_osc': SB['c_osc'], 'w_max': SB['w_max'], 'a_max': SB['a_max'],
                                                     'dv_cyc': float(np.mean(np.abs(np.diff([c[0] for c in SB['cyc']])))) if len(SB['cyc']) > 1 else None,
                                                     'dp_cyc': float(np.mean(np.abs(np.diff([c[1] for c in SB['cyc']])))) if len(SB['cyc']) > 1 else None}},
                                    'turn': {'planned': self.tplan is not None, 'strict_success': bool(res.get('success')) if self.tplan is not None else None,
                                             'final_err_deg': T17.get('final_err_deg'), 'yaw_rate_max': self.YW['rate_max'], 'over_max_deg': self.YW['over_max'],
                                             'cost_yaw': self.YW['c_rate'] + self.YW['c_over'], 'drag_mm': self.DG['mm'], 'phase_end': phase}}
                return obs, r, term, trunc, info
        stop = C3_.K1_STOP if stop_kind == 'k1' else C3_.K3['stop']      # training: the turn policy brakes (V3 training); eval: hybrid stop (Pi)
        env = V61(cd, C3_.K3['fin'], stop, rate_scale=0.5, plan_watchdog=True, train_overrides=copy.deepcopy(TR3.TRAIN_OVERRIDES))
        env.rank = rank
        C3_.C17.push_state(env)
        m = Monitor(env)
        m.reset(seed=seed + rank)
        return m
    return _init


if __name__ == '__main__':
    print(json.dumps({'arms': ARMS, 'pitch': PITCH, 'stab': STAB, 'yaw': YAW, 'drag': DRAG, 'scale': SCALE}, indent=1, default=str))
