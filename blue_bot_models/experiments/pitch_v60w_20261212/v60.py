"""V60.7-V60.9 (w6000k walk family), 12-12 afternoon (SIMULATION ONLY, Mac). Copy of pitch_v60_20261212/v60.py (same pitch + stability
objectives) with the parent = the forward-walking policy of v19_sess_w6000k (night_v19 w19_20261206 C_L125 checkpoint_6000k).
User 12-12 ~14:35: "V60.7 minimum forward pitch 6, maximum 13; V60.8 8 / 13; V60.9 10 / 13 ... Physical testing showed promising foot-lifting
behavior and rug compatibility, but insufficient regulation of forward inclination and momentum ... preserve the existing foot-lifting
behavior, walking speed and straightness ... the minimum forward pitch is a soft training objective during active locomotion, not a fixed
target angle or a termination condition; allow natural gait oscillations; disable the minimum during braking and standing."
Env = the V50 env (V13 CL clearance reward = the parent's own parent objective) + the V19 lane's straight terms (straight_b w_lat 0.5,
w_head 0.3, xt_free 3 mm, head_free 1.5 deg, as w6000k was trained) + gait bands vs w6000k's OWN gait (keeps its +25 % foot lift);
walks only (no braking / standing phase in this env: the minimum applies from 2 s after the start to the end of the walk).
--- original V60 notes below ---

User 12-12 ~13:55: parent v19_sess_v50_8_friction_steangth_7200k, forward torso pitch bands, "maintain sufficient forward inclination during
walking to generate and sustain autonomous forward momentum on the rug, without human assistance ... preserving the existing 13 deg maximum
total tilt constraint, gait characteristics, straightness and stopping capabilities. Keep all other training parameters identical."
~14:05: + the same from v19_sess_v41p2_40800k ("walked fast and handled the rug well, but required continuous forward and backward
corrections to maintain momentum and prevent falling"; preserve its gait, speed and straightness); "penalize being outside the tilt
interval [min, 13] heavily"; "remove the 6-8 minimum and make it only 8-13 and 10-13"; "split it four ways so each model gets 25 % of the
Mac's compute"; "make it increase in powers the further out of the interval the model goes".

ARMS (4 x 5 envs = 25 % of the Mac each):
  v60_2_pitch_8_13    parent v50_8 g0_7200k  (walk of v19_sess_v50_8_friction_steangth_7200k)   band 8-13 deg
  v60_3_pitch_10_13   parent v50_8 g0_7200k                                                    band 10-13 deg
  v60_5_pitch_8_13    parent v41.2 ln_40800k (walk of v19_sess_v41p2_40800k)                   band 8-13 deg
  v60_6_pitch_10_13   parent v41.2 ln_40800k                                                   band 10-13 deg
PITCH COST (all arms): per gait cycle after the first 2 s, cycle-mean ESTIMATED forward pitch p (sim pitch + 3.2, the Pi's reading, the
same estimate as the 13 deg rule), e = degrees outside [lo, 13]: cost = scale x (5 e + 5 e^2 + 2 e^3)
  (scale 1: 1 deg 12, 2 deg 46, 3 deg 114, 4 deg 228, 6 deg 642 per cycle; the v50_8 env's whole reward is ~3.6 per cycle -> heavy).
  Parents measured (cycle mean, after 2 s): v50_8 ~5.5 deg (rug 5.3).
SCALE per family (results/scale_v60.json, deterministic full walks on friction 8): |return| per gait cycle v50_8 env 3.6, v41.2 env 471
  (its straightness costs at wd 5) -> ratio ~130: the v41.2 arms' pitch cost, gait bands and 13 deg barrier are x130, so "heavy" is the same
  share of the reward in both families.
SHARED (identical within a family; each family keeps its own reward):
  * HARD 13 deg total-tilt stop (hypot(est pitch, roll)) + barrier from 11.5, realistic start (<= 6 deg), stop charge (cap raised so a
    stop never escapes the pitch cost), surfaces per walk 50 % simulated rug (randomised rug range) / 50 % friction 4 / 6 / 8 / 10,
    1.839 kg, KL anchor to the arm's OWN parent at fixed weight 0.01, gait bands (step +-15 %, toe lift -15 / +40 %, torso height
    +-5 mm) vs the arm's OWN parent's gait at k 3 x scale, PPO hand-off settings, 30 min natural selection, 2 h.
  * v50_8 family: the V50 env (V13 clearance reward), gait reference friction_v50 results/gait_ref.json.
  * v41.2 family: its own training env (line.cfg_d CL straight 30 s + VLine mode 'foot' with the v41.2 straightness stack at its final weight
    wd 5.0 (fixed, no tuner) and pitch k 0.536, weak hip-roll robots L x0.7-1 / R x0.35-1), gait reference results/gait_ref_v41p2.json
    (step 54.5 mm, lift 16.8 / 17.1 mm); the 13 deg stop also charges the rest of the walk at the line-cost rate (as in V52).
  Note: v41.2 in this env with the 13 deg stop: 15 of 16 deterministic walks stopped in the first 4 s (launch above 13 deg) - matches the
  robot needing constant corrections; its arms must first learn to launch under 13 deg.
LONGITUDINAL STABILITY (user 12-12 ~14:25, from the real floor logs of v40 / v41.2: forward lunges + backward corrections, v40 pitch
0.16-18.18 deg, pitch rate up to 86.4 deg/s; cycle-mean pitch surging over ~6 steps / 3 s, cycle-to-cycle change 2.4 deg (v41.2 1.6)).
All terms only charge the EXCESS over free bands sized from the parents' own normal walking in sim (results/stab_sim_v60.json:
pitch rate low-passed 0.1 s p95 30-43 deg/s, forward acceleration p95 1.5-2.0 m/s^2, cycle-to-cycle speed change p90 0.016-0.023 m/s,
cycle-to-cycle pitch change p90 1.3-1.9 deg), so normal stepping is free; after the first 2 s; x family scale; added to the stop charge:
  * pitch angular velocity: per tick 0.5 x ((|w_y low-passed 0.1 s| - 45 deg/s) / 10)^2
  * forward acceleration / deceleration: per tick 0.5 x ((|a| - 2.5 m/s^2) / 0.5)^2, a = derivative of the 0.1 s low-passed torso speed
  * velocity overshoot: per gait cycle 2 x ((v_cycle - 1.15 v_ref - 0.005) / 0.01)^2, v_ref = running mean of the previous cycle speeds
  * momentum oscillation: per gait cycle 2 x ((|dv| - 0.025 m/s) / 0.01)^2 + 2 x ((|dp| - 2.0 deg) / 0.5)^2, dv / dp = change of the
    cycle-mean speed / pitch vs the previous cycle; x1.5 when the change reverses direction (surge -> correction).
Walking-speed reward, stepping, rug handling, straightness terms, the 13 deg rule and all watchdogs / protective stops unchanged."""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
for p in (str(EXP / 'friction_v50_20261212'), str(EXP / 'lock_v52_20261212')):
    if p not in sys.path:
        sys.path.insert(0, p)
import v50 as V5  # noqa: E402

L = V5.L
RUNS = Path(os.environ.get('V60_RUNS', str(HERE / 'runs')))
RES = HERE / 'results'
LEVELS = (4, 6, 8, 10)
P_RUG = 0.5
WALK_S, TILT = V5.WALK_S, V5.TILT
PITCH = {'k1': 5.0, 'k2': 5.0, 'k3': 2.0, 'start_s': 2.0, 'hi': 13.0}
BETA, GAIT_K, STOP_CAP = 0.01, 3.0, 50000.0
STAB = {'w_tau': 0.10, 'w_free': 45.0, 'w_unit': 10.0, 'w_k': 0.5, 'v_tau': 0.10, 'a_free': 2.5, 'a_unit': 0.5, 'a_k': 0.5,
        'os_rel': 1.15, 'os_abs': 0.005, 'os_unit': 0.01, 'os_k': 2.0, 'ref_alpha': 0.3, 'ref_min_cyc': 3,
        'dv_free': 0.025, 'dv_unit': 0.01, 'dv_k': 2.0, 'dp_free': 2.0, 'dp_unit': 0.5, 'dp_k': 2.0, 'rev_x': 1.5, 'start_s': 2.0}
_SC = json.loads((RES / 'scale_v60w.json').read_text()) if (RES / 'scale_v60w.json').exists() else {}
_SC.setdefault('ratio_v41_over_v50', 130.0)
W19 = EXP / 'night_v19/runs/w19_20261206/C_L125/checkpoints/checkpoint_6000k'
STRAIGHT19 = {'w_lat': 0.5, 'w_head': 0.3, 'xt_free_m': 0.003, 'head_free_deg': 1.5}
FAM = {
    'w6000k': {'start': W19, 'anchor': W19, 'gait_ref': RES / 'gait_ref_w6000k.json', 'scale': float(_SC.get('ratio_w_over_v50', 1.0)),
               'label': 'parent w6000k checkpoint_6000k', 'bundle': 'v19_sess_w6000k'},
    'v50_8': {'start': EXP / 'friction_v50_20261212/runs/v50_8_friction_steangth/checkpoints/g0_7200k', 'anchor': V5.PARENT,
              'gait_ref': EXP / 'friction_v50_20261212/results/gait_ref.json', 'scale': 1.0,
              'label': 'parent v50_8 g0_7200k', 'bundle': 'v19_sess_v50_8_friction_steangth_7200k'},
    'v41p2': {'start': EXP / 'v13_line_20261209/runs/v41.2/checkpoints/ln_40800k', 'anchor': EXP / 'v13_line_20261209/runs/v41.2/checkpoints/ln_40800k',
              'gait_ref': EXP / 'pitch_v60_20261212/results/gait_ref_v41p2.json', 'scale': float(round(_SC['ratio_v41_over_v50'])),
              'label': 'parent v41.2 ln_40800k', 'bundle': 'v19_sess_v41p2_40800k'},
}
ARMS = {
    'v60_7_pitch_6_13': {'family': 'w6000k', 'band': (6.0, 13.0), 'seed': 60700000},
    'v60_8_pitch_8_13': {'family': 'w6000k', 'band': (8.0, 13.0), 'seed': 60800000},
    'v60_9_pitch_10_13': {'family': 'w6000k', 'band': (10.0, 13.0), 'seed': 60900000},
}
for _a in ARMS.values():
    _F = FAM[_a['family']]
    _a.update(beta=BETA, gait_k=GAIT_K * _F['scale'], scale=_F['scale'], start=str(_F['start']), anchor_ref=str(_F['anchor']), share='fixed 0.01')
ANCHOR = {'fixed': True, 'rad_per_unit': V5.ANCHOR['rad_per_unit']}
START = FAM['w6000k']['start']                                            # (the trainer uses ARMS[arm]['start'])
PARENT = V5.PARENT
V41_WD, V41_PITCH_K = 5.0, 0.536


def band_err(p, band):
    return max(0.0, band[0] - p) + max(0.0, p - band[1])


def pitch_cost(e, scale):
    return -scale * (PITCH['k1'] * e + PITCH['k2'] * e * e + PITCH['k3'] * e ** 3)


def gait_ref(arm):
    return json.loads(Path(FAM[ARMS[arm]['family']]['gait_ref']).read_text())


def cfg_d(arm):
    if ARMS[arm]['family'] == 'v41p2':
        return L.cfg_d(30.0)
    cd = V5.cfg_d()
    if ARMS[arm]['family'] == 'w6000k':
        cd['robust']['v10']['v11']['straight_b'].update(STRAIGHT19)
    return cd


def rug_spec(rng):
    r = L.ranges()['rug']
    u = lambda v: float(rng.uniform(v[0], v[1])) if isinstance(v, (list, tuple)) else float(v)  # noqa: E731
    return L.S.spec('rug', (r['mu'][0], r['mu'][1]), int(r['condim']), u(r['torsion']), u(r['solref_t']), u(r['solimp_w']), u(r['margin']))


def v41_W():
    import v52 as V52
    fx = RES / 'v41p2_fixed'
    fx.mkdir(parents=True, exist_ok=True)
    if not (fx / 'dir_weight.json').exists():
        (fx / 'dir_weight.json').write_text(json.dumps({'wd': V41_WD}))
        (fx / 'pitch.json').write_text(json.dumps({'k': V41_PITCH_K}))
    W = V52.line_W(fx)
    W['pitch_file'] = str(fx / 'pitch.json')
    return W, V52.HW


def make_env(cd, arm, rank, seed, ref):
    B = ARMS[arm]
    fam41 = B['family'] == 'v41p2'
    W, HW = v41_W() if fam41 else (None, None)

    def _init():
        from stable_baselines3.common.monitor import Monitor
        import common13 as C13
        V5.L.C3.install_1839()
        V5.GAIT['k'] = float(B['gait_k'])                                # gait bands x family scale (this worker only)
        V5.TILT['barrier_k'] = float(TILT['barrier_k']) * float(B['scale'])
        V5.STOPC['cap'] = STOP_CAP * float(B['scale'])
        Base = V5._cls()
        VLine = Base.__bases__[0]

        class V60(Base):
            def __init__(self):
                Base.__init__(self, cd, LEVELS[rank % len(LEVELS)], ref, gait_on=True)
                if fam41:
                    self.mode, self.W, self.hw = 'foot', dict(W), HW      # the v41.2 straightness stack (wd 5 fixed)
                self.srng = np.random.default_rng(seed + 7919 * (rank + 1))
                self.band = tuple(B['band'])

            def _surface(self):
                if self.srng.uniform() < P_RUG:
                    self.lvl = 'rug'
                    return rug_spec(self.srng)
                self.lvl = int(LEVELS[int(self.srng.integers(len(LEVELS)))])
                return V5.level(self.lvl)

            def reset(self, *a, **k):                                    # = V50.reset with this walk's surface (rug or friction level)
                sp = self._surface()
                self.force_surface = sp
                obs, info = VLine.reset(self, *a, **k)
                self.n_redraw = 0
                while V5.tilt_est(self.env)[0] > TILT['start_max_deg'] and self.n_redraw < 8:
                    self.n_redraw += 1
                    self.force_surface = sp
                    obs, info = VLine.reset(self)
                self.G = {'n': 0, 'ph': None, 'x0': 0.0, 'tz': [[], []], 'z': [], 'cost_gait': 0.0, 'cost_barrier': 0.0, 'cost_stop': 0.0,
                          'tilt_max': 0.0, 'pitch_max': -90.0, 'roll_max': 0.0, 'above13_ticks': 0, 'cyc': [], 'extra': 0.0, 'tilt13': False}
                self.PT = {'acc': [], 'cyc': [], 'cost': 0.0, 'all': []}
                self.SB = {'w': 0.0, 'vf': None, 'vprev': None, 'av': [], 'v_ref': None, 'cyc': [], 'dv_prev': 0.0, 'dp_prev': 0.0,
                           'c_w': 0.0, 'c_a': 0.0, 'c_os': 0.0, 'c_osc': 0.0, 'w_max': 0.0, 'a_max': 0.0}
                return obs, info

            def step(self, action):
                ph_prev = self.G['ph']
                obs, r, term, trunc, info = Base.step(self, action)
                K = self.K
                if fam41 and term and (info.get('line') or {}).get('stop') == 'tilt13' and self.W.get('stop_charge'):
                    wt = int(round(WALK_S / 0.02))                       # V52 rule: the 13 deg stop also charges the line-cost rate
                    rate_ep = K.get('extra_sum', 0.0) / max(K['n'], 1)
                    if K['n'] < wt - 5:
                        rate = min(rate_ep, getattr(self, '_ema_rate', rate_ep))
                        cs = max(float(self.W['stop_charge']) * rate * (wt - K['n']), -float(self.W.get('stop_cap', 5000.0)))
                        K['cost']['stopc'] += cs
                        r = float(r) + cs
                        info['line']['cost'] = dict(K['cost'])
                pe = V5.tilt_est(self.env)[1]
                P, SB, sc, Q = self.PT, self.SB, float(B['scale']), STAB
                t = 0.02 * self.G['n']
                e3 = self.env
                wsig = float(np.degrees(e3.data.qvel[4]))                 # torso pitch rate (body lateral axis = IMU gyro axis)
                SB['w'] += (0.02 / Q['w_tau']) * (wsig - SB['w'])
                v = float(e3.data.qvel[0:2] @ self.K['fwd'])               # forward torso speed
                SB['vf'] = v if SB['vf'] is None else SB['vf'] + (0.02 / Q['v_tau']) * (v - SB['vf'])
                acc = 0.0 if SB['vprev'] is None else (SB['vf'] - SB['vprev']) / 0.02
                SB['vprev'] = SB['vf']
                cst = 0.0
                if t >= Q['start_s']:
                    SB['w_max'], SB['a_max'] = max(SB['w_max'], abs(SB['w'])), max(SB['a_max'], abs(acc))
                    cw = -sc * Q['w_k'] * (max(0.0, abs(SB['w']) - Q['w_free']) / Q['w_unit']) ** 2
                    ca = -sc * Q['a_k'] * (max(0.0, abs(acc) - Q['a_free']) / Q['a_unit']) ** 2
                    SB['c_w'] += cw
                    SB['c_a'] += ca
                    cst += cw + ca
                    SB['av'].append(v)
                if 0.02 * self.G['n'] >= PITCH['start_s']:
                    P['acc'].append(pe)
                    P['all'].append(pe)
                ph = self.G['ph']
                if ph_prev is not None and ph is not None and ph < ph_prev - 0.5:
                    if SB['av'] and P['acc']:                            # stability per gait cycle: overshoot + momentum oscillation
                        vc, pc = float(np.mean(SB['av'])), float(np.mean(P['acc']))
                        if SB['cyc']:
                            dv, dp = vc - SB['cyc'][-1][0], pc - SB['cyc'][-1][1]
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
                        SB['cyc'].append((vc, pc))
                    SB['av'] = []
                if cst:
                    self.G['extra'] += cst
                    r = float(r) + cst
                if ph_prev is not None and ph is not None and ph < ph_prev - 0.5:
                    if P['acc']:
                        pm = float(np.mean(P['acc']))
                        e = band_err(pm, self.band)
                        c = pitch_cost(e, float(B['scale']))
                        P['cyc'].append((pm, e))
                        P['cost'] += c
                        self.G['extra'] += c
                        r = float(r) + c
                    P['acc'] = []
                if term or trunc:
                    ln = info.get('line') or {}
                    cy = P['cyc']
                    ln['v60'] = {'band': list(self.band), 'pitch_walk_mean': float(np.mean(P['all'])) if P['all'] else None,
                                 'pitch_cyc_mean': float(np.mean([c[0] for c in cy])) if cy else None,
                                 'in_band_share': float(np.mean([c[1] == 0.0 for c in cy])) if cy else None,
                                 'band_err_mean': float(np.mean([c[1] for c in cy])) if cy else None, 'cost_pitch': P['cost'],
                                 'surface': self.lvl, 'cost_stab': SB['c_w'] + SB['c_a'] + SB['c_os'] + SB['c_osc'],
                                 'stab': {'c_w': SB['c_w'], 'c_a': SB['c_a'], 'c_os': SB['c_os'], 'c_osc': SB['c_osc'], 'w_max': SB['w_max'], 'a_max': SB['a_max'],
                                          'dv_cyc': float(np.mean(np.abs(np.diff([c[0] for c in SB['cyc']])))) if len(SB['cyc']) > 1 else None,
                                          'dp_cyc': float(np.mean(np.abs(np.diff([c[1] for c in SB['cyc']])))) if len(SB['cyc']) > 1 else None}}
                    info['line'] = ln
                return obs, r, term, trunc, info
        inner = V60()
        inner.rank = rank
        C13.push_state(inner)
        env = Monitor(inner)
        env.reset(seed=seed + rank)
        return env
    return _init


if __name__ == '__main__':
    print(json.dumps({'arms': ARMS, 'pitch': PITCH, 'scale': _SC}, indent=1, default=str))
