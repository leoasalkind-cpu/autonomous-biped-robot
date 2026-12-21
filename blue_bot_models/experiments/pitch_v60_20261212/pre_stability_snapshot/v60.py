"""V60 forward-pitch campaign, 12-12 afternoon (SIMULATION ONLY, Mac). Shared definitions.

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
  robot needing constant corrections; its arms must first learn to launch under 13 deg."""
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
_SC = json.loads((RES / 'scale_v60.json').read_text()) if (RES / 'scale_v60.json').exists() else {'ratio_v41_over_v50': 130.0}
FAM = {
    'v50_8': {'start': EXP / 'friction_v50_20261212/runs/v50_8_friction_steangth/checkpoints/g0_7200k', 'anchor': V5.PARENT,
              'gait_ref': EXP / 'friction_v50_20261212/results/gait_ref.json', 'scale': 1.0,
              'label': 'parent v50_8 g0_7200k', 'bundle': 'v19_sess_v50_8_friction_steangth_7200k'},
    'v41p2': {'start': EXP / 'v13_line_20261209/runs/v41.2/checkpoints/ln_40800k', 'anchor': EXP / 'v13_line_20261209/runs/v41.2/checkpoints/ln_40800k',
              'gait_ref': RES / 'gait_ref_v41p2.json', 'scale': float(round(_SC['ratio_v41_over_v50'])),
              'label': 'parent v41.2 ln_40800k', 'bundle': 'v19_sess_v41p2_40800k'},
}
ARMS = {
    'v60_2_pitch_8_13': {'family': 'v50_8', 'band': (8.0, 13.0), 'seed': 60200000},
    'v60_3_pitch_10_13': {'family': 'v50_8', 'band': (10.0, 13.0), 'seed': 60300000},
    'v60_5_pitch_8_13': {'family': 'v41p2', 'band': (8.0, 13.0), 'seed': 60500000},
    'v60_6_pitch_10_13': {'family': 'v41p2', 'band': (10.0, 13.0), 'seed': 60600000},
}
for _a in ARMS.values():
    _F = FAM[_a['family']]
    _a.update(beta=BETA, gait_k=GAIT_K * _F['scale'], scale=_F['scale'], start=str(_F['start']), anchor_ref=str(_F['anchor']), share='fixed 0.01')
ANCHOR = {'fixed': True, 'rad_per_unit': V5.ANCHOR['rad_per_unit']}
START = FAM['v50_8']['start']                                            # (the trainer uses ARMS[arm]['start'])
PARENT = V5.PARENT
V41_WD, V41_PITCH_K = 5.0, 0.536


def band_err(p, band):
    return max(0.0, band[0] - p) + max(0.0, p - band[1])


def pitch_cost(e, scale):
    return -scale * (PITCH['k1'] * e + PITCH['k2'] * e * e + PITCH['k3'] * e ** 3)


def gait_ref(arm):
    return json.loads(Path(FAM[ARMS[arm]['family']]['gait_ref']).read_text())


def cfg_d(arm):
    return L.cfg_d(30.0) if ARMS[arm]['family'] == 'v41p2' else V5.cfg_d()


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
                P = self.PT
                if 0.02 * self.G['n'] >= PITCH['start_s']:
                    P['acc'].append(pe)
                    P['all'].append(pe)
                ph = self.G['ph']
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
                                 'surface': self.lvl}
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
