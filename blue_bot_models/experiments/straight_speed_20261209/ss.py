"""Straight-then-fast campaign 2026-12-09 (SIMULATION ONLY, Mac). Shared definitions.

BASELINE (kept frozen): v19_sess_w6000k forward-walking policy = night V19 walking lane C_L125 checkpoint_6000k
  experiments/night_v19/runs/w19_20261206/C_L125/checkpoints/checkpoint_6000k.zip  sha256 47d55dc16d6df01b0ea9861289f97079515541290cb22cb42a73b2556f613fa2
  why: deployed on the Pi (Gemini's default walker), its latest floor log (2026-12-08 20:38, ppo_floor_v19_sess_w6000k_20261208_203824) walked 10 s,
  braked on the scripted stop and stood in 2.3 s with no safety stop, and it is the session walker (start / stop / restart) the agent drives.

TRAINING ENV = the baseline's OWN training env (night V19 walk19: V16Env, lane C_L125, per-foot lift targets, V13 straight_b terms w_lat 0.5 /
w_head 0.3, speed ladder 0.025 m/s p 0.65 + 0.05 m/s; walk19.patch() applied INSIDE every worker) plus, identical for every arm:
  * 1.839 kg (V7 1.76 kg placement + 79 g converter; position ESTIMATED and jittered, c3.install_1839)
  * a per-episode surface: 55 % parquet (mu 0.40-0.50), 15 % medium grip, 30 % rug (the surface campaign's rug range; ESTIMATES)
and the ONLY difference between arms:
  DRIFT  line anchored at the start of the Walk_Forward episode (start torso ground position, start heading = commanded direction); torso signed
         sideways distance y from that fixed line (simulator position: reward only, never a policy input); at every gait-cycle end (the
         stepping reference's phase wrap) the mean of y over that cycle, ybar; cost w_drift * |ybar| / 1 cm (linear, no free zone, no cap),
         only while walking forward (before the return-to-crouch). Heading tracking terms stay as they were.
Policy inputs unchanged (116 Pi-available entries)."""
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PKG = HERE.parents[1]
EXP = PKG / 'experiments'
for p in (str(EXP / 'surface_20261209'), str(EXP / 'campaign_20261209'), str(EXP / 'overnight_20261208'), str(EXP / 'walk_v16' / 'v16'),
          str(EXP / 'night_v19' / 'n19')):
    if p not in sys.path:
        sys.path.insert(0, p)
import surf as S  # noqa: E402  (also adds the evaluation stack paths)

RES = HERE / 'results'
RUNS = HERE / 'runs'
W19 = EXP / 'night_v19' / 'runs' / 'w19_20261206'
BASE = W19 / 'C_L125' / 'checkpoints' / 'checkpoint_6000k'
BASE_LABEL = 'v19_sess_w6000k'
BASE_SHA = '47d55dc16d6df01b0ea9861289f97079515541290cb22cb42a73b2556f613fa2'
LANE = 'C_L125'
ARMS = {'ss_control': 0.0, 'ss_drift_mod': None, 'ss_drift_strong': None}      # w_drift per arm; filled from results/arms.json (set after the audit)
ARM_SEED = {'ss_control': 29600000, 'ss_drift_mod': 29610000, 'ss_drift_strong': 29620000}
MIX = [(0.55, 'parquet'), (0.15, 'medium'), (0.30, 'rug')]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def dumps(o):
    return json.dumps(o, indent=1, default=float)


def arms():
    f = RES / 'arms.json'
    A = dict(ARMS)
    if f.exists():
        A.update(json.loads(f.read_text())['w_drift'])
    return A


def cfg_d():
    import common16 as C16
    import walk19
    walk19.patch()
    cfg = json.loads((W19 / 'config_used.json').read_text())
    cal = json.loads((W19 / 'calibration.json').read_text())
    d = C16.cfg_d_for(cfg, LANE, cal, training=True, scorer_lane=LANE)
    d['robust']['juan'] = {**d['robust']['juan'], 'heavy_kg': [1.76, 1.76], 'p_heavy': 1.0}
    return d


def ranges():
    R = json.loads((S.RES / 'surface_ranges.json').read_text())['ranges']
    return {'parquet': R['parquet'], 'medium': R['medium'], 'rug': R['rug']}


def draw_surface(rng):
    w = np.array([m[0] for m in MIX])
    name = MIX[int(rng.choice(len(MIX), p=w / w.sum()))][1]
    r = ranges()[name]
    u = lambda v: float(rng.uniform(v[0], v[1])) if isinstance(v, (list, tuple)) else float(v)  # noqa: E731
    return S.spec(name, (r['mu'][0], r['mu'][1]), int(r['condim']), u(r['torsion']), u(r['solref_t']), u(r['solimp_w']), u(r['margin']))


def _cls():
    import env_v16

    class VSS(env_v16.V16Env):
        """baseline training env + surface + mass + the cycle-averaged drift cost (w_drift; 0 = control) + a per-episode reward audit."""

        def __init__(self, cfg_d, w_drift):
            env_v16.V16Env.__init__(self, cfg_d)
            self.w_drift = float(w_drift)
            self.sp = None
            self.K = None

        def _draw_friction(self, rng_seed):
            lo, hi = self.sp['mu']
            return float(np.random.default_rng([int(rng_seed), int(self._fcount), 31]).uniform(lo, hi)), self.sp['name']

        def reset(self, *a, **k):
            fs = getattr(self, 'force_surface', None)
            self.sp = draw_surface(self.np_random) if fs is None else fs
            S.apply_surface(self.env, self.sp)
            obs, info = env_v16.V16Env.reset(self, *a, **k)
            e = self.env
            y0 = float(e.yaw())
            f = np.array([math.cos(y0), math.sin(y0)])
            self.K = {'xy0': e.data.qpos[0:2].copy(), 'fwd': f, 'lat': np.array([-f[1], f[0]]), 'ph': None, 'cyc_y': [], 'cyc_means': [],
                      'drift_cost': 0.0, 'R': 0.0, 'n': 0, 'cmd': float(getattr(e.episode, 'v', 0.0) or 0.0)}
            return obs, info

        def step(self, action):
            walking = self._m.get('ret') is None
            obs, r, term, trunc, info = env_v16.V16Env.step(self, action)
            e, K = self.env, self.K
            K['n'] += 1
            extra = 0.0
            if walking and self._m.get('ret') is None:
                d = e.data.qpos[0:2] - K['xy0']
                y = float(d @ K['lat'])
                ph = float(e.phase()) % 1.0
                K['cyc_y'].append(y)
                if K['ph'] is not None and ph < K['ph'] - 0.5 and K['cyc_y']:          # gait cycle ended
                    yb = float(np.mean(K['cyc_y']))
                    K['cyc_means'].append(yb)
                    K['cyc_y'] = []
                    c = self.w_drift * abs(yb) / 0.01
                    K['drift_cost'] += c
                    extra -= c
                K['ph'] = ph
            r = float(r) + extra
            K['R'] += r
            if term or trunc:
                info = dict(info)
                info['ss'] = self.audit()
            return obs, r, term, trunc, info

        def audit(self):
            R9, A, K, v9m = self.r9, self._a, self.K, self._m
            n = max(int(R9.n), 1)
            d = self.env.data.qpos[0:2] - K['xy0']
            sh = dict(R9.sh)
            out = {'surface': self.sp['name'], 'cmd': float(v9m.get('v', K['cmd']) or K['cmd']), 'stop': v9m.get('stop'), 'ticks': int(R9.n),
                   'dist_m': float(d @ K['fwd']), 'lat_m': float(d @ K['lat']), 'cyc_abs_mean_cm': 100 * float(np.mean(np.abs(K['cyc_means']))) if K['cyc_means'] else None,
                   'n_cycles': len(K['cyc_means']), 'drift_unit': float(np.sum(np.abs(K['cyc_means']))) / 0.01,
                   'R_total': K['R'], 'hw_factor_mean': A['hw_factor_sum'] / n,
                   'r9_tick_paid_sum': {k: float(v) for k, v in R9.sum.items()},
                   'r9_tick_max': {k: float(sh[k]) * n for k in ('progress', 'grip', 'straight')},
                   'q_mean': {k: float(v) / n for k, v in R9.q_sum.items()},
                   'pen11': {k: float(v) for k, v in R9.pen.items()}, 'pen14': {k: float(v) for k, v in getattr(R9, 'pen14', {}).items()},
                   'v16_pay': {k: float(v) for k, v in (self.s16 or {}).get('pay', {}).items()},
                   'v16_pen': {k: float(v) for k, v in (self.s16 or {}).get('pen', {}).items()},
                   'stop_pen': float(A['stop_pen']), 'bal_stop': float(getattr(self, 'bal_pen', 0.0)), 'ret': float(A['ret']), 'r9_paid': float(A['r9_paid']),
                   'drift_cost': -K['drift_cost'], 'w_drift': self.w_drift}
            return out
    return VSS


def make_env(cd, w_drift, rank, seed):
    def _init():
        from stable_baselines3.common.monitor import Monitor
        import c3
        import common16 as C16
        import walk19
        walk19.patch()
        c3.install_1839()
        inner = _cls()(cd, w_drift)
        inner.rank = rank
        C16.push_state(inner)
        env = Monitor(inner)
        env.reset(seed=seed + rank)
        return env
    return _init
