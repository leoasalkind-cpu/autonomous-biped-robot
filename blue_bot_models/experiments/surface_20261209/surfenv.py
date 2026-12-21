"""Training env for the surface children of v19_sess_w6000k (SIMULATION ONLY). = the V19.2 env (V16Env, lane C_L125 = the parent's own
config; policy inputs unchanged; V19.2 straightness terms; stance-share cost off) at 1.839 kg (c3: V7 1.76 kg + 79 g converter, position
ESTIMATED and jittered) + a per-episode surface drawn from the branch's mix (results/surface_ranges.json, chosen by sweep_surf.py from the
parent sweep; parquet always in the mix) + shaping:
  stall     after 2 s, every tick whose forward progress over the last 1.5 s is < 30 % of the command's: -w_stall (standing upright, shuffling
            in place or high stepping without advancing all score poorly; the env's own progress reward is unchanged)
  scuff     -w_scuff per swing that never clears 3 mm above the surface / pile top (dragged or caught step)
  margin    -w_margin * c2(4 - Pi-rule margin, 0, 4) per tick, x2 in the first 2 s (startup roll + pitch)
Stop / standing / restart / turn components are not trained (frozen in the session bundle)."""
import json
import math

import numpy as np

import surf as S

BRANCHES = {
    'v19_grip_medium': {'family': 'v19', 'seed': 29300000},
    'v19_grip_high': {'family': 'v19', 'seed': 29310000},
    'v19_grip_rug': {'family': 'v19', 'seed': 29320000},
}
SHAPE = {'w_stall': 0.10, 'w_scuff': 0.05, 'w_margin': 0.05, 'early_x': 2.0}
for b in BRANCHES.values():
    b.update(parent=S.PARENT, parent_label=S.PARENT_LABEL, shape=SHAPE)
STRESS_P = 0.0
CONV_JITTER_M = (0.015, 0.010, 0.040)


def c2(x, free, full):
    return min(1.0, (max(0.0, x - free) / max(full - free, 1e-9)) ** 2)


def ranges():
    return json.loads((S.RES / 'surface_ranges.json').read_text())


def draw(mix, rng):
    """mix = [(weight, range-spec)], range-spec values are [lo, hi] (sampled uniformly) or scalars."""
    w = np.array([m[0] for m in mix], float)
    k = int(rng.choice(len(mix), p=w / w.sum()))
    r = mix[k][1]
    u = lambda v: float(rng.uniform(v[0], v[1])) if isinstance(v, (list, tuple)) else float(v)  # noqa: E731
    sp = S.spec(r['name'], (r['mu'][0], r['mu'][1]), int(r['condim']), u(r['torsion']), u(r['solref_t']), u(r['solimp_w']), u(r['margin']))
    return sp


def cfg_for(branch):
    import env_v192
    cd, cfg = env_v192.cfg_d()
    cd['robust']['juan'] = {**cd['robust']['juan'], 'heavy_kg': [1.76, 1.76], 'p_heavy': 1.0}
    return cd, cfg


def _cls():
    import env_v192

    class VSurf(env_v192.V192Env):
        def __init__(self, cfg_d, branch):
            env_v192.V192Env.__init__(self, cfg_d, w_sym=0.0)
            self.mix = ranges()['train_mix'][branch]
            self.sp = None

        def _draw_friction(self, rng_seed):                # the V8 stack's per-episode sliding-mu hook: the drawn surface's mu
            lo, hi = self.sp['mu']
            return float(np.random.default_rng([int(rng_seed), int(self._fcount), 29]).uniform(lo, hi)), self.sp['name']

        def reset(self, *a, **k):
            e = self.env
            self.sp = draw(self.mix, self.np_random)
            S.apply_surface(e, self.sp)
            obs, info = env_v192.V192Env.reset(self, *a, **k)
            self.M = S.meter_class()(self.env)
            self.n = 0
            self.cost = {'stall': 0.0, 'scuff': 0.0, 'margin': 0.0}
            self.scuffs = 0
            self.stall_ticks = 0
            return obs, info

        def step(self, action):
            obs, r, term, trunc, info = env_v192.V192Env.step(self, action)
            self.n += 1
            t = self.n * 0.02
            M = self.M
            M.tick(t)
            extra = 0.0
            x = M.T['x']
            if t > 2.0 and len(x) > 75:
                if x[-1] - x[-76] < 0.3 * 0.025 * 1.5:
                    extra -= SHAPE['w_stall']
                    self.cost['stall'] += SHAPE['w_stall']
                    self.stall_ticks += 1
            sc = sum(M.k['scuff_events'])
            if sc > self.scuffs:
                p = SHAPE['w_scuff'] * (sc - self.scuffs)
                self.scuffs = sc
                extra -= p
                self.cost['scuff'] += p
            margin = M.T['bound'][-1] - M.T['tilt'][-1]
            q = SHAPE['w_margin'] * c2(4.0 - margin, 0.0, 4.0) * (SHAPE['early_x'] if t < 2.0 else 1.0)
            extra -= q
            self.cost['margin'] += q
            if term or trunc:
                s = M.summary(t)
                info = dict(info)
                info['c3'] = {'stress': self.sp['name'], 'cost': dict(self.cost), 'dist_m': s['dist_m'], 'lat_m': s['lat_end_m'], 'head_deg': s['head_end_deg'],
                              'above_adj': s['above_s'], 'rule_fault': M.rule_fault is not None, 'stall_ticks': self.stall_ticks, 'scuffs': self.scuffs,
                              'stall': bool(not (info.get('v9') or {}).get('stop') and s['dist_m'] < S.STALL_DIST_M)}
            return obs, float(r) + extra, term, trunc, info
    return VSurf


def make_env(branch, cd, rank, seed):
    def _init():
        from stable_baselines3.common.monitor import Monitor
        import c3
        import common16 as C16
        c3.install_1839()
        inner = _cls()(cd, branch)
        inner.rank = rank
        C16.push_state(inner)
        inner.set_cmd(0.025)
        env = Monitor(inner)
        env.reset(seed=seed + rank)
        return env
    return _init


sha = S.__dict__.get('sha') or (lambda p: __import__('hashlib').sha256(open(p, 'rb').read()).hexdigest())


def dumps(o):
    return json.dumps(o, indent=1, default=float)
