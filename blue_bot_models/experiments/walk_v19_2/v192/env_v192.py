"""V19.2 "straiter" training environment (SIMULATION ONLY) = the V19 walking lane's V16Env (C_L125: V16 / V14 balance terms with natural lean,
pitch kicks both directions, per-foot ankle-lift credit 1.25 x baseline, stance slip, keep-moving, fall / stop charges, 1.76 kg both covers,
50 Hz servo / bus model, every protective stop; the saved V13 training state via push_state), with:
  * the per-foot lift targets and the V13 straight terms applied INSIDE every worker process (night V19 applied them with a main-process patch;
    spawned workers may not have seen it), heading weight reduced: straight_b w_lat 0.5 (per tick), w_head 0.15 (was 0.3);
  * command fixed at 0.025 m/s (no 0.05 m/s ladder: speed training comes later);
  * cross-track along the START LINE (start ground position + initial forward direction, simulated body position): at every gait-cycle
    boundary after 1 s, w_xt * c2(|offset|, 10 mm, 60 mm), and at the finish of a completed walk w_fin * c2(|offset|, 10 mm, 80 mm) - absolute
    values, so drifting out and coming back still registers; heading at cycle boundaries w_hs * c2(|heading|, 2, 12 deg) (smaller);
  * optional mild L/R symmetry cost (w_sym, default 0 = off): at each gait-cycle boundary, w_sym * min(1, |stance ticks L - R| / total / 0.1)
    (stance share asymmetry was the parent's drift predictor in simulation, r = +0.35).
Policy inputs unchanged (116 Pi-available entries, the parent's fixed in-env scaling)."""
import math

import numpy as np

import common192 as C
from env_v16 import V16Env


def c2(x, free, full):
    return min(1.0, (max(0.0, x - free) / max(full - free, 1e-9)) ** 2)


class V192Env(V16Env):
    def __init__(self, cfg_d, overrides=None, w_sym=0.0):
        super().__init__(cfg_d, overrides)
        self.w_sym = float(w_sym)
        self.k = None

    def _resolve(self, rec, cont):                          # per-foot lift targets (night V19 intent)
        tf = self.Lc.get('target_feet')
        if not tf:
            return super()._resolve(rec, cont)
        h0 = self.H16
        self.H16 = float(tf[rec['foot']])
        try:
            return super()._resolve(rec, cont)
        finally:
            self.H16 = h0

    def reset(self, *a, **k):
        obs, info = super().reset(*a, **k)
        e = self.env
        y0 = float(e.yaw())
        f = np.array([math.cos(y0), math.sin(y0)])
        self.k = {'yaw0': y0, 'xy0': e.data.qpos[0:2].copy(), 'fwd': f, 'lat': np.array([-f[1], f[0]]), 'ph': None, 'n': 0, 'xt_cost': 0.0,
                  'hs_cost': 0.0, 'fin_cost': 0.0, 'sym_cost': 0.0, 'cyc': 0, 'cyc_y': [], 'air': [0, 0], 'steps': [[], []]}
        return obs, info

    def step(self, action):
        obs, r, term, trunc, info = super().step(action)
        e, K, S = self.env, self.k, C.SHAPE
        K['n'] += 1
        t = K['n'] * 0.02
        d = e.data.qpos[0:2] - K['xy0']
        x, y = float(d @ K['fwd']), float(d @ K['lat'])
        h = math.degrees((float(e.yaw()) - K['yaw0'] + math.pi) % (2 * math.pi) - math.pi)
        extra = 0.0
        ph = float(e.phase()) % 1.0
        if K['ph'] is not None and ph < K['ph'] - 0.5 and t > 1.0:
            p = S['w_xt'] * c2(abs(y), S['xt_free_m'], S['xt_full_m'])
            q = S['w_hs'] * c2(abs(h), S['hs_free_deg'], S['hs_full_deg'])
            K['xt_cost'] += p
            K['hs_cost'] += q
            K['cyc'] += 1
            K['cyc_y'].append(abs(y))
            extra -= p + q
        K['ph'] = ph
        if self.w_sym > 0.0:                                 # stance-time symmetry over the last gait cycle (the parent's drift predictor)
            loads = e.foot_forces() / max(float(e.weight), 1e-6)
            for leg in (0, 1):
                K['air'][leg] = K['air'][leg] + int(loads[leg] > 0.05) if isinstance(K['air'][leg], int) else int(loads[leg] > 0.05)
            if K['ph'] == ph and K['cyc'] and K.get('_sym_cyc') != K['cyc']:
                K['_sym_cyc'] = K['cyc']
                sL, sR = K['air']
                if sL + sR > 0:
                    p = self.w_sym * min(1.0, abs(sL - sR) / (sL + sR) / 0.1)
                    K['sym_cost'] += p
                    extra -= p
                K['air'] = [0, 0]
        if term or trunc:
            v9 = info.get('v9') or {}
            if not v9.get('stop'):                          # finished walk: absolute offset from the start line at the finish
                p = S['w_fin'] * c2(abs(y), S['fin_free_m'], S['fin_full_m'])
                K['fin_cost'] += p
                extra -= p
            info = dict(info)
            info['v192'] = {'t': t, 'dist_m': x, 'lat_m': y, 'head_deg': h, 'xt_cost': K['xt_cost'], 'hs_cost': K['hs_cost'], 'fin_cost': K['fin_cost'],
                            'sym_cost': K['sym_cost'], 'cycles': K['cyc'], 'cyc_lat_abs_mean': float(np.mean(K['cyc_y'])) if K['cyc_y'] else None,
                            'stop': v9.get('stop')}
        return obs, float(r) + extra, term, trunc, info


def cfg_d():
    import copy
    import json
    import common16 as C16
    cfg = json.loads(C.CFG.read_text())
    cal = json.loads(C.CAL.read_text())
    d = C16.cfg_d_for(cfg, C.LANE, cal, training=True, scorer_lane=C.LANE)
    d['robust']['v10']['v11']['straight_b'].update(C.STRAIGHT_B)
    v19 = copy.deepcopy(cfg.get('v19') or {})
    v19['speeds'] = [0.025]
    v19['straight_b'] = C.STRAIGHT_B
    d['robust']['v10']['v19'] = v19
    return d, cfg


def make_env(cfg, rank, seed, w_sym=0.0):
    def _init():
        from stable_baselines3.common.monitor import Monitor
        import common16 as C16
        inner = V192Env(cfg, w_sym=w_sym)
        inner.rank = rank
        C16.push_state(inner)
        inner.set_cmd(0.025)
        env = Monitor(inner)
        env.reset(seed=seed + rank)
        return env
    return _init
