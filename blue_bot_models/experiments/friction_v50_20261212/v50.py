"""V50 friction-strength campaign, 12-12 night (SIMULATION ONLY, Mac). Shared definitions.

User 12-12 00:20: "take v13_CL clearance and train it over night on friction 4,6,8,10, penalize extremely if it changes the way it walks
... call them v50_{4,6,8,10}_friction_steangth ... in 5 hours see which 2 models are best and give them all of the rest of the compute
until 10 tomorrow ... do not allow the tilt to exceed 13!" + 00:40: natural selection, every iteration starts from the best so far.

PARENT (frozen, read-only): v13_CL_clearance_3500k = walk_v13/runs/v13_20261203/CL_clearance/checkpoints/checkpoint_3500k
  zip sha256 c218db63...  vecnormalize a06bdbdc...  (#3 of 21 on high friction in the 12-11 friction study; the V19 session walk)

TRAINING ENV = the parent's own V13Env (CL lane, its own 'clearance' objective = its training reward), 30 s walks, 1.839 kg, the saved
V13 training state, every protective stop unchanged, through line.VLine (mode 'plain' = no line terms) plus:
  * FRICTION: every episode on the arm's level i of the friction study: sliding mu 0.45 + 0.205 i (+-0.01), torsion 0.005 + 0.0055 i,
    condim 4, parquet softness (dual_controller_20261211/friction_study.level).
  * REALISTIC START: a reset whose robot already stands above 6 deg estimated tilt (the randomised V13 robot sometimes stands at
    8-12 deg before any action; the real robot stands at ~2.7 deg) is re-drawn (up to 8 times).
  * TILT <= 13 deg (hard): estimated robot tilt = hypot(sim pitch + 3.2 deg (the measured robot-vs-sim lean offset), roll). Above 13 deg
    the walk STOPS like any protective stop (-50 + the V11 stop charge + the charge below) and a barrier cost grows from 11.5 deg.
    The existing 13 deg forward-pitch cost of the line runs (k 0.134 above 12 deg) stays.
  * GAIT LOCK, layer 1 (trainer, train_v50.AnchoredPPO): every PPO minibatch adds beta x KL(parent || child) on the SAME observations
    (the joint commands the parent would give in that exact situation), beta adapted every rollout so the RMS difference of the mean joint
    commands stays <= ANCHOR['budget_deg'] (x2 when above 1.5 x budget, /1.5 when below budget / 1.5). The policy residual is 0.25 rad
    per unit action; the parent's own exploration noise is ~1.6 deg.
  * GAIT LOCK, layer 2 (env): per gait cycle, step length, toe lift (each foot) and torso height vs the PARENT'S OWN PARQUET GAIT
    (results/gait_ref.json, measured deterministic on level 0 in this env): free band, then u(x) = x^2 (x <= 2) / linear beyond, x = excess
    in units; cost = GAIT['k'] x (u_step + mean(u_lift) + u_height) per cycle.
  * STOP CHARGE for the v50 costs: a stop also costs the remaining ticks x the walk's running v50 cost rate (capped), so ending a walk
    early never escapes the gait or tilt costs.
Policy inputs unchanged (the parent's 147-entry observation)."""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
for p in (str(EXP / 'v13_line_20261209'), str(EXP / 'dual_controller_20261211'), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import line as L  # noqa: E402  (also puts campaign / surface / walk_v13 stacks on the path)

RUNS = Path(__import__('os').environ.get('V50_RUNS', str(HERE / 'runs')))   # V50_RUNS: orchestrator dry runs only
RES = HERE / 'results'
PARENT = EXP / 'walk_v13/runs/v13_20261203/CL_clearance/checkpoints/checkpoint_3500k'
PARENT_LABEL = 'v13_CL_clearance_3500k'
PARENT_SHA = 'c218db63c7f07fe94315362b876dc9f16997e0c9dfa05dfffe54affacbec2644'
WALK_S = 30.0
ARMS = {f'v50_{i}_friction_steangth': {'level': i, 'seed': 50000000 + 10000 * i} for i in (4, 6, 8, 10)}
TILT = {'limit_deg': 13.0, 'offset_deg': 3.2, 'barrier_from_deg': 11.5, 'barrier_k': 0.3, 'start_max_deg': 6.0}
ANCHOR = {'beta0': 1.0, 'beta_min': 1.0, 'beta_max': 1e4, 'budget_deg': 1.0, 'up': 2.0, 'down': 1.5, 'rad_per_unit': 0.25}
GAIT = {'k': 3.0, 'step_band': 0.15, 'lift_band_lo': 0.15, 'lift_band_hi': 0.40, 'rel_unit': 0.10, 'height_band_m': 0.005,
        'height_unit_m': 0.005, 'start_s': 2.0}
STOPC = {'cap': 2000.0, 'min_ticks': 100}


def level(i):
    mu = 0.45 + 0.205 * i
    return {'name': f'fric{i}', 'mu': [mu - 0.01, mu + 0.01], 'condim': 3 if i == 0 else 4, 'torsion': 0.005 + 0.0055 * i,
            'solref_t': 0.02, 'solimp_w': 0.001, 'margin': 0.0}


def gait_ref():
    f = RES / 'gait_ref.json'
    return json.loads(f.read_text()) if f.exists() else None


def cfg_d(seconds=WALK_S):
    import common13 as C13
    root = C13.RUNS / 'v13_20261203'
    cal = json.loads((root / 'calibration.json').read_text())
    cd = C13.cfg_d_for(C13.load_config(root / 'config_used.json'), 'CL', 'clearance', cal, seconds=float(seconds))
    cd['robust']['juan'] = {**cd['robust']['juan'], 'heavy_kg': [1.76, 1.76], 'p_heavy': 1.0}
    return cd


def _u(x):
    return x * x if x <= 2.0 else 4.0 + 4.0 * (x - 2.0)


def tilt_est(e):
    g = e.gravity_robot()
    p = math.degrees(math.atan2(g[0], -g[2])) + TILT['offset_deg']
    r = math.degrees(math.atan2(-g[1], -g[2]))
    return math.hypot(p, r), p, r


def _cls():
    VLine = L._cls()

    class V50(VLine):
        def __init__(self, cfg_d_, lvl, ref=None, gait_on=True):
            VLine.__init__(self, cfg_d_, 'plain', {}, pitch=True, hw=None)
            self.lvl = lvl
            self.ref = ref
            self.gait_on = bool(gait_on) and ref is not None
            self.force_surface = level(lvl)

        def reset(self, *a, **k):
            self.force_surface = level(self.lvl)
            obs, info = VLine.reset(self, *a, **k)
            self.n_redraw = 0
            while tilt_est(self.env)[0] > TILT['start_max_deg'] and self.n_redraw < 8:   # realistic start (robot stands ~2.7 deg)
                self.n_redraw += 1
                self.force_surface = level(self.lvl)
                obs, info = VLine.reset(self)
            self.G = {'n': 0, 'ph': None, 'x0': 0.0, 'tz': [[], []], 'z': [], 'cost_gait': 0.0, 'cost_barrier': 0.0, 'cost_stop': 0.0,
                      'tilt_max': 0.0, 'pitch_max': -90.0, 'roll_max': 0.0, 'above13_ticks': 0, 'cyc': [], 'extra': 0.0, 'tilt13': False}
            return obs, info

        def _cycle_cost(self, x_now):
            G, R, P = self.G, self.ref, GAIT
            step = x_now - G['x0']
            lifts = [max(z) - min(z) if len(z) > 3 else None for z in G['tz']]
            zm = float(np.mean(G['z'])) if G['z'] else None
            rec = {'t': 0.02 * G['n'], 'step_m': step, 'lift_m': lifts, 'z_m': zm}
            G['cyc'].append(rec)
            if not self.gait_on or 0.02 * G['n'] < P['start_s']:
                return 0.0
            us = _u(max(0.0, abs(step / R['step_m'] - 1.0) - P['step_band']) / P['rel_unit'])
            ul = []
            for f in (0, 1):
                if lifts[f] is None:
                    continue
                rr = lifts[f] / R['lift_m'][f] - 1.0
                ex = max(0.0, -rr - P['lift_band_lo']) if rr < 0 else max(0.0, rr - P['lift_band_hi'])
                ul.append(_u(ex / P['rel_unit']))
            uh = _u(max(0.0, abs(zm - R['z_m']) - P['height_band_m']) / P['height_unit_m']) if zm is not None else 0.0
            c = -P['k'] * (us + (float(np.mean(ul)) if ul else 0.0) + uh)
            rec['cost'] = c
            return c

        def step(self, action):
            obs, r, term, trunc, info = VLine.step(self, action)
            e, G, K = self.env, self.G, self.K
            G['n'] += 1
            extra = 0.0
            ti, pe, ro = tilt_est(e)
            G['tilt_max'] = max(G['tilt_max'], ti)
            G['pitch_max'] = max(G['pitch_max'], pe)
            G['roll_max'] = max(G['roll_max'], abs(ro))
            G['above13_ticks'] += int(ti > TILT['limit_deg'])
            if ti > TILT['barrier_from_deg']:
                cb = -TILT['barrier_k'] * (ti - TILT['barrier_from_deg']) ** 2
                G['cost_barrier'] += cb
                extra += cb
            d = e.data.qpos[0:2] - K['xy0']
            x = float(d @ K['fwd'])
            tz = self.toe_points()[:, 2]
            G['tz'][0].append(float(tz[0]))
            G['tz'][1].append(float(tz[1]))
            G['z'].append(float(e.data.qpos[2]))
            ph = float(e.phase()) % 1.0
            if G['ph'] is not None and ph < G['ph'] - 0.5:                 # gait cycle ended (same rule as line.VLine)
                cg = self._cycle_cost(x)
                G['cost_gait'] += cg
                extra += cg
                G['x0'], G['tz'], G['z'] = x, [[], []], []
            G['ph'] = ph
            stop_v50 = None
            if not (term or trunc) and ti > TILT['limit_deg']:              # hard 13 deg limit: a protective stop
                stop_v50 = 'tilt13'
                term = True
                G['tilt13'] = True
                ch = float(self.r9.stop_charge()) if hasattr(self.r9, 'stop_charge') else 0.0
                extra += -50.0 + ch
                G['cost_stop'] += -50.0 + ch
            G['extra'] += extra
            if term or trunc:
                v9s = (info.get('v9') or {}).get('stop') or stop_v50
                wt = int(round(WALK_S / 0.02))
                if v9s and v9s != 'ended' and G['n'] < wt - 5:
                    rate = min(0.0, G['extra'] / max(G['n'], 1), getattr(self, '_ema50', 0.0))
                    cs = max(rate * (wt - G['n']), -STOPC['cap'])
                    G['cost_stop'] += cs
                    extra += cs
                elif G['n'] >= STOPC['min_ticks']:
                    rr = G['extra'] / max(G['n'], 1)
                    self._ema50 = rr if not hasattr(self, '_ema50') else 0.9 * self._ema50 + 0.1 * rr
            r = float(r) + extra
            if term or trunc:
                info = dict(info)
                ln = dict(info.get('line') or {})
                if stop_v50:
                    ln['stop'] = stop_v50
                cy = [c for c in G['cyc'] if c['t'] >= GAIT['start_s']]
                ln.setdefault('t', 0.02 * G['n'])
                ln.setdefault('dist_m', x)
                ln.setdefault('lat_m', float(d @ K['lat']))
                ln['v50'] = {'level': self.lvl, 'tilt_max': G['tilt_max'], 'pitch_est_max': G['pitch_max'], 'roll_max': G['roll_max'],
                             'above13_s': 0.02 * G['above13_ticks'], 'tilt13': G['tilt13'], 'redraws': getattr(self, 'n_redraw', 0), 'cost_gait': G['cost_gait'],
                             'cost_barrier': G['cost_barrier'], 'cost_stop': G['cost_stop'], 'n_cyc': len(cy),
                             'step_m': float(np.median([c['step_m'] for c in cy])) if cy else None,
                             'lift_m': [float(np.median([c['lift_m'][f] for c in cy if c['lift_m'][f] is not None])) if cy else None for f in (0, 1)],
                             'z_m': float(np.median([c['z_m'] for c in cy if c['z_m'] is not None])) if cy else None}
                info['line'] = ln
            return obs, r, term, trunc, info
    return V50


def make_env(cd, lvl, rank, seed, ref, gait_on=True):
    def _init():
        from stable_baselines3.common.monitor import Monitor
        import common13 as C13
        L.C3.install_1839()
        inner = _cls()(cd, lvl, ref, gait_on)
        inner.rank = rank
        C13.push_state(inner)
        env = Monitor(inner)
        env.reset(seed=seed + rank)
        return env
    return _init
