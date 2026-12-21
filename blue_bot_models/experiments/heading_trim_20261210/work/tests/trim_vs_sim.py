#!/usr/bin/env python3
"""MAC ONLY (simulation), 2026-12-10. --heading-trim-deg check: the DEPLOYED pipeline (WalkController + CompositeActor, as
tests/composite_vs_sim.py) with the launcher's trim (heading target = first yaw + trim, observation recomputed before the first
action) vs the TRAINING simulator with the same trim on its own heading target (env.command.heading_target += trim after reset).

    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python <this folder>/trim_vs_sim.py v13_line_tilt_6258k [--seconds 15] [--seeds 4]

Per seed: run 1 trim 0 -> travel angle theta (least-squares line of the torso ground path after 2 s vs the start direction,
+ = left); run 2 trim = -theta. Reports per run: the pipeline parity (max |deployed - sim| for observation blocks incl. the
heading input, actions, joint targets), the travel angle, the sideways offset at the end, the nose angle from the start direction,
the heading-watchdog margin (max |yaw - trimmed target|) and the sim outcome. Writes tests/trim_vs_sim_<time>.json.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
_PKG = next(p for p in Path(__file__).resolve().parents if (p / 'experiments' / 'walk_v10').is_dir())   # the Mac workspace root
for _p in (_PKG / 'experiments' / 'walk_v10' / 'physical', _PKG / 'experiments' / 'walk_v10' / 'v10'):
    sys.path.insert(0, str(_p))
import composite_vs_sim as CVS  # noqa: E402  (adds the launcher path)
from bluebot_deploy.controller import WalkController  # noqa: E402

TRIM = [0.0]
RAMP = [5.0]                                      # launcher --heading-trim-ramp-s (0 = all at once)
_orig_start = WalkController.start
_orig_advance = WalkController.advance


def frac(t):
    return 1.0 if RAMP[0] <= 0 else min(1.0, t / RAMP[0])


def _start(self, *a, **k):                       # exactly the launcher's ppo_loop lines after ctl.start(...)
    _orig_start(self, *a, **k)
    self._first_yaw = float(self.heading_target)
    if TRIM[0]:
        self.heading_target = self._first_yaw + math.radians(TRIM[0] * frac(0.0))
        self.obs = self.observation()
    return self.obs


def _advance(self, *a, **k):                      # the launcher sets the ramped target for tick k before ctl.advance (t becomes k dt)
    if TRIM[0]:
        self.heading_target = self._first_yaw + math.radians(TRIM[0] * frac(self.t + self.dt))
    return _orig_advance(self, *a, **k)


WalkController.start = _start
WalkController.advance = _advance


def run(env, walker, seed, mu, placement, kg, trim):
    TRIM[0] = float(trim)
    e = env.env
    P = {}
    orig_reset, orig_step = env.reset, env.step

    tr = math.radians(TRIM[0])

    def heading_error_trimmed():                  # the sim's heading input and heading stop measured from (heading target + ramped trim)
        return (e.yaw() - (e.command.heading_target + tr * frac(float(e.episode.t))) + math.pi) % (2 * math.pi) - math.pi

    def reset(*a, **k):
        r = orig_reset(*a, **k)
        P['xy0'], P['yaw0'] = e.data.qpos[0:2].copy(), float(e.yaw())
        P['xy'], P['yaw'] = [], []
        P['target0'] = float(e.command.heading_target)
        P['tgt'] = []
        return r

    def step(a):
        out = orig_step(a)
        P['xy'].append(e.data.qpos[0:2].copy())
        P['yaw'].append(float(e.yaw()))
        P['tgt'].append(P['target0'] + tr * frac(float(e.episode.t)))
        return out
    env.reset, env.step = reset, step
    if tr:
        e.heading_error = heading_error_trimmed
    try:
        r = CVS.episode(env, walker, seed, mu, placement, kg)
    finally:
        env.reset, env.step = orig_reset, orig_step
        e.__dict__.pop('heading_error', None)
    f = np.array([math.cos(P['yaw0']), math.sin(P['yaw0'])])
    lat = np.array([-f[1], f[0]])
    d = np.asarray(P['xy']) - P['xy0']
    x, y = d @ f, d @ lat
    t = 0.02 * np.arange(1, len(x) + 1)
    sel = t > 2.0
    ang = math.degrees(math.atan(np.polyfit(x[sel], y[sel], 1)[0])) if sel.sum() > 50 and np.ptp(x[sel]) > 0.03 else None
    wrap = lambda v: (v + math.pi) % (2 * math.pi) - math.pi  # noqa: E731
    nose = [math.degrees(wrap(v - P['yaw0'])) for v in P['yaw']]
    err = [math.degrees(wrap(v - g)) for v, g in zip(P['yaw'], P['tgt'])]
    return {'trim_deg': trim, 'seed': seed, 'ticks': r['ticks'], 'parity_max': {'obs_heading': r['max_abs']['obs']['heading[sin,cos]'],
            'obs_all': max(r['max_abs']['obs'].values()), 'action': r['max_abs']['a'], 'target_rad': r['max_abs']['target']},
            'travel_angle_deg': ang, 'forward_m': float(x[-1]), 'sideways_end_cm': float(100 * y[-1]),
            'nose_mean_deg': float(np.mean(nose[100:])) if len(nose) > 100 else None, 'nose_end_deg': nose[-1],
            'watchdog_err_max_deg': float(np.max(np.abs(err))), 'sim': r['sim_outcome']}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('walker')
    ap.add_argument('--seconds', type=float, default=15.0)
    ap.add_argument('--seeds', type=int, default=4)
    ap.add_argument('--ramp', type=float, default=5.0)
    ap.add_argument('--fixed-trim', type=float, default=None, help='use this trim for every seed instead of -(measured angle)')
    a = ap.parse_args()
    RAMP[0] = a.ramp
    out_ramp = a.ramp
    import v10_collect as V
    import common10 as C10
    env = V.make_env(a.seconds)
    out = {'built': time.strftime('%Y-%m-%d %H:%M:%S'), 'walker': a.walker, 'seconds': a.seconds, 'ramp_s': out_ramp, 'runs': []}
    for i in range(a.seeds):
        sd = 16_910_000 + i
        placement, kg = C10.EVAL_PLACEMENTS[i % len(C10.EVAL_PLACEMENTS)]
        mu = (0.6, 0.9)[i % 2]
        r0 = run(env, a.walker, sd, mu, placement, kg, 0.0)
        trim = a.fixed_trim if a.fixed_trim is not None else (-round(r0['travel_angle_deg'], 1) if r0['travel_angle_deg'] is not None else 0.0)
        r1 = run(env, a.walker, sd, mu, placement, kg, trim)
        for r in (r0, r1):
            out['runs'].append(r)
            print(f"seed {sd} trim {r['trim_deg']:+6.1f}: travel angle {r['travel_angle_deg'] if r['travel_angle_deg'] is None else round(r['travel_angle_deg'], 2):>6} deg, "
                  f"forward {r['forward_m']:.2f} m, sideways at end {r['sideways_end_cm']:+6.1f} cm, nose mean {r['nose_mean_deg']:+6.1f} deg, "
                  f"watchdog |err| max {r['watchdog_err_max_deg']:5.1f} deg; parity obs {r['parity_max']['obs_all']:.1e} "
                  f"(heading {r['parity_max']['obs_heading']:.1e}) action {r['parity_max']['action']:.1e}; sim {r['sim']}", flush=True)
    p = Path(__file__).resolve().parent / f"trim_vs_sim_{time.strftime('%Y%m%d_%H%M%S')}.json"
    p.write_text(json.dumps(out, indent=1, default=float) + '\n')
    print(p)


if __name__ == '__main__':
    main()
