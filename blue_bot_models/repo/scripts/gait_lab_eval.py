#!/usr/bin/env python3
"""Evaluate the UNCHANGED Goal V2 policy under gait variations (blue_bot_rl/v2/gait_lab.py). SIMULATION ONLY: no training,
nothing written outside results/gait_lab/. Identical seeds and physics for every variation.

Cells per variation:
  speed_<case>   constant 0.05 m/s command (0.01 m/s^2 ramp), 20 s          case = nominal / randomized / backfall
  goal_<case>    the complete 1 m goal-reaching task (Goal V2's profile), up to 40 s
  refonly_nominal  the scripted reference alone (zero residual), 0.05 m/s - separates "the reference cannot walk"
                   from "the policy does not tolerate the new reference"

    .venv/bin/python scripts/gait_lab_eval.py                      # all variations, ~3-5 min, 10 processes
    .venv/bin/python scripts/gait_lab_eval.py --variants baseline slow20_stride15 --quick
"""
import argparse
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from blue_bot_rl.v2 import gait_lab as G  # noqa: E402

OUT = ROOT / 'results' / 'gait_lab'


def seeds(quick):
    n = {'nominal': 2, 'randomized': 6, 'backfall': 1} if quick else {'nominal': 4, 'randomized': 12, 'backfall': 2}
    return {c: list(range(970000 + 1000 * i, 970000 + 1000 * i + n[c])) for i, c in enumerate(G.CASES)}


def f(v, p=1, w=6):
    return f'{v:{w}.{p}f}' if isinstance(v, float) and math.isfinite(v) else f'{"nan":>{w}s}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variants', nargs='*', default=list(G.VARIANTS))
    ap.add_argument('--policy', default=str(G.V2_BEST))
    ap.add_argument('--speed', type=float, default=0.05)
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--workers', type=int, default=10)
    a = ap.parse_args()
    S = seeds(a.quick)
    tasks = []
    for v in a.variants:
        for c in G.CASES:
            tasks += [(v, c, 'speed', s, 20.0, a.policy, a.speed) for s in S[c]]
            tasks += [(v, c, 'goal', s, 40.0, a.policy, a.speed) for s in S[c]]
        tasks += [(v, 'nominal', 'speed', s, 20.0, None, a.speed) for s in S['nominal']]
    t0 = time.time()
    with mp.get_context('spawn').Pool(a.workers) as pool:
        rows = pool.map(G.run_episode, tasks, chunksize=1)
    res = {}
    for v in a.variants:
        prof = G.reference_profile(G.variant_config(v), speed=a.speed)
        cells = {}
        for c in G.CASES:
            for mode in ('speed', 'goal'):
                rs = [r for r in rows if r['variant'] == v and r['case'] == c and r['mode'] == mode and r['policy'] == 'goal_v2']
                cells[f'{mode}_{c}'] = G.aggregate(rs)
        cells['refonly_nominal'] = G.aggregate([r for r in rows if r['variant'] == v and r['policy'] == 'reference_only'])
        cls = {k: G.classify(cells[k], prof['ref_cycle_travel_mm']) for k in ('speed_nominal', 'speed_randomized', 'speed_backfall')}
        res[v] = {'spec': G.VARIANTS.get(v, v), 'reference': prof, 'cells': cells, 'classification': cls}
    OUT.mkdir(parents=True, exist_ok=True)
    rep = {'policy': a.policy, 'speed': a.speed, 'seeds': S, 'wall_s': time.time() - t0, 'variants': res}
    path = OUT / ('gait_eval_quick.json' if a.quick else 'gait_eval.json')
    path.write_text(json.dumps(rep, indent=1, default=float) + '\n')

    lines = ['| variant | cycle Hz | sched steps/s | swing / stance s (ref) | ref travel / cycle mm | ankle at floor % | peak joint rad/s |',
             '|' + '---|' * 7]
    for v, r in res.items():
        p = r['reference']
        lines.append(f'| {v} | {p["cycle_hz"]:.2f} | {p["scheduled_steps_per_s"]:.2f} | {p["swing_s"]:.3f} / {p["stance_s"]:.3f} | '
                     f'{p["ref_cycle_travel_mm"]:.1f} | {100 * p["ankle_at_floor_share"]:.0f} | {p["peak_joint_speed_rad_s"]:.2f} |')
    head = ('| variant | cell | unsafe | speed mm/s | stride mm | step mm | alt/s | swing s | stance s | dbl supp | clear mm | '
            'slip/fwd | pitch max | roll max | lat mm/s | yaw drift | lim eps | 1 m ok | genuine |')
    lines += ['', head, '|' + '---|' * 19]
    for v, r in res.items():
        for k in ('speed_nominal', 'speed_randomized', 'speed_backfall', 'goal_randomized', 'goal_backfall', 'refonly_nominal'):
            c = r['cells'][k]
            g = r['classification'].get(k, {}).get('genuine_forward_stepping')
            lines.append(f'| {v} | {k} | {f(c["unsafe"], 2)} | {f(c["speed_mm_s"])} | {f(c["stride_mm"])} | {f(c["step_len_mm"])} | '
                         f'{f(c["alt_per_s"], 2)} | {f(c["swing_s"], 3)} | {f(c["stance_s"], 3)} | {f(c["double_support_share"], 2)} | '
                         f'{f(c["clear_mm"])} | {f(c["slip_per_forward"], 2)} | {f(c["pitch_absmax_deg"])} | {f(c["roll_absmax_deg"])} | '
                         f'{f(c["lat_rate_mm_s"])} | {f(c["yaw_drift_deg"])} | {f(c["lim_episodes"], 2)} | {f(c["reached"], 2)} | '
                         f'{"" if g is None else "yes" if g else "NO"} |')
    lines += ['', 'Reasons for "NO" (speed cells):']
    for v, r in res.items():
        for k, cl in r['classification'].items():
            if not cl['genuine_forward_stepping']:
                lines.append(f'- {v} / {k}: ' + '; '.join(cl['reasons']))
    md = '\n'.join(lines)
    (path.with_suffix('.md')).write_text(md + '\n')
    print(md)
    b = res.get('baseline')
    if b:
        c = b['cells']['speed_nominal']
        print(f'\nGoal V2 baseline gait (speed_nominal): joint ranges hip pitch {c["q_range_hip_pitch_deg"]:.1f}, knee {c["q_range_knee_deg"]:.1f}, '
              f'ankle {c["q_range_ankle_deg"]:.1f} deg; residual RMS {c["residual_rms_deg"]:.1f} deg vs reference deviation from home '
              f'{c["reference_dev_rms_deg"]:.1f} deg; fore-aft foot separation mean {c["foot_sep_mean_mm"]:.1f} / p95 {c["foot_sep_p95_mm"]:.1f} mm; '
              f'lowest ankle {c["ankle_min_deg"]:.1f} deg')
    print(f'wrote {path} and {path.with_suffix(".md")} ({rep["wall_s"]:.0f} s)')


if __name__ == '__main__':
    main()
