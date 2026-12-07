#!/usr/bin/env python3
"""Search the stepping-reference parameters by DYNAMIC simulation (gravity, ground contact, v1 servo model
with latency/delay), then validate the best one. SIMULATION ONLY.

    .venv/bin/python scripts/v2_reference_search.py                 # ~10 min on 10 cores
    .venv/bin/python scripts/v2_reference_search.py --validate-only # re-validate models/v2/stepping_reference.json

Writes models/v2/stepping_reference.json (params + validation report) and
results/v2/reference_search.json (every candidate evaluated). Nothing in models/blue_bot_rl.xml, the
calibration or any v1 run is modified.
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ['PYTHONPATH'] = str(ROOT) + os.pathsep + os.environ.get('PYTHONPATH', '')

import numpy as np  # noqa: E402

from blue_bot_rl.v2.reference import ReferenceParams, save_reference  # noqa: E402

OUT_REF = ROOT / 'models' / 'v2' / 'stepping_reference.json'
OUT_SEARCH = ROOT / 'results' / 'v2' / 'reference_search.json'
# Search box. Every target is still clipped to the TRAINING limits inside the reference.
BOUNDS = {
    'period': (0.40, 1.00), 'sway_deg': (0.0, 10.0), 'sway_phase': (0.0, 1.0), 'lift_m': (0.008, 0.030),
    'swing_frac': (0.20, 0.48), 'swing_abd_deg': (-3.0, 6.0), 'crouch_m': (0.0, 0.020),
    'foot_fwd_m': (-0.012, 0.012), 'ankle_offset_deg': (-4.0, 4.0), 'stance_ext_m': (0.0, 0.010),
    'lift_peak': (0.30, 0.60),
}
KEYS = list(BOUNDS)
SEARCH_SECONDS = 10.0
SEARCH_SEEDS = (0, 1, 2)


def _eval(task):
    """speed None = search objective: in place AND 0.05 m/s stride (both must work); a number = that speed only."""
    params, seconds, seeds, speed = task
    from blue_bot_rl.v2.ref_eval import rollout, score
    speeds = (0.0, 0.05) if speed is None else (speed,)
    ms, scores, out = [], [], {}
    for sp in speeds:
        msp = [rollout(params, seconds=seconds, seed=s, speed=sp)[0] for s in seeds]
        ssp = [score(m, seconds) for m in msp]
        out[sp] = float(np.mean(ssp) - 0.5 * np.std(ssp))
        ms += msp if sp == speeds[0] else []
        scores += ssp
    agg = {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}
    total = float(np.prod([max(v, 0.0) for v in out.values()]) ** (1.0 / len(out)))
    return {'params': params, 'score': total, 'score_by_speed': {str(k): v for k, v in out.items()},
            'min_score': float(min(scores)), 'metrics': agg}


def to_params(x):
    d = ReferenceParams().to_dict()
    for k, v in zip(KEYS, x):
        lo, hi = BOUNDS[k]
        d[k] = float(np.clip(v, lo, hi)) if k != 'sway_phase' else float(v % 1.0)
    return d


def search(pool, n_random, generations, popsize, seed):
    rng = np.random.default_rng(seed)
    lo = np.array([BOUNDS[k][0] for k in KEYS])
    hi = np.array([BOUNDS[k][1] for k in KEYS])
    results = []
    t0 = time.time()
    xs = lo + rng.uniform(size=(n_random, len(KEYS))) * (hi - lo)
    xs[0] = [ReferenceParams().to_dict()[k] for k in KEYS]
    xs[1] = [ReferenceParams(sway_deg=0.0).to_dict()[k] for k in KEYS]
    batch = [(to_params(x), SEARCH_SECONDS, SEARCH_SEEDS, None) for x in xs]
    results += pool.map(_eval, batch)
    print(f'random phase: {len(results)} candidates, best {max(r["score"] for r in results):.3f} '
          f'({time.time() - t0:.0f} s)', flush=True)
    # (mu, lambda) evolution strategy around the elite
    sigma = 0.15 * (hi - lo)
    for g in range(generations):
        elite = sorted(results, key=lambda r: -r['score'])[:max(4, popsize // 6)]
        ex = np.array([[e['params'][k] for k in KEYS] for e in elite])
        wts = np.log(len(elite) + 0.5) - np.log(np.arange(1, len(elite) + 1))
        wts /= wts.sum()
        mean = wts @ ex
        cand = []
        for i in range(popsize):
            base = ex[i % len(ex)] if i < len(ex) else mean
            cand.append(base + rng.normal(size=len(KEYS)) * sigma)
        batch = [(to_params(x), SEARCH_SECONDS, SEARCH_SEEDS, None) for x in cand]
        results += pool.map(_eval, batch)
        sigma *= 0.85
        best = max(results, key=lambda r: r['score'])
        bm = best['metrics']
        print(f'gen {g + 1}/{generations}: best {best["score"]:.3f} {best["score_by_speed"]}  alt/s {bm["alt_steps_per_s"]:.2f} '
              f'clear {bm["mean_step_clearance_mm"]:.1f} mm  tilt {bm["max_tilt_deg"]:.1f}  imp {bm["max_impact_bw"]:.2f} '
              f'({time.time() - t0:.0f} s)', flush=True)
    return results


def validate(pool, params, seeds=20, seconds=20.0):
    """Full validation: 20 s episodes on many seeds (random initial joint offsets +-0.05 rad and velocities),
    nominal physics, plus robustness probes. Returns (pass, report)."""
    from blue_bot_rl.v2.ref_eval import rollout  # noqa: F401
    tasks = [(params, seconds, (s,), 0.0) for s in range(100, 100 + seeds)]
    res = pool.map(_eval, tasks)
    ms = [r['metrics'] for r in res]
    col = lambda k: np.array([m[k] for m in ms])
    summary = {
        'episodes': seeds, 'seconds': seconds,
        'survival_rate': float(col('survived').mean()), 'falls': int(col('fell').sum()), 'hardware_stops': int(col('broke').sum()),
        'mean_real_steps': float(col('real_steps').mean()), 'mean_alternating_steps': float(col('alternating_steps').mean()),
        'mean_alternating_share': float(col('alternating_share').mean()),
        'alt_steps_per_s': float(col('alt_steps_per_s').mean()), 'scheduled_steps_per_s': float(col('scheduled_steps_per_s').mean()),
        'min_alt_steps_per_s': float(col('alt_steps_per_s').min()),
        'mean_step_clearance_mm': float(col('mean_step_clearance_mm').mean()),
        'min_step_clearance_mm': float(col('min_step_clearance_mm').min()),
        'steps_left': float(col('steps_left').mean()), 'steps_right': float(col('steps_right').mean()),
        'mean_airtime_s': float(col('mean_airtime_s').mean()),
        'mean_stance_slip_speed_mps': float(col('mean_stance_slip_speed_mps').mean()),
        'max_tilt_deg': float(col('max_tilt_deg').max()), 'max_impact_bw_5ms': float(col('max_impact_bw').max()),
        'max_impact_raw_bw_1ms': float(col('max_impact_raw_bw').max()),
        'mean_abs_lateral_m': float(np.abs(col('lateral_m')).mean()), 'mean_abs_forward_m': float(np.abs(col('forward_m')).mean()),
        'mean_abs_yaw_drift_deg': float(np.abs(col('yaw_drift_deg')).mean()),
        'episodes_with_leg_contact': int((col('leg_contact_steps') > 0).sum()),
        'max_leg_overlap_mm': float(col('max_leg_overlap_mm').max()),
        'min_knee_deg': float(col('min_knee_deg').min()), 'peak_torque_stall': float(col('peak_torque_stall').max()),
    }
    criteria = {
        'no_falls_or_stops': summary['falls'] == 0 and summary['hardware_stops'] == 0,
        'repeated_alternating_steps': summary['min_alt_steps_per_s'] >= 0.7 * summary['scheduled_steps_per_s'],
        'alternation': summary['mean_alternating_share'] >= 0.9,
        'clearance_ge_8mm': summary['min_step_clearance_mm'] >= 8.0 * 0.6 and summary['mean_step_clearance_mm'] >= 8.0,
        'both_feet_step': min(summary['steps_left'], summary['steps_right']) >= 0.4 * max(summary['steps_left'], summary['steps_right']),
        'no_leg_collision': summary['episodes_with_leg_contact'] == 0,
        'knee_not_hyperextended': summary['min_knee_deg'] >= 0.0,
        'upright_tilt_lt_20deg': summary['max_tilt_deg'] < 20.0,
        'low_slip': summary['mean_stance_slip_speed_mps'] < 0.03,
    }
    fwd = [r['metrics'] for r in pool.map(_eval, [(params, seconds, (s,), 0.05) for s in range(100, 100 + seeds // 2)])]
    fcol = lambda k: np.array([m[k] for m in fwd])
    forward = {'command_mps': 0.05, 'episodes': len(fwd), 'survival_rate': float(fcol('survived').mean()),
               'forward_speed_mps': float(fcol('forward_speed_mps').mean()), 'alt_steps_per_s': float(fcol('alt_steps_per_s').mean()),
               'mean_step_clearance_mm': float(fcol('mean_step_clearance_mm').mean()),
               'mean_abs_lateral_m': float(np.abs(fcol('lateral_m')).mean()),
               'mean_abs_yaw_drift_deg': float(np.abs(fcol('yaw_drift_deg')).mean()),
               'max_tilt_deg': float(fcol('max_tilt_deg').max()), 'falls': int(fcol('fell').sum()), 'stops': int(fcol('broke').sum()),
               'note': 'information only (open loop); forward walking is what the residual policy is trained for'}
    return all(criteria.values()), {'summary': summary, 'criteria': criteria, 'forward_0.05_open_loop': forward,
                                    'per_episode': ms}


def robustness(pool, params, seconds=10.0):
    """Probes (reported, not required): servo/timing/contact changes the residual policy must absorb."""
    probes = {'action_delay_2': {'nominal_action_delay_steps': 2}, 'latency_19ms': {'nominal_latency_s': 0.019},
              'kp_x0.7': {'kp': 10.5}, 'kp_x1.3': {'kp': 19.5}, 'armature_1e-3': {'armature': 0.001},
              'stall_x0.85': {'stall_torque': 3.43 * 0.85}}
    out = {}
    for name, robot in probes.items():
        tasks = [(params, seconds, (s,), 0.0, robot) for s in range(200, 205)]
        res = pool.map(_eval_robot, tasks)
        out[name] = {'survival': float(np.mean([r['survived'] for r in res])),
                     'alt_steps_per_s': float(np.mean([r['alt_steps_per_s'] for r in res])),
                     'clear_mm': float(np.mean([r['mean_step_clearance_mm'] for r in res])),
                     'max_tilt_deg': float(np.max([r['max_tilt_deg'] for r in res]))}
    return out


def _eval_robot(task):
    params, seconds, seeds, speed, robot = task
    from blue_bot_rl.v2.ref_eval import rollout
    m, _ = rollout(params, seconds=seconds, seed=seeds[0], speed=speed, robot=robot)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--random', type=int, default=200)
    ap.add_argument('--generations', type=int, default=6)
    ap.add_argument('--popsize', type=int, default=80)
    ap.add_argument('--workers', type=int, default=min(os.cpu_count() or 4, 10))
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--validate-only', action='store_true')
    ap.add_argument('--top', type=int, default=8, help='validate this many of the best candidates')
    args = ap.parse_args()
    ctx = mp.get_context('spawn')
    with ctx.Pool(args.workers) as pool:
        if args.validate_only:
            params = json.loads(OUT_REF.read_text())['params']
            ok, rep = validate(pool, params)
            print(json.dumps({'pass': ok, **{k: rep[k] for k in ('summary', 'criteria', 'forward_0.05_open_loop')}}, indent=2))
            return
        results = search(pool, args.random, args.generations, args.popsize, args.seed)
        OUT_SEARCH.parent.mkdir(parents=True, exist_ok=True)
        OUT_SEARCH.write_text(json.dumps({'bounds': BOUNDS, 'seconds': SEARCH_SECONDS, 'seeds': SEARCH_SEEDS,
                                          'results': sorted(results, key=lambda r: -r['score'])}, indent=1))
        chosen = None
        for cand in sorted(results, key=lambda r: -r['score'])[:args.top]:
            ok, rep = validate(pool, cand['params'])
            s = rep['summary']
            print(f"validate score {cand['score']:.3f}: pass={ok} surv {s['survival_rate']:.2f} alt/s {s['alt_steps_per_s']:.2f} "
                  f"(min {s['min_alt_steps_per_s']:.2f}) clear {s['mean_step_clearance_mm']:.1f} (min {s['min_step_clearance_mm']:.1f}) "
                  f"tilt {s['max_tilt_deg']:.1f} imp {s['max_impact_bw_5ms']:.2f}/{s['max_impact_raw_bw_1ms']:.2f} "
                  f"slip {s['mean_stance_slip_speed_mps']:.3f} failed={[k for k, v in rep['criteria'].items() if not v]}",
                  flush=True)
            if ok:
                chosen = (cand, rep)
                break
        if chosen is None:
            print('NO VALID REFERENCE FOUND: do not start PPO. See results/v2/reference_search.json', flush=True)
            sys.exit(2)
        cand, rep = chosen
        rob = robustness(pool, cand['params'])
        report = {'validation': {k: rep[k] for k in ('summary', 'criteria', 'forward_0.05_open_loop')}, 'passed': True,
                  'search_score': cand['score'], 'robustness_probes': rob,
                  'created': time.strftime('%Y-%m-%dT%H:%M:%S'), 'simulation_only': True}
        save_reference(OUT_REF, ReferenceParams.from_dict(cand['params']), report)
        print(json.dumps(report, indent=2))
        print(f'saved {OUT_REF}')


if __name__ == '__main__':
    main()
