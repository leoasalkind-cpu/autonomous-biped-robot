#!/usr/bin/env python3
"""Evaluate a v2 policy against the scripted reference alone (held-out seeds, deterministic, nominal physics).
SIMULATION ONLY.

    .venv/bin/python scripts/v2_evaluate.py runs_v2/smoke_v2_50k                    # final_model, 20 eps x 20 s
    .venv/bin/python scripts/v2_evaluate.py runs_v2/walk_v2 --model checkpoints/blue_bot_v2_1000000_steps.zip
    .venv/bin/python scripts/v2_evaluate.py --reference-only                         # the reference by itself

Metrics per command (0 m/s = stepping in place, 0.05 m/s = walking): survival, falls, hardware stops,
forward distance and speed, lateral drift, yaw drift, real and alternating steps (corrected tracker),
swing-foot clearance, stance slip, leg-leg collisions, tilt, impact, residual size. Writes
<run>/evaluation.json and evaluation.md (or results/v2/reference_evaluation.*).
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ['PYTHONPATH'] = str(ROOT) + os.pathsep + os.environ.get('PYTHONPATH', '')

import numpy as np  # noqa: E402

HELDOUT = 900_000
_CACHE = {}
COLS = [('survival', 'survived', 'mean'), ('falls', 'fell', 'sum'), ('hw stops', 'broke', 'sum'),
        ('ep s', 'seconds', 'mean'), ('fwd m', 'forward_m', 'mean'), ('m/s', 'forward_speed_mps', 'mean'),
        ('|lat| m', 'lateral_m', 'absmean'), ('|yaw| deg', 'yaw_drift_deg', 'absmean'),
        ('real steps', 'real_steps', 'mean'), ('alt steps', 'alternating_steps', 'mean'),
        ('alt/s', 'alt_steps_per_s', 'mean'), ('alt share', 'alternating_share', 'mean'),
        ('clear mm', 'mean_step_clearance_mm', 'mean'), ('min clear mm', 'min_step_clearance_mm', 'min'),
        ('slip m/s', 'mean_stance_slip_speed_mps', 'mean'), ('leg-contact eps', 'leg_contact_steps', 'count'),
        ('max tilt', 'max_tilt_deg', 'max'), ('impact 5ms BW', 'max_impact_bw', 'max'),
        ('|residual| rad', 'mean_abs_residual_rad', 'mean'), ('success', 'success', 'mean')]


def _worker(task):
    kind, run, model_file, cfg_dict, speed, seconds, seed, ref_amp = task
    from blue_bot_rl.v2.config_v2 import V2Config
    from blue_bot_rl.v2.env_v2 import BlueBotV2Env
    cfg = V2Config.from_dict(cfg_dict)
    cfg.base.episode_seconds = seconds
    cfg.residual.reliance_curriculum = False
    key = (kind, run, model_file, seconds)
    if key not in _CACHE:
        _CACHE.clear()
        env = BlueBotV2Env(cfg.to_dict())
        model = vn = None
        if kind == 'policy':
            from stable_baselines3 import PPO
            from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
            mf = Path(model_file)
            vn_path = mf.parent / mf.name.replace('blue_bot_v2_', 'blue_bot_v2_vecnormalize_').replace('.zip', '.pkl') \
                if 'checkpoints' in str(mf) else Path(run) / 'vecnormalize.pkl'
            vn = VecNormalize.load(str(vn_path), DummyVecEnv([lambda: BlueBotV2Env(cfg.to_dict())]))
            vn.training = False
            model = PPO.load(str(mf), device='cpu')
        _CACHE[key] = (env, model, vn)
    env, model, vn = _CACHE[key]
    env.ref_amp = ref_amp
    env.imitation_weight = 1.0
    obs, _ = env.reset(seed=seed, options={'speed': speed})
    zero = np.zeros(env.nu)
    while True:
        if model is None:
            act = zero
        else:
            act, _ = model.predict(vn.normalize_obs(obs[None]), deterministic=True)
            act = act[0]
        obs, _, term, trunc, info = env.step(act)
        if term or trunc:
            return {'seed': seed, **{k: float(v) for k, v in info['episode_metrics'].items()}}


def agg(eps):
    out = {}
    for name, key, how in COLS:
        v = np.array([e[key] for e in eps], float)
        out[name] = {'mean': v.mean(), 'sum': v.sum(), 'absmean': np.abs(v).mean(), 'min': v.min(), 'max': v.max(),
                     'count': float((v > 0).sum())}[how]
    return {k: float(v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run', nargs='?')
    ap.add_argument('--model', default='final_model.zip', help='relative to the run directory')
    ap.add_argument('--reference-only', action='store_true')
    ap.add_argument('--episodes', type=int, default=20)
    ap.add_argument('--seconds', type=float, default=20.0)
    ap.add_argument('--speeds', default='0.0,0.05')
    ap.add_argument('--ref-amp', type=float, help='reference amplitude for the policy (default: run curriculum)')
    ap.add_argument('--tag', help='suffix for the output files (keeps existing evaluation files untouched)')
    ap.add_argument('--no-reference', action='store_true', help='skip the reference-only rows')
    ap.add_argument('--workers', type=int, default=min(os.cpu_count() or 4, 10))
    args = ap.parse_args()
    from blue_bot_rl.v2.config_v2 import V2Config, default_config
    speeds = [float(s) for s in args.speeds.split(',')]
    if args.reference_only or not args.run:
        cfg, run, out_dir, ref_amp_policy = default_config(), None, ROOT / 'results' / 'v2', 1.0
        prefix = 'reference_evaluation'
    else:
        run = Path(args.run)
        cfg = V2Config.load(run)
        out_dir, prefix = run, 'evaluation' if args.model == 'final_model.zip' else f'evaluation_{Path(args.model).stem}'
        cur = json.loads((run / 'curriculum.json').read_text()) if (run / 'curriculum.json').exists() else {}
        ref_amp_policy = args.ref_amp if args.ref_amp is not None else float(cur.get('ref_amp', 1.0))
    if args.tag:
        prefix = f'{prefix}_{args.tag}'
    seeds = range(HELDOUT, HELDOUT + args.episodes)
    tasks, labels = [], []
    kinds = ([] if args.no_reference and run else [('reference', None, 1.0)]) + ([('policy', str(run / args.model), ref_amp_policy)] if run else [])
    for kind, mf, amp in kinds:
        for sp in speeds:
            labels.append((kind, sp))
            tasks.append([(kind, str(run) if run else None, mf, cfg.to_dict(), sp, args.seconds, s, amp) for s in seeds])
    flat = [t for group in tasks for t in group]
    with mp.get_context('spawn').Pool(args.workers) as pool:
        res = pool.map(_worker, flat, chunksize=max(1, args.episodes // args.workers))
    results, i = {}, 0
    for (kind, sp), group in zip(labels, tasks):
        eps = res[i:i + len(group)]
        i += len(group)
        results[f'{kind}@{sp:.2f}'] = {'kind': kind, 'command_mps': sp, 'summary': agg(eps), 'episodes': eps}
    meta = {'episodes': args.episodes, 'seconds': args.seconds, 'seeds': f'{HELDOUT}..{HELDOUT + args.episodes - 1}',
            'deterministic': True, 'physics': 'nominal', 'model': args.model if run else None,
            'policy_ref_amp': ref_amp_policy if run else None}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f'{prefix}.json').write_text(json.dumps({'meta': meta, 'results': results}, indent=1))
    lines = [f"Held-out evaluation: {args.episodes} episodes x {args.seconds:.0f} s (seeds {meta['seeds']}), deterministic, "
             f"nominal physics. Policy reference amplitude: {meta['policy_ref_amp']}.", '',
             '| controller | cmd m/s | ' + ' | '.join(c[0] for c in COLS) + ' |', '|' + '---|' * (len(COLS) + 2)]
    for name, r in results.items():
        s = r['summary']
        lines.append(f"| {r['kind']} | {r['command_mps']:.2f} | " + ' | '.join(
            f'{s[c[0]]:.3f}' if abs(s[c[0]]) < 10 else f'{s[c[0]]:.1f}' for c in COLS) + ' |')
    (out_dir / f'{prefix}.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print(f'wrote {out_dir / (prefix + ".json")}')


if __name__ == '__main__':
    main()
