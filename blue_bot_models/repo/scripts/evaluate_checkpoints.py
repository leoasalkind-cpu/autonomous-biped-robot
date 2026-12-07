#!/usr/bin/env python3
"""Evaluate every checkpoint of a continuation on the SAME held-out episodes and build a comparison table.
SIMULATION ONLY.

    python scripts/evaluate_checkpoints.py runs/walk_250k_to_3m --episodes 100

Entries: the source run's final model (read only, from continuation_info.json), every checkpoint in
<run>/checkpoints/index.json, and <run>/final_model. Each is run deterministically on episodes with fixed
seeds 900000.. (never used to seed training), the run's own command and physics (walk stage: 0.05 m/s,
nominal), the run's episode length. Metrics: survival, falls / hardware stops, forward distance and speed,
alternating steps, swing-foot clearance, stance-foot slip, leg-leg collisions, clipping, minimum knee angle.
Writes <run>/comparison.{csv,md,json} and TensorBoard scalars heldout/* in <run>/heldout_eval/.
Already evaluated entries are reused (re-run it any time while training continues).
"""
import argparse
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from blue_bot_rl.callbacks import summarize  # noqa: E402
from blue_bot_rl.evaluation import HELDOUT_SEED0 as SEED0, run_episodes as _run_episodes, walking_score  # noqa: E402

COLUMNS = [('timesteps', 'timesteps', '{:d}'), ('walking_score', 'walk score', '{:.3f}'), ('survival_rate', 'survival', '{:.2f}'), ('fall_rate', 'falls', '{:.2f}'),
           ('hardware_stop_rate', 'hw stops', '{:.2f}'), ('mean_episode_seconds', 'ep s', '{:.1f}'),
           ('mean_forward_m', 'fwd m', '{:.3f}'), ('mean_forward_speed_mps', 'm/s', '{:.3f}'),
           ('mean_alternating_steps', 'alt steps', '{:.1f}'), ('mean_alternating_share', 'alt share', '{:.2f}'),
           ('swings_per_episode', 'swings', '{:.1f}'), ('mean_swing_clearance_mm', 'clear mm', '{:.1f}'),
           ('mean_stance_slip_m', 'slip m', '{:.3f}'), ('stance_slip_per_forward_m', 'slip/fwd', '{:.2f}'),
           ('episodes_with_leg_contact', 'leg-contact eps', '{:d}'), ('max_leg_overlap_mm', 'overlap mm', '{:.1f}'),
           ('mean_clipping_pct', 'clip %', '{:.1f}'), ('min_knee_deg', 'min knee', '{:.1f}')]

def entries(run):
    info = json.loads((run / 'continuation_info.json').read_text())
    src = Path(info['source_run'])
    if not src.exists():   # moved together with the run folder
        src = run.parent / src.name
    items = [{'label': f'source {src.name}', 'timesteps': info['source_num_timesteps'],
              'model': src / 'final_model.zip', 'vecnormalize': src / 'vecnormalize.pkl'}]
    idx = run / 'checkpoints' / 'index.json'
    for c in (json.loads(idx.read_text()) if idx.exists() else []):
        items.append({'label': c['model'], 'timesteps': c['num_timesteps'],
                      'model': run / 'checkpoints' / f'{c["model"]}.zip',
                      'vecnormalize': run / 'checkpoints' / f'blue_bot_vecnormalize_{c["milestone"]}_steps.pkl'})
    best = run / 'best_walking' / 'best_walking.json'
    if best.exists():
        b = json.loads(best.read_text())
        items.append({'label': 'best_walking (inline eval)', 'timesteps': b['num_timesteps'],
                      'model': run / 'best_walking' / 'model.zip', 'vecnormalize': run / 'best_walking' / 'vecnormalize.pkl'})
    end = info.get('result', {}).get('end_num_timesteps')
    if (run / 'final_model.zip').exists() and end:
        items.append({'label': 'final_model (after last update)', 'timesteps': end, 'model': run / 'final_model.zip',
                      'vecnormalize': run / 'vecnormalize.pkl'})
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run', type=Path, help='continuation run directory')
    ap.add_argument('--episodes', type=int, default=100)
    ap.add_argument('--seconds', type=float, help='episode length (default: the run\'s own, 20 s)')
    ap.add_argument('--workers', type=int, default=min(os.cpu_count() or 2, 10))
    a = ap.parse_args()
    run = a.run.resolve()
    cfg = json.loads((run / 'config.json').read_text())
    seconds = a.seconds or cfg['episode_seconds']
    seeds = list(range(SEED0, SEED0 + a.episodes))
    cache_path = run / 'comparison_episodes.json'
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    setting = f'{a.episodes}ep_{seconds}s'
    rows = []
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for e in entries(run):
            key = f'{e["model"]}|{setting}'
            if key not in cache:
                chunks = [seeds[i::a.workers] for i in range(a.workers) if seeds[i::a.workers]]
                tasks = [(str(e['model']), str(e['vecnormalize']), cfg, seconds, ch) for ch in chunks]
                eps = sorted((x for part in pool.map(_run_episodes, tasks) for x in part), key=lambda x: x['seed'])
                cache[key] = eps
                cache_path.write_text(json.dumps(cache) + '\n')
                print(f'evaluated {e["label"]} ({e["timesteps"]} steps) on {len(eps)} held-out episodes', flush=True)
            s = summarize(cache[key])
            rows.append({'label': e['label'], 'timesteps': int(e['timesteps']),
                         'walking_score': walking_score(s, cfg['command']['speed_range'][1]), **s})
    rows.sort(key=lambda r: r['timesteps'])
    with open(run / 'comparison.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['label'] + [c for c, _, _ in COLUMNS])
        w.writeheader()
        for r in rows:
            w.writerow({'label': r['label'], **{c: r.get(c) for c, _, _ in COLUMNS}})
    head = '| model | ' + ' | '.join(h for _, h, _ in COLUMNS) + ' |'
    md = [f'Held-out evaluation: {a.episodes} episodes (seeds {SEED0}-{SEED0 + a.episodes - 1}), {seconds:g} s, '
          f'command {cfg["command"]["speed_range"][1]} m/s, deterministic policy, nominal physics.', '', head,
          '|' + '---|' * (len(COLUMNS) + 1)]
    for r in rows:
        md.append(f'| {r["label"]} | ' + ' | '.join(fmt.format(r[c]) if r.get(c) is not None else '-' for c, _, fmt in COLUMNS) + ' |')
    (run / 'comparison.md').write_text('\n'.join(md) + '\n')
    (run / 'comparison.json').write_text(json.dumps({'episodes': a.episodes, 'seeds': [SEED0, SEED0 + a.episodes - 1],
                                                     'seconds': seconds, 'rows': rows}, indent=2) + '\n')
    try:
        from torch.utils.tensorboard import SummaryWriter
        w = SummaryWriter(str(run / 'heldout_eval'))
        for r in rows:
            for c, _, _ in COLUMNS[1:]:
                if r.get(c) is not None:
                    w.add_scalar(f'heldout/{c}', float(r[c]), r['timesteps'])
        w.close()
    except ImportError:
        print('tensorboard not installed: comparison saved without TensorBoard scalars')
    print('\n'.join(md))
    print(f'\nwrote {run / "comparison.md"} (+ .csv, .json, heldout_eval/)')


if __name__ == '__main__':
    main()
