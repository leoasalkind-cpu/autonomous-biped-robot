#!/usr/bin/env python3
"""Integrity check of a finished goal training run (READ-ONLY by default; no training, no model is modified).

    .venv/bin/python scripts/v2_check_run.py runs_v2/walk_v2_goal2_5m             # check only
    .venv/bin/python scripts/v2_check_run.py runs_v2/walk_v2_goal2_5m --recover   # + write MISSING metadata only

Checks: every checkpoint_<N>k (.zip loads as a PPO model with the expected cumulative step count, _vecnormalize.pkl
loads, _curriculum.json parses and restores, _eval.json has all 6 cells), progress.csv rows match the checkpoints,
final_model.zip + vecnormalize.pkl load, config is goal version 2.
--recover writes only files that do NOT exist yet (never overwrites):
  curriculum.json        <- checkpoints/checkpoint_<last>_curriculum.json (worker 0 at the last checkpoint; the final
                            per-worker states were lost in the crash) - provenance in recovery_info.json
  training_summary.json  <- recomputed from episodes.jsonl (blue_bot_rl/v2/callbacks_v2.summarize)
  recovery_info.json     <- what was recovered, from what, and SHA-256 of every model / normalization file
"""
import argparse
import csv
import hashlib
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OK, NOTES = [], []


def check(name, cond, detail=''):
    OK.append(bool(cond))
    print(f'[{"PASS" if cond else "FAIL"}] {name} {detail}', flush=True)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--every', type=int, default=250_000)
    ap.add_argument('--new-steps', type=int, default=5_000_000)
    ap.add_argument('--recover', action='store_true')
    a = ap.parse_args()
    run = Path(a.run)
    from stable_baselines3 import PPO
    from blue_bot_rl.v2.config_v2 import V2Config
    from blue_bot_rl.v2.env_goal import BlueBotGoalEnv
    cfg = V2Config.load(run)
    check('config_v2.json: goal env version 2', cfg.robust.get('goal', {}).get('version') == 2)
    info = json.loads((run / 'checkpoint_info.json').read_text())
    start = int(info['resumed_from_total_timesteps'])
    names = [f'checkpoint_{m // 1000}k' for m in range(a.every, a.new_steps + 1, a.every)]
    ck = run / 'checkpoints'
    rows = {r['checkpoint']: r for r in csv.DictReader(open(run / 'progress.csv'))}
    env = BlueBotGoalEnv(cfg.to_dict())
    bad, hashes = [], {}
    for i, n in enumerate(names):
        files = {s: ck / f'{n}{s}' for s in ('.zip', '_vecnormalize.pkl', '_curriculum.json', '_eval.json')}
        missing = [s for s, p in files.items() if not p.exists()]
        if missing:
            bad.append(f'{n}: missing {missing}')
            continue
        try:
            m = PPO.load(str(files['.zip']), device='cpu')
            steps = int(m.num_timesteps)
            vn = pickle.load(open(files['_vecnormalize.pkl'], 'rb'))
            env.set_curriculum_state(json.loads(files['_curriculum.json'].read_text()))
            ev = json.loads(files['_eval.json'].read_text())
            cells = sorted(ev)
            row = rows.get(n)
            problems = []
            if len(cells) != 6:
                problems.append(f'eval cells {cells}')
            if row is None:
                problems.append('no progress.csv row')
            elif int(row['total_steps']) != steps or int(row['new_steps']) != (i + 1) * a.every:
                problems.append(f'csv steps {row["new_steps"]}/{row["total_steps"]} vs model {steps}')
            if not 0 <= steps - start - (i + 1) * a.every < 20480 + 10:
                problems.append(f'model cumulative steps {steps} not start {start} + {(i + 1) * a.every}')
            if vn.obs_rms.mean.shape != (env.observation_space.shape[0],):
                problems.append('vecnormalize shape')
            if problems:
                bad.append(f'{n}: {problems}')
            hashes[n] = {'zip': sha(files['.zip']), 'vecnormalize': sha(files['_vecnormalize.pkl']), 'total_steps': steps}
        except Exception as e:   # noqa: BLE001
            bad.append(f'{n}: {type(e).__name__}: {e}')
    check(f'all {len(names)} checkpoints present, loadable, steps consistent with progress.csv, 6 eval cells each',
          not bad, '; '.join(bad[:5]))
    check('progress.csv has exactly one row per checkpoint', sorted(rows) == sorted(names), f'({len(rows)} rows)')
    fm = PPO.load(str(run / 'final_model.zip'), device='cpu')
    vnf = pickle.load(open(run / 'vecnormalize.pkl', 'rb'))
    last = hashes.get(names[-1], {})
    check('final_model.zip + vecnormalize.pkl load; final steps >= last checkpoint',
          int(fm.num_timesteps) >= last.get('total_steps', 0) and vnf.obs_rms.mean.shape == (env.observation_space.shape[0],),
          f'(final {int(fm.num_timesteps):,} total = {int(fm.num_timesteps) - start:,} new; {names[-1]} {last.get("total_steps", 0):,})')
    check(f'{names[-1]} and final_model are different files (both preserved)', last.get('zip') != sha(run / 'final_model.zip'))
    eps = [json.loads(line) for line in open(run / 'episodes.jsonl')]
    meta = [f for f in ('curriculum.json', 'training_summary.json', 'selection_report.json', 'progress_table.md',
                        'best_goal_policy') if (run / f).exists()]
    print(f'   episodes.jsonl: {len(eps)} training episodes; final metadata present: {", ".join(meta) or "none"}')
    if a.recover:
        rec = {'recovered_by': 'scripts/v2_check_run.py --recover', 'files': {}, 'resumed_from_total_timesteps': start,
               'final_total_timesteps': int(fm.num_timesteps), 'final_new_timesteps': int(fm.num_timesteps) - start,
               'sha256': {**hashes, 'final_model.zip': sha(run / 'final_model.zip'), 'vecnormalize.pkl': sha(run / 'vecnormalize.pkl')}}
        cur = run / 'curriculum.json'
        if not cur.exists():
            src = ck / f'{names[-1]}_curriculum.json'
            cur.write_text(src.read_text())
            rec['files']['curriculum.json'] = (f'copied from {src.name}: worker-0 state at {names[-1]}; the per-worker states '
                                               'at the final step were lost when save_curriculum crashed')
        summ = run / 'training_summary.json'
        if not summ.exists():
            from blue_bot_rl.v2.callbacks_v2 import summarize
            n = len(eps)
            summ.write_text(json.dumps({'whole_run': summarize(eps), 'last_20pct_of_episodes': summarize(eps[int(0.8 * n):]),
                                        'nonfinite_events': None, 'recovered_from': 'episodes.jsonl'}, indent=2) + '\n')
            rec['files']['training_summary.json'] = f'recomputed from episodes.jsonl ({n} episodes)'
        ri = run / 'recovery_info.json'
        if ri.exists():
            print(f'   {ri} exists: not overwritten')
        else:
            ri.write_text(json.dumps(rec, indent=1) + '\n')
            print(f'   recovered: {list(rec["files"]) or "nothing missing"}; wrote {ri.name}')
    print('RUN INTEGRITY OK' if all(OK) else 'RUN INTEGRITY PROBLEMS')
    sys.exit(0 if all(OK) else 1)


if __name__ == '__main__':
    main()
