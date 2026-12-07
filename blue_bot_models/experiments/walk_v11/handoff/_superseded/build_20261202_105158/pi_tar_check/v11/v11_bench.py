#!/usr/bin/env python3
"""V11 Mac mini benchmark -> results/budget.json (the per-stage step budgets the trainer uses; copied into a run when its parent is frozen).

    .venv/bin/python experiments/walk_v11/v11/v11_bench.py [--steps 81920]

Measures, on the FIXTURE: PPO training throughput of V11Env (8 SubprocVecEnv workers, the training settings), the cost of one monitor
evaluation (DEV seeds x 2 placements x low / normal, candidate + cached references), the shared-A selection evaluation and the final.
Then plans equal budgets per stage for ~8 h nights split at stage boundaries.
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common11 as C11  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=81920)
    ap.add_argument('--night-h', type=float, default=8.0)
    ap.add_argument('--per-branch', type=float, default=6.0e6)
    a = ap.parse_args()
    cfg = C11.load_config()
    src = C11.run_root(C11.FIXTURE['tag'], fixture=True)
    root = C11.run_root('FIXTURE_bench', fixture=True)
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    for f in ('parent.json', 'config_used.json'):
        shutil.copy2(src / f, root / f)
    t0 = time.time()
    subprocess.run([sys.executable, str(Path(__file__).parent / 'v11_train.py'), '--run', 'FIXTURE_bench', '--fixture', '--branch', 'A50', '--max-steps', str(a.steps), '--no-monitor'],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    b = json.loads((root / 'A50' / 'BENCH.json').read_text())
    import v11_eval as VE
    pstem = C11.PKG / C11.load_parent(root)['stem']
    pool = VE.pool(cfg['train']['workers'])
    sd = VE.seeds(cfg, 'DEV', cfg['train']['monitor_seeds'])
    VE.evaluate({'X': str(pstem) + '.zip'}, 'low', sd[:1], pool, pstem, 0.025, 10.0, cfg)          # warm the workers
    t1 = time.time()
    for g in cfg['eval']['rank_grips']:
        VE.evaluate({'X': str(pstem) + '.zip'}, g, sd, pool, pstem, 0.025, 10.0, cfg)
    mon_s = time.time() - t1
    t2 = time.time()
    VE.evaluate({'X': str(pstem) + '.zip'}, 'normal', VE.seeds(cfg, 'FINAL', 5), pool, pstem, 0.025, 20.0, cfg)
    ep20 = (time.time() - t2) / 10
    pool.close()
    shutil.rmtree(root)
    rate = b['steps_per_s']
    every = cfg['train']['monitor_every']
    per_step = 1.0 / rate + mon_s / every                     # seconds per training step incl. monitors (references cached once per branch)
    eff = 1.0 / per_step
    ep10 = mon_s / (len(sd) * 2 * 2)
    sel_h = (cfg['eval']['select_seeds'] * 2 * 2 * 3 * ep10) / 3600
    fin_h = (cfg['eval']['final_seeds'] * 2 * 2 * 9 * (ep10 + ep20)) / 3600 + 0.25          # 9 policies, 10 + 20 s, + videos
    over = 0.25                                                 # integrity, quick preflight, reference evaluations per launch
    S = int(a.per_branch)
    h_br = S / eff / 3600
    stage = {'A (A25 + A50, then the shared-A evaluation)': round(2 * h_br + sel_h, 2), 'B (B1 + B2, then freeze B for C)': round(2 * h_br, 2),
             'C (C1 + C2)': round(2 * h_br, 2), 'final (held-out comparison + videos)': round(fin_h, 2)}
    one_night = sum(stage.values()) + over
    big = {k: int(((a.night_h - over - extra) * 3600 * eff / 2) // 500_000 * 500_000) for k, extra in (('A', sel_h), ('B', 0.0), ('C', fin_h))}
    plan = {'measured': time.strftime('%Y-%m-%dT%H:%M:%S'), 'train_steps_per_s': round(rate, 1), 'monitor_eval_s': round(mon_s, 1),
            'steps_per_s_incl_monitor': round(eff, 1), 'episode_10s_s': round(ep10, 3), 'episode_20s_s': round(ep20, 3),
            'selection_eval_h': round(sel_h, 2), 'final_h': round(fin_h, 2), 'night_h': a.night_h,
            'steps': {'A': S, 'B': S, 'C': S}, 'hours_per_branch': round(h_br, 2), 'stage_hours': stage,
            'plan_default': f'ONE night, stage "all": {round(one_night, 2)} h for the whole tree at {S / 1e6:.1f}M steps per branch (needs a conclusive simulation A choice; '
                            f'otherwise it stops after A, ~{round(stage["A (A25 + A50, then the shared-A evaluation)"] + over, 1)} h, for the physical A25 / A50 comparison, and '
                            f'"run_v11.sh C" after "B" finishes the rest in ~{round(stage["B (B1 + B2, then freeze B for C)"] + stage["C (C1 + C2)"] + stage["final (held-out comparison + videos)"] + 2 * over, 1)} h)',
            'plan_alternative_full_nights': {'per_branch_steps': big, 'nights': 3, 'hours_each': a.night_h,
                                             'note': 'one stage per ~8 h night at the largest equal budget per stage (set "steps" to these values before freezing a parent to use it)'}}
    plan['total_h_default'] = round(one_night, 2)
    C11.RESULTS.mkdir(parents=True, exist_ok=True)
    (C11.RESULTS / 'budget.json').write_text(json.dumps(plan, indent=1) + '\n')
    print(json.dumps(plan, indent=1))


if __name__ == '__main__':
    main()
