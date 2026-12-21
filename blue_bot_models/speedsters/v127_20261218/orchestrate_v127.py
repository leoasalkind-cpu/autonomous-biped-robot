#!/usr/bin/env python3
"""V127 end-of-run evaluation (SIMULATION ONLY, 12-18 21:30). Waits for results/v127_a_train.done and v127_b_train.done, then evaluates
every 4M checkpoint, the final and both parents (eval_v127.py, trained governor lead, self pace, same seeds as V125/V126):
  clean  : healthy n 96 at floor mu 1.0, 1.5, 2.0                  (tags fin_clean_mu<mu>_n96)
  weak   : weak right hip n 48 at mu 1.5                            (fin_weak_mu1.5_n48)
  pert   : the fixed disturbance test (--pert std) n 96 at mu 1.5    (fin_pert_mu1.5_n96)
Score = 0.4 x clean full share (mean of the 3 frictions) + 0.2 x weak full share + 0.4 x disturbance-test full share, among checkpoints
whose clean median end speed (mean of the 3 frictions) >= 0.40 m/s sim. Best per run -> results/final_selection.md / .json,
then results/final.done. Resumable (existing tags reused).
    orchestrate_v127.py [--now]   (--now: do not wait for the trainers)"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = str(HERE.parent.parent / '.venv' / 'bin' / 'python')
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
RUNS = {'v127_a': HERE.parent / 'v125_20261217' / 'runs' / 'v126_fric1' / 'checkpoints' / 'v126_fric1_8000k',
        'v127_b': HERE.parent / 'v125_20261217' / 'runs' / 'v126_fric2' / 'checkpoints' / 'v126_fric2_8000k'}
MUS = (1.0, 1.5, 2.0)
V_FLOOR = 0.40
E = HERE / 'results' / 'eval'


def log(msg):
    with open(HERE / 'logs' / 'orchestrator.log', 'a') as f:
        f.write(time.strftime('%Y-%m-%d %H:%M:%S ') + msg + '\n')


def ckpts(run, every=4_000_000):
    out = []
    for z in sorted((HERE / 'runs' / run / 'checkpoints').glob('*.zip')):
        stem = str(z)[:-4]
        if not (Path(stem + '_vecnormalize.pkl').exists() and Path(stem + '_state.json').exists()):
            continue
        n = int(json.loads(Path(stem + '_state.json').read_text())['steps'])
        if '_final_' in z.name or n % every == 0:
            out.append((n, stem))
    return [s for _, s in sorted(out)]


def evaluate(stems, tag, n, weak=0, mu=None, pert=None):
    if (E / f'{tag}.json').exists():
        log(f'{tag}: exists, reused')
    else:
        cmd = [PY, str(HERE / 'eval_v127.py'), '--stems', *stems, '--pace', 'self', '--n', str(n), '--weak', str(weak), '--tag', tag,
               '--procs', '10', '--chunk', '8']
        if mu is not None:
            cmd += ['--mu', str(mu)]
        if pert:
            cmd += ['--pert', pert]
        log(f'{tag}: {len(stems)} checkpoints x {n}')
        subprocess.run(cmd, cwd=HERE, env=ENV, check=True, stdout=subprocess.DEVNULL, stderr=open(HERE / 'logs' / f'eval_{tag}.err', 'w'))
    return {s['stem']: s for s in json.loads((E / f'{tag}.json').read_text())['summary']}


def main():
    log(f'orchestrator start pid {os.getpid()}')
    if '--now' not in sys.argv:
        while not all((HERE / 'results' / f'{r}_train.done').exists() for r in RUNS):
            time.sleep(60)
        log('both trainers finished')
    stems = [str(p) for p in RUNS.values()] + [s for r in RUNS for s in ckpts(r)]
    C = {mu: evaluate(stems, f'fin_clean_mu{mu}_n96', 96, mu=mu) for mu in MUS}
    Wk = evaluate(stems, 'fin_weak_mu1.5_n48', 48, weak=1, mu=1.5)
    Pt = evaluate(stems, 'fin_pert_mu1.5_n96', 96, mu=1.5, pert='std')
    rows = []
    for s in stems:
        k = Path(s).name
        c = [C[mu][k] for mu in MUS]
        clean = sum(x['full_share'] for x in c) / len(MUS)
        v = sum(x['v_end_med'] for x in c) / len(MUS)
        rows.append({'stem': k, 'path': s, 'clean': clean, 'clean_by_mu': [x['full'] for x in c], 'weak': Wk[k]['full_share'], 'weak_full': Wk[k]['full'],
                     'pert': Pt[k]['full_share'], 'pert_full': Pt[k]['full'], 'pert_ok': [Pt[k]['pert_ok'], Pt[k]['pert_n']],
                     'pert_kinds': {kk: Pt[k][f'pert_{kk}'] for kk in ('push', 'trip', 'slip', 'sag')}, 'v_end': v,
                     'drift': sum(x['drift_med_cm_per_m'] for x in c) / len(MUS),
                     'score': 0.4 * clean + 0.2 * Wk[k]['full_share'] + 0.4 * Pt[k]['full_share']})
    sel = {}
    md = ['# V127 final selection (trained lead, self pace; clean = healthy n 96 at mu 1.0 / 1.5 / 2.0; weak n 48 at mu 1.5; '
          'disturbance test n 96 at mu 1.5)', '',
          f'Score = 0.4 clean + 0.2 weak + 0.4 disturbance test, among checkpoints with clean end speed >= {V_FLOOR} m/s sim.', '']
    for run, parent in RUNS.items():
        rr = [r for r in rows if r['stem'].startswith(run + '_') or r['stem'] == parent.name]
        ok = [r for r in rr if r['stem'] != parent.name and r['v_end'] == r['v_end'] and r['v_end'] >= V_FLOOR]
        best = max(ok, key=lambda r: r['score']) if ok else None
        sel[run] = {'parent': parent.name, 'best': best, 'rows': rr}
        md += [f'## {run} (parent `{parent.name}`)', '',
               '| Checkpoint | Clean full mu 1.0 / 1.5 / 2.0 | Weak (48) | Disturbance test full (96) | Disturbances survived | push / trip / slip / sag | '
               'End speed | Drift | Score |', '|---|---|---|---|---|---|---|---|---|']
        for r in rr:
            tag = ' **best**' if best and r['stem'] == best['stem'] else (' (parent)' if r['stem'] == parent.name else '')
            pk = ' / '.join(f"{a}/{b}" for a, b in r['pert_kinds'].values())
            md.append(f"| `{r['stem']}`{tag} | {' / '.join(map(str, r['clean_by_mu']))} | {r['weak_full']} | {r['pert_full']} | "
                      f"{r['pert_ok'][0]}/{r['pert_ok'][1]} | {pk} | {r['v_end']:.3f} | {r['drift']:.1f} | {r['score']:.3f} |")
        md.append('')
    (HERE / 'results' / 'final_selection.md').write_text('\n'.join(md))
    (HERE / 'results' / 'final_selection.json').write_text(json.dumps(sel, indent=1, default=float))
    (HERE / 'results' / 'final.done').write_text(time.strftime('%Y-%m-%d %H:%M:%S') + '\n')
    log('final evaluation done -> results/final.done')


if __name__ == '__main__':
    main()
