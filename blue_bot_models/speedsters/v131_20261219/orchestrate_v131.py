#!/usr/bin/env python3
"""V131 end-of-run evaluation (SIMULATION ONLY, 12-19 21:20; = v130_20261219/orchestrate_v130.py for the three V131 strategy runs, with the
soft-floor tests added because the robot is tested on the real rug on 12-20). Waits for results/v131_<arm>_train.done of all three runs,
then evaluates the parent, every 4M checkpoint and each final (eval_v131.py, trained governor lead, self pace, ranking seeds 12,000,000):
  clean  : hard floor n 96 at mu 1.0, 1.5, 2.0                                   (rk_clean_mu<mu>_n96)
  rug    : soft_mild @ mu 1.5, rug_soft @ mu 1.6, rug_thick @ mu 2.0, n 96 each      (rk_<rug>_n96)
  weak   : weak right hip n 48 at mu 1.5                                          (rk_weak_mu1.5_n48)
  pert   : the fixed disturbance test (--pert std) n 96 at mu 1.5                  (rk_pert_mu1.5_n96)
Score = 0.25 clean + 0.35 rug + 0.10 weak + 0.30 disturbance test (full-run shares; clean and rug = mean of their three conditions),
among checkpoints whose hard-floor clean end speed (mean of the 3 frictions) >= 0.40 m/s sim. Best per run -> results/final_selection.md
/ .json. Then a CONFIRMATION on fresh seeds (13,000,000) of the parent and each run's best and final (same tests, disturbance test n 192)
-> results/confirm_fresh.md / .json, then results/final.done. Resumable (existing tags reused).
23:10: if no checkpoint of a run reaches the speed floor, its best by score is still named (flagged 'below_speed_floor').
    orchestrate_v131.py [--now]   (--now: do not wait for the trainers)"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = str(HERE.parent.parent / '.venv' / 'bin' / 'python')
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
ARMS = ('v131_steps', 'v131_calm', 'v131_smooth')
MUS = (1.0, 1.5, 2.0)
RUGS = (('soft_mild', 1.5), ('rug_soft', 1.6), ('rug_thick', 2.0))
V_FLOOR = 0.40
E = HERE / 'results' / 'eval'
PROCS = int(os.environ.get('V131_EVAL_PROCS', '10'))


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


def evaluate(stems, tag, n, weak=0, mu=None, pert=None, seed0=None, rug='hard'):
    if (E / f'{tag}.json').exists():
        log(f'{tag}: exists, reused')
    else:
        cmd = [PY, str(HERE / 'eval_v131.py'), '--stems', *stems, '--pace', 'self', '--n', str(n), '--weak', str(weak), '--tag', tag,
               '--procs', str(PROCS), '--chunk', '8', '--rug', rug]
        if mu is not None:
            cmd += ['--mu', str(mu)]
        if pert:
            cmd += ['--pert', pert]
        if seed0 is not None:
            cmd += ['--seed0', str(seed0)]
        log(f'{tag}: {len(stems)} checkpoints x {n}')
        subprocess.run(cmd, cwd=HERE, env=ENV, check=True, stdout=subprocess.DEVNULL, stderr=open(HERE / 'logs' / f'eval_{tag}.err', 'w'))
    return {s['stem']: s for s in json.loads((E / f'{tag}.json').read_text())['summary']}


def suite(stems, pre, n_pert, seed0=None):
    C = {mu: evaluate(stems, f'{pre}_clean_mu{mu}_n96', 96, mu=mu, seed0=seed0) for mu in MUS}
    Rg = {rg: evaluate(stems, f'{pre}_{rg}_n96', 96, mu=mu, seed0=seed0, rug=rg) for rg, mu in RUGS}
    Wk = evaluate(stems, f'{pre}_weak_mu1.5_n48', 48, weak=1, mu=1.5, seed0=seed0)
    Pt = evaluate(stems, f'{pre}_pert_mu1.5_n{n_pert}', n_pert, mu=1.5, pert='std', seed0=seed0)
    rows = []
    for s in stems:
        k = Path(s).name
        c = [C[mu][k] for mu in MUS]
        g = [Rg[rg][k] for rg, _ in RUGS]
        clean = sum(x['full_share'] for x in c) / len(MUS)
        rug = sum(x['full_share'] for x in g) / len(RUGS)
        v = sum(x['v_end_med'] for x in c) / len(MUS)
        rows.append({'stem': k, 'path': s, 'clean': clean, 'clean_by_mu': [x['full'] for x in c], 'rug': rug, 'rug_by': [x['full'] for x in g],
                     'weak': Wk[k]['full_share'], 'weak_full': Wk[k]['full'], 'pert': Pt[k]['full_share'], 'pert_full': Pt[k]['full'],
                     'pert_ok': [Pt[k]['pert_ok'], Pt[k]['pert_n']], 'pert_kinds': {kk: Pt[k][f'pert_{kk}'] for kk in ('push', 'trip', 'slip', 'sag')},
                     'v_end': v, 'v_end_rug': sum((x['v_end_med'] if x['v_end_med'] == x['v_end_med'] else 0.0) for x in g) / len(RUGS),
                     'drift': sum(x['drift_med_cm_per_m'] for x in c) / len(MUS),
                     'score': 0.25 * clean + 0.35 * rug + 0.10 * Wk[k]['full_share'] + 0.30 * Pt[k]['full_share']})
    return rows


def table(rows, parent, best=None, n_pert=96):
    md = ['| Checkpoint | Hard floor mu 1.0 / 1.5 / 2.0 (of 96 each) | Soft mild / rug soft / rug thick (of 96 each) | Weak (48) | '
          f'Disturbance test ({n_pert}) | push / trip / slip / sag | End speed hard / rug | Score |', '|---|---|---|---|---|---|---|---|']
    for r in rows:
        tag = ' **best**' if best and r['stem'] == best else (' (parent)' if r['stem'] == parent else '')
        pk = ' / '.join(f"{a}/{b}" for a, b in r['pert_kinds'].values())
        md.append(f"| `{r['stem']}`{tag} | {' / '.join(map(str, r['clean_by_mu']))} | {' / '.join(map(str, r['rug_by']))} | {r['weak_full']} | "
                  f"{r['pert_full']} | {pk} | {r['v_end']:.3f} / {r['v_end_rug']:.3f} | {r['score']:.3f} |")
    return md


def main():
    log(f'orchestrator start pid {os.getpid()}')
    choice = json.loads((HERE / 'results' / 'parent_choice.json').read_text())
    parent = choice['parent']
    pname = Path(parent).name
    if '--now' not in sys.argv:
        while not all((HERE / 'results' / f'{r}_train.done').exists() for r in ARMS):
            time.sleep(60)
        log('all three trainers finished')
    stems = list(dict.fromkeys([parent] + [s for r in ARMS for s in ckpts(r)]))
    rows = suite(stems, 'rk', 96)
    sel = {}
    md = ['# V131 final selection (ranking seeds 12,000,000; trained lead, self pace)', '',
          'Score = 0.25 hard-floor clean + 0.35 soft floors + 0.10 weak hip + 0.30 disturbance test (full-run shares), among checkpoints with '
          f'hard-floor end speed >= {V_FLOOR} m/s sim. Soft floors: soft_mild (solref 0.03 s, 2 mm) at mu 1.5, rug_soft (0.05 s, 4 mm) at mu 1.6, '
          'rug_thick (0.06 s, 6 mm, 6 mm pile) at mu 2.0.', '']
    for run in ARMS:
        rr = [r for r in rows if r['stem'].startswith(run + '_') or r['stem'] == pname]
        ok = [r for r in rr if r['stem'] != pname and r['v_end'] == r['v_end'] and r['v_end'] >= V_FLOOR]
        slow = False
        if not ok:                                   # 23:10: every checkpoint below the speed floor -> still name the best (flagged), so each
            ok = [r for r in rr if r['stem'] != pname]   #   strategy has a walker for the rug comparison (parent v130_b_20000k is at 0.415)
            slow = bool(ok)
        best = max(ok, key=lambda r: r['score']) if ok else None
        sel[run] = {'parent': pname, 'best': best, 'rows': rr, 'below_speed_floor': slow}
        md += [f'## {run} (parent `{pname}`)', ''] + (['**No checkpoint reached the speed floor; best by score shown (slower than the floor).**', '']
                                                      if slow else []) + table(rr, pname, best['stem'] if best else None) + ['']
    (HERE / 'results' / 'final_selection.md').write_text('\n'.join(md))
    (HERE / 'results' / 'final_selection.json').write_text(json.dumps(sel, indent=1, default=float))
    conf = [parent]
    for run in ARMS:
        if sel[run]['best']:
            conf.append(sel[run]['best']['path'])
        conf += [s for s in ckpts(run) if '_final_' in Path(s).name]
    conf = list(dict.fromkeys(conf))
    log(f'confirmation on fresh seeds: {[Path(s).name for s in conf]}')
    crow = suite(conf, 'cf', 192, seed0=13_000_000)
    cm = ['# V131 confirmation on FRESH seeds (13,000,000 + 101 k): parent vs each run\'s best and final', ''] + table(crow, pname, None, 192)
    (HERE / 'results' / 'confirm_fresh.md').write_text('\n'.join(cm) + '\n')
    (HERE / 'results' / 'confirm_fresh.json').write_text(json.dumps(crow, indent=1, default=float))
    (HERE / 'results' / 'final.done').write_text(time.strftime('%Y-%m-%d %H:%M:%S') + '\n')
    log('final evaluation done -> results/final.done')


if __name__ == '__main__':
    main()
