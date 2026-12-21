#!/usr/bin/env python3
"""V131 launcher (SIMULATION ONLY, 12-19 21:25). User 12-19 ~20:00: "plan three different strategies ... three new models trained in
parallel in tonight's 9 hour session; take the new model if it is more balanced; three ways to improve its reliability in the real
world so it does not make one wrong step and go flying, as separate reward functions; tomorrow we see which strategy did best on the
real rug."
1. Waits for V130's final evaluation (../v130_20261219/results/final.done; trainers end 22:38).
2. PARENT: the V130 walker if it is MORE BALANCED than v127_a_16000k on V130's fresh-seed confirmation (results/eval/conf_*):
   disturbance test >= parent + 10 full runs of 192, clean (mu 1.0 + 1.5 + 2.0) >= parent - 10 of 288, weak hip >= parent - 4 of 48,
   hard-floor end speed >= 0.40 m/s sim; among those, the best 0.4 clean + 0.2 weak + 0.4 disturbance score. Otherwise v127_a_16000k.
   If final.done has not appeared by WAIT_UNTIL, v127_a_16000k (logged). -> results/parent_choice.json / .md
3. Writes runs/v131_<arm>/reward_cfg.json = the parent's own training settings (cfg_hist) + the shared V131 world + the arm's reward,
   launches the three trainers (9 h, 3 envs each), caffeinate, and orchestrate_v131.py. PIDs in runs/*.pid.
    start_v131.py            (normal: wait, choose, launch)
    start_v131.py --smoke    (parent v127_a_16000k, runs v131_smoke_<arm>, train_v131.py --test, sequential; no waiting)"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SP = HERE.parent
V130 = SP / 'v130_20261219'
PY = str(SP.parent / '.venv' / 'bin' / 'python')
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
BASE_PARENT = SP / 'v127_20261218' / 'runs' / 'v127_a' / 'checkpoints' / 'v127_a_16000k'
WAIT_UNTIL = '2026-12-20 00:30'
HOURS = 9.0
ENVS = 3
COMMON = dict(k_back=0.0, k_up_rec=0.0,                                   # V130 B's back-to-walk bonus showed no effect: off
              rug_p=0.6, rug_lvl0=0.3, rug_up=0.60, rug_down=0.40,         # soft floor in 60 % of episodes, adaptive softness
              fric_mu_range=[0.9, 2.2],                                    # covers the V126 friction bracket for the real rug
              ppo_ent_coef=0.001, ppo_log_std_max=-1.8,                    # V130 exploration (the recovery gain)
              back_tilt_deg=10.0, back_roll_deg=10.0, back_w=2.4)          # back-to-walk statistic (logged, no reward)
# 21:05 smoke (50k each, k = 1, caps 9): training costs per tick capture 0.10-0.38, edge 0.17-0.18, smooth 0.06 vs ~0.75 walking reward
# -> scaled so each strategy costs roughly 10 % of the reward in training, single-tick cap 4
ARMS = {'v131_steps': dict(k_cap=0.3, cap_max=4.0),                        # A: capture-point band (catch steps)
        'v131_calm': dict(k_edge=0.4, edge_max=4.0, k_warn=5.0, k_fall=50.0),   # B: near-fall barrier + near-miss cost + higher fall cost
        'v131_smooth': dict(k_rate=0.04, rate_sc=0.06, k_acc=0.02, acc_sc=75.0, smooth_max=4.0, imp_free_bw=1.9)}   # C: smooth, gentle commands


def log(msg):
    (HERE / 'logs').mkdir(exist_ok=True)
    with open(HERE / 'logs' / 'start_v131.log', 'a') as f:
        f.write(time.strftime('%Y-%m-%d %H:%M:%S ') + msg + '\n')


def summ(tag):
    p = V130 / 'results' / 'eval' / f'{tag}.json'
    return {s['stem']: s for s in json.loads(p.read_text())['summary']}


def choose_parent():
    pn = BASE_PARENT.name
    tags = {mu: f'conf_clean_mu{mu}_n96' for mu in (1.0, 1.5, 2.0)}
    try:
        C = {mu: summ(t) for mu, t in tags.items()}
        Wk, Pt = summ('conf_weak_mu1.5_n48'), summ('conf_pert_mu1.5_n192')
    except (OSError, ValueError, KeyError) as e:
        return str(BASE_PARENT), {'why': f'V130 confirmation not readable ({e}); kept {pn}', 'rows': []}
    rows = []
    for k in Pt:
        cl = sum(C[mu][k]['full'] for mu in C)
        v = sum(C[mu][k]['v_end_med'] for mu in C) / 3
        rows.append({'stem': k, 'clean': cl, 'weak': Wk[k]['full'], 'pert': Pt[k]['full'], 'v_end': v,
                     'score': 0.4 * cl / 288 + 0.2 * Wk[k]['full'] / 48 + 0.4 * Pt[k]['full'] / 192})
    P = next(r for r in rows if r['stem'] == pn)
    for r in rows:
        r['gate'] = (r['stem'] != pn and r['pert'] >= P['pert'] + 10 and r['clean'] >= P['clean'] - 10 and r['weak'] >= P['weak'] - 4
                     and r['v_end'] == r['v_end'] and r['v_end'] >= 0.40)
    ok = [r for r in rows if r['gate']]
    if not ok:
        return str(BASE_PARENT), {'why': f'no V130 walker passed the balance gate; kept {pn}', 'rows': rows, 'parent_row': P}
    b = max(ok, key=lambda r: r['score'])
    run = '_'.join(b['stem'].split('_')[:2])
    path = V130 / 'runs' / run / 'checkpoints' / b['stem']
    return str(path), {'why': f"{b['stem']} is more balanced: disturbance test {b['pert']} vs {P['pert']} of 192, clean {b['clean']} vs "
                              f"{P['clean']} of 288, weak {b['weak']} vs {P['weak']} of 48, end speed {b['v_end']:.3f}", 'rows': rows, 'parent_row': P}


def compose_cfg(parent, arm):
    sys.path.insert(0, str(HERE))
    import importlib.util
    sp_ = importlib.util.spec_from_file_location('cfg_hist_v131', HERE / 'cfg_hist.py')
    ch = importlib.util.module_from_spec(sp_)
    sp_.loader.exec_module(ch)
    import imit131 as J
    st = Path(parent)
    run = st.parent.parent.name
    steps = ch.steps_of(st)
    base = ch.cfg_at(run, steps)
    cfg = dict(J.CFG)
    cfg.update(base)
    cfg.pop('v_top', None)
    cfg.update(COMMON)
    cfg.update(ARMS[arm])
    return cfg, f'cfg_hist {run} @ {steps} + COMMON + {arm}'


def launch(parent, runs, test=False):
    bump = 0.4 if 'v127_' in Path(parent).name else 0.0          # a V130 parent already explores (log_std about -1.8)
    pids = {}
    for arm, run in runs.items():
        rd = HERE / 'runs' / run
        if (rd / 'checkpoints').exists() and any((rd / 'checkpoints').glob('*.zip')):
            raise SystemExit(f'{run} already has checkpoints: refusing to overwrite')
        rd.mkdir(parents=True, exist_ok=True)
        cfg, src = compose_cfg(parent, arm)
        (rd / 'reward_cfg.json').write_text(json.dumps(cfg, indent=1))
        (rd / 'cfg_source.txt').write_text(src + '\n')
        cmd = [PY, 'train_v131.py', '--resume', '--init', str(parent), '--run', run, '--hours', str(HOURS), '--envs', str(ENVS),
               '--v-top-cap', '0.53', '--resume-bump', str(bump), '--ent-coef', '0.001'] + (['--test'] if test else [])
        out = open(HERE / 'logs' / f'train_{run}_stdout.log', 'a')
        if test:
            subprocess.run(cmd, cwd=HERE, env=ENV, stdout=out, stderr=subprocess.STDOUT, check=True)
            continue
        p = subprocess.Popen(cmd, cwd=HERE, env=ENV, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        (HERE / 'runs' / f'train_{run}.pid').write_text(f'{p.pid}\n')
        pids[run] = p.pid
        log(f'launched {run} pid {p.pid} ({src}, bump {bump})')
    return pids


def main():
    if '--smoke' in sys.argv:
        launch(str(BASE_PARENT), {a: a.replace('v131_', 'v131_smoke_') for a in ARMS}, test=True)
        print('smoke done')
        return
    log(f'start_v131 pid {os.getpid()}: waiting for V130 final.done (until {WAIT_UNTIL})')
    deadline = time.mktime(time.strptime(WAIT_UNTIL, '%Y-%m-%d %H:%M'))
    while not (V130 / 'results' / 'final.done').exists() and time.time() < deadline:
        time.sleep(30)
    if (V130 / 'results' / 'final.done').exists():
        parent, info = choose_parent()
    else:
        parent, info = str(BASE_PARENT), {'why': f'V130 final.done missing at {WAIT_UNTIL}; kept {BASE_PARENT.name}', 'rows': []}
    info['parent'] = parent
    info['at'] = time.strftime('%Y-%m-%d %H:%M:%S')
    (HERE / 'results').mkdir(exist_ok=True)
    (HERE / 'results' / 'parent_choice.json').write_text(json.dumps(info, indent=1, default=float))
    md = ['# V131 parent choice', '', f"**{Path(parent).name}**: {info['why']}", '',
          '| Walker (V130 fresh seeds) | Clean (288) | Weak (48) | Disturbance test (192) | End speed | Gate |', '|---|---|---|---|---|---|']
    md += [f"| `{r['stem']}` | {r['clean']} | {r['weak']} | {r['pert']} | {r['v_end']:.3f} | {'pass' if r.get('gate') else '-'} |" for r in info['rows']]
    (HERE / 'results' / 'parent_choice.md').write_text('\n'.join(md) + '\n')
    log(f"parent {Path(parent).name}: {info['why']}")
    pids = launch(parent, {a: a for a in ARMS})
    c = subprocess.Popen(['caffeinate', '-i', '-m', '-s', '-t', str(int((HOURS + 0.75) * 3600))], start_new_session=True)
    (HERE / 'runs' / 'caffeinate.pid').write_text(f'{c.pid}\n')
    o = subprocess.Popen([PY, 'orchestrate_v131.py'], cwd=HERE, env=ENV, stdout=open(HERE / 'logs' / 'orchestrator.out', 'a'),
                         stderr=subprocess.STDOUT, start_new_session=True)
    (HERE / 'runs' / 'orchestrator.pid').write_text(f'{o.pid}\n')
    log(f'caffeinate pid {c.pid}, orchestrator pid {o.pid}; trainers {pids}')
    (HERE / 'results' / 'launch.json').write_text(json.dumps({'parent': parent, 'trainers': pids, 'caffeinate': c.pid, 'orchestrator': o.pid,
                                                              'at': time.strftime('%Y-%m-%d %H:%M:%S'), 'hours': HOURS, 'envs': ENVS}, indent=1))


if __name__ == '__main__':
    main()
