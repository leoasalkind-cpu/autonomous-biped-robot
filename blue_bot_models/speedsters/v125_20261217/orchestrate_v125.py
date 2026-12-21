#!/usr/bin/env python3
"""V125 -> V126 driver (SIMULATION ONLY, Mac), 12-17 night. User (going to sleep): after the 10 h V125 run "pick the best, and start the
training of the 4 using it as the parent for the 8 additional hours" (friction 1, 1.5, 2, 2.5). Resumable (state in results/orch_state.json).
  1. wait for both V125 trainers (results/<run>_train.done, or their PIDs gone);
  2. selection: every V125 checkpoint (+ the parent V124c 16000k) on standing starts, self pace, real-servo settings:
       pass 1  n=96 healthy + n=48 weak right hip (same seeds as V124's evaluation);
       pass 2  the best 6 of pass 1 + the parent: n=400 healthy + n=200 weak + n=96 at friction 2.0 (information);
     score = 0.6 x full-run share healthy + 0.4 x full-run share weak (reliability first, user), only checkpoints whose completed runs
     end at a median >= 0.40 m/s in sim (user: "I don't want to fall below 30 cm/s in real life"; 0.40 sim leaves a margin).
     A manual pick in results/stage1_pick_override.json ({"stem": ..., "arm": ...}) replaces the automatic one.
  3. V126: four children of the pick, fixed friction mu 1.0 / 1.5 / 2.0 / 2.5 (imit125 fric_mu: condim 4 + the friction study's torsion),
     the pick's own reward settings (+ fall cost >= 30 and landing-impact cost >= 1.0), top speed fixed at the pick's, 8 h, 2 envs each;
  4. after V126: each arm's checkpoints at its own friction (n=96) and the four finals at all four frictions (n=96) -> results/eval/,
     then results/stage2.done. Videos, bundles and the report are made by the reviewer (Claude) afterwards.
    orchestrate_v125.py            (nohup; log logs/orchestrator.log)"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = os.path.abspath(str(HERE / '..' / '..' / '.venv' / 'bin' / 'python'))   # NOT resolve(): the venv python is a symlink
PARENT = str((HERE / '..' / 'v124_20261217' / 'runs' / 'v124c' / 'checkpoints' / 'v124c_16000k').resolve())
S1 = ['v125_stable', 'v125_run60']
FRIC = [('v126_fric1', 1.0), ('v126_fric1p5', 1.5), ('v126_fric2', 2.0), ('v126_fric2p5', 2.5)]
HOURS2, ENVS2 = 8.0, 2
STATE = HERE / 'results' / 'orch_state.json'
LOG = HERE / 'logs' / 'orchestrator.log'
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
TEST = os.environ.get('V125_ORCH_TEST') == '1'          # dry run: smoke checkpoints, tiny evaluations, tags test_*, nothing launched
if TEST:
    S1, STATE, LOG = ['v125_smoke'], HERE / 'results' / 'test_orch_state.json', HERE / 'logs' / 'test_orchestrator.log'


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    with open(LOG, 'a') as f:
        f.write(line + '\n')
    print(line, flush=True)


def load_state():
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def save_state(s):
    STATE.write_text(json.dumps(s, indent=1))


def alive(pid):
    try:
        os.kill(int(pid), 0)
    except (OSError, ValueError):
        return False
    out = subprocess.run(['ps', '-p', str(pid), '-o', 'command='], capture_output=True, text=True).stdout
    return 'train_v125.py' in out


def wait_runs(runs):
    while True:
        left = []
        for r in runs:
            done = (HERE / 'results' / f'{r}_train.done').exists()
            pf = HERE / 'runs' / f'train_{r}.pid'
            pid = pf.read_text().strip() if pf.exists() else None
            if not done and pid and alive(pid):
                left.append(r)
        if not left:
            return
        time.sleep(60)


def ckpts(run):
    d = HERE / 'runs' / run / 'checkpoints'
    out = []
    for z in d.glob(f'{run}_*k.zip'):
        stem = str(z)[:-4]
        if Path(stem + '_vecnormalize.pkl').exists() and Path(stem + '_state.json').exists():
            out.append((json.loads(Path(stem + '_state.json').read_text())['steps'], stem))
    return [s for _, s in sorted(out)]


def evaluate(stems, tag, n, weak=0, mu=None, procs=10):
    if TEST:
        tag, n = 'test_' + tag, 8
    if (HERE / 'results' / 'eval' / f'{tag}.json').exists():
        log(f'eval {tag}: exists, reused')
    else:
        cmd = [PY, str(HERE / 'eval_v125.py'), '--stems', *stems, '--pace', 'self', '--n', str(n), '--weak', str(weak), '--tag', tag,
               '--procs', str(procs), '--chunk', '8']
        if mu is not None:
            cmd += ['--mu', str(mu)]
        log(f'eval {tag}: {len(stems)} checkpoints x {n} (weak {weak}, mu {mu})')
        subprocess.run(cmd, cwd=HERE, env=ENV, check=True, stdout=subprocess.DEVNULL, stderr=open(HERE / 'logs' / f'eval_{tag}.err', 'w'))
    return {s['stem']: s for s in json.loads((HERE / 'results' / 'eval' / f'{tag}.json').read_text())['summary']}


def score(h, w):
    return 0.6 * h['full_share'] + 0.4 * w['full_share']


def select(st):
    stems = [PARENT] + [s for r in S1 for s in ckpts(r)]
    H = evaluate(stems, 'sel1_healthy_n96', 96)
    W = evaluate(stems, 'sel1_weak_n48', 48, weak=1)
    rows = []
    for s in stems:
        k = Path(s).name
        rows.append({'stem': s, 'name': k, 'score1': score(H[k], W[k]), 'v_end_med': H[k]['v_end_med'], 'full_h': H[k]['full'], 'full_w': W[k]['full']})
    ok = [r for r in rows if r['stem'] != PARENT and r['v_end_med'] == r['v_end_med'] and r['v_end_med'] >= (0.0 if TEST else 0.40)]
    top = sorted(ok, key=lambda r: -r['score1'])[:6]
    st['sel1'] = rows
    save_state(st)
    stems2 = [PARENT] + [r['stem'] for r in top]
    H2 = evaluate(stems2, 'sel2_healthy_n400', 400)
    W2 = evaluate(stems2, 'sel2_weak_n200', 200, weak=1)
    M2 = evaluate(stems2, 'sel2_mu2_n96', 96, mu=2.0)
    rows2 = []
    for s in stems2:
        k = Path(s).name
        rows2.append({'stem': s, 'name': k, 'score': score(H2[k], W2[k]), 'full_h': H2[k]['full'], 'full_w': W2[k]['full'], 'full_mu2': M2[k]['full'],
                      'v_end_med': H2[k]['v_end_med'], 'dist_m': H2[k]['dist_full_m'], 'drift': H2[k]['drift_med_cm_per_m'],
                      'airborne': H2[k]['both_off_share'], 'stops_h': H2[k]['stops']})
    st['sel2'] = rows2
    cand = [r for r in rows2 if r['stem'] != PARENT and r['v_end_med'] >= (0.0 if TEST else 0.40)]
    if not cand:
        cand = [r for r in rows2 if r['stem'] != PARENT]
        log('no V125 checkpoint ends at >= 0.40 m/s: picking the most reliable anyway')
    best = max(cand, key=lambda r: r['score'])
    st['pick_auto'] = best
    save_state(st)
    lines = ['| checkpoint | score | full healthy /400 | full weak /200 | full mu 2.0 /96 | end speed | dist 12 s | drift cm/m | airborne | stops (healthy) |',
             '|---|---|---|---|---|---|---|---|---|---|']
    for r in sorted(rows2, key=lambda r: -r['score']):
        lines.append(f"| {r['name']} | {r['score']:.3f} | {r['full_h']} | {r['full_w']} | {r['full_mu2']} | {r['v_end_med']:.3f} | {r['dist_m']:.2f} | "
                     f"{r['drift']:.1f} | {r['airborne']:.3f} | {r['stops_h']} |")
    (HERE / 'results' / (('test_' if TEST else '') + 'stage1_selection.md')).write_text('\n'.join(lines) + f"\n\nauto pick: {best['name']}\n")
    log(f"auto pick {best['name']} score {best['score']:.3f} (healthy {best['full_h']}/400, weak {best['full_w']}/200, end {best['v_end_med']:.3f})")
    return best


def launch_v126(st, pick_stem):
    arm = Path(pick_stem).name.split('_')[0] + '_' + Path(pick_stem).name.split('_')[1] if Path(pick_stem).name.startswith('v125_') else None
    if arm:                                  # 12-18 01:40: reward_cfg.json is hot-reloaded by the reviews -> the settings in effect AT the
        import cfg_hist                      # pick's checkpoint step (replayed from its training log), not the file's latest version
        stp = cfg_hist.steps_of(pick_stem)
        base = cfg_hist.cfg_at(arm, stp)
        cfg_src = f'logs/train_{arm}.log @ {stp} steps (cfg_hist.cfg_at)'
        (HERE / 'runs' / arm / f'reward_cfg_at_{stp // 1000}k.json').write_text(json.dumps(base, indent=1))
    else:
        cfg_src = HERE.parent / 'v124_20261217' / 'runs' / 'v124c' / 'reward_cfg.json'
        base = json.loads(cfg_src.read_text())
    base['k_fall'] = max(float(base.get('k_fall', 0.0)), 30.0)
    base['k_imp'] = max(float(base.get('k_imp', 0.0)), 1.0)
    base.setdefault('imp_free_bw', 2.4)
    v_top = float(json.loads(Path(pick_stem + '_state.json').read_text())['v_top'])
    st['v126'] = {'parent': pick_stem, 'cfg_from': str(cfg_src), 'v_top': v_top, 'pids': {}}
    for run, mu in FRIC:
        rd = HERE / 'runs' / run
        if TEST:
            log(f'TEST would launch {run} mu {mu} from {pick_stem} top {v_top} cfg ' + json.dumps(dict(base, fric_mu=mu))[:300])
            continue
        if (rd / 'checkpoints').exists():
            raise SystemExit(f'{rd} already has checkpoints - refusing to overwrite')
        rd.mkdir(parents=True, exist_ok=True)
        (rd / 'reward_cfg.json').write_text(json.dumps(dict(base, fric_mu=mu, fric_condim=4, fric_torsion=None), indent=1))
        out = open(HERE / 'logs' / f'train_{run}_stdout.log', 'w')
        p = subprocess.Popen([PY, 'train_v125.py', '--resume', '--init', pick_stem, '--run', run, '--hours', str(HOURS2), '--envs', str(ENVS2),
                              '--v-top-cap', str(v_top)], cwd=HERE, env=ENV, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        (HERE / 'runs' / f'train_{run}.pid').write_text(str(p.pid))
        st['v126']['pids'][run] = p.pid
        log(f'V126 {run}: mu {mu}, pid {p.pid}, {HOURS2} h, {ENVS2} envs, top {v_top}')
    save_state(st)
    if TEST:
        return
    subprocess.Popen(['caffeinate', '-i', '-m', '-s', '-t', str(int(HOURS2 * 3600 + 5400))], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     start_new_session=True)


def wait_v126():
    while True:
        left = []
        for run, _ in FRIC:
            done = (HERE / 'results' / f'{run}_train.done').exists()
            pf = HERE / 'runs' / f'train_{run}.pid'
            pid = pf.read_text().strip() if pf.exists() else None
            if not done and pid and alive(pid):
                left.append(run)
        if not left:
            return
        time.sleep(60)


def final_v126(st):
    for run, mu in FRIC:
        stems = ckpts(run)                                   # includes <run>_final_<k>k
        evaluate(stems, f'{run}_own_mu_n96', 96, mu=mu)
        evaluate(stems, f'{run}_own_mu_weak_n48', 48, weak=1, mu=mu)
    finals = []
    for run, _ in FRIC:
        fin = sorted((HERE / 'runs' / run / 'checkpoints').glob(f'{run}_final_*k.zip'))
        if fin:
            finals.append(str(fin[-1])[:-4])
    finals.append(st['v126']['parent'])
    for _, mu in FRIC:
        evaluate(finals, f'v126_finals_mu{mu}_n96', 96, mu=mu)
    (HERE / 'results' / 'stage2.done').write_text(time.strftime('%Y-%m-%d %H:%M:%S') + '\n')
    log('stage 2 evaluations done -> results/stage2.done')


def main():
    st = load_state()
    log(f'orchestrator start (pid {os.getpid()}), state keys {list(st)}')
    if 'v126' not in st:
        wait_runs(S1)
        log('V125 trainers finished')
        st['s1_done'] = time.strftime('%Y-%m-%d %H:%M:%S')
        save_state(st)
        ov = HERE / 'results' / 'stage1_pick_override.json'
        if ov.exists():
            pick = json.loads(ov.read_text())
            log(f"manual pick from {ov.name}: {pick['stem']}")
            st['pick_manual'] = pick
            stem = pick['stem']
        else:
            stem = select(st)['stem']
        st['pick'] = stem
        save_state(st)
        launch_v126(st, stem)
    if TEST:
        log('TEST done (stage 2 not run)')
        return
    if 'stage2_evaluated' not in st:
        wait_v126()
        log('V126 trainers finished')
        final_v126(st)
        st['stage2_evaluated'] = time.strftime('%Y-%m-%d %H:%M:%S')
        save_state(st)


if __name__ == '__main__':
    main()
