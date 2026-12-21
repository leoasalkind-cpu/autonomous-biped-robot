#!/usr/bin/env python3
"""V50 overnight controller with NATURAL SELECTION (SIMULATION ONLY; never touches the Pi).
User 12-12 00:20 + 00:40 ("every iteration starts from the best so far"):
  * 4 arms (v50.ARMS) train from the parent; every ROUND_H hours every training arm is paused (SIGSTOP), its newest checkpoint (candidate)
    and its best-so-far (incumbent; at first the parent) walk the SAME round seeds (own friction level x N_OWN, parquet x N_SIDE,
    rug x N_SIDE), score eval_v50.score:
      candidate >= incumbent           -> candidate becomes the incumbent, training continues
      candidate <  incumbent - MARGIN  -> roll back: the arm restarts from its incumbent (new generation + seed)
      otherwise                        -> training continues, incumbent unchanged
  * SELECT_H hours after the start: every arm's incumbent + the parent on a common set (friction 4/6/8/10, parquet, rug x N_SEL);
    the best 2 scores keep training from their incumbents with all the CPU (10 envs each) until the deadline; the other 2 stop
    (their incumbent = their final model, kept for the user's rug test).
  * Deadline (10:00): the winners stop, last paired round, then the FINAL held-out evaluation of all 4 final models + the parent
    (6 surfaces x N_FINAL), results/final.json, REPORT_V50.md, then prep_agent_v50.py (agent bundles; separate script).
Processes are signalled only by verified PID (ps shows train_v50.py --arm <arm>). State: orchestrator_state.json (resumable).
    orchestrate_v50.py [--test]"""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
PY = str(EXP.parent / '.venv/bin/python')
TEST = '--test' in sys.argv
ROOT = HERE / ('_test_orch' if TEST else '.')
RUNS = ROOT / 'runs'
os.environ['V50_RUNS'] = str(RUNS)
sys.path.insert(0, str(HERE))
import v50 as V  # noqa: E402
import eval_v50 as EV  # noqa: E402

DEADLINE = time.mktime(time.strptime('2026-12-12 10:00', '%Y-%m-%d %H:%M'))
ROUND_H, SELECT_H, MARGIN = 1.0, 5.0, 5.0
N_OWN, N_SIDE, N_SEL, N_FINAL = 32, 16, 16, 32
SEEDS = {'round': 51000000, 'select': 51500000, 'final': 52000000}
LAST_GAP = 1800                                                          # no hourly round in the last 30 min (the deadline round follows)
PARENT_ZIP = str(V.PARENT) + '.zip'
if TEST:
    DEADLINE = time.time() + 20 * 60
    ROUND_H, SELECT_H = 4 / 60, 8 / 60
    N_OWN, N_SIDE, N_SEL, N_FINAL = 3, 2, 2, 2
    LAST_GAP = 150
SF = ROOT / 'orchestrator_state.json'
LOG = ROOT / 'orchestrator.log'
(ROOT / 'logs').mkdir(parents=True, exist_ok=True)
(ROOT / 'results').mkdir(parents=True, exist_ok=True)
CHILD = {}                                                               # pid -> Popen (processes started by this controller)


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOG, 'a') as f:
        f.write(line + '\n')


def save(S):
    tmp = SF.with_suffix('.tmp')
    tmp.write_text(json.dumps(S, indent=1, default=float))
    tmp.replace(SF)


def ps_cmd(pid):
    try:
        out = subprocess.run(['ps', '-o', 'stat=,command=', '-p', str(int(pid))], capture_output=True, text=True).stdout.strip()
    except Exception:                                                    # noqa: BLE001
        return None
    if not out or out.split()[0].startswith('Z'):
        if int(pid) in CHILD:
            CHILD[int(pid)].poll()
        return None
    return out


def verified(pid, arm):
    c = ps_cmd(pid)
    return bool(c) and 'train_v50.py' in c and f'--arm {arm}' in c


def signal_arm(S, arm, sig):
    pid = S['arms'][arm].get('pid')
    if pid and verified(pid, arm):
        os.kill(int(pid), sig)
        return True
    return False


def start_arm(S, arm, resume, n_envs):
    A = S['arms'][arm]
    gen = A['gen'] + 1 if A.get('pid') or A.get('started_once') else A['gen']
    A['gen'] = gen
    cmd = [PY, str(HERE / 'train_v50.py'), '--arm', arm, '--n-envs', str(n_envs), '--deadline', str(DEADLINE), '--gen', str(gen)]
    if TEST:
        cmd += ['--ckpt-every', '8192']
    if resume and resume != 'parent':
        cmd += ['--resume-from', resume]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', V50_RUNS=str(RUNS))
    fh = open(ROOT / 'logs' / f'{arm}_g{gen}.log', 'a')
    p = subprocess.Popen(cmd, cwd=str(HERE), stdout=fh, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    CHILD[p.pid] = p
    A.update({'pid': p.pid, 'n_envs': n_envs, 'status': 'training', 'started_once': True, 'resume': resume})
    A.setdefault('events', []).append({'at': time.strftime('%H:%M:%S'), 'event': 'start', 'gen': gen, 'from': resume, 'n_envs': n_envs, 'pid': p.pid})
    log(f'{arm}: start gen {gen} from {Path(resume).name if resume else "parent"} ({n_envs} envs, pid {p.pid})')
    save(S)


def stop_arm(S, arm, why, wait_s=90):
    A = S['arms'][arm]
    pid = A.get('pid')
    if pid and verified(pid, arm):
        os.kill(int(pid), signal.SIGCONT)
        os.kill(int(pid), signal.SIGTERM)
        t0 = time.time()
        while time.time() - t0 < wait_s and ps_cmd(pid):
            time.sleep(2)
        if ps_cmd(pid) and verified(pid, arm):                           # hung after its final checkpoint (venv.close): kill it
            log(f'{arm}: pid {pid} still alive after {wait_s} s -> SIGKILL (its final checkpoint: {latest_ckpt(arm)})')
            os.kill(int(pid), signal.SIGKILL)
            time.sleep(3)
    A['pid'] = None
    A.setdefault('events', []).append({'at': time.strftime('%H:%M:%S'), 'event': 'stop', 'why': why})
    log(f'{arm}: stopped ({why})')
    save(S)


def latest_ckpt(arm, gen=None):
    sf = RUNS / arm / 'train_state.json'
    if not sf.exists():
        return None
    st = json.loads(sf.read_text())
    for seg in reversed(st['segments']):
        if seg.get('last_ckpt') and (gen is None or seg['gen'] == gen):
            return str(RUNS / arm / 'checkpoints' / seg['last_ckpt'])
    return None


def steps_of(stem):
    if stem in (None, 'parent'):
        return 0
    return int(json.loads(Path(stem + '_anchor.json').read_text())['steps'])


def zip_of(stem):
    return PARENT_ZIP if stem in (None, 'parent') else stem + '.zip'


def evaluate(tasks, tag):
    t0 = time.time()
    R = EV.run_tasks(tasks, workers=10, out_jsonl=str(ROOT / 'results' / f'{tag}.jsonl'))
    log(f'eval {tag}: {len(R)} walks in {(time.time() - t0) / 60:.1f} min, errors {sum("error" in r for r in R)}')
    return EV.by_model(R)


def do_round(S, arms, k, final=False):
    """paired candidate vs incumbent for each arm in `arms` (trainers already paused or stopped)."""
    seeds = SEEDS['round'] + 1000 * k
    T, cand = [], {}
    for a in arms:
        A = S['arms'][a]
        c = latest_ckpt(a, A['gen'])
        if c is None or c == A['incumbent']:
            log(f'{a}: no new checkpoint this round')
            continue
        cand[a] = c
        lv = V.ARMS[a]['level']
        for nm, stem in ((f'{a}|cand', c), (f'{a}|inc', A['incumbent'])):
            for sf, n in ((f'fric{lv}', N_OWN), ('parquet', N_SIDE), ('rug', N_SIDE)):
                T += [EV.task(nm, zip_of(stem), sf, seeds + i) for i in range(n)]
    if not T:
        return {}
    M = evaluate(T, f'round{k}')
    dec = {}
    for a, c in cand.items():
        A = S['arms'][a]
        sc, si = M[f'{a}|cand']['score'], M[f'{a}|inc']['score']
        if sc >= si:
            d = 'promote'
            A['incumbent'], A['incumbent_score_round'] = c, sc
        elif sc < si - MARGIN:
            d = 'rollback'
        else:
            d = 'keep'
        if TEST and k == 1:                                               # dry run: exercise the rollback path once
            d = 'rollback'
        rec = {'round': k, 'at': time.strftime('%H:%M:%S'), 'candidate': Path(c).name, 'cand_steps': steps_of(c), 'incumbent_was': Path(A['incumbent']).name if d != 'promote' else Path(c).name,
               'score_cand': sc, 'score_inc': si, 'decision': d, 'cand': M[f'{a}|cand']['all'], 'inc': M[f'{a}|inc']['all']}
        A.setdefault('rounds', []).append(rec)
        dec[a] = d
        log(f'{a}: round {k} cand {Path(c).name} {sc:.1f} vs incumbent {si:.1f} -> {d} '
            f'(good {M[f"{a}|cand"]["all"]["good"]:.2f}/{M[f"{a}|inc"]["all"]["good"]:.2f}, tilt>13 {M[f"{a}|cand"]["all"]["tilt_viol"]:.2f}/{M[f"{a}|inc"]["all"]["tilt_viol"]:.2f})')
    save(S)
    return dec


def common_eval(S, models, seeds, n, tag, surfaces=('fric4', 'fric6', 'fric8', 'fric10', 'parquet', 'rug')):
    T = []
    for nm, stem in models.items():
        for sf in surfaces:
            T += [EV.task(nm, zip_of(stem), sf, seeds + i) for i in range(n)]
    return evaluate(T, tag)


def adopt(S):
    for a in V.ARMS:
        A = S['arms'].setdefault(a, {'gen': 0, 'incumbent': 'parent', 'status': 'training', 'pid': None})
        sf = RUNS / a / 'train_state.json'
        if A.get('pid') is None and sf.exists():
            seg = json.loads(sf.read_text())['segments'][-1]
            if verified(seg['pid'], a):
                A.update({'pid': seg['pid'], 'gen': seg['gen'], 'n_envs': seg['n_envs'], 'started_once': True})
                log(f'{a}: adopted running trainer pid {seg["pid"]} (gen {seg["gen"]})')
    save(S)


def f1(x, nd=1):
    return '-' if x is None else f'{x:.{nd}f}'


def write_report(S, final=None):
    L = ['# V50 friction strength: overnight 12-12 (simulation only)', '',
         f'Parent {V.PARENT_LABEL} (zip sha256 {V.PARENT_SHA[:12]}). Arms train on one friction level each (mu 0.45 + 0.205 i, '
         'torsion 0.005 + 0.0055 i). Gait lock: KL anchor to the parent (budget 1 deg RMS joint command, weight never below 1, doubles '
         'above 1.5 deg) + per-cycle step / toe lift / torso height bands vs the parent\'s parquet gait. Tilt: hard stop above 13 deg '
         '(hypot of sim pitch + 3.2 and roll), barrier from 11.5. Natural selection every hour (paired candidate vs best-so-far, '
         f'rollback if worse by > {MARGIN} points). Score = 100 good + 10 distance(m) - 2 drift(cm/m) - 50 tilt>13 share; good = no stop, '
         'tilt <= 13, >= 1 m in 30 s.', '', f'Started {S["t0_str"]}; selection {S.get("selected_at", "pending")}; deadline 10:00.', '']
    L += ['## Rounds', '', '| arm | round | candidate | steps | score cand | score best | good cand/best | tilt>13 cand/best | decision |', '|---|---|---|---|---|---|---|---|---|']
    for a, A in S['arms'].items():
        for r in A.get('rounds', []):
            L.append(f"| {a} | {r['round']} | {r['candidate']} | {r['cand_steps'] / 1e6:.2f}M | {r['score_cand']:.1f} | {r['score_inc']:.1f} | "
                     f"{r['cand']['good']:.2f} / {r['inc']['good']:.2f} | {r['cand']['tilt_viol']:.2f} / {r['inc']['tilt_viol']:.2f} | {r['decision']} |")
    if S.get('selection'):
        L += ['', '## Selection (5 h): common set friction 4/6/8/10 + parquet + rug', '', '| model | score | good | tilt>13 | dist m | drift cm/m | completed |', '|---|---|---|---|---|---|---|']
        for m, v in sorted(S['selection'].items(), key=lambda kv: -kv[1]['score']):
            s = v['all']
            L.append(f"| {m} | {v['score']:.1f} | {s['good']:.2f} | {s['tilt_viol']:.2f} | {s['dist_m']:.2f} | {s['drift_cm_per_m']:.1f} | {s['completed']:.2f} |")
        L += ['', f"Winners: {', '.join(S.get('winners', []))}"]
    if final:
        L += ['', '## FINAL held-out evaluation (seeds 52000000+, 32 per surface)', '',
              '| model | checkpoint | score | good | tilt>13 | dist m | drift cm/m | completed | lift mm | step mm |', '|---|---|---|---|---|---|---|---|---|---|']
        for m, v in sorted(final['models'].items(), key=lambda kv: -kv[1]['score']):
            s = v['all']
            L.append(f"| {m} | {final['stems'][m]} | {v['score']:.1f} | {s['good']:.2f} | {s['tilt_viol']:.2f} | {s['dist_m']:.2f} | {s['drift_cm_per_m']:.1f} | "
                     f"{s['completed']:.2f} | {f1(s['lift_mm'])} | {f1(s['step_mm'])} |")
        L += ['', '### Good walks by surface', '', '| model | ' + ' | '.join(final['surfaces']) + ' |', '|---' * (len(final['surfaces']) + 1) + '|']
        for m, v in final['models'].items():
            L.append(f'| {m} | ' + ' | '.join(f"{v['surfaces'][sf]['good']:.2f} ({v['surfaces'][sf]['tilt_viol']:.2f})" for sf in final['surfaces']) + ' |')
        L += ['', '(good share, in brackets the share of walks above 13 deg tilt)']
    L += ['', '## Arm history', '']
    for a, A in S['arms'].items():
        L.append(f"- {a}: status {A.get('status')}, final/best {Path(A['incumbent']).name if A['incumbent'] != 'parent' else 'parent'}; events: " +
                 '; '.join(f"{e['at']} {e['event']}" + (f" g{e['gen']} from {Path(e['from']).name if e.get('from') else 'parent'}" if e['event'] == 'start' else f" ({e.get('why')})") for e in A.get('events', [])))
    (ROOT / 'REPORT_V50.md').write_text('\n'.join(L) + '\n')


def main():
    S = json.loads(SF.read_text()) if SF.exists() else {'t0': time.time(), 't0_str': time.strftime('%Y-%m-%d %H:%M:%S'), 'arms': {}, 'round': 0, 'phase': 'train4'}
    if TEST and 'arms' in S and not S['arms']:
        for a in V.ARMS:
            S['arms'][a] = {'gen': 0, 'incumbent': 'parent', 'status': 'training', 'pid': None}
            start_arm(S, a, None, 2)
    if not TEST and S.get('t0_from_trainers') is None:
        t0s = []
        for a in V.ARMS:
            sf = RUNS / a / 'train_state.json'
            if sf.exists():
                t0s.append(time.mktime(time.strptime(json.loads(sf.read_text())['segments'][0]['started'], '%Y-%m-%d %H:%M:%S')))
        if t0s:
            S['t0'], S['t0_str'], S['t0_from_trainers'] = min(t0s), time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(min(t0s))), True
    adopt(S)
    log(f"controller pid {os.getpid()} phase {S['phase']} round {S['round']} t0 {S['t0_str']} deadline {time.strftime('%H:%M', time.localtime(DEADLINE))}")
    S['controller_pid'] = os.getpid()
    save(S)
    while True:
        now = time.time()
        training = [a for a, A in S['arms'].items() if A['status'] == 'training']
        for a in training:                                                # crash watch: restart from the newest checkpoint
            A = S['arms'][a]
            if A.get('pid') and not ps_cmd(A['pid']) and now < DEADLINE - 300:
                c = latest_ckpt(a, A['gen']) or A['incumbent']
                log(f'{a}: trainer pid {A["pid"]} exited unexpectedly -> restart from {Path(c).name if c != "parent" else "parent"}')
                A['pid'] = None
                start_arm(S, a, c, A.get('n_envs', 5))
        if S['phase'] in ('train4', 'train2') and now >= DEADLINE:
            break
        nxt = S['t0'] + 3600 * ROUND_H * (S['round'] + 1)
        if now >= nxt and nxt < DEADLINE - LAST_GAP:
            k = S['round'] + 1
            for a in training:
                signal_arm(S, a, signal.SIGSTOP)
            log(f'round {k}: paused {", ".join(training)}')
            try:
                dec = do_round(S, training, k)
            except Exception as ex:                                       # noqa: BLE001
                dec = {}
                log(f'round {k} FAILED: {ex!r}')
            S['round'] = k
            sel_due = S['phase'] == 'train4' and now >= S['t0'] + 3600 * SELECT_H - 60
            for a in training:
                if dec.get(a) == 'rollback' and not sel_due:
                    stop_arm(S, a, f'rollback after round {k}')
                    start_arm(S, a, S['arms'][a]['incumbent'], S['arms'][a].get('n_envs', 5))
                else:
                    signal_arm(S, a, signal.SIGCONT)
            if sel_due:
                for a in training:
                    signal_arm(S, a, signal.SIGSTOP)
                models = {a: S['arms'][a]['incumbent'] for a in V.ARMS}
                models['parent'] = 'parent'
                try:
                    M = common_eval(S, models, SEEDS['select'], N_SEL, 'selection')
                except Exception as ex:                                   # noqa: BLE001
                    log(f'selection eval FAILED: {ex!r} -> ranking by the last round scores')
                    M = {a: {'score': (S['arms'][a].get('rounds') or [{}])[-1].get('score_cand', -1e9), 'all': None} for a in V.ARMS}
                S['selection'] = {m: {'score': v['score'], 'all': v['all'], 'surfaces': v.get('surfaces')} for m, v in M.items()}
                rank = sorted(V.ARMS, key=lambda a: -M[a]['score'])
                S['winners'], S['selected_at'] = rank[:2], time.strftime('%Y-%m-%d %H:%M:%S')
                log(f'SELECTION: ranking {[(a, round(M[a]["score"], 1)) for a in rank]} parent {M.get("parent", {}).get("score")}; winners {rank[:2]}')
                for a in V.ARMS:
                    stop_arm(S, a, 'selection: ' + ('winner, restart with 10 envs' if a in rank[:2] else 'not selected (final = its best checkpoint)'))
                    if a not in rank[:2]:
                        S['arms'][a]['status'] = 'final'
                for a in rank[:2]:
                    start_arm(S, a, S['arms'][a]['incumbent'], 10 if not TEST else 2)
                S['phase'] = 'train2'
            save(S)
            write_report(S)
        time.sleep(30 if not TEST else 5)
    # ---- deadline: trainers stop by themselves at DEADLINE (final checkpoint); wait, then the last paired round
    log('deadline reached: waiting for the trainers to save and exit')
    training = [a for a, A in S['arms'].items() if A['status'] == 'training']
    t0 = time.time()
    while time.time() - t0 < 600 and any(S['arms'][a].get('pid') and ps_cmd(S['arms'][a]['pid']) for a in training):
        time.sleep(5)
    for a in training:
        if S['arms'][a].get('pid') and ps_cmd(S['arms'][a]['pid']):
            stop_arm(S, a, 'deadline (still running)')
        S['arms'][a]['pid'] = None
    try:
        do_round(S, training, S['round'] + 1, final=True)
    except Exception as ex:                                               # noqa: BLE001
        log(f'last round FAILED: {ex!r}')
    for a in training:
        S['arms'][a]['status'] = 'final'
    S['phase'] = 'final_eval'
    save(S)
    models = {a: S['arms'][a]['incumbent'] for a in V.ARMS}
    models['parent'] = 'parent'
    surfaces = ('fric4', 'fric6', 'fric8', 'fric10', 'parquet', 'rug')
    M = common_eval(S, models, SEEDS['final'], N_FINAL, 'final', surfaces)
    final = {'models': M, 'stems': {m: (Path(s).name if s != 'parent' else 'parent') for m, s in models.items()}, 'paths': models,
             'surfaces': list(surfaces), 'winners': S.get('winners'), 'at': time.strftime('%Y-%m-%d %H:%M:%S')}
    (ROOT / 'results' / 'final.json').write_text(json.dumps(final, indent=1, default=float))
    S['phase'] = 'agent_prep'
    save(S)
    write_report(S, final)
    log('final evaluation written: REPORT_V50.md, results/final.json')
    prep = HERE / 'prep_agent_v50.py'
    if prep.exists() and not TEST:
        log('starting prep_agent_v50.py')
        r = subprocess.run([PY, str(prep)], cwd=str(HERE), env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'),
                           stdout=open(ROOT / 'logs' / 'prep_agent.log', 'a'), stderr=subprocess.STDOUT)
        log(f'prep_agent_v50.py exit {r.returncode}')
    S['phase'] = 'done'
    save(S)
    log('done')


if __name__ == '__main__':
    main()
