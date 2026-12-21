#!/usr/bin/env python3
"""V53 controller (SIMULATION ONLY; never touches the Pi): one controller (bus A) vs two controllers (bus C), both from the best V52
final model. Copy of lock_v52_20261212/orchestrate_v52.py with 2 arms x 10 envs; every round walks each arm on ITS OWN bus; the final
held-out evaluation walks both finals AND the V52 parent on BOTH buses (6 surfaces normal robot + weak-right robot on parquet / rug),
so the table shows what training on each bus bought and what the second controller alone gives.
    orchestrate_v53.py --deadline-unix T [--test]"""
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
ROOT = HERE / '_test_orch' if TEST else HERE
RUNS = ROOT / 'runs'
os.environ['V53_RUNS'] = str(RUNS)
sys.path.insert(0, str(HERE))
import v53 as V  # noqa: E402
import eval_v50 as EV  # noqa: E402  (friction_v50_20261212, on the path through v53)

DEADLINE = float(sys.argv[sys.argv.index('--deadline-unix') + 1])
ROUND_MIN, MARGIN, N_ENVS = 30.0, 5.0, 10
N_LVL, N_SIDE, N_FINAL = 8, 16, 32
SEEDS = {'round': 55000000, 'final': 55500000}
LAST_GAP = 900                                                           # no round in the last 15 min (the deadline round follows)
if TEST:
    ROUND_MIN, N_ENVS = 1.5, 2
    N_LVL, N_SIDE, N_FINAL = 1, 1, 1
    LAST_GAP = 30
SF = ROOT / 'orchestrator_state.json'
LOG = ROOT / 'orchestrator.log'
(ROOT / 'logs').mkdir(parents=True, exist_ok=True)
(ROOT / 'results').mkdir(parents=True, exist_ok=True)
CHILD = {}
SURF = ('fric4', 'fric6', 'fric8', 'fric10', 'parquet', 'rug')
WEAK_SURF_ROUND = ('parquet',)
WEAK_SURF_FINAL = ('parquet', 'rug')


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
    return bool(c) and 'train_v53.py' in c and f'--arm {arm}' in c


def signal_arm(S, arm, sig):
    pid = S['arms'][arm].get('pid')
    if pid and verified(pid, arm):
        os.kill(int(pid), sig)
        return True
    return False


def start_arm(S, arm, resume):
    A = S['arms'][arm]
    gen = A['gen'] + 1 if A.get('started_once') else A['gen']
    A['gen'] = gen
    cmd = [PY, str(HERE / 'train_v53.py'), '--arm', arm, '--n-envs', str(N_ENVS), '--deadline', str(DEADLINE), '--gen', str(gen)]
    if TEST:
        cmd += ['--ckpt-every', '8192']
    if resume and resume != 'start':
        cmd += ['--resume-from', resume]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', V53_RUNS=str(RUNS))
    fh = open(ROOT / 'logs' / f'{arm}_g{gen}.log', 'a')
    p = subprocess.Popen(cmd, cwd=str(HERE), stdout=fh, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    CHILD[p.pid] = p
    A.update({'pid': p.pid, 'status': 'training', 'started_once': True, 'resume': resume})
    A.setdefault('events', []).append({'at': time.strftime('%H:%M:%S'), 'event': 'start', 'gen': gen, 'from': resume, 'pid': p.pid})
    log(f'{arm}: start gen {gen} from {name_of(resume or "start", arm)} ({N_ENVS} envs, pid {p.pid})')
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
        if ps_cmd(pid) and verified(pid, arm):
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
    if stem in (None, 'start', 'parent'):
        return 0
    return int(json.loads(Path(stem + '_anchor.json').read_text())['steps'])


def zip_of(stem, arm=None):
    if stem == 'parent':
        return str(V.PARENT) + '.zip'
    if stem in (None, 'start'):
        return V.ARMS[arm or next(iter(V.ARMS))]['start'] + '.zip'
    return stem + '.zip'


def name_of(stem, arm=None):
    if stem in (None, 'start'):
        s = V.ARMS[arm or next(iter(V.ARMS))]['start']
        return f'start ({Path(s).parent.parent.name} {Path(s).name})' if s else 'start'
    return {'parent': V.PARENT_LABEL}.get(stem, Path(stem).name)


def task(nm, zipf, sf, seed, robot='nominal', bus='A'):
    return dict(EV.task(nm, zipf, sf, seed), robot=robot, bus=bus)


def evaluate(tasks, tag):
    t0 = time.time()
    R = EV.run_tasks(tasks, workers=10, out_jsonl=str(ROOT / 'results' / f'{tag}.jsonl'))
    log(f'eval {tag}: {len(R)} walks in {(time.time() - t0) / 60:.1f} min, errors {sum("error" in r for r in R)}')
    return EV.by_model(R)


def do_round(S, arms, k):
    seeds = SEEDS['round'] + 1000 * k
    T, cand = [], {}
    for a in arms:
        A = S['arms'][a]
        c = latest_ckpt(a, A['gen'])
        if c is None or c == A['incumbent']:
            log(f'{a}: no new checkpoint this round')
            continue
        cand[a] = c
        for nm, stem in ((f'{a}|cand', c), (f'{a}|inc', A['incumbent'])):
            bus = V.ARMS[a]['bus']                                           # each arm on its own bus
            for sf in SURF:
                n = N_LVL if sf.startswith('fric') else N_SIDE
                T += [task(nm, zip_of(stem, a), sf, seeds + i, 'nominal', bus) for i in range(n)]
            for sf in WEAK_SURF_ROUND:
                T += [task(nm, zip_of(stem, a), sf, seeds + 500 + i, 'weakR', bus) for i in range(N_SIDE)]
    if not T:
        return {}
    M = evaluate(T, f'round{k}')
    dec = {}
    for a, c in cand.items():
        A = S['arms'][a]
        sc, si = M[f'{a}|cand']['score'], M[f'{a}|inc']['score']
        if sc >= si:
            d = 'promote'
            A['incumbent'] = c
        elif sc < si - MARGIN:
            d = 'rollback'
        else:
            d = 'keep'
        if TEST and k == 1 and a == arms[0]:                              # dry run: exercise the rollback path once
            d = 'rollback'
        rec = {'round': k, 'at': time.strftime('%H:%M:%S'), 'candidate': Path(c).name, 'cand_steps': steps_of(c),
               'incumbent_was': name_of(A['incumbent'], a) if d != 'promote' else Path(c).name, 'wd': wd_of(a), 'foot_line_deg': stat_of(a, 'foot_line_deg'),
               'score_cand': sc, 'score_inc': si, 'decision': d, 'cand': M[f'{a}|cand']['all'], 'inc': M[f'{a}|inc']['all'],
               'dev_deg': dev_of(a)}
        A.setdefault('rounds', []).append(rec)
        dec[a] = d
        log(f'{a}: round {k} cand {Path(c).name} {sc:.1f} vs best {si:.1f} -> {d} (good {M[f"{a}|cand"]["all"]["good"]:.2f}/{M[f"{a}|inc"]["all"]["good"]:.2f}, '
            f'tilt>13 {M[f"{a}|cand"]["all"]["tilt_viol"]:.2f}/{M[f"{a}|inc"]["all"]["tilt_viol"]:.2f}, moved {f1(dev_of(a), 2)} deg from the original walk)')
    save(S)
    return dec


def stat_of(arm, key):
    sf = RUNS / arm / 'train_state.json'
    if not sf.exists():
        return None
    for h in reversed(json.loads(sf.read_text()).get('history') or []):
        if h.get(key) is not None and h.get(key) == h.get(key):
            return float(h[key])
    return None


def wd_of(arm):
    sf = RUNS / arm / 'train_state.json'
    return json.loads(sf.read_text()).get('dir', {}).get('wd') if sf.exists() else None


def by_surface_robot(R):
    out = {}
    for m in sorted({r['model'] for r in R}):
        X = [r for r in R if r['model'] == m and 'error' not in r]
        out[m] = {f"{sf}|{rb}": EV.summarize([r for r in X if r['surface'] == sf and r['robot'] == rb])
                  for sf, rb in sorted({(r['surface'], r['robot']) for r in X})}
    return out


def dev_of(arm):
    """latest RMS difference (deg) between this arm's mean joint commands and the original walk's, measured on the arm's own rollouts"""
    sf = RUNS / arm / 'train_state.json'
    if not sf.exists():
        return None
    H = json.loads(sf.read_text()).get('history') or []
    for h in reversed(H):
        d = (h.get('anchor') or {}).get('dev_deg')
        if d is not None:
            return float(d)
    return None


def f1(x, nd=1):
    return '-' if x is None else f'{x:.{nd}f}'


def write_report(S, final=None):
    L = ['# V53 one controller vs two controllers, 12-12 (simulation only)', '',
         f"Both arms start from the best V52 final model ({V.FORK.get('parent_arm')} {Path(V.FORK.get('start') or '-').name}, lock {V.ARMS['v53_one_controller']['share']}) "
         "and train with the same rewards (V41.2 straightness stack, weak hip-roll robots, friction 4-10, hard 13 deg stop); only the servo bus differs: "
         f"v53_one_controller = bus A {V.BUS_LABEL['A']}, v53_two_controllers = bus C {V.BUS_LABEL['C']}. "

         f'The "don\'t change your walk" lock is measured against the original {V.PARENT_LABEL}; each arm runs it at a fixed share of last '
         'night\'s strength (anchor weight beta and gait-band k). Tilt: hard stop above 13 deg (hypot of sim pitch + 3.2 and roll), barrier '
         f'from 11.5. Natural selection every {ROUND_MIN:.0f} min (paired candidate vs best-so-far, rollback if worse by > {MARGIN} points). '
         'Score = 100 good + 10 distance(m) - 2 drift(cm/m) - 50 tilt>13 share; good = no stop, tilt <= 13, >= 1 m in 30 s.', '',
         f'Started {S["t0_str"]}; training deadline {time.strftime("%H:%M", time.localtime(DEADLINE))}.', '',
         '| arm | lock share | anchor beta | gait-band k | started from | moved from original (deg) | wd now | footprint line deg (training) |', '|---|---|---|---|---|---|---|---|']
    for a, B in V.ARMS.items():
        L.append(f"| {a} | {B['share']} | {B['beta']:.4g} | {B['gait_k']:.3g} | {name_of('start', a)} | {f1(dev_of(a), 2)} | {f1(wd_of(a), 2)} | {f1(stat_of(a, 'foot_line_deg'), 1)} |")
    L += ['', '## Rounds', '', '| arm | round | candidate | steps | score cand | score best | good cand/best | tilt>13 cand/best | moved deg | decision |',
          '|---|---|---|---|---|---|---|---|---|---|']
    for a, A in S['arms'].items():
        for r in A.get('rounds', []):
            L.append(f"| {a} | {r['round']} | {r['candidate']} | {r['cand_steps'] / 1e6:.2f}M | {r['score_cand']:.1f} | {r['score_inc']:.1f} | "
                     f"{r['cand']['good']:.2f} / {r['inc']['good']:.2f} | {r['cand']['tilt_viol']:.2f} / {r['inc']['tilt_viol']:.2f} | {f1(r.get('dev_deg'), 2)} | {r['decision']} |")
    if final:
        L += ['', f'## FINAL held-out evaluation (new seeds {SEEDS["final"]}+, {N_FINAL} per surface, 6 surfaces)', '',
              '| model | checkpoint | score | good | tilt>13 | dist m | drift cm/m | completed | lift mm | step mm |', '|---|---|---|---|---|---|---|---|---|---|']
        for m, v in sorted(final['models'].items(), key=lambda kv: -kv[1]['score']):
            s = v['all']
            L.append(f"| {m} | {final['stems'][m]} | {v['score']:.1f} | {s['good']:.2f} | {s['tilt_viol']:.2f} | {s['dist_m']:.2f} | {s['drift_cm_per_m']:.1f} | "
                     f"{s['completed']:.2f} | {f1(s['lift_mm'])} | {f1(s['step_mm'])} |")
        L += ['', '### One vs two controllers (score, all final walks of that model on that bus)', '', '| model | bus A (one controller) | bus C (two controllers) |', '|---|---|---|']
        for base in final['base_models']:
            L.append(f"| {base} | " + ' | '.join(f"{final['models'][base + ' | bus ' + b]['score']:.1f} (good {final['models'][base + ' | bus ' + b]['all']['good']:.2f}, "
                                                 f"tilt>13 {final['models'][base + ' | bus ' + b]['all']['tilt_viol']:.2f})" for b in ('A', 'C')) + ' |')
        cols = list(next(iter(final['by_sr'].values())).keys())
        L += ['', '### Good walks by surface and robot', '', '| model | ' + ' | '.join(cols) + ' |', '|---' * (len(cols) + 1) + '|']
        for m, v in final['by_sr'].items():
            L.append(f'| {m} | ' + ' | '.join(f"{v[c]['good']:.2f} ({v[c]['tilt_viol']:.2f})" if v.get(c) else '-' for c in cols) + ' |')
        L += ['', '(good share, in brackets the share of walks above 13 deg tilt)', '', '### Straightness: sideways drift (cm per m, median of completed walks)', '',
              '| model | ' + ' | '.join(cols) + ' |', '|---' * (len(cols) + 1) + '|']
        for m, v in final['by_sr'].items():
            L.append(f'| {m} | ' + ' | '.join(f"{v[c]['drift_cm_per_m']:.1f}" if v.get(c) else '-' for c in cols) + ' |')
    L += ['', '## Arm history', '']
    for a, A in S['arms'].items():
        L.append(f"- {a}: status {A.get('status')}, best {name_of(A['incumbent'], a)}; events: " +
                 '; '.join(f"{e['at']} {e['event']}" + (f" g{e['gen']} from {name_of(e.get('from') or 'start', a)}" if e['event'] == 'start' else f" ({e.get('why')})")
                           for e in A.get('events', [])))
    (ROOT / 'REPORT_V53.md').write_text('\n'.join(L) + '\n')


def main():
    S = json.loads(SF.read_text()) if SF.exists() else {'t0': time.time(), 't0_str': time.strftime('%Y-%m-%d %H:%M:%S'), 'arms': {}, 'round': 0,
                                                        'phase': 'train', 'deadline': DEADLINE}
    for a in V.ARMS:
        if a not in S['arms']:
            S['arms'][a] = {'gen': 0, 'incumbent': 'start', 'status': 'training', 'pid': None}
            start_arm(S, a, 'start')
        elif S['arms'][a].get('pid') and not verified(S['arms'][a]['pid'], a):
            S['arms'][a]['pid'] = None
    log(f"controller pid {os.getpid()} phase {S['phase']} round {S['round']} t0 {S['t0_str']} deadline {time.strftime('%H:%M', time.localtime(DEADLINE))}")
    S['controller_pid'] = os.getpid()
    save(S)
    write_report(S)
    while S['phase'] == 'train':
        now = time.time()
        training = [a for a, A in S['arms'].items() if A['status'] == 'training']
        for a in training:                                                # crash watch: restart from the newest checkpoint
            A = S['arms'][a]
            if (not A.get('pid') or not ps_cmd(A['pid'])) and now < DEADLINE - 300:
                c = latest_ckpt(a, A['gen']) or A['incumbent']
                log(f'{a}: trainer pid {A.get("pid")} not running -> restart from {name_of(c, a)}')
                A['pid'] = None
                start_arm(S, a, c)
        if now >= DEADLINE:
            break
        nxt = S['t0'] + 60 * ROUND_MIN * (S['round'] + 1)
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
            for a in training:
                if dec.get(a) == 'rollback':
                    stop_arm(S, a, f'rollback after round {k}')
                    start_arm(S, a, S['arms'][a]['incumbent'])
                else:
                    signal_arm(S, a, signal.SIGCONT)
            save(S)
            write_report(S)
        time.sleep(30 if not TEST else 5)
    if S['phase'] == 'train':
        log('deadline reached: waiting for the trainers to save and exit')
        training = [a for a, A in S['arms'].items() if A['status'] == 'training']
        t0 = time.time()
        while time.time() - t0 < 300 and any(S['arms'][a].get('pid') and ps_cmd(S['arms'][a]['pid']) for a in training):
            time.sleep(5)
        for a in training:
            if S['arms'][a].get('pid') and ps_cmd(S['arms'][a]['pid']):
                stop_arm(S, a, 'deadline (still running)')
            S['arms'][a]['pid'] = None
        try:
            do_round(S, training, S['round'] + 1)
        except Exception as ex:                                           # noqa: BLE001
            log(f'last round FAILED: {ex!r}')
        for a in training:
            S['arms'][a]['status'] = 'final'
        S['phase'] = 'final_eval'
        save(S)
    base = {a: (S['arms'][a]['incumbent'], a) for a in V.ARMS}
    base[f"V52 parent ({V.FORK.get('parent_arm')})"] = ('start', None)
    models = {}
    T = []
    for nm, (stem, arm) in base.items():
        for b in ('A', 'C'):
            models[f'{nm} | bus {b}'] = (stem, arm)
            for sf in SURF:
                T += [task(f'{nm} | bus {b}', zip_of(stem, arm), sf, SEEDS['final'] + i, 'nominal', b) for i in range(N_FINAL)]
            for sf in WEAK_SURF_FINAL:
                T += [task(f'{nm} | bus {b}', zip_of(stem, arm), sf, SEEDS['final'] + 500 + i, 'weakR', b) for i in range(N_FINAL)]
    t0 = time.time()
    R = EV.run_tasks(T, workers=10, out_jsonl=str(ROOT / 'results' / 'final.jsonl'))
    log(f'eval final: {len(R)} walks in {(time.time() - t0) / 60:.1f} min, errors {sum("error" in r for r in R)}')
    M = EV.by_model(R)
    final = {'models': M, 'base_models': list(base), 'by_sr': by_surface_robot(R), 'stems': {m: name_of(s, a) for m, (s, a) in models.items()},
             'paths': {m: zip_of(s, a) for m, (s, a) in models.items()}, 'surfaces': list(SURF), 'weak_surfaces': list(WEAK_SURF_FINAL),
             'dev_deg': {a: dev_of(a) for a in V.ARMS}, 'wd': {a: wd_of(a) for a in V.ARMS}, 'at': time.strftime('%Y-%m-%d %H:%M:%S')}
    (ROOT / 'results' / 'final.json').write_text(json.dumps(final, indent=1, default=float))
    S['phase'] = 'done'
    save(S)
    write_report(S, final)
    log('final evaluation written: REPORT_V53.md, results/final.json')
    log('done')


if __name__ == '__main__':
    main()
