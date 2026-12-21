#!/usr/bin/env python3
"""V60 controller with natural selection (SIMULATION ONLY; never touches the Pi). Pattern of lock_v51_20261212/orchestrate_v51.py.
  * 4 arms (v60.ARMS: v50_8 family bands 8-13 / 10-13, v41.2 family bands 8-13 / 10-13), each from its own parent, N_ENVS envs each
    (4 x 5 = 25 % of the Mac each).
  * every ROUND_MIN minutes: paused (SIGSTOP); newest checkpoint (candidate) vs best-so-far (incumbent; at first the parent) on the SAME
    seeds: rug x 24 + rug weak-right robot x 8 + friction 8 x 8 + parquet x 8; eval_v60.score (V50 score - 5 x deg outside the band):
    promote if >=, roll back if worse by > MARGIN, else keep.
  * deadline: trainers stop, last round, FINAL held-out evaluation of the 4 finals + both parents (rug x 32, rug weak-right x 32,
    friction 8 x 32, parquet x 32), results/final.json + REPORT_V60.md, then prep_v60.py (session bundles + launch check + Pi folders).
Processes are signalled only by verified PID. State orchestrator_state.json (resumable).
    orchestrate_v60.py --deadline-unix T [--test]"""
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
os.environ['V60_RUNS'] = str(RUNS)
sys.path.insert(0, str(HERE))
import v60 as V  # noqa: E402
import eval_v60 as EV6  # noqa: E402

DEADLINE = float(sys.argv[sys.argv.index('--deadline-unix') + 1])
ROUND_MIN, MARGIN, N_ENVS = 30.0, 5.0, int(os.environ.get('V60_N_ENVS', '4'))
ROUND_SET = [('rug', 'nominal', 24), ('rug', 'weakR', 8), ('fric8', 'nominal', 8), ('parquet', 'nominal', 8)]
FINAL_SET = [('rug', 'nominal', 32), ('rug', 'weakR', 32), ('fric8', 'nominal', 32), ('parquet', 'nominal', 32)]
SEEDS = {'round': 62000000, 'final': 62500000}
LAST_GAP = 900
if TEST:
    ROUND_MIN, N_ENVS, LAST_GAP = 1.5, 2, 30
    ROUND_SET = [(s, r, 1) for s, r, _ in ROUND_SET]
    FINAL_SET = [(s, r, 1) for s, r, _ in FINAL_SET]
SF = ROOT / 'orchestrator_state.json'
LOG = ROOT / 'orchestrator.log'
(ROOT / 'logs').mkdir(parents=True, exist_ok=True)
(ROOT / 'results').mkdir(parents=True, exist_ok=True)
CHILD = {}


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
    return bool(c) and 'train_v60.py' in c and f'--arm {arm}' in c


def signal_arm(S, arm, sig):
    pid = S['arms'][arm].get('pid')
    if pid and verified(pid, arm):
        os.kill(int(pid), sig)
        return True
    return False


def name_of(stem, arm=None):
    if stem in (None, 'start'):
        return V.FAM[V.ARMS[arm]['family']]['label'] if arm else 'parent'
    if str(stem).startswith('parent:'):
        return V.FAM[stem.split(':', 1)[1]]['label']
    return Path(stem).name


def zip_of(stem, arm=None):
    if str(stem).startswith('parent:'):
        return str(V.FAM[stem.split(':', 1)[1]]['start']) + '.zip'
    return V.ARMS[arm]['start'] + '.zip' if stem in (None, 'start') else stem + '.zip'


def start_arm(S, arm, resume):
    A = S['arms'][arm]
    gen = A['gen'] + 1 if A.get('started_once') else A['gen']
    A['gen'] = gen
    cmd = [PY, str(HERE / 'train_v60.py'), '--arm', arm, '--n-envs', str(N_ENVS), '--deadline', str(DEADLINE), '--gen', str(gen)]
    if TEST:
        cmd += ['--ckpt-every', '8192']
    if resume and resume != 'start':
        cmd += ['--resume-from', resume]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', V60_RUNS=str(RUNS))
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
            log(f'{arm}: pid {pid} still alive after {wait_s} s -> SIGKILL')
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
    return 0 if stem in (None, 'start') else int(json.loads(Path(stem + '_anchor.json').read_text())['steps'])


def hist_of(arm, key):
    sf = RUNS / arm / 'train_state.json'
    if not sf.exists():
        return None
    for h in reversed(json.loads(sf.read_text()).get('history') or []):
        v = h.get(key) if key != 'dev_deg' else (h.get('anchor') or {}).get('dev_deg')
        if v is not None and v == v:
            return float(v)
    return None


def evaluate(T, tag, bands):
    t0 = time.time()
    R = EV6.run_tasks(T, workers=10, out_jsonl=str(ROOT / 'results' / f'{tag}.jsonl'))
    log(f'eval {tag}: {len(R)} walks in {(time.time() - t0) / 60:.1f} min, errors {sum("error" in r for r in R)}')
    return EV6.by_model(R, bands)


def tasks_for(nm, stem, seeds, sets, arm=None):
    T = []
    for sf, rb, n in sets:
        off = 500 if rb == 'weakR' else 0
        T += [EV6.task(nm, zip_of(stem, arm), sf, seeds + off + i, rb) for i in range(n)]
    return T


def f1(x, nd=1):
    return '-' if x is None else f'{x:.{nd}f}'


def do_round(S, arms, k):
    seeds = SEEDS['round'] + 1000 * k
    T, cand, bands = [], {}, {}
    for a in arms:
        A = S['arms'][a]
        c = latest_ckpt(a, A['gen'])
        if c is None or c == A['incumbent']:
            log(f'{a}: no new checkpoint this round')
            continue
        cand[a] = c
        for nm, stem in ((f'{a}|cand', c), (f'{a}|inc', A['incumbent'])):
            T += tasks_for(nm, stem, seeds, ROUND_SET, a)
            bands[nm] = V.ARMS[a]['band']
    if not T:
        return {}
    M = evaluate(T, f'round{k}', bands)
    dec = {}
    for a, c in cand.items():
        A = S['arms'][a]
        mc, mi = M[f'{a}|cand'], M[f'{a}|inc']
        sc, si = mc['score'], mi['score']
        d = 'promote' if sc >= si else ('rollback' if sc < si - MARGIN else 'keep')
        if TEST and k == 1 and a == arms[0]:
            d = 'rollback'
        if d == 'promote':
            A['incumbent'] = c
        A.setdefault('rounds', []).append({'round': k, 'at': time.strftime('%H:%M:%S'), 'candidate': Path(c).name, 'cand_steps': steps_of(c),
                                           'score_cand': sc, 'score_inc': si, 'decision': d, 'cand': mc['all'], 'inc': mi['all'],
                                           'dev_deg': hist_of(a, 'dev_deg')})
        dec[a] = d
        log(f"{a}: round {k} cand {Path(c).name} {sc:.1f} vs best {si:.1f} -> {d} (pitch {f1(mc['all']['pitch_mean'])}/{f1(mi['all']['pitch_mean'])} deg, "
            f"band {V.ARMS[a]['band']}, good {mc['all']['good']:.2f}/{mi['all']['good']:.2f}, tilt>13 {mc['all']['tilt_viol']:.2f}/{mi['all']['tilt_viol']:.2f})")
    save(S)
    return dec


def write_report(S, final=None):
    L = ['# V60.7-V60.9 forward pitch (min 6 / 8 / 10, max 13) on the v19_sess_w6000k walk, 12-12 (simulation only)', '',
         'Parent: w6000k checkpoint_6000k (the walk of v19_sess_w6000k; V13 clearance reward + its V19 straight terms + gait bands vs its own gait). Cost per gait cycle '
         f"after the first 2 s: scale x ({V.PITCH['k1']} e + {V.PITCH['k2']} e^2 + {V.PITCH['k3']} e^3), e = degrees of the cycle-mean ESTIMATED pitch "
         '(sim + 3.2, as the Pi reads it) outside [min, 13]; scale 1 for v50_8, ' + f"{V.FAM['v41p2']['scale']:.0f}" + ' for v41.2 (its reward per cycle is that much larger). '
         'Shared: hard 13 deg total-tilt stop + barrier from 11.5, gait bands vs each parent\'s own gait, KL anchor to each parent at fixed '
         f'weight {V.BETA}, 50 % simulated rug / 50 % friction 4-10, 1.839 kg; each family keeps its own reward (v41.2: its straightness stack at wd 5). '
         'Longitudinal stability (12-12): excess pitch rate (> 45 deg/s, 0.1 s low-passed), forward acceleration (> 2.5 m/s^2), speed overshoot (> 1.15 x running cycle speed) '
         'and cycle-to-cycle speed / pitch changes (> 0.025 m/s / 2 deg, x1.5 on reversal) charged per tick / cycle x family scale. '
         f'Natural selection every {ROUND_MIN:.0f} min (score = V50 score - {EV6.K_PITCH} x deg outside the band - surge / pitch-rate excess).', '',
         f'Started {S["t0_str"]}; training deadline {time.strftime("%H:%M", time.localtime(DEADLINE))}.', '',
         '| arm | band deg | best | training: cycle pitch (all / rug) | in band | rug completed | rug dist m | moved from original deg |', '|---|---|---|---|---|---|---|---|']
    for a, B in V.ARMS.items():
        A = S['arms'].get(a, {})
        L.append(f"| {a} | {B['band'][0]:.0f}-{B['band'][1]:.0f} | {name_of(A.get('incumbent'), a)} | {f1(hist_of(a, 'pitch_cyc_med'))} / {f1(hist_of(a, 'pitch_rug_med'))} | "
                 f"{f1(hist_of(a, 'in_band'), 2)} | {f1(hist_of(a, 'rug_completed'), 2)} | {f1(hist_of(a, 'rug_dist_m'), 2)} | {f1(hist_of(a, 'dev_deg'), 2)} |")
    L += ['', '## Rounds', '', '| arm | round | candidate | steps | score cand / best | pitch cand / best | good cand / best | tilt>13 cand / best | decision |', '|---|---|---|---|---|---|---|---|---|']
    for a, A in S['arms'].items():
        for r in A.get('rounds', []):
            L.append(f"| {a} | {r['round']} | {r['candidate']} | {r['cand_steps'] / 1e6:.2f}M | {r['score_cand']:.1f} / {r['score_inc']:.1f} | "
                     f"{f1(r['cand'].get('pitch_mean'))} / {f1(r['inc'].get('pitch_mean'))} | {r['cand']['good']:.2f} / {r['inc']['good']:.2f} | "
                     f"{r['cand']['tilt_viol']:.2f} / {r['inc']['tilt_viol']:.2f} | {r['decision']} |")
    if final:
        L += ['', f'## FINAL held-out evaluation (new seeds {SEEDS["final"]}+)', '',
              '| model | checkpoint | band | walking pitch deg (rug) | in band (rug) | score | good | tilt>13 | rug: good / dist m / speed cm/s | rug weak-right: good / dist m | drift cm/m (rug) |',
              '|---|---|---|---|---|---|---|---|---|---|---|']
        for m, v in final['models'].items():
            s, rg, rw = v['all'], v['by'].get('rug|nominal') or {}, v['by'].get('rug|weakR') or {}
            b = final['bands'].get(m)
            L.append(f"| {m} | {final['stems'][m]} | {'-' if not b else f'{b[0]:.0f}-{b[1]:.0f}'} | {f1(rg.get('pitch_mean'))} | {f1(rg.get('in_band'), 2)} | {v['score']:.1f} | "
                     f"{s['good']:.2f} | {s['tilt_viol']:.2f} | {f1(rg.get('good'), 2)} / {f1(rg.get('dist_m'), 2)} / {f1(100 * rg['speed_mps'] if rg.get('speed_mps') else None)} | "
                     f"{f1(rw.get('good'), 2)} / {f1(rw.get('dist_m'), 2)} | {f1(rg.get('drift_cm_per_m'))} |")
        cols = sorted({c for v in final['models'].values() for c in v['by']})
        L += ['', '### By surface (good share / walking pitch deg / walks above 13 deg)', '', '| model | ' + ' | '.join(cols) + ' |', '|---' * (len(cols) + 1) + '|']
        for m, v in final['models'].items():
            L.append(f'| {m} | ' + ' | '.join((f"{v['by'][c]['good']:.2f} / {f1(v['by'][c].get('pitch_mean'))} / {v['by'][c]['tilt_viol']:.2f}" if v['by'].get(c) else '-') for c in cols) + ' |')
    L += ['', '## Arm history', '']
    for a, A in S['arms'].items():
        L.append(f"- {a}: status {A.get('status')}, best {name_of(A.get('incumbent'), a)}; events: " +
                 '; '.join(f"{e['at']} {e['event']}" + (f" g{e['gen']} from {name_of(e.get('from') or 'start', a)}" if e['event'] == 'start' else f" ({e.get('why')})")
                           for e in A.get('events', [])))
    (ROOT / 'REPORT_V60.md').write_text('\n'.join(L) + '\n')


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
        for a in training:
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
    if S['phase'] == 'final_eval':
        models = {a: (S['arms'][a]['incumbent'], a) for a in V.ARMS}
        for fam in sorted({B['family'] for B in V.ARMS.values()}):
            models[V.FAM[fam]['label']] = (f'parent:{fam}', None)
        bands = {a: V.ARMS[a]['band'] for a in V.ARMS}
        T = []
        for nm, (stem, arm) in models.items():
            T += tasks_for(nm, stem, SEEDS['final'], FINAL_SET, arm)
        M = evaluate(T, 'final', bands)
        final = {'models': M, 'stems': {m: name_of(s, a) for m, (s, a) in models.items()}, 'paths': {m: zip_of(s, a)[:-4] for m, (s, a) in models.items()},
                 'bands': bands, 'families': {a: V.ARMS[a]['family'] for a in V.ARMS}, 'at': time.strftime('%Y-%m-%d %H:%M:%S')}
        (ROOT / 'results' / 'final.json').write_text(json.dumps(final, indent=1, default=float))
        write_report(S, final)
        log('final evaluation written: REPORT_V60.md, results/final.json')
        S['phase'] = 'prep'
        save(S)
    if S['phase'] == 'prep':
        prep = HERE / 'prep_v60.py'
        if prep.exists() and not TEST:
            log('starting prep_v60.py (session bundles, launch check, Pi install folders)')
            r = subprocess.run([PY, str(prep)], cwd=str(HERE), env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'),
                               stdout=open(ROOT / 'logs' / 'prep_v60.log', 'a'), stderr=subprocess.STDOUT)
            log(f'prep_v60.py exit {r.returncode}')
        S['phase'] = 'done'
        save(S)
    log('done')


if __name__ == '__main__':
    main()
