#!/usr/bin/env python3
"""V62 controller (SIMULATION ONLY; never touches the Pi): 2 arms (v62.ARMS: exact pitch target 13 / 14 deg) from V60.2 g1_2162k,
N_ENVS envs each, natural selection every ROUND_MIN minutes (paired candidate vs best-so-far on the same seeds: rug x 16 + parquet x 8 +
friction 8 x 8, 30 s; eval_v62.score; never promote a candidate slower than 0.9 x the incumbent), roll back if worse by > MARGIN;
deadline -> last round -> FINAL held-out evaluation of both finals + V60.2 (rug x 32, parquet x 16, friction 8 x 16 at 30 s, rug x 16 at
60 s; V60.2 scored against both targets) -> REPORT_V62.md -> prep_v62.py (session bundles, Stop_and_Stand launch check, Pi folders).
Pattern of pitch_v60_20261212/orchestrate_v60.py.   orchestrate_v62.py --deadline-unix T [--test]"""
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
os.environ['V62_RUNS'] = str(RUNS)
sys.path.insert(0, str(HERE))
import v62 as V  # noqa: E402
import eval_v62 as EV6  # noqa: E402

DEADLINE = float(sys.argv[sys.argv.index('--deadline-unix') + 1])
ROUND_MIN, MARGIN, N_ENVS = 30.0, 5.0, 8
ROUND_SET = [('rug', 30.0, 16), ('parquet', 30.0, 8), ('fric8', 30.0, 8)]
FINAL_SET = [('rug', 30.0, 32), ('parquet', 30.0, 16), ('fric8', 30.0, 16), ('rug', 60.0, 16)]
SEEDS = {'round': 64000000, 'final': 64500000}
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
    return bool(c) and 'train_v62.py' in c and f'--arm {arm}' in c


def signal_arm(S, arm, sig):
    pid = S['arms'][arm].get('pid')
    if pid and verified(pid, arm):
        os.kill(int(pid), sig)
        return True
    return False


def name_of(stem, arm=None):
    if stem in (None, 'start', 'parent'):
        return V.START_LABEL
    return Path(stem).name


def zip_of(stem, arm=None):
    return str(V.START) + '.zip' if stem in (None, 'start', 'parent') else stem + '.zip'


def start_arm(S, arm, resume):
    A = S['arms'][arm]
    gen = A['gen'] + 1 if A.get('started_once') else A['gen']
    A['gen'] = gen
    cmd = [PY, str(HERE / 'train_v62.py'), '--arm', arm, '--n-envs', str(N_ENVS), '--deadline', str(DEADLINE), '--gen', str(gen)]
    if TEST:
        cmd += ['--ckpt-every', '8192']
    if resume and resume != 'start':
        cmd += ['--resume-from', resume]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', V62_RUNS=str(RUNS))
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


def tasks_for(nm, stem, seeds, sets, arm=None, target=None):
    T = []
    tg = float(target if target is not None else V.ARMS[arm]['target'])
    for sf, ws, n in sets:
        off = 700 if ws > 30 else 0
        T += [EV6.task(nm, zip_of(stem, arm), sf, seeds + off + i, tg, ws) for i in range(n)]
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
        slow = mc['all']['dist_m_per_30s'] < 0.9 * mi['all']['dist_m_per_30s']        # pitch accuracy bought by slowing down: never promote
        d = 'promote' if (sc >= si and not slow) else ('rollback' if sc < si - MARGIN else 'keep')
        if TEST and k == 1 and a == arms[0]:
            d = 'rollback'
        if d == 'promote':
            A['incumbent'] = c
        A.setdefault('rounds', []).append({'round': k, 'at': time.strftime('%H:%M:%S'), 'candidate': Path(c).name, 'cand_steps': steps_of(c),
                                           'score_cand': sc, 'score_inc': si, 'decision': d, 'cand': mc['all'], 'inc': mi['all'],
                                           'dev_deg': hist_of(a, 'dev_deg'), 'slow_guard': bool(slow)})
        dec[a] = d
        log(f"{a}: round {k} cand {Path(c).name} {sc:.1f} vs best {si:.1f} -> {d}{' (slower than 0.9 x best: not promoted)' if slow else ''} "
            f"(pitch {f1(mc['all']['p_mean'])}/{f1(mi['all']['p_mean'])} deg target {V.ARMS[a]['target']:g}, |err| {f1(mc['all']['p_abs_err'], 2)}/{f1(mi['all']['p_abs_err'], 2)}, "
            f"good {mc['all']['good']:.2f}/{mi['all']['good']:.2f}, {f1(mc['all']['speed_cm_s'], 2)}/{f1(mi['all']['speed_cm_s'], 2)} cm/s, falls {mc['all']['fall_share']:.2f}/{mi['all']['fall_share']:.2f})")
    save(S)
    return dec


def write_report(S, final=None):
    L = ['# V62 precise forward pitch: target 13 / 14 deg from V60.2, 12-12 (simulation only)', '',
         f'Parent {V.START_LABEL} (sha256 {V.START_SHA[:12]}). Per walking tick: pitch_penalty = lambda x 0.5 x (e^2 + e^4), e = (x - T) / 2, x = simulated torso '
         f'forward pitch + 3.2 deg (what the IMU reads), lambda = {V.LAMBDA:.3f} (= V60.2\'s positive walking reward per tick: 2 deg off costs one tick of walking reward, 4 deg ten), '
         'ramped in with the startup command ramp. The 13 deg stop / 11.5 deg barrier / 12 deg pitch cost / 8-13 band of V60.2\'s training are replaced by the Pi floor '
         'tilt rule (20 deg forward, 15 deg roll / backward). Everything else as V60.2 was trained.', '',
         f'Started {S["t0_str"]}; training deadline {time.strftime("%H:%M", time.localtime(DEADLINE))}.', '',
         '| arm | target | best | training: pitch mean / std | mean abs err | within 1 deg | penalty per tick | Pi-rule stops | completed | rug dist m |', '|---|---|---|---|---|---|---|---|---|---|']
    for a, B in V.ARMS.items():
        A = S['arms'].get(a, {})
        L.append(f"| {a} | {B['target']:g} | {name_of(A.get('incumbent'), a)} | {f1(hist_of(a, 'q_pitch_mean'))} / {f1(hist_of(a, 'q_pitch_std'))} | {f1(hist_of(a, 'q_abs_err'), 2)} | "
                 f"{f1(hist_of(a, 'q_in1'), 2)} | {f1(hist_of(a, 'q_pen_per_tick'), 2)} | {f1(hist_of(a, 'pi_tilt_stops'), 2)} | {f1(hist_of(a, 'completed'), 2)} | {f1(hist_of(a, 'rug_dist_m'), 2)} |")
    L += ['', '## Rounds', '', '| arm | round | candidate | steps | score cand / best | pitch cand / best | abs err | good | cm/s | falls | decision |', '|---|---|---|---|---|---|---|---|---|---|---|']
    for a, A in S['arms'].items():
        for r in A.get('rounds', []):
            c_, i_ = r['cand'], r['inc']
            L.append(f"| {a} | {r['round']} | {r['candidate']} | {r['cand_steps'] / 1e6:.2f}M | {r['score_cand']:.1f} / {r['score_inc']:.1f} | {f1(c_.get('p_mean'))} / {f1(i_.get('p_mean'))} | "
                     f"{f1(c_.get('p_abs_err'), 2)} / {f1(i_.get('p_abs_err'), 2)} | {c_['good']:.2f} / {i_['good']:.2f} | {f1(c_.get('speed_cm_s'), 2)} / {f1(i_.get('speed_cm_s'), 2)} | "
                     f"{c_['fall_share']:.2f} / {i_['fall_share']:.2f} | {r['decision']}{' (slow guard)' if r.get('slow_guard') else ''} |")
    if final:
        cols = ['target', 'p_mean', 'p_std', 'p_abs_err', 'p_rms_err', 'p_in05', 'p_in1', 'p_in2', 'p_min', 'p_max', 'fall_forward', 'fall_backward', 'fall_sideways',
                'dist_m_per_30s', 'speed_cm_s', 'v_ss_cm_s', 'lift_mm', 'slip_mmps', 'roll_rms', 'drift_cm_per_m', 'head_end_abs_deg', 'good', 'startup_stop']
        L += ['', f'## FINAL held-out evaluation (identical new seeds {SEEDS["final"]}+ for every model; harness: Pi bus, Pi protections, 1.839 kg)', '',
              '### All 30 s walks (rug x 32, parquet x 16, friction 8 x 16)', '', '| model | score | ' + ' | '.join(cols) + ' |', '|---' * (len(cols) + 2) + '|']
        for m, v in final['models'].items():
            s_ = v['by30']
            L.append(f"| {m} | {v['score']:.1f} | " + ' | '.join(f1(s_.get(c), 2) if isinstance(s_.get(c), (int, float)) else str(s_.get(c)) for c in cols) + ' |')
        L += ['', '### Rug only, 30 s and 60 s', '', '| model | rug 30 s: good / cm/s / pitch / abs err / falls fwd-back | rug 60 s: good (>= 2 m) / cm/s / pitch / abs err / falls fwd-back |', '|---|---|---|']
        for m, v in final['models'].items():
            def cell(x):
                return '-' if not x else f"{x['good']:.2f} / {f1(x['speed_cm_s'], 2)} / {f1(x['p_mean'])} / {f1(x['p_abs_err'], 2)} / {x['fall_forward']:.2f}-{x['fall_backward']:.2f}"
            L.append(f"| {m} | {cell(v['by'].get('rug|30s'))} | {cell(v['by'].get('rug|60s'))} |")
        L += ['', 'Stop reasons per model: ' + '; '.join(f"{m}: {v['all']['stops']}" for m, v in final['models'].items()),
              '', 'Stop_and_Stand / restart: see AGENT_V62.md (session launch check, written by prep_v62.py).']
    L += ['', '## Arm history', '']
    for a, A in S['arms'].items():
        L.append(f"- {a}: status {A.get('status')}, best {name_of(A.get('incumbent'), a)}; events: " +
                 '; '.join(f"{e['at']} {e['event']}" + (f" g{e['gen']} from {name_of(e.get('from') or 'start', a)}" if e['event'] == 'start' else f" ({e.get('why')})")
                           for e in A.get('events', [])))
    (ROOT / 'REPORT_V62.md').write_text('\n'.join(L) + '\n')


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
        models = {a: (S['arms'][a]['incumbent'], a, V.ARMS[a]['target']) for a in V.ARMS}
        for tg in sorted({B['target'] for B in V.ARMS.values()}):
            models[f'V60.2 parent (vs {tg:g} deg)'] = ('parent', None, tg)
        T = []
        for nm, (stem, arm, tg) in models.items():
            T += tasks_for(nm, stem, SEEDS['final'], FINAL_SET, arm, tg)
        t0_ = time.time()
        R = EV6.run_tasks(T, workers=10, out_jsonl=str(ROOT / 'results' / 'final.jsonl'))
        log(f'eval final: {len(R)} walks in {(time.time() - t0_) / 60:.1f} min, errors {sum("error" in r for r in R)}')
        M = EV6.by_model(R)
        for m in M:
            X30 = [r for r in R if r['model'] == m and float(r.get('walk_s', 30)) == 30.0]
            M[m]['by30'] = dict(EV6.summarize(X30), target=models[m][2])
            M[m]['score'] = EV6.score(M[m]['by30'])
        final = {'models': M, 'stems': {m: name_of(s, a) for m, (s, a, _) in models.items()}, 'paths': {m: zip_of(s, a)[:-4] for m, (s, a, _) in models.items()},
                 'targets': {m: tg for m, (_, _, tg) in models.items()}, 'lambda': V.LAMBDA, 'at': time.strftime('%Y-%m-%d %H:%M:%S')}
        (ROOT / 'results' / 'final.json').write_text(json.dumps(final, indent=1, default=float))
        write_report(S, final)
        log('final evaluation written: REPORT_V62.md, results/final.json')
        S['phase'] = 'prep'
        save(S)
    if S['phase'] == 'prep':
        prep = HERE / 'prep_v62.py'
        if prep.exists() and not TEST:
            log('starting prep_v62.py (session bundles, Stop_and_Stand launch check, Pi install folders)')
            r = subprocess.run([PY, str(prep)], cwd=str(HERE), env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'),
                               stdout=open(ROOT / 'logs' / 'prep_v62.log', 'a'), stderr=subprocess.STDOUT)
            log(f'prep_v62.py exit {r.returncode}')
        S['phase'] = 'done'
        save(S)
    log('done')


if __name__ == '__main__':
    main()
