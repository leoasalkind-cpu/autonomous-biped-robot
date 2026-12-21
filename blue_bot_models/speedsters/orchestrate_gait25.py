#!/usr/bin/env python3
"""SPEEDSTERS GAIT25 overnight controller (SIMULATION ONLY; never touches the Pi), 12-16 ~00:30. User 12-15 ~23:30 after the rug tests:
"take these two models and teach them the new form of walking required to reach 25 cm/second. I think it will either require larger steps,
or running (both legs off the floor). Plan the training for both models overnight so 4 models tomorrow ... run the training without me ...
inspect the progress every 3 hours to see if any improvements can be made to the loss functions ... the next 9 hours."
  V107 w1 g0_70000k: "very good, stable, barely needed my support, however almost fell backwards 3 times" -> V109S (longer steps), V109R (running)
  V107 w2 g0_72696k: "the best, walked almost a meter without support, needs holding at the start (launches itself forward), lost control
                      after that ~1 m"                                   -> V110S (longer steps), V110R (running)
Reward = V107's live runner cfg without the imitation terms / speed cap / pitch ramps, the V108 speed push (W_V 1.5, K_T 2, v_tgt ramped toward
rug 0.33 / hard 0.36 m/s), + the speed.py GAIT25 terms: S arms stride (W_S / K_S vs S_T, ramped toward S_GOAL 0.14 m foot advance per swing),
R arms running steps (W_F, alternating flight) + bounce (W_BO); all arms back-lean guard K_B 3 / P_LO 6, launch lunge cost K_LF, random
backward pushes PB_*. Every 20 min: v_tgt = 1.06 x the training median per class, S_T = 1.05 x the training median advance (both capped,
held while completion < 0.6 x the first). Windows every 3 h (32 nominal walks + 8 backward-push walks per model) with the collapse net;
FINAL at 9 h on new seeds, then bundles for every checkpoint (prep_speed.py) and a Desktop zip.
Score (common, as the sprint): 100 good - 60 falls + 2 x steady cm/s - drift cm per m.
    orchestrate_gait25.py --hours H [--test]"""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT_REPO = HERE.parent
EXP = ROOT_REPO / 'experiments'
PY = str(ROOT_REPO / '.venv/bin/python')
TEST = '--test' in sys.argv
ROOT = Path(os.environ['SPEED_TEST_ROOT']) if TEST else HERE / 'gait25_20261216'
RUNS = ROOT / 'runs'
os.environ['SPEED_RUNS'] = str(RUNS)
sys.path.insert(0, str(HERE))
import speed as V  # noqa: E402
sys.path.insert(0, str(EXP / 'pitch_v66_20261213'))
import eval_v66 as EV6  # noqa: E402

HOURS = float(sys.argv[sys.argv.index('--hours') + 1]) if '--hours' in sys.argv else 9.0
WINDOW_H, N_ENVS, EVAL_WORKERS, CKPT_EVERY = 3.0, 3, 3, 400_000
TGT_MIN = 20.0
ARMS_R = ('v109s', 'v109r', 'v110s', 'v110r')
STRIDE_ARMS = ('v109s', 'v110s')
REFS = {'V107 w1 g0_70000k (ref)': str(V.V107_W1), 'V107 w2 g0_72696k (ref)': str(V.V107_W2)}
REF_OF = {'v109s': 'V107 w1 g0_70000k (ref)', 'v109r': 'V107 w1 g0_70000k (ref)',
          'v110s': 'V107 w2 g0_72696k (ref)', 'v110r': 'V107 w2 g0_72696k (ref)'}
HARNESS_T = 11.0                                                  # the lineage's angle target (V107 T_R, IMU frame) for the pitch columns
GOAL = {'rug': 0.33, 'hard': 0.36}
REAL_PER_SIM = 0.75
COLLAPSE, MAX_RESTARTS = 0.5, 6
BACK_PUSH = {'dir': 'fwd', 'sign': -1, 'mps': 0.10, 't': 10.0}     # the harness push test, backward (EV6._push)
WIN_SET = [('rug', 30.0, 16, 'nominal', None), ('parquet', 30.0, 8, 'nominal', None), ('fric8', 30.0, 8, 'nominal', None),
           ('rug', 30.0, 8, 'nominal', BACK_PUSH)]
FINAL_SET = [('rug', 30.0, 24, 'nominal', None), ('parquet', 30.0, 12, 'nominal', None), ('fric8', 30.0, 12, 'nominal', None),
             ('high', 30.0, 12, 'nominal', None), ('rug', 60.0, 8, 'nominal', None), ('rug', 30.0, 12, 'nominal', BACK_PUSH)]
NOMINAL_KEYS = ('rug|30s', 'parquet|30s', 'fric8|30s', 'high|30s', 'rug|60s')
SEEDS = {'window': 85100000, 'final': 85500000}                    # new (sprint 84900000, imitation 84200000 / 84600000)
PARENT_NM = 'V60.2 (parent)'
if TEST:
    WINDOW_H, N_ENVS, EVAL_WORKERS, CKPT_EVERY, TGT_MIN = HOURS / 2.0, 2, 2, 8192, 1.0
    WIN_SET = [(a, b, 1, d, e) for a, b, _, d, e in WIN_SET]
    FINAL_SET = [(a, b, 1, d, e) for a, b, _, d, e in FINAL_SET]
SF = ROOT / 'orchestrator_state.json'
LOG = ROOT / 'orchestrator.log'
CTRL = ROOT / 'control.json'
for d in ('logs', 'results'):
    (ROOT / d).mkdir(parents=True, exist_ok=True)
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
    return bool(c) and 'train_speed.py' in c and f'--arm {arm} ' in c + ' '


def name_of(stem):
    return V.START_LABEL if stem in (None, 'start') else Path(stem).name


def latest_ckpt(arm):
    sf = RUNS / arm / 'train_state.json'
    if not sf.exists():
        return None
    st = json.loads(sf.read_text())
    for seg in reversed(st['segments']):
        if seg.get('last_ckpt'):
            return str(RUNS / arm / 'checkpoints' / seg['last_ckpt'])
    return None


def history(arm, n=6):
    sf = RUNS / arm / 'train_state.json'
    if not sf.exists():
        return []
    try:
        return (json.loads(sf.read_text()).get('history') or [])[-n:]
    except Exception:                                                    # noqa: BLE001
        return []


def start_arm(S, arm, resume, why):
    A = S['arms'][arm]
    gen = A['gen'] + 1 if A.get('started_once') else 0
    A['gen'] = gen
    cmd = [PY, str(HERE / 'train_speed.py'), '--arm', arm, '--n-envs', str(N_ENVS), '--deadline', str(S['deadline']), '--gen', str(gen),
           '--ckpt-every', str(CKPT_EVERY)]
    if TEST:
        cmd += ['--log-every', '4096']
    if resume and resume != 'start':
        cmd += ['--resume-from', resume]
    if A.get('ppo'):
        cmd += ['--ppo', json.dumps(A['ppo'])]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', SPEED_RUNS=str(RUNS))
    fh = open(ROOT / 'logs' / f'{arm}_g{gen}.log', 'a')
    p = subprocess.Popen(cmd, cwd=str(HERE), stdout=fh, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    CHILD[p.pid] = p
    A.update({'pid': p.pid, 'status': 'training', 'started_once': True, 'resume': resume})
    A.setdefault('events', []).append({'at': time.strftime('%Y-%m-%d %H:%M:%S'), 'event': 'start', 'gen': gen, 'from': name_of(resume),
                                       'pid': p.pid, 'why': why, 'ppo': A.get('ppo')})
    log(f'{arm}: start gen {gen} from {name_of(resume)} ({N_ENVS} envs, pid {p.pid}) - {why}')
    save(S)


def stop_arm(S, arm, why, wait_s=150):
    A = S['arms'][arm]
    pid = A.get('pid')
    if pid and verified(pid, arm):
        os.kill(int(pid), signal.SIGTERM)
        t0 = time.time()
        while time.time() - t0 < wait_s and ps_cmd(pid):
            time.sleep(2)
        if ps_cmd(pid) and verified(pid, arm):
            log(f'{arm}: pid {pid} still alive after {wait_s} s -> SIGKILL')
            os.kill(int(pid), signal.SIGKILL)
            time.sleep(3)
    A['pid'] = None
    A['status'] = 'stopped'
    A.setdefault('events', []).append({'at': time.strftime('%Y-%m-%d %H:%M:%S'), 'event': 'stop', 'why': why})
    log(f'{arm}: stopped ({why})')
    save(S)


def tasks_for(nm, zipf, seeds, sets):
    rel = os.path.relpath(str(Path(zipf).resolve()), str(EXP.resolve()))      # the harness resolves model zips relative to experiments/
    T = []
    for j, (sf, ws, n, robot, push) in enumerate(sets):
        T += [EV6.task(nm, rel, sf, seeds + 100 * j + i, HARNESS_T, ws, robot, push) for i in range(n)]
    return T


def summ(R):
    """'all' = the NOMINAL walks only (the backward-push walks are reported apart: 'push' and by key)"""
    nom = [r for r in R if not r.get('push_dir')]
    s = EV6.summarize(nom)
    if not s:
        return None
    by = {}
    for k in sorted({EV6.key(r) for r in R}):
        by[k] = EV6.summarize([r for r in R if EV6.key(r) == k])
    P = [r for r in R if r.get('push_dir')]
    return {'all': s, 'by': by, 'push': EV6.summarize(P) if P else None}


def evaluate(models, seeds, sets, out_jsonl, workers):
    T = []
    for nm, stem in models.items():
        zipf = stem if str(stem).endswith('.zip') else str(stem) + '.zip'
        T += tasks_for(nm, zipf, seeds, sets)
    t0 = time.time()
    R = EV6.run_tasks(T, workers=workers, out_jsonl=out_jsonl)
    log(f'evaluated {len(T)} walks of {len(models)} models in {time.time() - t0:.0f} s')
    out = {}
    for nm in models:
        X = [r for r in R if r.get('model') == nm and 'error' not in r]
        err = [r for r in R if r.get('model') == nm and 'error' in r]
        if err:
            log(f'  {nm}: {len(err)} walks with errors, e.g. {str(err[0].get("error"))[:200]}')
        out[nm] = summ(X)
    return out


def score(a):
    """common score (sprint): reliability + speed + straightness, no angle term"""
    if not a:
        return None
    return 100 * a['good'] - 60 * a['fall_share'] + 2 * float(a.get('v_ss_cm_s') or 0.0) - float(a.get('drift_cm_per_m') or 0.0)


def f(x, nd=2):
    return '-' if x is None else (f'{x:.{nd}f}' if isinstance(x, (int, float)) else str(x))


def row(nm, s, sc=None):
    a = s['all']
    P = s.get('push') or {}
    rug = (s['by'].get('rug|30s') or {}).get('v_ss_cm_s')
    return (f"| {nm} | {f(sc, 1)} | {f(a['good'])} | {f(a['fall_share'])} | {f(a.get('fall_forward'))} / {f(a.get('fall_backward'))} | "
            f"{f(a['v_ss_cm_s'], 1)} | {f(rug, 1)} | {f(None if rug is None else REAL_PER_SIM * rug, 1)} | {f(a['step_mm'], 1)} | "
            f"{f(a['steps_per_s'])} | {f(a['flight_share'], 3)} | {f(a.get('su_p_max'), 1)} | {f(a.get('startup_fail'))} | "
            f"{f(P.get('good'))} / {f(P.get('fall_share'))} | {f(a['p_mean'], 1)} | {f(a['p_std'], 2)} | {f(a.get('drift_cm_per_m'), 1)} | {a['stops']} |")


HDR = ("| model | score | good | falls | falls fwd / back | steady cm/s | rug steady | ~robot cm/s | step mm | steps/s | flight share | "
       "launch pitch max | launch fails | back push good / falls | pitch mean | pitch sd | drift cm/m | stops |\n"
       "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")


def write_report(S, final=None):
    L = ['# SPEEDSTERS GAIT25: V107 w1 / w2 taught a new gait for 25 cm/s on the robot (longer steps: V109S / V110S; running: V109R / V110R), simulation only', '',
         f"Started {S['t0_str']}, training deadline {time.strftime('%Y-%m-%d %H:%M', time.localtime(S['deadline']))}. {N_ENVS} envs per arm. "
         "Evaluation = the independent Pi harness (eval_v66: Pi servo bus A, Pi protections and floor tilt rule, command 0.025 m/s ramped like the Pi). "
         "Score = 100 good - 60 falls + 2 x steady cm/s - drift cm/m (nominal walks only). '~robot' = rug steady x 0.75 (the only measured ratio, V60.2). "
         "Back push = rug walks with a 0.10 m/s backward push at 10 s (the harness push test). Launch pitch max = robot-equivalent pitch in the first 3 s.", '',
         'Goal: 25 cm/s on the robot = ~33 cm/s sim rug steady. Parents: ~20 cm/s sim steady, ~36 mm harness steps at ~4 steps/s, flight share 0.001.', '']
    for k, W in sorted(S.get('windows', {}).items(), key=lambda kv: int(kv[0])):
        L += [f"## Window {k} ({W['at']}): v_tgt {W.get('vtgt')}, stride targets S_T {W.get('S_T')}", '', HDR]
        for nm, s in W['res'].items():
            if s:
                L.append(row(nm, s, W['scores'].get(nm)))
        L += ['', 'Training (last ~150k steps): ' + '; '.join(f"{a}: {W['train'].get(a)}" for a in ARMS_R)]
        if W.get('notes'):
            L += [''] + [f'- {n}' for n in W['notes']]
        L.append('')
    if final:
        L += ['## FINAL held-out evaluation (seeds 85500000+; rug x 24, parquet x 12, friction 8 x 12, high friction x 12 at 30 s, rug x 8 at 60 s; '
              '+ rug x 12 with a backward push)', '', HDR]
        for nm, s in final['res'].items():
            if s:
                L.append(row(nm, s, final['scores'].get(nm)))
        keys = sorted({k for s in final['res'].values() if s for k in s['by']})
        L += ['', '### Per surface (steady cm/s / good / falls)', '', '| model | ' + ' | '.join(keys) + ' |', '|---|' + '---|' * len(keys)]
        for nm, s in final['res'].items():
            if not s:
                continue
            cells = []
            for k in keys:
                b = s['by'].get(k)
                cells.append('-' if not b else f"{f(b['v_ss_cm_s'], 1)} / {f(b['good'])} / {f(b['fall_share'])}")
            L.append(f'| {nm} | ' + ' | '.join(cells) + ' |')
        L.append('')
    L += ['## Events', '']
    for arm, A in S['arms'].items():
        for e in A.get('events', []):
            L.append(f"- {arm} {e['at']}: {e['event']} {e.get('why', '')} {('gen ' + str(e['gen']) + ' from ' + str(e['from'])) if e['event'] == 'start' else ''}")
    for c in S.get('cfg_changes', []):
        L.append(f"- {c['at']} {c['arm']} reward cfg: {c['why']}")
    (ROOT / 'REPORT_GAIT25.md').write_text('\n'.join(L) + '\n')


def train_summary(arm):
    H = history(arm, 3)
    if not H:
        return None
    md = lambda k: (float(np.median([h[k] for h in H if h.get(k) is not None and h.get(k) == h.get(k)]))  # noqa: E731
                    if any(h.get(k) is not None and h.get(k) == h.get(k) for h in H) else None)
    return {k: (round(md(k), 4) if md(k) is not None else None) for k in ('completed', 'v_ss_rug', 'v_ss_hard', 'adv_mm', 'run_share', 'bounce',
                                                                          'flight_share', 'pitch_mean_imu', 'pitch_start_max')}


def do_window(S, k):
    models, stems = {}, {}
    for arm in ARMS_R:
        st = latest_ckpt(arm)
        if st:
            nm = f'{arm.upper()} w{k} {Path(st).name}'
            models[nm] = st
            stems[arm] = (nm, st)
    for nm, st in [(PARENT_NM, str(V.START))] + list(REFS.items()):       # V60.2 and the two parents: evaluated once, cached
        if nm not in S.get('parent_window', {}):
            models[nm] = st
    log(f'window {k}: evaluating {list(models)}')
    res = evaluate(models, SEEDS['window'], WIN_SET, str(ROOT / 'results' / f'window_{k}.jsonl'), EVAL_WORKERS)
    for nm in [PARENT_NM] + list(REFS):
        if nm in res:
            S.setdefault('parent_window', {})[nm] = res[nm]
        res[nm] = S['parent_window'][nm]
    scores = {nm: score(s['all']) for nm, s in res.items() if s}
    notes = []
    W = {'at': time.strftime('%Y-%m-%d %H:%M:%S'), 'k': k, 'res': res, 'scores': scores, 'stems': {arm: v[1] for arm, v in stems.items()},
         'vtgt': {a: V.read_cfg(a).get('v_tgt') for a in ARMS_R}, 'S_T': {a: V.read_cfg(a).get('S_T') for a in STRIDE_ARMS},
         'train': {a: train_summary(a) for a in ARMS_R}}
    for arm, (nm, st) in stems.items():                                   # safety net: collapse vs the previous window (or the parent)
        cur = (res.get(nm) or {}).get('all')
        prev_k = max([int(j) for j in S.get('windows', {}) if arm in S['windows'][j].get('stems', {})] or [0])
        if prev_k:
            P = S['windows'][str(prev_k)]
            pnm = [n for n in P['res'] if n.startswith(arm.upper() + ' ')]
            prev = (P['res'].get(pnm[0]) or {}).get('all') if pnm else None
            prev_stem = P['stems'][arm]
        else:
            prev, prev_stem = (res.get(REF_OF[arm]) or {}).get('all'), REFS[REF_OF[arm]]
        if cur and prev and cur['good'] < COLLAPSE * prev['good']:
            notes.append(f"{arm}: COLLAPSE good {cur['good']:.2f} < {COLLAPSE} x {prev['good']:.2f} -> restart from {name_of(prev_stem)}")
            stop_arm(S, arm, f'collapse at window {k}')
            start_arm(S, arm, prev_stem, f'collapse rollback at window {k}')
    W['notes'] = notes
    S.setdefault('windows', {})[str(k)] = W
    save(S)
    write_report(S)
    (ROOT / 'results' / f'window_{k}.json').write_text(json.dumps(W, indent=1, default=float))
    (ROOT / 'results' / f'window_{k}.done').write_text(W['at'] + '\n')
    log(f'window {k} done: ' + ', '.join(f'{nm} {f(sc, 1)}' for nm, sc in scores.items()))


def ramp(S):
    """every TGT_MIN: v_tgt per class -> min(GOAL, max(old, 1.06 x the training median steady speed)); S_T -> min(S_GOAL, max(old, 1.05 x the
    training median foot advance)). Held while the arm's training completion is below 0.6 x its first logged completion."""
    for arm in ARMS_R:
        H = history(arm, 3)
        if not H:
            continue
        A = S['arms'][arm]
        comp = float(np.median([h['completed'] for h in H]))
        A.setdefault('comp0', comp)
        if comp < 0.6 * float(A['comp0']):
            log(f'{arm}: targets held (training completion {comp:.2f} < 0.6 x the first {A["comp0"]:.2f})')
            continue
        c = V.read_cfg(arm)
        why = []
        old = dict(c['v_tgt'])
        new = dict(old)
        for cls_ in ('rug', 'hard'):
            vs = [h.get('v_ss_' + cls_) for h in H if h.get('v_ss_' + cls_) is not None and h.get('v_ss_' + cls_) == h.get('v_ss_' + cls_)]
            if vs:
                new[cls_] = round(min(GOAL[cls_], max(float(old[cls_]), 1.06 * float(np.median(vs)))), 4)
        if new != old:
            c['v_tgt'] = new
            why.append(f'v_tgt {old} -> {new} (1.06 x training median, goal {GOAL})')
        if arm in STRIDE_ARMS and c.get('S_T'):
            av = [h.get('adv_mm') for h in H if h.get('adv_mm') is not None and h.get('adv_mm') == h.get('adv_mm')]
            if av:
                o = float(c['S_T'])
                n_ = round(min(float(c.get('S_GOAL', 0.14)), max(o, 1.05 * float(np.median(av)) / 1000.0)), 4)
                if n_ != o:
                    c['S_T'] = n_
                    why.append(f'S_T {o} -> {n_} m (1.05 x training median foot advance {np.median(av):.1f} mm, goal {c.get("S_GOAL")})')
        if why:
            w = '; '.join(why) + f' (completion {comp:.2f})'
            V.write_cfg(arm, c, w)
            S.setdefault('cfg_changes', []).append({'at': time.strftime('%Y-%m-%d %H:%M:%S'), 'arm': arm, 'why': w})
            log(f'{arm}: {w}')
    save(S)


def control(S):
    if not CTRL.exists():
        return
    try:
        C = json.loads(CTRL.read_text())
    except Exception:                                                    # noqa: BLE001
        return
    done = set(S.setdefault('ctrl_done', []))
    for cmd in C.get('cmds', []):
        cid = cmd.get('id')
        if cid in done:
            continue
        S['ctrl_done'].append(cid)
        arm = cmd.get('arm')
        if arm not in S['arms']:
            continue
        if cmd.get('ppo') is not None:
            S['arms'][arm]['ppo'] = cmd['ppo']
        act = cmd.get('action')
        if act == 'restart':
            fr = cmd.get('from', 'latest')
            fr = latest_ckpt(arm) if fr == 'latest' else fr
            stop_arm(S, arm, f"control {cid}: {cmd.get('why', '')}")
            start_arm(S, arm, fr, f"control {cid}: {cmd.get('why', '')}")
        elif act == 'stop':
            stop_arm(S, arm, f"control {cid}: {cmd.get('why', '')}")
            S['arms'][arm]['status'] = 'held'
        log(f'control {cid} done: {cmd}')
        save(S)


def final(S):
    for arm in S['arms']:
        pid = S['arms'][arm].get('pid')
        t0 = time.time()
        while pid and ps_cmd(pid) and time.time() - t0 < 400:
            time.sleep(5)
        if pid and verified(pid, arm):
            stop_arm(S, arm, 'deadline (still running)')
        S['arms'][arm]['status'] = 'final'
    models = {PARENT_NM: str(V.START), **REFS}
    for arm in ARMS_R:
        seen = set()
        for k, W in sorted(S.get('windows', {}).items(), key=lambda kv: int(kv[0])):
            st = W.get('stems', {}).get(arm)
            if st and st not in seen:
                seen.add(st)
                models[f'{arm.upper()} w{k} {Path(st).name}'] = st
        st = latest_ckpt(arm)
        if st and st not in seen:
            models[f'{arm.upper()} final {Path(st).name}'] = st
    log(f'FINAL evaluation of {list(models)}')
    res = evaluate(models, SEEDS['final'], FINAL_SET, str(ROOT / 'results' / 'final.jsonl'), 4 if TEST else 10)
    scores = {nm: score(s['all']) for nm, s in res.items() if s}
    F = {'at': time.strftime('%Y-%m-%d %H:%M:%S'), 'res': res, 'scores': scores, 'models': models}
    (ROOT / 'results' / 'final.json').write_text(json.dumps(F, indent=1, default=float))
    S['final'] = {'at': F['at'], 'scores': scores, 'models': models}
    save(S)
    write_report(S, F)
    log('FINAL done: ' + ', '.join(f'{nm} {f(sc, 1)}' for nm, sc in scores.items()))
    (ROOT / 'results' / 'final.done').write_text(F['at'] + '\n')
    if TEST or os.environ.get('SPEED_SKIP_PREP'):                          # a dry run never exports bundles into the shared walkers folder
        log('prep skipped (test / SPEED_SKIP_PREP)')
        (ROOT / 'results' / 'all.done').write_text(time.strftime('%Y-%m-%d %H:%M:%S') + '\n')
        return
    try:
        p = subprocess.run([PY, str(HERE / 'prep_speed.py')] + (['--test'] if TEST else []), cwd=str(HERE), capture_output=True, text=True,
                           env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1', SPEED_ROOT=str(ROOT), SPEED_REPORT='REPORT_GAIT25.md',
                                    **({} if TEST else {'SPEED_ZIP': f"BlueBot_speedsters_gait25_{time.strftime('%Y%m%d')}.zip"})), timeout=5400)
        (ROOT / 'logs' / 'prep.log').write_text(p.stdout + '\n' + p.stderr)
        log(f'prep_speed.py exit {p.returncode}')
    except Exception as ex:                                              # noqa: BLE001
        log(f'prep_speed.py failed: {ex}')
    (ROOT / 'results' / 'all.done').write_text(time.strftime('%Y-%m-%d %H:%M:%S') + '\n')


def main():
    if SF.exists():
        S = json.loads(SF.read_text())
        log('resuming controller state')
    else:
        t0 = time.time()
        S = {'t0': t0, 't0_str': time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(t0)), 'deadline': t0 + HOURS * 3600.0,
             'window_h': WINDOW_H, 'n_windows': int(round(HOURS / WINDOW_H)), 'pid': os.getpid(),
             'arms': {a: {'gen': 0, 'status': 'new', 'events': []} for a in ARMS_R}, 'next_tgt': t0 + TGT_MIN * 60.0}
        for arm in ARMS_R:
            if not V.cfg_file(arm).exists():
                V.write_cfg(arm, V.read_cfg(arm), 'initial (speed.DEFAULT_CFG 12-16 gait25: V107 live cfg without imitation / cap / ramps; '
                                                  'speed push W_V 1.5, K_T 2; back-lean K_B 3 / P_LO 6; lunge K_LF 6; backward pushes; '
                                                  + ('stride W_S 20 / K_S 8, S_T 0.090 -> 0.14 m)' if arm in STRIDE_ARMS else
                                                     'running steps W_F 6, bounce W_BO 3)'))
        save(S)
        log(f"SPEEDSTERS GAIT25 start: {HOURS} h, windows every {WINDOW_H:.2f} h, deadline {time.strftime('%Y-%m-%d %H:%M', time.localtime(S['deadline']))}")
        for arm in ARMS_R:
            start_arm(S, arm, V.ARMS[arm]['start'], 'initial: continue the chosen parent with the new gait terms')
    S['pid'] = os.getpid()
    save(S)
    while time.time() < S['deadline'] - 30:
        control(S)
        for arm, A in S['arms'].items():
            if A.get('status') == 'training' and A.get('pid') and not ps_cmd(A['pid']) and time.time() < S['deadline'] - 300:
                n = sum(1 for e in A.get('events', []) if e['event'] == 'start' and str(e.get('why', '')).startswith('crash'))
                st = latest_ckpt(arm)
                log(f'{arm}: trainer pid {A["pid"]} exited before the deadline (restart {n + 1}/{MAX_RESTARTS})')
                if n < MAX_RESTARTS:
                    start_arm(S, arm, st or V.ARMS[arm]['start'], f'crash restart from {name_of(st)}')
                else:
                    A['status'] = 'failed'
                    save(S)
        k_due = int((time.time() - S['t0']) // (WINDOW_H * 3600.0))
        done_k = max([int(j) for j in S.get('windows', {})] or [0])
        if k_due > done_k and k_due < S['n_windows']:
            do_window(S, done_k + 1)
        if time.time() >= S['next_tgt']:
            ramp(S)
            S['next_tgt'] = time.time() + TGT_MIN * 60.0
            save(S)
        time.sleep(5 if TEST else 30)
    log('deadline reached')
    final(S)
    log('controller finished')


if __name__ == '__main__':
    main()
