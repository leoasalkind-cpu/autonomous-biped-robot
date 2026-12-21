#!/usr/bin/env python3
"""SPEEDSTERS NIGHT 2 controller (SIMULATION ONLY; never touches the Pi), 12-14 20:40. User after the rug tests: "train v100, v101 w1 and
v81 w2"; V81 w2 lineage: "no backwards leaning or backwards swinging, 10 % speed increase"; V101 w1: "analyze the angle I was holding it to
train it to stay there"; V100: "train it to be more able to avoid falls". Copy of orchestrate_v81.py with:
  * arms V82a / V82b (precise, continue V81 w2 g1_58000k; IMU pitch target ramped 10 -> 12.5 / 14.5, backward side x2, speed +10 %,
    Pi target-step stop), V102 (runner, continues V101 w1 g0_48800k; holds IMU pitch 8.7) and V103 (runner, continues V100 final g6_40972k;
    IMU pitch ramped 9.0 -> 7.0); sim targets = the physical perfect angle (11.5 deg on the robot) minus each family's measured
    real-minus-sim gap (speedsters/results/phys_angle_20261214.json, frames_phys_1214.json)
  * every 20 min: pitch targets step 0.5 deg toward T_goal; every 30 min: V102 / V103 speed floors ratchet up to their training medians
  * 3 windows of HOURS / 3 h (default 10 h) on NEW seeds 83100000+, refs V60.2, V81 w2, V101 w1, V100 final (evaluated once); collapse net
    vs each arm's parent from window 1; FINAL on NEW seeds 83500000+ -> REPORT_NIGHT2.md -> prep_speed.py (a Pi bundle for every checkpoint)
Scores: V82a / V82b = the V80 score with the share within +-1 deg of the arm's own target. V102 / V103 = 100 good - 60 falls + 2 x steady
cm/s - drift cm per m (as V101).
    orchestrate_night2.py --hours 10 [--test]"""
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
ROOT = Path(os.environ['SPEED_TEST_ROOT']) if TEST else HERE / 'night2_20261214'
RUNS = ROOT / 'runs'
os.environ['SPEED_RUNS'] = str(RUNS)
sys.path.insert(0, str(HERE))
import speed as V  # noqa: E402
sys.path.insert(0, str(EXP / 'pitch_v66_20261213'))
import eval_v66 as EV6  # noqa: E402

HOURS = float(sys.argv[sys.argv.index('--hours') + 1]) if '--hours' in sys.argv else 10.0
WINDOW_H, N_ENVS, EVAL_WORKERS, CKPT_EVERY = HOURS / 3.0, 6, 3, 400_000
T_MIN = 20.0
TGT_MIN = 30.0
ARMS_R = ('v82a', 'v82b', 'v102', 'v103')
RUNNERS = ('v102', 'v103')
REFS = {'V81 w2 g1_58000k (ref)': str(V.V81_W2), 'V101 w1 g0_48800k (ref)': str(V.V101_W1), 'V100 final g6_40972k (ref)': str(V.V100_FINAL)}
REF_OF = {'v82a': 'V81 w2 g1_58000k (ref)', 'v82b': 'V81 w2 g1_58000k (ref)', 'v102': 'V101 w1 g0_48800k (ref)', 'v103': 'V100 final g6_40972k (ref)'}
HARNESS_T = {'V82A': 12.5, 'V82B': 14.5}                          # harness share-within-1-deg target per precise arm (refs: 10)
RUNNER_PREFIX = ('V100', 'V101', 'V102', 'V103')


def target_of(nm):
    return HARNESS_T.get(nm.split()[0], 10.0)
COLLAPSE, MAX_RESTARTS = 0.5, 6
WIN_SET = [('rug', 30.0, 16, 'nominal', None), ('parquet', 30.0, 8, 'nominal', None), ('fric8', 30.0, 8, 'nominal', None)]
FINAL_SET = [('rug', 30.0, 24, 'nominal', None), ('parquet', 30.0, 12, 'nominal', None), ('fric8', 30.0, 12, 'nominal', None),
             ('high', 30.0, 12, 'nominal', None), ('rug', 60.0, 8, 'nominal', None)]
SEEDS = {'window': 83100000, 'final': 83500000}                    # new: never used before
PARENT_NM = 'V60.2 (parent)'
if TEST:
    WINDOW_H, N_ENVS, EVAL_WORKERS, CKPT_EVERY, TGT_MIN, T_MIN = HOURS / 2.0, 2, 2, 8192, 1.0, 1.0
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
        T += [EV6.task(nm, rel, sf, seeds + 100 * j + i, target_of(nm), ws, robot, push) for i in range(n)]
    return T


def summ(R):
    s = EV6.summarize(R)
    if not s:
        return None
    by = {}
    for k in sorted({EV6.key(r) for r in R}):
        by[k] = EV6.summarize([r for r in R if EV6.key(r) == k])
    return {'all': s, 'by': by}


def evaluate(models, seeds, sets, out_jsonl, workers):
    """models: {name: stem or zip path}; returns {name: summary}"""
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


def score80(s, base):
    """V80 / V82: walking without falls, time within +-1 deg of the arm's target, clearance vs V60.2 (same seeds), speed vs V60.2"""
    if not s or not base:
        return None
    ok, deficit = EV6.clearance_gate(s, base)
    return (100 * s['good'] - 60 * s['fall_share'] + 150 * float(s.get('p_in1') or 0.0) - 30 * deficit
            + 60 * (s['speed_cm_s'] / max(base['speed_cm_s'], 0.1) - 1.0))


def score100(s, base):
    """V101 (and the V100 ref): reliability first, speed kept, straighter: 100 good - 60 falls + 2 x steady cm/s - drift cm per m"""
    if not s:
        return None
    return 100 * s['good'] - 60 * s['fall_share'] + 2 * float(s.get('v_ss_cm_s') or 0.0) - float(s.get('drift_cm_per_m') or 0.0)


def f(x, nd=2):
    return '-' if x is None else (f'{x:.{nd}f}' if isinstance(x, (int, float)) else str(x))


def row(nm, s, base, sc=None):
    a = s['all']
    gate = EV6.clearance_gate(a, base['all'])[1] if base else None
    F = a['feet']
    return (f"| {nm} | {f(sc, 1)} | {f(a['good'])} | {f(a['fall_share'])} | {f(a['speed_cm_s'])} | {f(a['v_ss_cm_s'])} | "
            f"{f((s['by'].get('rug|30s') or {}).get('speed_cm_s'))} | {f(a['p_mean'])} | {f(a['p_std'])} | {f(a['p_between_sd'])} | {f(a['p_in1'])} | "
            f"{f(a['p_min'], 1)} / {f(a['p_max'], 1)} | {f(F[0]['lift_mean'])} / {f(F[1]['lift_mean'])} | {f(F[0]['apex_mean'])} / {f(F[1]['apex_mean'])} | "
            f"{f(gate)} | {f(a['step_mm'], 1)} | {f(a['steps_per_s'])} | {f(a['flight_share'], 3)} | {a['stops']} |")


HDR = ("| model | score | good | falls | cm/s | steady cm/s | rug cm/s | pitch mean | pitch sd (in walk) | sd between walks | share 9-11 | "
       "min / max | lift L / R mm | apex L / R mm | clearance deficit vs V60.2 mm | step mm | steps/s | flight share | stops |\n"
       "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")


def write_report(S, final=None):
    L = ['# SPEEDSTERS NIGHT 2: V82a / V82b (from V81 w2: no backward lean, +10 % speed), V102 (from V101 w1: perfect angle), V103 (from V100 final: avoid falls), simulation only', '',
         f"Parent {V.START_LABEL} (sha256 {V.START_SHA[:12]}). Started {S['t0_str']}, training deadline "
         f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(S['deadline']))}. {N_ENVS} envs per lineage. Evaluation = the independent Pi harness "
         "(eval_v66: Pi servo bus A, Pi protections and floor tilt rule, command 0.025 m/s ramped like the Pi). Pitch = robot-equivalent "
         "(harness + 3.2 + 2.24; V60.2 reads its physical ~10 deg on the rug). Share 9-11 = steady-state ticks (after 3 s) inside 9-11 deg.", '',
         'V82 score = 100 good - 60 falls + 150 share(within 1 deg of the arm target: V82a 12.5, V82b 14.5, refs 10) - 30 clearance deficit '
         '(mm vs V60.2 on the same seeds) + 60 (speed / V60.2 speed - 1). Runner score = 100 good - 60 falls + 2 x steady cm/s - drift cm per m. '
         'Pitch targets in training are in the IMU frame (robot-equivalent + random mount bias); the harness reports true pitch (~0.35 deg lower). '
         'Window seeds 83100000+, final seeds 83500000+ (new).', '']
    for k, W in sorted(S.get('windows', {}).items(), key=lambda kv: int(kv[0])):
        L += [f"## Window {k} ({W['at']}): pitch targets {W.get('stage_used')}, runner speed floors {W.get('v100_vtgt')} m/s", '',
              HDR]
        base = (W['res'].get(PARENT_NM) or {})
        for nm, s in W['res'].items():
            if s:
                L.append(row(nm, s, base, W['scores'].get(nm)))
        if W.get('notes'):
            L += [''] + [f'- {n}' for n in W['notes']]
        L.append('')
    if final:
        L += ['## FINAL held-out evaluation (seeds 83500000+; rug x 24, parquet x 12, friction 8 x 12, high friction x 12 at 30 s, rug x 8 at 60 s)', '', HDR]
        base = final['res'].get(PARENT_NM) or {}
        for nm, s in final['res'].items():
            if s:
                L.append(row(nm, s, base, final['scores'].get(nm)))
        L += ['', '### Per surface (cm/s, good, share 9-11, lift L / R)', '', '| model | ' + ' | '.join(sorted({k for s in final['res'].values() if s for k in s['by']})) + ' |',
              '|---|' + '---|' * len({k for s in final['res'].values() if s for k in s['by']})]
        keys = sorted({k for s in final['res'].values() if s for k in s['by']})
        for nm, s in final['res'].items():
            if not s:
                continue
            cells = []
            for k in keys:
                b = s['by'].get(k)
                cells.append('-' if not b else f"{f(b['speed_cm_s'], 1)} / {f(b['good'])} / {f(b['p_in1'])} / {f(b['feet'][0]['lift_mean'], 1)}-{f(b['feet'][1]['lift_mean'], 1)}")
            L.append(f'| {nm} | ' + ' | '.join(cells) + ' |')
        L.append('')
    L += ['## Events', '']
    for arm, A in S['arms'].items():
        for e in A.get('events', []):
            L.append(f"- {arm} {e['at']}: {e['event']} {e.get('why', '')} {('gen ' + str(e['gen']) + ' from ' + str(e['from'])) if e['event'] == 'start' else ''}")
    for c in S.get('cfg_changes', []):
        L.append(f"- {c['at']} {c['arm']} reward cfg: {c['why']}")
    (ROOT / 'REPORT_NIGHT2.md').write_text('\n'.join(L) + '\n')


def do_window(S, k):
    stage_used = {a: V.read_cfg(a).get('T' if a not in RUNNERS else 'T_R') for a in ARMS_R}   # pitch targets in use
    models = {}
    stems = {}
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
    base = (res.get(PARENT_NM) or {}).get('all')
    scores, notes = {}, []
    for nm, s in res.items():
        if not s:
            continue
        a = s['all']
        scores[nm] = score100(a, base) if nm.startswith(RUNNER_PREFIX) else score80(a, base)
    W = {'at': time.strftime('%Y-%m-%d %H:%M:%S'), 'k': k, 'stage_used': stage_used, 'res': res, 'scores': scores,
         'stems': {arm: v[1] for arm, v in stems.items()}, 'v100_vtgt': {a: V.read_cfg(a).get('v_tgt') for a in RUNNERS}}
    # safety net: collapse vs the previous window (or V60.2 for window 1)
    for arm, (nm, st) in stems.items():
        cur = (res.get(nm) or {}).get('all')
        prev_k = max([int(j) for j in S.get('windows', {}) if arm in S['windows'][j].get('stems', {})] or [0])
        if prev_k:
            P = S['windows'][str(prev_k)]
            pnm = [n for n in P['res'] if n.startswith(arm.upper() + ' ')]
            prev = (P['res'].get(pnm[0]) or {}).get('all') if pnm else None
            prev_stem = P['stems'][arm]
        else:
            prev, prev_stem = (res.get(REF_OF[arm]) or {}).get('all'), REFS[REF_OF[arm]]   # round 2: window 1 vs the parent final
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


def update_v100_target(S):
    """V102 / V103 speed FLOOR per surface class: v_tgt = max(v_tgt, the median steady training speed on that class over the last ~150k steps)"""
    for arm in RUNNERS:
        H = history(arm, 3)
        c = V.read_cfg(arm)
        old = dict(c['v_tgt'])
        new = dict(old)
        for cls_ in ('rug', 'hard'):
            vs = [h.get('v_ss_' + cls_) for h in H if h.get('v_ss_' + cls_) is not None and h.get('v_ss_' + cls_) == h.get('v_ss_' + cls_)]
            if vs:
                new[cls_] = round(max(float(old[cls_]), float(np.median(vs))), 4)
        if new == old:
            continue
        c['v_tgt'] = new
        why = f'speed floor v_tgt {old} -> {new} (raised to the training median speed per class)'
        V.write_cfg(arm, c, why)
        S.setdefault('cfg_changes', []).append({'at': time.strftime('%Y-%m-%d %H:%M:%S'), 'arm': arm, 'why': why})
        log(f'{arm}: {why}')
    save(S)


def update_pitch_targets(S):
    """every T_MIN: each arm's pitch target (precise T, runner T_R) steps T_step toward T_goal (the physical perfect angle in sim terms)"""
    for arm in ARMS_R:
        c = V.read_cfg(arm)
        key = 'T_R' if arm in RUNNERS else 'T'
        if 'T_goal' not in c or float(c[key]) == float(c['T_goal']):
            continue
        old, goal, step = float(c[key]), float(c['T_goal']), abs(float(c.get('T_step', 0.5)))
        new = round(min(goal, old + step) if goal > old else max(goal, old - step), 3)
        c[key] = new
        why = f'pitch target {key} {old} -> {new} (goal {goal}, IMU frame)'
        V.write_cfg(arm, c, why)
        S.setdefault('cfg_changes', []).append({'at': time.strftime('%Y-%m-%d %H:%M:%S'), 'arm': arm, 'why': why})
        log(f'{arm}: {why}')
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
    base = (res.get(PARENT_NM) or {}).get('all')
    scores = {nm: (score100(s['all'], base) if nm.startswith(RUNNER_PREFIX) else score80(s['all'], base)) for nm, s in res.items() if s}
    F = {'at': time.strftime('%Y-%m-%d %H:%M:%S'), 'res': res, 'scores': scores, 'models': models}
    (ROOT / 'results' / 'final.json').write_text(json.dumps(F, indent=1, default=float))
    S['final'] = {'at': F['at'], 'scores': scores, 'models': models}
    save(S)
    write_report(S, F)
    log('FINAL done: ' + ', '.join(f'{nm} {f(sc, 1)}' for nm, sc in scores.items()))
    (ROOT / 'results' / 'final.done').write_text(F['at'] + '\n')
    if os.environ.get('SPEED_SKIP_PREP'):
        log('prep skipped (SPEED_SKIP_PREP)')
        (ROOT / 'results' / 'all.done').write_text(time.strftime('%Y-%m-%d %H:%M:%S') + '\n')
        return
    try:
        p = subprocess.run([PY, str(HERE / 'prep_speed.py')] + (['--test'] if TEST else []), cwd=str(HERE), capture_output=True, text=True,
                           env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1', SPEED_ROOT=str(ROOT), SPEED_REPORT='REPORT_NIGHT2.md',
                                    **({} if TEST else {'SPEED_ZIP': f"BlueBot_speedsters_night2_{time.strftime('%Y%m%d')}.zip"})), timeout=3600)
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
             'arms': {a: {'gen': 0, 'status': 'new', 'events': []} for a in ARMS_R}, 'next_tgt': t0 + TGT_MIN * 60.0, 'next_T': t0 + T_MIN * 60.0}
        for arm in ARMS_R:
            if not V.cfg_file(arm).exists():
                V.write_cfg(arm, V.read_cfg(arm), 'initial (speed.DEFAULT_CFG night 2: v82a / v82b = V81 cfg + JUMP_STOP, K_J 30, v0 1.10 x V81 w2 '
                                                  'training speed, LO_X 2, T 10 -> T_goal; v102 / v103 = V101 cfg (5 s launch, K_B) + pitch band K_P 0.6, HW_P 2)')
        save(S)
        log(f"SPEEDSTERS NIGHT 2 start: {HOURS} h, windows every {WINDOW_H:.2f} h, deadline {time.strftime('%Y-%m-%d %H:%M', time.localtime(S['deadline']))}")
        for arm in ARMS_R:
            start_arm(S, arm, V.ARMS[arm]['start'], 'initial: continue the chosen parent')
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
                    start_arm(S, arm, st or 'start', f'crash restart from {name_of(st)}')
                else:
                    A['status'] = 'failed'
                    save(S)
        k_due = int((time.time() - S['t0']) // (WINDOW_H * 3600.0))
        done_k = max([int(j) for j in S.get('windows', {})] or [0])
        if k_due > done_k and k_due < S['n_windows']:
            do_window(S, done_k + 1)
        if time.time() >= S.get('next_T', 0):
            update_pitch_targets(S)
            S['next_T'] = time.time() + T_MIN * 60.0
            save(S)
        if time.time() >= S['next_tgt']:
            update_v100_target(S)
            S['next_tgt'] = time.time() + TGT_MIN * 60.0
            save(S)
        time.sleep(5 if TEST else 30)
    log('deadline reached')
    final(S)
    log('controller finished')


if __name__ == '__main__':
    main()
