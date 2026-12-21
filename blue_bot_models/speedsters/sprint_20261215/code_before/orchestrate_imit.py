#!/usr/bin/env python3
"""SPEEDSTERS REAL -> SIM IMITATION controller (SIMULATION ONLY; never touches the Pi), 12-15 ~14:00. User 12-15 ~13:55: "what about taking
the exact signals from the good walk I had of V101 w1 and make the simulator learn to copy that motion exactly (the motion I supported with the
wire to hold 11 degrees) ... keep one of 83 A/B and one of 104/105 ... change the other two to implement this new strategy". The exact-angle
run keeps V83b and V104; V83a and V105 are held there (their checkpoints are still evaluated and bundled). Copy of orchestrate_angle.py with:
  * arms V106 (runner, continues V101 w1 g0_48800k = the policy that made the walk; simulated wire 2 N faded by 0.25 N every 30 min) and
    V107 (runner, continues V102 final g0_66476k; no wire). Reward = the runner reward with the speed pay capped (0.12 m/s), speed floor
    0.06, + the imitation terms (speed.py IM_*: real measured joints, real commands, real IMU pitch per gait phase;
    imit_20261215/results/imit_ref_v101w1.json) + the PX exact-angle cost at T_R ramped 9.5 -> 11.7 (lead-gated, the real walk's mean)
  * no runner speed-floor ratchet; windows every 2.2 h (deadline 21:52, 15 min after the exact-angle run: the two FINAL evaluations and
    preparations do not overlap; prep waits for angle_20261215/results/all.done), seeds 84200000+ / 84600000+ (new)
Score = runner score + 150 x share within +-1 deg of 11.7 - 20 x |mean pitch - 11.7| - 20 x in-walk pitch sd.
    orchestrate_imit.py --hours H [--test]"""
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
ROOT = Path(os.environ['SPEED_TEST_ROOT']) if TEST else HERE / 'imit_20261215'
RUNS = ROOT / 'runs'
os.environ['SPEED_RUNS'] = str(RUNS)
sys.path.insert(0, str(HERE))
import speed as V  # noqa: E402
sys.path.insert(0, str(EXP / 'pitch_v66_20261213'))
import eval_v66 as EV6  # noqa: E402

HOURS = float(sys.argv[sys.argv.index('--hours') + 1]) if '--hours' in sys.argv else 8.0
WINDOW_H, N_ENVS, EVAL_WORKERS, CKPT_EVERY = 2.2, 6, 3, 400_000
T_MIN = 20.0
TGT_MIN = 30.0
ARMS_R = ('v106', 'v107')
RUNNERS = ('v106', 'v107')
RATCHET = ()                                                       # no speed-floor ratchet (the imitation sets the motion)
REFS = {'V101 w1 g0_48800k (ref)': str(V.V101_W1), 'V102 final g0_66476k (ref)': str(V.V102_FINAL)}
REF_OF = {'v106': 'V101 w1 g0_48800k (ref)', 'v107': 'V102 final g0_66476k (ref)'}
# harness target = the real walk's own IMU pitch (no gap correction: the sim is asked to reproduce the real signals)
HARNESS_T = {'V106': 11.7, 'V107': 11.7, 'V101': 11.7, 'V102': 11.7}
RUNNER_PREFIX = ('V100', 'V101', 'V102', 'V103', 'V104', 'V105', 'V106', 'V107')
ANGLE_DONE = HERE / 'angle_20261215' / 'results' / 'all.done'
T_LEAD_DEFAULT = 1.5


def target_of(nm):
    return HARNESS_T.get(nm.split()[0], 10.0)
COLLAPSE, MAX_RESTARTS = 0.5, 6
WIN_SET = [('rug', 30.0, 16, 'nominal', None), ('parquet', 30.0, 8, 'nominal', None), ('fric8', 30.0, 8, 'nominal', None)]
FINAL_SET = [('rug', 30.0, 24, 'nominal', None), ('parquet', 30.0, 12, 'nominal', None), ('fric8', 30.0, 12, 'nominal', None),
             ('high', 30.0, 12, 'nominal', None), ('rug', 60.0, 8, 'nominal', None)]
SEEDS = {'window': 84200000, 'final': 84600000}                    # new (exact-angle run 84100000 / 84500000, night 2 83100000 / 83500000)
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


def score_any(nm, a, base):
    """12-15: family score + exact-angle terms vs the lineage target (harness pitch, robot-equivalent; ~IMU frame within 0.3 deg)"""
    T = target_of(nm)
    s = (score100(a, base) + 150 * float(a.get('p_in1') or 0.0)) if nm.startswith(RUNNER_PREFIX) else score80(a, base)
    if s is None:
        return None
    return s - 20.0 * abs(float(a['p_mean']) - T) - 20.0 * float(a.get('p_std') or 0.0)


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
    L = ['# SPEEDSTERS REAL -> SIM IMITATION: V106 (from V101 w1, simulated wire faded) and V107 (from V102 final): copy the held V101 w1 rug walk (joints, commands, IMU pitch 11.7), simulation only', '',
         f"Parent {V.START_LABEL} (sha256 {V.START_SHA[:12]}). Started {S['t0_str']}, training deadline "
         f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(S['deadline']))}. {N_ENVS} envs per lineage. Evaluation = the independent Pi harness "
         "(eval_v66: Pi servo bus A, Pi protections and floor tilt rule, command 0.025 m/s ramped like the Pi). Pitch = robot-equivalent "
         "(harness + 3.2 + 2.24; V60.2 reads its physical ~10 deg on the rug). Share 9-11 = steady-state ticks (after 3 s) inside 9-11 deg.", '',
         'Precise score = 100 good - 60 falls + 150 share(within 1 deg of the target: V83 / V82 14.6) - 30 clearance deficit '
         '(mm vs V60.2 on the same seeds) + 60 (speed / V60.2 speed - 1). Runner score = 100 good - 60 falls + 2 x steady cm/s - drift cm per m '
         '+ 150 share(within 1 deg of the target: V104 / V102 8.0, V105 / V103 6.8). Both - 20 x |mean pitch - target| - 20 x in-walk pitch sd. '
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
    (ROOT / 'REPORT_IMIT.md').write_text('\n'.join(L) + '\n')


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
        scores[nm] = score_any(nm, a, base)
    W = {'at': time.strftime('%Y-%m-%d %H:%M:%S'), 'k': k, 'stage_used': stage_used, 'res': res, 'scores': scores,
         'stems': {arm: v[1] for arm, v in stems.items()}, 'v100_vtgt': {a: V.read_cfg(a).get('v_tgt') for a in RUNNERS},
         'train_lean_imu': {a: train_lean(a) for a in ARMS_R},
         'train_imit': {a: (history(a, 1) or [{}])[-1].get('im_q_rms') for a in ARMS_R},
         'assist_n': {a: V.read_cfg(a).get('ASSIST_N') for a in ARMS_R}}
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
    for arm in RATCHET:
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


def train_lean(arm, n=3):
    """median IMU pitch of the arm's last n training log rows (~150k steps) or None"""
    v = [h.get('pitch_mean_imu') for h in history(arm, n) if h.get('pitch_mean_imu') is not None]
    return float(np.median(v)) if v else None


def update_assist(S):
    """every TGT_MIN (30 min): the simulated wire ASSIST_N steps down by ASSIST_STEP until 0 (V106)"""
    for arm in ARMS_R:
        c = V.read_cfg(arm)
        if float(c.get('ASSIST_N', 0.0)) <= 0.0:
            continue
        old = float(c['ASSIST_N'])
        new = round(max(0.0, old - float(c.get('ASSIST_STEP', 0.25))), 3)
        c['ASSIST_N'] = new
        why = f'simulated wire ASSIST_N {old} -> {new} N'
        V.write_cfg(arm, c, why)
        S.setdefault('cfg_changes', []).append({'at': time.strftime('%Y-%m-%d %H:%M:%S'), 'arm': arm, 'why': why})
        log(f'{arm}: {why}')
    save(S)


def update_pitch_targets(S):
    """every T_MIN: a precise arm's target T steps T_step toward T_goal, but only while (new T - its trained IMU lean) <= T_LEAD, so the
    extreme cost works near its steep part instead of far beyond the trained lean. Runner targets (T_R) are fixed (no T_goal)."""
    for arm in ARMS_R:
        c = V.read_cfg(arm)
        key = 'T_R' if arm in RUNNERS else 'T'
        if 'T_goal' not in c or float(c[key]) == float(c['T_goal']):
            continue
        old, goal, step = float(c[key]), float(c['T_goal']), abs(float(c.get('T_step', 0.5)))
        new = round(min(goal, old + step) if goal > old else max(goal, old - step), 3)
        lean = train_lean(arm)
        lead = float(c.get('T_LEAD', T_LEAD_DEFAULT))
        if lean is None or abs(new - lean) > lead:
            log(f'{arm}: pitch target {key} held at {old} (trained IMU lean {lean}, next step {new} would lead by more than {lead})')
            continue
        c[key] = new
        why = f'pitch target {key} {old} -> {new} (goal {goal}, IMU frame; trained lean {lean:.2f})'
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
    scores = {nm: score_any(nm, s['all'], base) for nm, s in res.items() if s}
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
    t_w = time.time()
    while not TEST and not ANGLE_DONE.exists() and time.time() - t_w < 5400:   # never two preparations at once (shared export dirs)
        time.sleep(30)
    log(f'prep: exact-angle all.done {"present" if ANGLE_DONE.exists() else "MISSING after 90 min - preparing anyway"}')
    try:
        p = subprocess.run([PY, str(HERE / 'prep_speed.py')] + (['--test'] if TEST else []), cwd=str(HERE), capture_output=True, text=True,
                           env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1', SPEED_ROOT=str(ROOT), SPEED_REPORT='REPORT_IMIT.md',
                                    **({} if TEST else {'SPEED_ZIP': f"BlueBot_speedsters_imit_{time.strftime('%Y%m%d')}.zip"})), timeout=3600)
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
                V.write_cfg(arm, V.read_cfg(arm), 'initial (speed.DEFAULT_CFG 12-15 imitation: runner cfg + IM_* imitation of the held V101 w1 '
                                                  'rug walk, PX T_R 9.5 -> 11.7 lead-gated, speed pay cap 0.12, floor 0.06; v106 wire 2 N fading)')
        save(S)
        log(f"SPEEDSTERS IMITATION start: {HOURS} h, windows every {WINDOW_H:.2f} h, deadline {time.strftime('%Y-%m-%d %H:%M', time.localtime(S['deadline']))}")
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
            update_assist(S)
            S['next_tgt'] = time.time() + TGT_MIN * 60.0
            save(S)
        time.sleep(5 if TEST else 30)
    log('deadline reached')
    final(S)
    log('controller finished')


if __name__ == '__main__':
    main()
