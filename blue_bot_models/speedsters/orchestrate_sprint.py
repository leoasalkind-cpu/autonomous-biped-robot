#!/usr/bin/env python3
"""SPEEDSTERS SPRINT controller (SIMULATION ONLY; never touches the Pi), 12-15 15:50. User 12-15 15:38: "in 2 hours eval todays models and
then pick the best and fastest to train alone for 2 hours to reach 25 cm/s in real life".
  1. at --stop-at (17:38) every arm still training in angle_20261215 (V83b, V104) and imit_20261215 (V106, V107) is stopped through that
     run's own control.json (its controller SIGTERMs the verified trainer, which saves a checkpoint); then the two controllers (verified PIDs,
     no evaluation child running) are ended before their later windows / deadlines, so nothing else competes for the CPU.
  2. each run's own FINAL (its final(): the seeds, walks and score planned for 21:37 / 21:52; prep deferred): every window checkpoint and the
     latest checkpoint of V83a / V83b / V104 / V105 and V106 / V107, refs = their parents, V60.2 = score base.
  3. pick: among today's runner checkpoints (V104-V107; the precise V83s are built for ~10 cm/s), v* = the fastest steady speed; eligible =
     steady speed >= 0.92 v* and good >= 0.5; pick = the best COMMON score among the eligible (walk core 100 good - 60 falls
     + 2 x steady cm/s - drift, minus that of V102 final, which both FINALs evaluate; the run scores use other seeds and angle targets).
  4. V108 = the pick trained alone for TRAIN_H (2 h, 10 envs) for speed (speed.py SPRINT block; cfg = the pick's live cfg with W_V 1.5, K_T 2,
     v_tgt every 20 min = min(goal, max(v_tgt, 1.06 x median training speed)) per surface class, goal rug 0.33 / hard 0.36 m/s = 25 cm/s on
     the robot / 0.75; imitation terms, speed cap, wire and pitch-target ramps removed; angle cost (PX at the pick's T_R), Pi target-step
     stop, margins and every protective stop kept). Meanwhile prep_speed.py bundles every checkpoint of the two runs (niced, one at a time).
  5. FINAL of V108 (checkpoints at 40 / 80 min and the last) vs the pick on new seeds 84900000+ -> REPORT_SPRINT.md -> prep_speed.py ->
     Desktop zip BlueBot_speedsters_sprint_<date>.zip.
    orchestrate_sprint.py --stop-at HH:MM [--train-h 2] [--dry]   (--dry: SPRINT_TEST_ROOT, night-2 finals as input, nothing stopped)"""
import importlib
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
DRY = '--dry' in sys.argv
ROOT = Path(os.environ['SPRINT_TEST_ROOT']) if DRY else HERE / 'sprint_20261215'
RUNS = ROOT / 'runs'
PICK_F = ROOT / 'pick.json'
os.environ['SPEED_RUNS'] = str(RUNS)
os.environ['SPEED_SPRINT_PICK'] = str(PICK_F)
sys.path.insert(0, str(HERE))
import speed as V  # noqa: E402
sys.path.insert(0, str(EXP / 'pitch_v66_20261213'))
import eval_v66 as EV6  # noqa: E402


def _arg(k, d):
    return sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d


def _hm(s):
    t = time.localtime()
    h, m = (int(x) for x in s.split(':'))
    return time.mktime((t.tm_year, t.tm_mon, t.tm_mday, h, m, 0, 0, 0, -1))


STOP_AT = _hm(_arg('--stop-at', time.strftime('%H:%M')))
TRAIN_H = float(_arg('--train-h', '2.0'))
ARM = 'v108'
N_ENVS, CKPT_EVERY, RAMP_MIN, SNAP_MIN, EVAL_WORKERS = (10, 400_000, 20.0, (40.0, 80.0), 10) if not DRY else (2, 8192, 1.0, (1.0, 2.0), 4)
GOAL = {'rug': 0.33, 'hard': 0.36}            # m/s sim = 25 cm/s on the robot / 0.75 (V60.2: ~5 cm/s real vs 6.6 sim rug steady, the only real speed)
LEAD = 1.06
REAL_PER_SIM = 0.75
FAST_FRAC, GOOD_MIN = 0.92, 0.5
BASE_REF = 'V102 final g0_66476k'             # evaluated by both FINALs (angle: ref of V104; imit: ref of V107)
DROP = ('V_CAP', 'IM_REF', 'W_IQ', 'W_IC', 'W_IP', 'IM_SQ', 'IM_SC', 'IM_SP', 'ASSIST_N', 'ASSIST_H', 'ASSIST_STEP', 'T_goal', 'T_step', 'T_LEAD')
SEED_FINAL = 84900000                         # new (angle 84100000 / 84500000, imit 84200000 / 84600000)
FINAL_SET = [('rug', 30.0, 24, 'nominal', None), ('parquet', 30.0, 12, 'nominal', None), ('fric8', 30.0, 12, 'nominal', None),
             ('high', 30.0, 12, 'nominal', None), ('rug', 60.0, 8, 'nominal', None)]
if DRY:
    FINAL_SET = [(a, b, 1, d, e) for a, b, _, d, e in FINAL_SET]
STAMP = time.strftime('%Y%m%d')
SRC = ({'angle': {'root': HERE / 'angle_20261215', 'script': 'orchestrate_angle.py', 'pid': 15633, 'report': 'REPORT_ANGLE.md',
                  'zip': f'BlueBot_speedsters_angle_{STAMP}.zip'},
        'imit': {'root': HERE / 'imit_20261215', 'script': 'orchestrate_imit.py', 'pid': 16674, 'report': 'REPORT_IMIT.md',
                 'zip': f'BlueBot_speedsters_imit_{STAMP}.zip'}}
       if not DRY else {'night2': {'root': HERE / 'night2_20261214', 'script': None, 'pid': None, 'report': None, 'zip': None}})
WHY_STOP = ("user 12-15 15:38: 'in 2 hours eval todays models and then pick the best and fastest to train alone for 2 hours to reach 25 cm/s "
            "in real life' -> stopped at 17:38 for this run's FINAL; the pick continues alone as V108 (speedsters/sprint_20261215)")
SF = ROOT / 'sprint_state.json'
LOG = ROOT / 'orchestrator.log'
for d in ('logs', 'results', 'runs'):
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


def children(pid):
    """live (non-zombie) child processes of pid, e.g. a window evaluation pool"""
    out = subprocess.run(['ps', '-A', '-o', 'pid=,ppid=,stat='], capture_output=True, text=True).stdout.splitlines()
    C = []
    for ln in out:
        f = ln.split()
        if len(f) >= 3 and f[1] == str(int(pid)) and not f[2].startswith('Z'):
            C.append(int(f[0]))
    return C


def trainer_ok(pid, arm):
    c = ps_cmd(pid)
    return bool(c) and 'train_speed.py' in c and f'--arm {arm} ' in c + ' '


def jload(p, d=None):
    try:
        return json.loads(Path(p).read_text())
    except Exception:                                                    # noqa: BLE001
        return d


# ---------------------------------------------------------------- 1. stop today's runs
def stop_runs(S):
    want = {}
    for k, R in SRC.items():
        st = jload(R['root'] / 'orchestrator_state.json', {})
        arms = [a for a, A in (st.get('arms') or {}).items() if A.get('status') == 'training']
        want[k] = arms
        f = R['root'] / 'control.json'
        C = jload(f, {'cmds': []}) or {'cmds': []}
        ids = {c.get('id') for c in C.get('cmds', [])}
        new = [{'id': f'sprint_stop_{a}_1215', 'arm': a, 'action': 'stop', 'why': WHY_STOP} for a in arms if f'sprint_stop_{a}_1215' not in ids]
        if new:
            C['cmds'] = C.get('cmds', []) + new
            tmp = f.with_suffix('.tmp')
            tmp.write_text(json.dumps(C, indent=1))
            tmp.replace(f)
        log(f'{k}: stop requested through control.json for {arms}')
    S['stop_req'] = want
    save(S)
    t0 = time.time()
    while time.time() - t0 < 2700:                                     # a window evaluation may still be running (control waits for it)
        pend = []
        for k, R in SRC.items():
            st = jload(R['root'] / 'orchestrator_state.json', {})
            done = set(st.get('ctrl_done', []))
            for a in want[k]:
                pid = (st.get('arms', {}).get(a) or {}).get('pid')
                if f'sprint_stop_{a}_1215' not in done or (pid and trainer_ok(pid, a)):
                    pend.append((k, a))
        if not pend or all(not ps_cmd(SRC[k]['pid']) for k, _ in pend):
            break
        time.sleep(15)
    for k, R in SRC.items():                                           # fallback: a trainer its controller did not stop
        st = jload(R['root'] / 'orchestrator_state.json', {})
        for a in want[k]:
            pid = (st.get('arms', {}).get(a) or {}).get('pid')
            if pid and trainer_ok(pid, a):
                log(f'{k}/{a}: trainer pid {pid} still running -> SIGTERM (it saves a checkpoint)')
                os.kill(int(pid), signal.SIGTERM)
                t1 = time.time()
                while time.time() - t1 < 180 and ps_cmd(pid):
                    time.sleep(3)
                if ps_cmd(pid) and trainer_ok(pid, a):
                    os.kill(int(pid), signal.SIGKILL)
    for k, R in SRC.items():                                           # end the controller (no evaluation child running)
        pid = R['pid']
        t1 = time.time()
        while ps_cmd(pid) and R['script'] in (ps_cmd(pid) or '') and children(pid) and time.time() - t1 < 2400:
            time.sleep(15)
        c = ps_cmd(pid)
        if c and R['script'] in c:
            os.kill(int(pid), signal.SIGTERM)
            t1 = time.time()
            while time.time() - t1 < 30 and ps_cmd(pid):
                time.sleep(1)
            if ps_cmd(pid) and R['script'] in (ps_cmd(pid) or ''):
                os.kill(int(pid), signal.SIGKILL)
            log(f'{k}: controller pid {pid} ended (its arms are stopped; FINAL runs now instead of at its deadline)')
        else:
            log(f'{k}: controller pid {pid} was not running')
    S['stopped_at'] = time.strftime('%Y-%m-%d %H:%M:%S')
    save(S)


# ---------------------------------------------------------------- 2. each run's own FINAL
def run_finals(S):
    for k, R in SRC.items():
        if (R['root'] / 'results' / 'final.done').exists():
            log(f'{k}: final already done')
            continue
        mod = R['script'][:-3]
        code = (f"import sys, json; sys.argv = ['{R['script']}']; import {mod} as O; S = json.loads(O.SF.read_text()); O.final(S)")
        t0 = time.time()
        with open(ROOT / 'logs' / f'final_{k}.log', 'a') as fh:
            p = subprocess.run([PY, '-c', code], cwd=str(HERE), stdout=fh, stderr=subprocess.STDOUT, timeout=5400,
                               env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1', SPEED_SKIP_PREP='1'))
        log(f'{k}: FINAL exit {p.returncode} in {(time.time() - t0) / 60:.1f} min')
    S['finals_at'] = time.strftime('%Y-%m-%d %H:%M:%S')
    save(S)


# ---------------------------------------------------------------- 3. pick + 4. V108 cfg
def candidates():
    C = []
    for k, R in SRC.items():
        F = jload(R['root'] / 'results' / 'final.json')
        if not F:
            log(f'{k}: no final.json')
            continue
        for d, stem in F['models'].items():
            arm = d.split()[0].lower()
            s = (F['res'].get(d) or {}).get('all') if F['res'].get(d) else None
            row = {'run': k, 'display': d, 'arm': arm, 'stem': stem, 'kind': V.ARMS.get(arm, {}).get('kind'), 'today': not (d.startswith('V60.2') or '(ref)' in d)}
            if s:
                by = F['res'][d].get('by') or {}
                row.update(v=float(s.get('v_ss_cm_s') or 0.0), speed=float(s.get('speed_cm_s') or 0.0), good=float(s['good']),
                           falls=float(s['fall_share']), p_mean=float(s['p_mean']), p_std=float(s.get('p_std') or 0.0),
                           v_rug=float((by.get('rug|30s') or {}).get('v_ss_cm_s') or 0.0), score=F['scores'].get(d),
                           drift=float(s.get('drift_cm_per_m') or 0.0), steps_per_s=float(s.get('steps_per_s') or 0.0),
                           step_mm=float(s.get('step_mm') or 0.0))
            C.append(row)
    return C


def pick(S):
    C = candidates()
    R = [c for c in C if c['today'] and c['kind'] == 'runner' and 'v' in c]
    if not R:
        raise SystemExit('no runner checkpoint of today was evaluated')
    # 16:50: the two runs' scores are not comparable (different seeds, angle targets 8.0 / 6.8 vs 11.7), so "best" = a COMMON score:
    # walk core (100 good - 60 falls + 2 x steady cm/s - drift cm/m, no angle term) minus the core of V102 final g0_66476k, which both
    # FINALs evaluate as a ref (removes the seed difficulty of each run's walks)
    for c in C:
        if 'v' in c:
            c['core'] = 100 * c['good'] - 60 * c['falls'] + 2 * c['v'] - c['drift']
    base = {c['run']: c['core'] for c in C if c['display'].startswith(BASE_REF) and 'core' in c}
    for c in C:
        if 'core' in c:
            c['common'] = c['core'] - base.get(c['run'], 0.0)
    vmax = max(c['v'] for c in R)
    E = [c for c in R if c['v'] >= FAST_FRAC * vmax and c['good'] >= GOOD_MIN] or [c for c in R if c['v'] >= FAST_FRAC * vmax]
    P = max(E, key=lambda c: (c['common'], c['v']))
    src = SRC[P['run']]['root']
    live = jload(src / 'runs' / P['arm'] / 'reward_cfg.json')
    live.pop('_history', None)
    dropped = {k: live.pop(k) for k in DROP if k in live}
    H = (jload(src / 'runs' / P['arm'] / 'train_state.json', {}) or {}).get('history', [])[-3:]
    med = {}
    for cls_ in ('rug', 'hard'):
        vs = [h.get('v_ss_' + cls_) for h in H if h.get('v_ss_' + cls_) is not None and h.get('v_ss_' + cls_) == h.get('v_ss_' + cls_)]
        if vs:
            med[cls_] = float(np.median(vs))
    vt0 = live['v_tgt'] if isinstance(live['v_tgt'], dict) else {'rug': live['v_tgt'], 'hard': live['v_tgt']}
    live['v_tgt'] = {c_: round(min(GOAL[c_], max(float(vt0.get(c_, 0.0)), LEAD * med.get(c_, 0.0))), 4) for c_ in ('rug', 'hard')}
    old = {'W_V': live.get('W_V'), 'K_T': live.get('K_T'), 'v_tgt': vt0, 'JUMP_STOP': live.get('JUMP_STOP')}
    live.update(W_V=1.5, K_T=2.0, SPRINT_GOAL=GOAL, JUMP_STOP=True)          # the Pi target-step stop always on in training
    PK = {'at': time.strftime('%Y-%m-%d %H:%M:%S'), 'arm': P['arm'], 'display': P['display'], 'stem': P['stem'], 'run': P['run'],
          'target': float(live.get('T_R', 10.0)), 'cfg': live, 'dropped': dropped, 'changed_from': old, 'train_median_v': med,
          'rule': (f'fastest steady v* = {vmax:.2f} cm/s; eligible: v >= {FAST_FRAC} v* and good >= {GOOD_MIN}; pick = best common score '
                   f'(100 good - 60 falls + 2 x steady cm/s - drift, minus the same for {BASE_REF} in that run\'s FINAL; refs {base})'),
          'eligible': [c['display'] for c in E], 'candidates': C}
    PICK_F.write_text(json.dumps(PK, indent=1, default=float))
    importlib.reload(V)
    V.write_cfg(ARM, V.read_cfg(ARM), f"initial: {P['display']} live cfg; W_V {old['W_V']} -> 1.5, K_T {old['K_T']} -> 2.0, v_tgt {vt0} -> "
                                      f"{live['v_tgt']} (1.06 x training median {med}, goal {GOAL}); dropped {sorted(dropped)}")
    S['pick'] = {k: PK[k] for k in ('at', 'arm', 'display', 'stem', 'run', 'target', 'rule', 'eligible')}
    save(S)
    log(f"PICK {P['display']} ({P['run']}): steady {P['v']:.2f} cm/s, good {P['good']:.2f}, falls {P['falls']:.2f}, common {P['common']:.1f}, run score {P['score']}; "
        f"eligible {PK['eligible']}; v_tgt {live['v_tgt']}")


# ---------------------------------------------------------------- 5. training alone
def latest_ckpt():
    st = jload(RUNS / ARM / 'train_state.json')
    if not st:
        return None
    for seg in reversed(st['segments']):
        if seg.get('last_ckpt'):
            return str(RUNS / ARM / 'checkpoints' / seg['last_ckpt'])
    return None


def start_train(S, resume, why):
    gen = S.get('gen', -1) + 1
    S['gen'] = gen
    cmd = [PY, str(HERE / 'train_speed.py'), '--arm', ARM, '--n-envs', str(N_ENVS), '--deadline', str(S['train_deadline']), '--gen', str(gen),
           '--ckpt-every', str(CKPT_EVERY), '--resume-from', resume]
    if DRY:
        cmd += ['--log-every', '4096']
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', SPEED_RUNS=str(RUNS), SPEED_SPRINT_PICK=str(PICK_F))
    fh = open(ROOT / 'logs' / f'{ARM}_g{gen}.log', 'a')
    p = subprocess.Popen(cmd, cwd=str(HERE), stdout=fh, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    CHILD[p.pid] = p
    S['pid'] = p.pid
    S.setdefault('events', []).append({'at': time.strftime('%Y-%m-%d %H:%M:%S'), 'event': 'start', 'gen': gen, 'from': resume, 'pid': p.pid, 'why': why})
    log(f'{ARM}: start gen {gen} from {Path(resume).name} ({N_ENVS} envs, pid {p.pid}) - {why}')
    save(S)


def ramp(S):
    H = (jload(RUNS / ARM / 'train_state.json', {}) or {}).get('history', [])[-3:]
    c = V.read_cfg(ARM)
    old = dict(c['v_tgt'])
    if len(H) < 2:
        return
    comp = float(np.median([h.get('completed') or 0.0 for h in H]))
    S.setdefault('comp0', comp)
    if comp < 0.6 * float(S['comp0']):
        log(f'{ARM}: speed target held at {old} (training completion {comp:.2f} < 0.6 x the first {S["comp0"]:.2f})')
        return
    new = dict(old)
    for cls_ in ('rug', 'hard'):
        vs = [h.get('v_ss_' + cls_) for h in H if h.get('v_ss_' + cls_) is not None and h.get('v_ss_' + cls_) == h.get('v_ss_' + cls_)]
        if vs:
            new[cls_] = round(min(GOAL[cls_], max(float(old[cls_]), LEAD * float(np.median(vs)))), 4)
    if new != old:
        c['v_tgt'] = new
        why = f'speed target v_tgt {old} -> {new} (1.06 x the training median per class, goal {GOAL}; completion {comp:.2f})'
        V.write_cfg(ARM, c, why)
        S.setdefault('cfg_changes', []).append({'at': time.strftime('%Y-%m-%d %H:%M:%S'), 'why': why})
        log(f'{ARM}: {why}')
    save(S)


def prep(k, R):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', SPEED_ROOT=str(R['root']), SPEED_REPORT=R['report'], SPEED_ZIP=R['zip'])
    env['SPEED_RUNS'] = str(R['root'] / 'runs')
    fh = open(R['root'] / 'logs' / 'prep.log', 'a')
    p = subprocess.Popen(['nice', '-n', '15', PY, str(HERE / 'prep_speed.py')], cwd=str(HERE), stdout=fh, stderr=subprocess.STDOUT, env=env,
                         start_new_session=True)
    CHILD[p.pid] = p
    log(f'{k}: prep_speed.py started (pid {p.pid}, nice 15) -> ~/Desktop/{R["zip"]}')
    return p


def train(S):
    if 'train_t0' not in S:
        S['train_t0'] = time.time()
        S['train_deadline'] = S['train_t0'] + TRAIN_H * 3600.0
        S['next_ramp'] = S['train_t0'] + RAMP_MIN * 60.0
        S['snaps'] = {}
        start_train(S, json.loads(PICK_F.read_text())['stem'], 'initial: continue the pick alone for speed')
    prep_q = [] if DRY else [k for k in SRC if not S.get('prep', {}).get(k)]
    cur = None
    while time.time() < S['train_deadline'] - 30:
        if S.get('pid') and not ps_cmd(S['pid']) and time.time() < S['train_deadline'] - 300:
            n = sum(1 for e in S.get('events', []) if e['event'] == 'start' and str(e.get('why', '')).startswith('crash'))
            st = latest_ckpt()
            log(f'{ARM}: trainer pid {S["pid"]} exited before the deadline (restart {n + 1}/3)')
            if n < 3 and st:
                start_train(S, st, f'crash restart from {Path(st).name}')
            else:
                S['pid'] = None
                save(S)
        el = (time.time() - S['train_t0']) / 60.0
        for i, m in enumerate(SNAP_MIN):
            tag = f'm{int(m)}' if not DRY else f'm{i + 1}'
            if el >= m and tag not in S['snaps']:
                st = latest_ckpt()
                if st:
                    S['snaps'][tag] = st
                    log(f'{ARM}: snapshot {tag} = {Path(st).name}')
                    save(S)
        if time.time() >= S['next_ramp']:
            ramp(S)
            S['next_ramp'] = time.time() + RAMP_MIN * 60.0
            save(S)
        if cur is None and prep_q:
            k = prep_q.pop(0)
            cur = (k, prep(k, SRC[k]))
        if cur is not None and cur[1].poll() is not None:
            S.setdefault('prep', {})[cur[0]] = {'exit': cur[1].returncode, 'at': time.strftime('%Y-%m-%d %H:%M:%S')}
            log(f'{cur[0]}: prep_speed.py exit {cur[1].returncode}')
            save(S)
            cur = None
        time.sleep(5 if DRY else 30)
    pid = S.get('pid')
    t0 = time.time()
    while pid and ps_cmd(pid) and time.time() - t0 < 600:
        time.sleep(5)
    if pid and trainer_ok(pid, ARM):
        os.kill(int(pid), signal.SIGTERM)
        t0 = time.time()
        while time.time() - t0 < 150 and ps_cmd(pid):
            time.sleep(2)
    S['pid'] = None
    S['trained'] = time.strftime('%Y-%m-%d %H:%M:%S')
    save(S)
    log(f'{ARM}: training finished (latest {Path(latest_ckpt() or "none").name})')
    return cur, prep_q


# ---------------------------------------------------------------- 6. FINAL of V108
def score(a, T):
    if not a:
        return None
    return (100 * a['good'] - 60 * a['fall_share'] + 2 * float(a.get('v_ss_cm_s') or 0.0) - float(a.get('drift_cm_per_m') or 0.0)
            + 150 * float(a.get('p_in1') or 0.0) - 20.0 * abs(float(a['p_mean']) - T) - 20.0 * float(a.get('p_std') or 0.0))


def final(S):
    PK = json.loads(PICK_F.read_text())
    T = float(PK['target'])
    models = {'V60.2 (parent)': str(V.START), f"{PK['display']} (ref)": PK['stem']}
    seen = {PK['stem']}
    for tag, st in sorted(S.get('snaps', {}).items(), key=lambda kv: kv[0]):
        if st not in seen:
            seen.add(st)
            models[f'V108 {tag} {Path(st).name}'] = st
    st = latest_ckpt()
    if st and st not in seen:
        models[f'V108 final {Path(st).name}'] = st
    log(f'FINAL evaluation of {list(models)}')
    Tk = []
    for j, (sf, ws, n, robot, push) in enumerate(FINAL_SET):
        for nm, stem in models.items():
            rel = os.path.relpath(str(Path(stem + '.zip').resolve()), str(EXP.resolve()))
            Tk += [EV6.task(nm, rel, sf, SEED_FINAL + 100 * j + i, T, ws, robot, push) for i in range(n)]
    t0 = time.time()
    Rr = EV6.run_tasks(Tk, workers=EVAL_WORKERS, out_jsonl=str(ROOT / 'results' / 'final.jsonl'))
    log(f'evaluated {len(Tk)} walks in {time.time() - t0:.0f} s')
    res = {}
    for nm in models:
        X = [r for r in Rr if r.get('model') == nm and 'error' not in r]
        err = [r for r in Rr if r.get('model') == nm and 'error' in r]
        if err:
            log(f'  {nm}: {len(err)} walks with errors, e.g. {str(err[0].get("error"))[:200]}')
        s = EV6.summarize(X)
        res[nm] = {'all': s, 'by': {k: EV6.summarize([r for r in X if EV6.key(r) == k]) for k in sorted({EV6.key(r) for r in X})}} if s else None
    scores = {nm: score(s['all'], T) for nm, s in res.items() if s}
    F = {'at': time.strftime('%Y-%m-%d %H:%M:%S'), 'res': res, 'scores': scores, 'models': models, 'target': T}
    (ROOT / 'results' / 'final.json').write_text(json.dumps(F, indent=1, default=float))
    S['final'] = {'at': F['at'], 'scores': scores, 'models': models}
    save(S)
    report(S, PK, F)
    (ROOT / 'results' / 'final.done').write_text(F['at'] + '\n')
    log('FINAL done: ' + ', '.join(f'{nm} {sc:.1f}' for nm, sc in scores.items() if sc is not None))


def fm(x, nd=2):
    return '-' if x is None else f'{x:.{nd}f}'


def report(S, PK, F):
    L = ['# SPEEDSTERS SPRINT: the best + fastest model of 12-15 trained alone for speed (goal 25 cm/s on the robot), simulation only', '',
         "User 12-15 15:38: \"in 2 hours eval todays models and then pick the best and fastest to train alone for 2 hours to reach 25 cm/s in real life\".", '',
         f"Today's runs were stopped at {S.get('stopped_at', '-')} and evaluated by their own FINAL (REPORT_ANGLE.md, REPORT_IMIT.md). "
         f"Pick rule: {PK['rule']}.", '',
         '## Today\'s models (each run\'s FINAL, 68 held-out walks; steady = speed after the launch)', '',
         '| model | run | steady cm/s | rug steady | ~robot cm/s (rug x 0.75) | good | falls | harness pitch | run score | common score |', '|---|---|---|---|---|---|---|---|---|---|']
    for c in sorted(PK['candidates'], key=lambda c: -(c.get('v') or 0)):
        if 'v' not in c:
            continue
        mark = ' **PICK**' if c['display'] == PK['display'] else ''
        L.append(f"| {c['display']}{mark} | {c['run']} | {c['v']:.2f} | {c['v_rug']:.2f} | {c['v_rug'] * REAL_PER_SIM:.1f} | {c['good']:.2f} | "
                 f"{c['falls']:.2f} | {c['p_mean']:.1f} | {fm(c.get('score'), 1)} | {fm(c.get('common'), 1)} |")
    L += ['', f"**V108 training** ({TRAIN_H:g} h alone, {N_ENVS} envs, from {PK['display']}): cfg = its live cfg with {PK['changed_from']} -> W_V 1.5, "
          f"K_T 2, speed target ramped every {RAMP_MIN:g} min to 1.06 x the training speed toward rug {GOAL['rug']} / hard {GOAL['hard']} m/s; "
          f"removed {sorted(PK['dropped'])}; angle cost at T_R {PK['target']}, Pi target-step stop, margins and every protective stop kept.", '']
    ch = S.get('cfg_changes', [])
    if ch:
        L += ['Speed target changes:', ''] + [f"- {c['at'][11:16]} {c['why']}" for c in ch] + ['']
    L += [f'## FINAL (seeds {SEED_FINAL}+: rug x 24, parquet x 12, friction 8 x 12, high friction x 12 at 30 s, rug x 8 at 60 s)', '',
          '| model | steady cm/s | rug steady | ~robot cm/s | good | falls | harness pitch | steps/s | step mm | score |', '|---|---|---|---|---|---|---|---|---|---|']
    for nm, s in F['res'].items():
        if not s:
            L.append(f'| {nm} | failed | | | | | | | | |')
            continue
        a = s['all']
        vr = float((s['by'].get('rug|30s') or {}).get('v_ss_cm_s') or 0.0)
        L.append(f"| {nm} | {fm(a.get('v_ss_cm_s'))} | {vr:.2f} | {vr * REAL_PER_SIM:.1f} | {a['good']:.2f} | {a['fall_share']:.2f} | {a['p_mean']:.1f} | "
                 f"{fm(a.get('steps_per_s'))} | {fm(a.get('step_mm'), 1)} | {fm(F['scores'].get(nm), 1)} |")
    L += ['', '"~robot cm/s" uses the only measured real/sim speed ratio (V60.2: about 5 cm/s on the robot vs 6.6 cm/s sim steady on the rug). It has not been '
          'checked for the runners, so treat it as a rough guide until the next rug log.', '']
    (ROOT / 'REPORT_SPRINT.md').write_text('\n'.join(L) + '\n')


def main():
    S = jload(SF) or {'t0_str': time.strftime('%Y-%m-%d %H:%M:%S'), 'stop_at': time.strftime('%Y-%m-%d %H:%M', time.localtime(STOP_AT)),
                      'train_h': TRAIN_H, 'pid_ctrl': os.getpid()}
    S['pid_ctrl'] = os.getpid()
    save(S)
    log(f"SPRINT controller: stop today's runs at {time.strftime('%H:%M', time.localtime(STOP_AT))}, then FINALs, pick, {TRAIN_H:g} h alone")
    while not DRY and time.time() < STOP_AT and 'stopped_at' not in S:
        time.sleep(30)
    if not DRY and 'stopped_at' not in S:
        stop_runs(S)
    if not DRY and 'finals_at' not in S:
        run_finals(S)
    if 'pick' not in S:
        pick(S)
    if 'trained' not in S:
        cur, prep_q = train(S)
    else:
        cur, prep_q = None, [k for k in SRC if not DRY and not S.get('prep', {}).get(k)]
    if 'final' not in S:
        final(S)
    if not DRY:                                                        # bundles: the two runs first (shared export dirs: one prep at a time)
        if cur is not None:
            cur[1].wait()
            S.setdefault('prep', {})[cur[0]] = {'exit': cur[1].returncode, 'at': time.strftime('%Y-%m-%d %H:%M:%S')}
            save(S)
        for k in prep_q:
            p = prep(k, SRC[k])
            p.wait()
            S.setdefault('prep', {})[k] = {'exit': p.returncode, 'at': time.strftime('%Y-%m-%d %H:%M:%S')}
            log(f'{k}: prep_speed.py exit {p.returncode}')
            save(S)
        R = {'root': ROOT, 'report': 'REPORT_SPRINT.md', 'zip': f'BlueBot_speedsters_sprint_{STAMP}.zip'}
        p = prep('sprint', R)
        p.wait()
        S.setdefault('prep', {})['sprint'] = {'exit': p.returncode, 'at': time.strftime('%Y-%m-%d %H:%M:%S')}
        log(f'sprint: prep_speed.py exit {p.returncode}')
    (ROOT / 'results' / 'all.done').write_text(time.strftime('%Y-%m-%d %H:%M:%S') + '\n')
    save(S)
    log('SPRINT controller finished')


if __name__ == '__main__':
    main()
