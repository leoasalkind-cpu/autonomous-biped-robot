#!/usr/bin/env python3
"""User 12-10 21:05: the new-loss run with the best chance gets ALL the compute, the other two are lined up after it:
    v35 (= v34 + foot / torso forward-vector terms)  ->  v32.2 (= v32 + the same)  ->  v34 (control)
One run trains at a time (arm_run.py, 10 envs = unchanged PPO settings, so matched-step comparisons stay valid). The others are stopped
cleanly (SIGTERM: the trainer saves a final checkpoint; arm_run resumes from it later). The running arm is evaluated every 2M steps on
the grid 13.6M, 15.6M, ... (compare_v35.evaluate: DEV x32 per robot, nominal + weakR -> COMPARE_V35.md; when a queued arm later reaches a
grid point it is evaluated there too, so the matched rows fill in).
"Finished" = plateau: metric m = worse of the two robots' drift (cm per m). After >= 3 checks of this arm since the queue started, the
arm is finished when none of its last 3 checks beat its best earlier check by >= 1.0 cm/m (or its target is met: drift <= 1 cm/m on both
robots). Then the next arm starts. Everything stops at the deadline. Log queue_v35.log, state queue_v35_state.json."""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
import compare_v35 as CV  # noqa: E402

RUNS = HERE.parent / 'v13_line_20261209' / 'runs'
QUEUE = sys.argv[2:] if len(sys.argv) > 2 else ['v35', 'v32.2', 'v34']   # 21:12: v36 v32.2 v34 v35
DEADLINE_S = sys.argv[1] if len(sys.argv) > 1 else '2026-12-11 04:00'
DEADLINE = time.mktime(time.strptime(DEADLINE_S, '%Y-%m-%d %H:%M'))
LOG = HERE / 'queue_v35.log'
STF = HERE / 'queue_v35_state.json'
GRID0, STEP = 13600, 2000


def log(m):
    with open(LOG, 'a') as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {m}\n")


def sh(*a):
    return subprocess.run(list(a), capture_output=True, text=True).stdout


def cmd(pid):
    return sh('ps', '-o', 'command=', '-p', str(pid)).strip()


def runner_pid(arm):
    for p in sh('pgrep', '-f', 'arm_run.py').split():
        c = cmd(p)
        if f'arm_run.py {arm} ' in c + ' ':
            return int(p)
    return None


def trainer_pid(arm):
    for p in sh('pgrep', '-f', 'train_line.py').split():
        c = cmd(p)
        if 'train_line.py' in c and f'--arm {arm} ' in c + ' ':
            return int(p)
    return None


def steps(arm):
    try:
        return json.loads((RUNS / arm / 'train_state.json').read_text())['history'][-1]['steps']
    except Exception:                                        # noqa: BLE001
        return None


def stop(arm):
    """Runner first (so it starts no new chunk), then the trainer (SIGTERM -> final checkpoint). Verified PIDs only."""
    rp = runner_pid(arm)
    if rp:
        os.kill(rp, signal.SIGTERM)
    tp = trainer_pid(arm)
    if not tp:
        log(f'stop {arm}: runner {rp}, no trainer running')
        return
    kids = [int(k) for k in sh('pgrep', '-P', str(tp)).split()]
    os.kill(tp, signal.SIGTERM)
    t0 = time.time()
    while time.time() - t0 < 240 and cmd(tp):
        time.sleep(3)
        if time.time() - t0 > 90 and cmd(tp):             # saved but stuck closing the env workers (seen 19:55): nudge once more
            try:
                os.kill(tp, signal.SIGTERM)
            except ProcessLookupError:
                pass
    if cmd(tp) and 'train_line.py' in cmd(tp):             # still alive after 4 min: kill it and its current children
        for k in [int(x) for x in sh('pgrep', '-P', str(tp)).split()] + [tp]:
            os.kill(k, signal.SIGKILL)
    for k in kids:                                         # orphaned env workers (re-parented to launchd) of this trainer only
        if sh('ps', '-o', 'ppid=', '-p', str(k)).strip() == '1' and 'BlueBot_models_20261123/.venv/bin/python' in cmd(k):
            os.kill(k, signal.SIGKILL)
    st = json.loads((RUNS / arm / 'train_state.json').read_text())
    log(f"stop {arm}: runner {rp}, trainer {tp} exited; final {st.get('final', {}).get('stem', '?').split('/')[-1]} (steps {st.get('final', {}).get('steps')})")


def start(arm):
    if runner_pid(arm):
        log(f'start {arm}: already running')
        return
    out = open(HERE / f'arm_run_{arm}.out', 'a')
    p = subprocess.Popen([str(ROOT / '.venv/bin/python'), str(HERE / 'arm_run.py'), arm, DEADLINE_S], cwd=str(ROOT), stdout=out,
                         stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1', F1_N_ENVS='10'), start_new_session=True)
    log(f'start {arm}: runner {p.pid} (resumes from its newest checkpoint, steps {steps(arm)})')


def metric(S):
    return max(S['nominal']['drift_cm_per_m_med'], S['weakR']['drift_cm_per_m_med'])


def finished(st, arm):
    h = st['checks'].get(arm, [])
    if not h:
        return False
    last = h[-1]
    if last['nominal'] <= 1.0 and last['weakR'] <= 1.0:
        return True
    if len(h) < 4:
        return False
    best_before = min(c['m'] for c in h[:-3])
    return min(c['m'] for c in h[-3:]) > best_before - 1.0


def main():
    st = json.loads(STF.read_text()) if STF.exists() else {'queue': QUEUE, 'done': [], 'checks': {}, 'started': time.strftime('%Y-%m-%d %H:%M:%S')}
    st['queue'], st['done'] = QUEUE, []                    # 21:12 restart with a new queue: every listed arm is pending again
    res = json.loads(CV.OUT.read_text())
    for arm in QUEUE:                                       # seed each arm's history with the checks it already has (13.6M)
        if arm not in st['checks']:
            st['checks'][arm] = [{'k': int(k), 'm': metric(P[arm]), 'nominal': P[arm]['nominal']['drift_cm_per_m_med'],
                                  'weakR': P[arm]['weakR']['drift_cm_per_m_med']} for k, P in sorted(res['points'].items(), key=lambda t: int(t[0]))
                                 if int(k) >= GRID0 and arm in P]
    STF.write_text(json.dumps(st, indent=1))
    log(f'queue start: {QUEUE}, deadline {DEADLINE_S}; checks so far {json.dumps(st["checks"])}')
    for arm in QUEUE[1:]:
        stop(arm)
    for arm in QUEUE:
        if arm in st['done']:
            continue
        start(arm)
        while time.time() < DEADLINE:
            done_k = {c['k'] for c in st['checks'][arm]}
            n = steps(arm) or 0
            k = max(done_k) + STEP if done_k else GRID0 + STEP * max(0, -(-((n // 1000) - GRID0) // STEP))   # next grid point
            z = RUNS / arm / 'checkpoints' / f'ln_{k}k'
            if Path(str(z) + '.zip').exists() and Path(str(z) + '_vecnormalize.pkl').exists():
                time.sleep(20)
                CV.evaluate([k])
                P = json.loads(CV.OUT.read_text())['points'][str(k)][arm]
                c = {'k': k, 'm': metric(P), 'nominal': P['nominal']['drift_cm_per_m_med'], 'weakR': P['weakR']['drift_cm_per_m_med'],
                     'completed': [P['nominal']['completed'], P['weakR']['completed']], 'above13': [P['nominal']['above13_mean_s'], P['weakR']['above13_mean_s']]}
                st['checks'][arm].append(c)
                STF.write_text(json.dumps(st, indent=1))
                log(f'{arm} check {k / 1000:.1f}M: drift nominal {c["nominal"]:.1f} / weakR {c["weakR"]:.1f} cm per m, completed {c["completed"]}, '
                    f'>13 deg {c["above13"]} (steps now {n})')
                if finished(st, arm):
                    log(f'{arm} FINISHED (plateau or target): {[round(x["m"], 1) for x in st["checks"][arm]]}')
                    break
            else:
                time.sleep(30)
        stop(arm)
        st['done'].append(arm)
        STF.write_text(json.dumps(st, indent=1))
        if time.time() >= DEADLINE:
            break
    log('queue done')


if __name__ == '__main__':
    main()
