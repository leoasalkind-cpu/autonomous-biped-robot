#!/usr/bin/env python3
"""Training queue 12-12 afternoon (SIMULATION ONLY; never touches the Pi).
User ~14:35: "Once the currently running training runs are complete, start the following additional training experiments before the others
in the queue. Do not interrupt the current training."  Order:
  1. wait for V60 (pitch_v60_20261212, 4 arms) to be done (its final evaluation + prep included)
  2. V61 left turns (turn_v61_20261212, 3 arms) and V60.7-9 (pitch_v60w_20261212, 3 arms) TOGETHER for HOURS h (4 envs per arm = 1/6 of the
     Mac each), each with its own natural selection, final evaluation and prep (bundles + commands)
  3. resume V52 (lock_v52_20261212, paused 13:56; remaining time from its pause.json; round clock shifted by the pause)
  4. start the V53 queue (bus_v53_20261212/queue_v53.py: waits for V52, then one vs two controllers for 2 h)
    queue_new_runs.py [--hours 2]"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
PY = str(EXP.parent / '.venv/bin/python')
HOURS = float(sys.argv[sys.argv.index('--hours') + 1]) if '--hours' in sys.argv else 2.0
LOG = HERE / 'queue_new_runs.log'
V60D, V61D, V60W = EXP / 'pitch_v60_20261212', EXP / 'turn_v61_20261212', EXP / 'pitch_v60w_20261212'
V52D, V53D = EXP / 'lock_v52_20261212', EXP / 'bus_v53_20261212'


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOG, 'a') as f:
        f.write(line + '\n')


def alive(pid, word):
    try:
        out = subprocess.run(['ps', '-o', 'command=', '-p', str(int(pid))], capture_output=True, text=True).stdout
    except Exception:                                                    # noqa: BLE001
        return False
    return word in out


def wait_done(d, word, name):
    gone = None
    while True:
        sf = d / 'orchestrator_state.json'
        S = json.loads(sf.read_text()) if sf.exists() else {}
        if S.get('phase') == 'done':
            log(f'{name} done')
            return True
        if S and not alive(S.get('controller_pid', 0), word):
            gone = gone or time.time()
            if time.time() - gone > 600:
                log(f'{name}: controller gone without finishing -> continuing the queue')
                return False
        else:
            gone = None
        time.sleep(60)


def start(d, script, env_extra, name):
    dl = time.time() + 3600 * HOURS
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', **env_extra)
    p = subprocess.Popen([PY, str(d / script), '--deadline-unix', str(dl)], cwd=str(d), env=env,
                         stdout=open(d / 'logs' / 'orchestrator.out', 'a'), stderr=subprocess.STDOUT, start_new_session=True)
    log(f'{name} started: {script} pid {p.pid}, deadline {time.strftime("%H:%M", time.localtime(dl))}')
    return p


def main():
    log(f'queue pid {os.getpid()}: V60 -> (V61 + V60.7-9, {HOURS} h) -> V52 resume -> V53 queue')
    wait_done(V60D, 'orchestrate_v60.py', 'V60 (4 arms)')
    start(V61D, 'orchestrate_v61.py', {'V61_N_ENVS': '4'}, 'V61 left turns')
    start(V60W, 'orchestrate_v60.py', {'V60_N_ENVS': '4'}, 'V60.7-9 (w6000k)')
    time.sleep(90)
    wait_done(V61D, 'orchestrate_v61.py', 'V61')
    wait_done(V60W, 'orchestrate_v60.py', 'V60.7-9')
    P = json.loads((V52D / 'pause.json').read_text())
    S52 = json.loads((V52D / 'orchestrator_state.json').read_text())
    shift = time.time() - time.mktime(time.strptime(P['paused_at'], '%Y-%m-%d %H:%M:%S'))
    S52['t0'] = S52['t0'] + shift
    S52.setdefault('pauses', []).append({'paused_at': P['paused_at'], 'resumed_at': time.strftime('%Y-%m-%d %H:%M:%S'), 'shift_s': shift})
    tmp = V52D / 'orchestrator_state.tmp'
    tmp.write_text(json.dumps(S52, indent=1, default=float))
    tmp.replace(V52D / 'orchestrator_state.json')
    dl = time.time() + float(P['remaining_s'])
    with open(V52D / 'orchestrator.log', 'a') as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} RESUMED after V60 / V61 / V60.7-9 (round clock shifted {shift / 60:.1f} min), new deadline "
                f"{time.strftime('%H:%M', time.localtime(dl))}\n")
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    p = subprocess.Popen([PY, str(V52D / 'orchestrate_v52.py'), '--deadline-unix', str(dl)], cwd=str(V52D), env=env,
                         stdout=open(V52D / 'logs' / 'orchestrator.out', 'a'), stderr=subprocess.STDOUT, start_new_session=True)
    log(f'V52 resumed: pid {p.pid}, deadline {time.strftime("%H:%M", time.localtime(dl))}')
    time.sleep(20)
    q = subprocess.Popen([PY, str(V53D / 'queue_v53.py'), '--hours', '2'], cwd=str(V53D), env=env,
                         stdout=open(V53D / 'logs' / 'queue.out', 'a'), stderr=subprocess.STDOUT, start_new_session=True)
    log(f'V53 queue started: pid {q.pid}')


if __name__ == '__main__':
    main()
