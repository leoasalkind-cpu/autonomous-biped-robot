#!/usr/bin/env python3
"""v34 catch-up (SIMULATION ONLY), user 12-10 16:15: "give more compute to v34 so it catches up to v33 and pause v32 until both v33
and v34 reach it, then resume all three; check status when v32 does 2 million more steps".
Each run keeps its own 10 envs (identical PPO settings, so the comparison stays fair); compute is shifted only by pausing:
  1. v32 reaches ln_<T>k  -> SIGSTOP its trainer (+ its env workers)
  2. v33 reaches ln_<T>k  -> SIGSTOP likewise (v34 then has the whole Mac)
  3. v34 reaches ln_<T>k  -> SIGCONT v32 + v33, matched-step comparison at T (all three)
  4. all three reach ln_<T+2000>k -> matched-step comparison at T+2000
The runners (v3x_run.py) are untouched; a paused trainer that passes its 2 h chunk end just stops, saves, evaluates and resumes from
its checkpoint when continued. Only the verified train_line.py child of each runner is signalled. Paused PIDs are kept in
catchup_state.json (manual resume: kill -CONT <pids>). Log catchup.log."""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
RUNS = HERE.parent / 'v13_line_20261209' / 'runs'
LOG = HERE / 'catchup.log'
STF = HERE / 'catchup_state.json'
RUNNERS = {'v32': 7402, 'v33': 8453, 'v34': 18984}
T = int(sys.argv[1]) if len(sys.argv) > 1 else 9600
T2 = T + 2000


def log(m):
    with open(LOG, 'a') as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {m}\n")


def cmdline(pid):
    r = subprocess.run(['ps', '-o', 'command=', '-p', str(pid)], capture_output=True, text=True)
    return r.stdout.strip()


def children(pid):
    r = subprocess.run(['pgrep', '-P', str(pid)], capture_output=True, text=True)
    return [int(x) for x in r.stdout.split()]


def trainer(arm):
    """The runner's current train_line.py child for this arm (verified by command line)."""
    rp = RUNNERS[arm]
    if f'{arm}_run.py' not in cmdline(rp):
        raise RuntimeError(f'runner {rp} is not {arm}_run.py: {cmdline(rp)!r}')
    for c in children(rp):
        cl = cmdline(c)
        if 'train_line.py' in cl and f'--arm {arm} ' in cl + ' ':
            return c
    return None


def reached(arm, k):
    d = RUNS / arm / 'checkpoints'
    return (d / f'ln_{k}k.zip').exists() and (d / f'ln_{k}k_vecnormalize.pkl').exists()


def steps(arm):
    try:
        return json.loads((RUNS / arm / 'train_state.json').read_text())['history'][-1]['steps']
    except Exception:                                        # noqa: BLE001
        return None


def pause(arm, st):
    while True:
        tp = trainer(arm)
        if tp:
            break
        time.sleep(5)                                        # between chunks (runner evaluating): wait for the next trainer
    time.sleep(2)                                            # let the checkpoint write finish
    kids = children(tp)
    os.kill(tp, signal.SIGSTOP)
    for c in kids:
        os.kill(c, signal.SIGSTOP)
    st['paused'][arm] = [tp] + kids
    STF.write_text(json.dumps(st, indent=1))
    log(f'{arm} reached {T}k -> paused trainer {tp} + {len(kids)} env workers (log steps {steps(arm)})')


def resume(arm, st):
    pids = st['paused'].pop(arm, [])
    for p in pids[1:] + pids[:1]:                            # workers first, then the trainer
        try:
            os.kill(p, signal.SIGCONT)
        except ProcessLookupError:
            pass
    STF.write_text(json.dumps(st, indent=1))
    log(f'{arm} resumed ({len(pids)} pids)')


def compare(k):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    r = subprocess.run([str(ROOT / '.venv/bin/python'), str(HERE / 'compare_v32_v33.py'), str(k)], cwd=str(ROOT), env=env,
                       capture_output=True, text=True)
    log(f'compare {k}: rc {r.returncode} {r.stdout.strip().splitlines()[-1:] if r.stdout.strip() else r.stderr[-300:]}')


def main():
    st = json.loads(STF.read_text()) if STF.exists() else {'T': T, 'paused': {}, 'phase': 'start'}
    log(f'start: target {T}k, then {T2}k; steps v32 {steps("v32")} v33 {steps("v33")} v34 {steps("v34")}')
    todo = ['v32', 'v33']
    while todo:
        for arm in list(todo):
            if reached(arm, T):
                pause(arm, st)
                todo.remove(arm)
        time.sleep(3)
    while not reached('v34', T):
        time.sleep(10)
    log(f'v34 reached {T}k (log steps {steps("v34")})')
    for arm in ('v32', 'v33'):
        resume(arm, st)
    st['phase'] = 'resumed'
    STF.write_text(json.dumps(st, indent=1))
    time.sleep(20)
    compare(T)
    while not all(reached(a, T2) for a in ('v32', 'v33', 'v34')):
        time.sleep(30)
    time.sleep(20)
    compare(T2)
    st['phase'] = 'done'
    STF.write_text(json.dumps(st, indent=1))
    log('done')


if __name__ == '__main__':
    try:
        main()
    except Exception as e:                                   # noqa: BLE001  never leave a run frozen
        log(f'ERROR {e!r}; resuming anything paused')
        st = json.loads(STF.read_text()) if STF.exists() else {'paused': {}}
        for arm in list(st.get('paused', {})):
            resume(arm, st)
        raise
