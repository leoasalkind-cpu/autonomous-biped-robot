#!/usr/bin/env python3
"""Supervisor of the 2026-12-09 three-hour campaign (SIMULATION ONLY, Mac). Detached (own session) under caffeinate.

  phase TRAIN  both branches (train_c3.py, 4 envs each) until TRAIN_END; a trainer that exits early is resumed from its newest checkpoint
               (at most 3 times per branch, never twice for the same final error); a trainer whose train_state.json is silent for 20 min is
               stopped (PID verified by its command line) and resumed; evidence -> results/recovery_*.log
  phase EVAL   eval_c3.py (DEV selection on fresh DEV seeds, held-out comparison on fresh seeds, report); one retry on failure;
               at REPORT_DEADLINE a partial report is written with what remains
Heartbeat: supervisor.json (every 60 s). Events: events.log. Nothing here touches the Pi, presets, archive, parents or Gemini's default."""
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = HERE.parents[1]
PY = str(PKG / '.venv' / 'bin' / 'python')
RUNS = HERE / 'runs'
RES = HERE / 'results'
EV = HERE / 'events.log'
HB = HERE / 'supervisor.json'
BR = ['v13_3_robust', 'v19_4_startup']
N_ENVS = 4
CKPT = 400_000


def now():
    return time.strftime('%Y-%m-%d %H:%M:%S')


def event(m):
    with open(EV, 'a') as fh:
        fh.write(f'{now()} {m}\n')


def cmdline(pid):
    r = subprocess.run(['ps', '-o', 'command=', '-p', str(pid)], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 and r.stdout.strip() else None


def tstate(b):
    f = RUNS / b / 'train_state.json'
    try:
        return json.loads(f.read_text()), (time.time() - f.stat().st_mtime) / 60
    except Exception:                                                         # noqa: BLE001
        return None, None


def launch(b, hours):
    (RUNS / b).mkdir(parents=True, exist_ok=True)
    log = open(RUNS / b / 'train.log', 'a')
    env = {**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'}
    p = subprocess.Popen([PY, str(HERE / 'train_c3.py'), '--branch', b, '--run', str(RUNS / b), '--hours', f'{hours:.4f}', '--steps', '50000000',
                          '--n-envs', str(N_ENVS), '--ckpt-every', str(CKPT)], cwd=str(PKG), stdout=log, stderr=subprocess.STDOUT, env=env)
    event(f'{b}: trainer launched pid {p.pid} (hours {hours:.3f})')
    return p


def stop_verified(pid, must):
    cl = cmdline(pid)
    if not cl or must not in cl:
        event(f'NOT stopping pid {pid}: command line {cl!r} does not contain {must!r}')
        return
    kids = subprocess.run(['pgrep', '-P', str(pid)], capture_output=True, text=True).stdout.split()
    os.kill(pid, signal.SIGTERM)
    for _ in range(60):
        if cmdline(pid) is None:
            break
        time.sleep(1)
    if cmdline(pid) is not None:
        os.kill(pid, signal.SIGKILL)
    for k in kids:
        c = cmdline(int(k))
        if c and 'multiprocessing' in c:
            try:
                os.kill(int(k), signal.SIGTERM)
            except ProcessLookupError:
                pass


def main():
    cfg = json.loads((HERE / 'campaign.json').read_text())
    train_end, report_deadline = cfg['train_end_unix'], cfg['report_deadline_unix']
    event(f'supervisor start pid {os.getpid()}; train end {time.strftime("%H:%M:%S", time.localtime(train_end))}, '
          f'report deadline {time.strftime("%H:%M:%S", time.localtime(report_deadline))}')
    procs, tries, last_err = {}, {b: 0 for b in BR}, {b: None for b in BR}
    for b in BR:
        procs[b] = launch(b, (train_end - time.time()) / 3600)
    while True:
        time.sleep(60)
        T = {}
        for b in BR:
            st, age = tstate(b)
            p = procs.get(b)
            alive = p is not None and p.poll() is None
            T[b] = {'pid': p.pid if p else None, 'alive': alive, 'state_age_min': round(age, 1) if age is not None else None,
                    'steps': ((st or {}).get('history') or [{}])[-1].get('steps'), 'checkpoints': len((st or {}).get('checkpoints') or []),
                    'done': bool((st or {}).get('done')), 'last': ((st or {}).get('history') or [None])[-1], 'tries': tries[b]}
            if p is None:
                continue
            if alive and age is not None and age > 20 and time.time() < train_end:
                event(f'{b}: STALL (train_state silent {age:.0f} min); stopping pid {p.pid} to resume from the newest checkpoint')
                stop_verified(p.pid, 'train_c3.py')
                alive = False
            if not alive:
                rc = p.poll()
                if (st or {}).get('done') or time.time() >= train_end - 120:
                    procs[b] = None
                    event(f'{b}: trainer finished rc {rc} at {T[b]["steps"]} steps')
                    continue
                tail = (RUNS / b / 'train.log').read_text(errors='replace').splitlines()[-40:]
                err = next((x for x in reversed(tail) if x.strip() and not x.startswith('{')), f'rc {rc}')
                tries[b] += 1
                (RES / f'recovery_{b}_{tries[b]}_{time.strftime("%H%M%S")}.log').write_text('\n'.join(tail) + '\n')
                if tries[b] > 3 or err == last_err[b]:
                    event(f'{b}: trainer exited rc {rc} ({err[:160]}); NOT resuming ({"same error twice" if err == last_err[b] else "3 resumes used"})')
                    procs[b] = None
                    continue
                last_err[b] = err
                event(f'{b}: trainer exited rc {rc} ({err[:160]}); resuming from the newest checkpoint (try {tries[b]})')
                procs[b] = launch(b, max((train_end - time.time()) / 3600, 0.05))
        free = shutil.disk_usage(str(PKG)).free / 1e9
        HB.write_text(json.dumps({'at': now(), 'phase': 'TRAIN', 'supervisor_pid': os.getpid(), 'free_disk_gb': round(free, 1), 'trainers': T}, indent=1, default=str))
        if all(procs[b] is None for b in BR):
            break
        if time.time() > train_end + 600:
            for b in BR:
                if procs[b] is not None and procs[b].poll() is None:
                    event(f'{b}: past the training deadline + 10 min; stopping pid {procs[b].pid}')
                    stop_verified(procs[b].pid, 'train_c3.py')
            break
    for attempt in (1, 2):
        HB.write_text(json.dumps({'at': now(), 'phase': f'EVAL attempt {attempt}', 'supervisor_pid': os.getpid()}, indent=1))
        event(f'evaluation attempt {attempt} start')
        env = {**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'}
        with open(HERE / 'eval.log', 'a') as log:
            p = subprocess.Popen([PY, str(HERE / 'eval_c3.py')], cwd=str(PKG), stdout=log, stderr=subprocess.STDOUT, env=env)
            while p.poll() is None:
                time.sleep(30)
                if time.time() > report_deadline - 240:
                    event('report deadline near: stopping the evaluation and writing the partial report')
                    stop_verified(p.pid, 'eval_c3.py')
                    break
        rc = p.poll()
        event(f'evaluation attempt {attempt} rc {rc}')
        if rc == 0 or time.time() > report_deadline - 300:
            break
    if not (HERE / 'REPORT_C3.md').exists() or rc != 0:
        r = subprocess.run([PY, str(HERE / 'eval_c3.py'), '--report-only'], cwd=str(PKG), capture_output=True, text=True,
                           env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})
        event(f'partial report rc {r.returncode}')
    HB.write_text(json.dumps({'at': now(), 'phase': 'DONE', 'supervisor_pid': os.getpid()}, indent=1))
    event('supervisor exit')


if __name__ == '__main__':
    sys.exit(main())
