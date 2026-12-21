#!/usr/bin/env python3
"""Surface-campaign supervisor (SIMULATION ONLY, Mac), detached under caffeinate.
  0 WAIT   until experiments/campaign_20261209/REPORT_C3.md exists AND that campaign's supervisor logged 'supervisor exit' (its evaluation done)
  1 SWEEP  sweep_surf.py (contact inspection, parent sweep, ranges -> results/surface_ranges.json); one retry
  2 TRAIN  v19_grip_medium, v19_grip_high, v19_grip_rug in parallel (3 envs each) for TRAIN_HOURS; a trainer that exits early is resumed from its
           newest checkpoint (max 3, never twice for the same error); silent 20 min -> stopped (PID verified) and resumed
  3 EVAL   eval_surf.py (DEV selection, held-out comparison, REPORT_SURFACE.md); one retry; then the report is always written
Heartbeat supervisor.json, events events.log. Never touches the Pi, presets, archive, parents or Gemini's default."""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = HERE.parents[1]
PY = str(PKG / '.venv' / 'bin' / 'python')
C3D = PKG / 'experiments' / 'campaign_20261209'
RUNS = HERE / 'runs'
EV = HERE / 'events.log'
HB = HERE / 'supervisor.json'
BR = ['v19_grip_medium', 'v19_grip_high', 'v19_grip_rug']
TRAIN_HOURS = 2.0
N_ENVS = 3
CKPT = 400_000
ENV = {**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'}


def now():
    return time.strftime('%Y-%m-%d %H:%M:%S')


def event(m):
    with open(EV, 'a') as fh:
        fh.write(f'{now()} {m}\n')


def hb(**k):
    HB.write_text(json.dumps({'at': now(), 'supervisor_pid': os.getpid(), **k}, indent=1, default=str))


def cmdline(pid):
    r = subprocess.run(['ps', '-o', 'command=', '-p', str(pid)], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 and r.stdout.strip() else None


def stop_verified(pid, must):
    cl = cmdline(pid)
    if not cl or must not in cl:
        event(f'NOT stopping pid {pid}: {cl!r} lacks {must!r}')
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


def run_step(name, script, log):
    for attempt in (1, 2):
        event(f'{name} attempt {attempt} start')
        with open(HERE / log, 'a') as fh:
            r = subprocess.run([PY, str(HERE / script)], cwd=str(PKG), stdout=fh, stderr=subprocess.STDOUT, env=ENV)
        event(f'{name} attempt {attempt} rc {r.returncode}')
        if r.returncode == 0:
            return True
    return False


def launch(b, hours):
    (RUNS / b).mkdir(parents=True, exist_ok=True)
    p = subprocess.Popen([PY, str(HERE / 'train_surf.py'), '--branch', b, '--run', str(RUNS / b), '--hours', f'{hours:.4f}', '--steps', '50000000',
                          '--n-envs', str(N_ENVS), '--ckpt-every', str(CKPT)], cwd=str(PKG), stdout=open(RUNS / b / 'train.log', 'a'),
                         stderr=subprocess.STDOUT, env=ENV)
    event(f'{b}: trainer launched pid {p.pid} (hours {hours:.3f})')
    return p


def main():
    event(f'supervisor start pid {os.getpid()}; waiting for campaign_20261209 REPORT_C3.md + supervisor exit')
    while True:
        done = (C3D / 'REPORT_C3.md').exists() and (C3D / 'events.log').exists() and 'supervisor exit' in (C3D / 'events.log').read_text()
        hb(phase='WAIT for REPORT_C3.md', trigger_met=done)
        if done:
            break
        time.sleep(60)
    event('trigger met: REPORT_C3.md written and campaign supervisor exited')
    hb(phase='SWEEP')
    if not run_step('sweep', 'sweep_surf.py', 'sweep.log') or not (HERE / 'results' / 'surface_ranges.json').exists():
        event('SWEEP FAILED twice: no ranges, no training; writing the report')
        subprocess.run([PY, str(HERE / 'eval_surf.py'), '--report-only'], cwd=str(PKG), env=ENV)
        return
    end = time.time() + TRAIN_HOURS * 3600
    (HERE / 'train_end.txt').write_text(time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(end)) + '\n')
    procs = {b: launch(b, TRAIN_HOURS) for b in BR}
    tries, last = {b: 0 for b in BR}, {b: None for b in BR}
    while any(p is not None for p in procs.values()):
        time.sleep(60)
        T = {}
        for b in BR:
            p = procs[b]
            sf = RUNS / b / 'train_state.json'
            st, age = None, None
            if sf.exists():
                try:
                    st, age = json.loads(sf.read_text()), (time.time() - sf.stat().st_mtime) / 60
                except Exception:                                         # noqa: BLE001
                    pass
            T[b] = {'pid': p.pid if p else None, 'alive': bool(p and p.poll() is None), 'steps': ((st or {}).get('history') or [{}])[-1].get('steps'),
                    'checkpoints': len((st or {}).get('checkpoints') or []), 'last': ((st or {}).get('history') or [None])[-1], 'tries': tries[b]}
            if p is None:
                continue
            if p.poll() is None and age is not None and age > 20 and time.time() < end:
                event(f'{b}: STALL ({age:.0f} min silent); stopping pid {p.pid}')
                stop_verified(p.pid, 'train_surf.py')
            if p.poll() is not None:
                if (st or {}).get('done') or time.time() >= end - 120:
                    procs[b] = None
                    event(f'{b}: trainer finished rc {p.returncode}')
                    continue
                tail = (RUNS / b / 'train.log').read_text(errors='replace').splitlines()[-40:]
                err = next((x for x in reversed(tail) if x.strip() and not x.startswith('{')), f'rc {p.returncode}')
                tries[b] += 1
                (HERE / 'results' / f'recovery_{b}_{tries[b]}.log').write_text('\n'.join(tail) + '\n')
                if tries[b] > 3 or err == last[b]:
                    event(f'{b}: exited ({err[:160]}); NOT resuming')
                    procs[b] = None
                    continue
                last[b] = err
                event(f'{b}: exited ({err[:160]}); resuming (try {tries[b]})')
                procs[b] = launch(b, max((end - time.time()) / 3600, 0.05))
        hb(phase='TRAIN', train_end=time.strftime('%H:%M:%S', time.localtime(end)), trainers=T)
        if time.time() > end + 600:
            for b, p in procs.items():
                if p is not None and p.poll() is None:
                    event(f'{b}: past training end + 10 min; stopping pid {p.pid}')
                    stop_verified(p.pid, 'train_surf.py')
            break
    hb(phase='EVAL')
    run_step('evaluation', 'eval_surf.py', 'eval.log')
    subprocess.run([PY, str(HERE / 'eval_surf.py'), '--report-only'], cwd=str(PKG), env=ENV, capture_output=True)
    hb(phase='DONE')
    event('supervisor exit')


if __name__ == '__main__':
    sys.exit(main())
