#!/usr/bin/env python3
"""Overnight supervisor (SIMULATION ONLY, Mac) - runs campaign.py to completion without anyone in the chat.

  * launches campaign.py (resumable phases in status.json) and relaunches it if it exits with an error: at most 3 attempts, and never again
    for the same final error line twice in a row (evidence saved to results/supervisor_attempt_<n>.log)
  * heartbeat every 2 min -> supervisor.json (phase, trainer steps, checkpoint counts, last log time, free disk)
  * trainer stall (P2): train_state.json not updated for 45 min while the trainer PID is alive -> that trainer (PID verified by its command line)
    is stopped once; campaign.py's P2 then resumes it from its latest checkpoint (a second stall of the same arm is only logged)
  * evaluation stall (P3 / P4): campaign.log not written for 100 min -> the campaign (verified PID) and its pool workers are stopped and relaunched
    (the phase restarts; completed phases are kept)
  * free disk < 5 GB -> logged
  * gives up -> writes the partial report (report_c.py) with what remains
Events: supervisor_events.log. Nothing here touches the Pi, the parents or saved checkpoints."""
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
LOG = HERE / 'campaign.log'
EV = HERE / 'supervisor_events.log'
HB = HERE / 'supervisor.json'
STATUS = HERE / 'status.json'
RUNS = {'v19.2_straiter': PKG / 'experiments/walk_v19_2/runs/v192_straiter', 'v19.2_straiter_sym': PKG / 'experiments/walk_v19_2/runs/v192_straiter_sym',
        'v13.2_strait_improved': PKG / 'experiments/walk_v13_2/runs/v132_strait_improved'}
ARGS = ['--hours', '4', '--n-envs-new', '3', '--v192-arm', 'v192_straiter:0', '--v192-arm', 'v192_straiter_sym:0.05']


def now():
    return time.strftime('%Y-%m-%d %H:%M:%S')


def event(m):
    with open(EV, 'a') as fh:
        fh.write(f'{now()} {m}\n')


def cmdline(pid):
    r = subprocess.run(['ps', '-o', 'command=', '-p', str(pid)], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def children(pid):
    r = subprocess.run(['pgrep', '-P', str(pid)], capture_output=True, text=True)
    return [int(x) for x in r.stdout.split()]


def status():
    try:
        return json.loads(STATUS.read_text())
    except Exception:                                                         # noqa: BLE001
        return {}


def phase_now(st):
    P = st.get('phases', {})
    for k in ('P1_wait', 'P2_train', 'P3_select', 'P4_final', 'P5_report'):
        if not (P.get(k) or {}).get('done'):
            return k
    return 'ALL DONE'


def trainers():
    out = {}
    for k, run in RUNS.items():
        ts = run / 'train_state.json'
        if not ts.exists():
            continue
        try:
            t = json.loads(ts.read_text())
        except Exception:                                                     # noqa: BLE001
            continue
        pid = t.get('pid')
        cl = cmdline(pid) if pid else None
        alive = bool(cl and ('train192.py' in cl or 'train132.py' in cl) and str(run) in cl)
        out[k] = {'pid': pid, 'alive': alive, 'done': bool(t.get('done')), 'steps': (t.get('history') or [{}])[-1].get('steps'),
                  'n_ckpt': len(t.get('checkpoints') or []), 'latest_ckpt': (t.get('checkpoints') or [{}])[-1].get('stem'),
                  'state_age_min': round((time.time() - ts.stat().st_mtime) / 60, 1)}
    return out


def stop_tree(pid, must_contain):
    cl = cmdline(pid)
    if not cl or must_contain not in cl:
        event(f'NOT stopping pid {pid}: command line does not match {must_contain!r} ({cl!r})')
        return False
    kids = children(pid)
    os.kill(pid, signal.SIGTERM)
    for _ in range(60):
        if cmdline(pid) is None:
            break
        time.sleep(1)
    if cmdline(pid) is not None:
        os.kill(pid, signal.SIGKILL)
    for c in kids:                                                            # pool / vec-env workers left behind
        cc = cmdline(c)
        if cc and 'multiprocessing' in cc:
            try:
                os.kill(c, signal.SIGTERM)
            except ProcessLookupError:
                pass
    return True


def main():
    env = {**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'}
    attempts, last_err, stalled = 0, None, set()
    event(f'supervisor start pid {os.getpid()}')
    while True:
        st = status()
        if phase_now(st) == 'ALL DONE':
            event('campaign ALL DONE')
            break
        attempts += 1
        with open(LOG, 'a') as fh:
            fh.write(f'{now()} ---- supervisor: campaign attempt {attempts}\n')
        p = subprocess.Popen([PY, str(HERE / 'campaign.py')] + ARGS, cwd=str(PKG), stdout=open(LOG, 'a'), stderr=subprocess.STDOUT, env=env)
        event(f'campaign attempt {attempts} launched pid {p.pid} (phase {phase_now(st)})')
        while p.poll() is None:
            time.sleep(120)
            st = status()
            ph = phase_now(st)
            T = trainers()
            free_gb = shutil.disk_usage(str(PKG)).free / 1e9
            HB.write_text(json.dumps({'at': now(), 'supervisor_pid': os.getpid(), 'campaign_pid': p.pid, 'attempt': attempts, 'phase': ph,
                                      'campaign_log_age_min': round((time.time() - LOG.stat().st_mtime) / 60, 1), 'free_disk_gb': round(free_gb, 1),
                                      'trainers': T, 'last_log': (st.get('log') or [''])[-1]}, indent=1))
            if free_gb < 5:
                event(f'LOW DISK {free_gb:.1f} GB free')
            if ph == 'P2_train':
                for k, t in T.items():
                    if t['alive'] and not t['done'] and t['state_age_min'] > 45:
                        if k in stalled:
                            continue
                        stalled.add(k)
                        event(f'STALL {k}: train_state.json not updated for {t["state_age_min"]} min at {t["steps"]} steps; stopping pid {t["pid"]} '
                              f'so the campaign resumes it from {t["latest_ckpt"]}')
                        stop_tree(t['pid'], RUNS[k].name)
            elif ph in ('P3_select', 'P4_final'):
                age = (time.time() - LOG.stat().st_mtime) / 60
                if age > 100:
                    event(f'STALL {ph}: campaign.log silent for {age:.0f} min; restarting the campaign (completed phases are kept)')
                    stop_tree(p.pid, 'campaign.py')
                    break
        rc = p.wait()
        st = status()
        if phase_now(st) == 'ALL DONE':
            event(f'campaign ALL DONE (rc {rc})')
            break
        tail = LOG.read_text(errors='replace').splitlines()[-60:]
        err = next((x for x in reversed(tail) if x.strip() and not x.startswith('20')), f'rc {rc}')
        (HERE / 'results' / f'supervisor_attempt_{attempts}.log').write_text('\n'.join(tail) + '\n')
        event(f'campaign attempt {attempts} exited rc {rc} in {phase_now(st)}: {err[:200]}')
        if attempts >= 3 or (err == last_err and rc != -signal.SIGTERM):
            event('giving up: ' + ('same error twice' if err == last_err else 'attempt limit') + '; writing the partial report')
            break
        last_err = err
        time.sleep(30)
    r = subprocess.run([PY, str(HERE / 'report_c.py')], cwd=str(HERE), capture_output=True, text=True, env=env)
    event(f'report_c.py rc {r.returncode}' + ('' if r.returncode == 0 else f': {r.stderr.strip().splitlines()[-1] if r.stderr.strip() else ""}'))
    event('supervisor exit')


if __name__ == '__main__':
    sys.exit(main())
