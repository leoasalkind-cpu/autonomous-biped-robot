#!/usr/bin/env python3
"""Pause the running Walk V10 sequence WITHOUT losing a completed checkpoint, then verify that it stopped (Mac only; never touches the Pi).

    .venv/bin/python experiments/walk_v10/physical/v10_pause.py            # SAFE (default): wait for the running arm's next checkpoint to be
                                                                           # saved AND evaluated, then stop everything (0 trained steps lost)
    .venv/bin/python experiments/walk_v10/physical/v10_pause.py --now      # stop immediately; steps since the last saved checkpoint are lost
    .venv/bin/python experiments/walk_v10/physical/v10_pause.py --verify   # no stopping: process check + checkpoint integrity + steps at risk
    .venv/bin/python experiments/walk_v10/physical/v10_pause.py --status   # what WOULD be lost if stopped now (no stopping)

How V10 saves (v10/v10_train.py): every 500,000 steps the trainer writes checkpoint_<N>k.zip, then _vecnormalize.pkl, then _config.json,
evaluates that checkpoint against V9-D on the DEV seeds, appends the record to v10_state.json and best.json, and only then resumes
training. A resume (rerun the launch command) continues from the LATEST checkpoint_*.zip; DONE.json arms are skipped. So:
  * stopping right after a checkpoint record is written loses only the few seconds of training after it;
  * stopping at a random moment loses every step since the last saved checkpoint (up to 500k, ~6 min of training);
  * the only unsafe instant is inside the 1-2 s save itself (a truncated zip / missing .pkl). This tool never stops inside a save in
    SAFE mode, and in every mode the verify step moves an incomplete newest checkpoint to checkpoints/_incomplete_<stamp>/ so the
    resume falls back to the previous complete one (nothing is deleted).
Stopping order: run_v10.sh + its caffeinate first (so the sequence cannot start the next arm), then the trainer and every descendant
process it started (SubprocVecEnv / forkserver / evaluation pool workers), SIGTERM then SIGKILL after 20 s for survivors.
"""
import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
import zipfile
from pathlib import Path

PKG = Path(__file__).resolve().parents[3]
ARMS = ('A', 'B', 'C', 'D', 'E')
EVERY = 500_000
BUDGET = 7_500_000


def procs():
    out = subprocess.run(['ps', '-axo', 'pid=,ppid=,command='], capture_output=True, text=True).stdout
    rows = []
    for line in out.splitlines():
        p = line.strip().split(None, 2)
        if len(p) == 3:
            rows.append((int(p[0]), int(p[1]), p[2]))
    return rows


def v10_tree(token):
    """(sequence pids, trainer pids, all pids incl. descendants of either) for processes whose command line names this experiment."""
    rows = procs()
    me = os.getpid()
    parent = {p: pp for p, pp, _ in rows}
    mine, q = set(), me                                   # this process and its ancestors (the invoking shell) are never touched
    while q and q not in mine:
        mine.add(q)
        q = parent.get(q)

    def first(c):
        return os.path.basename(c.split()[0]) if c.split() else ''
    seq = [p for p, _, c in rows if p not in mine and f'{token}/run_v10.sh' in c and first(c) in ('bash', 'sh', 'caffeinate')]
    work = [p for p, _, c in rows if p not in mine and f'{token}/v10/' in c and first(c).startswith('python')]
    kids = {}
    for p, pp, _ in rows:
        kids.setdefault(pp, []).append(p)
    allp, stack = set(), list(seq + work)
    while stack:
        p = stack.pop()
        if p in allp or p in mine:
            continue
        allp.add(p)
        stack.extend(kids.get(p, []))
    cmd = {p: c for p, _, c in rows}
    return seq, work, sorted(allp), cmd


def running_arm(cmd, pids):
    for p in pids:
        m = re.search(r'v10_train\.py --branch ([A-E])', cmd.get(p, ''))
        if m:
            return m.group(1)
    for p in pids:
        if 'v10_final.py' in cmd.get(p, ''):
            return 'final'
    return None


def ck_steps(p):
    return int(re.findall(r'checkpoint_(\d+)k', p.name)[-1]) * 1000


def complete(stem):
    """a checkpoint is recoverable when its zip is a valid archive with the policy inside and the reward normaliser + config exist."""
    z, pkl, cfg = Path(str(stem) + '.zip'), Path(str(stem) + '_vecnormalize.pkl'), Path(str(stem) + '_config.json')
    why = []
    try:
        with zipfile.ZipFile(z) as f:
            names = set(f.namelist())
            bad = f.testzip()
        if 'policy.pth' not in names or 'data' not in names:
            why.append('zip lacks policy.pth / data')
        if bad:
            why.append(f'zip member {bad} corrupt')
    except Exception as ex:                               # noqa: BLE001
        why.append(f'zip unreadable: {ex.__class__.__name__}')
    for p in (pkl, cfg):
        if not p.exists() or p.stat().st_size == 0:
            why.append(f'missing {p.name}')
    if pkl.exists():
        try:
            import pickle
            with open(pkl, 'rb') as fh:
                pickle.load(fh)
        except Exception as ex:                           # noqa: BLE001
            why.append(f'{pkl.name} unreadable: {ex.__class__.__name__}')
    return not why, why


def last_trained_steps(run_dir):
    """the most recent training step seen in the episode log (an episode ends every <= ~10 s of simulated time per worker)."""
    f = run_dir / 'episodes_train.csv'
    if not f.exists():
        return None
    with open(f, 'rb') as fh:
        fh.seek(0, 2)
        size = fh.tell()
        fh.seek(max(0, size - 4096))
        tail = fh.read().decode(errors='ignore').strip().splitlines()
    for line in reversed(tail):
        try:
            return int(line.split(',')[0])
        except ValueError:
            continue
    return None


def arm_status(runs, a):
    d = runs / f'v10_{a}'
    if not d.exists():
        return {'arm': a, 'state': 'not started'}
    cks = sorted(d.glob('checkpoints/checkpoint_*k.zip'), key=ck_steps)
    st = json.loads((d / 'v10_state.json').read_text()) if (d / 'v10_state.json').exists() else {}
    evaluated = {c['checkpoint']: c for c in st.get('checkpoints', [])}
    latest_ok, incomplete = None, []
    for z in reversed(cks):
        ok, why = complete(str(z)[:-4])
        if ok:
            latest_ok = z
            break
        incomplete.append({'checkpoint': z.stem, 'why': why})
    best = json.loads((d / 'best.json').read_text()) if (d / 'best.json').exists() else None
    trained = last_trained_steps(d)
    out = {'arm': a, 'state': 'DONE' if (d / 'DONE.json').exists() else 'partial', 'n_checkpoints': len(cks),
           'latest_complete': latest_ok.stem if latest_ok else None, 'latest_complete_steps': ck_steps(latest_ok) if latest_ok else 0,
           'latest_complete_evaluated': bool(latest_ok and latest_ok.stem in evaluated),
           'incomplete_newer': incomplete, 'best': best, 'trained_steps_seen': trained, 'n_evaluated': len(evaluated)}
    if out['state'] == 'partial' and trained is not None:
        out['steps_at_risk'] = max(0, trained - out['latest_complete_steps'])
    return out


def quarantine(runs, stamp):
    moved = []
    for a in ARMS:
        d = runs / f'v10_{a}'
        if not d.exists() or (d / 'DONE.json').exists():
            continue
        cks = sorted(d.glob('checkpoints/checkpoint_*k.zip'), key=ck_steps)
        for z in reversed(cks):
            stem = str(z)[:-4]
            ok, why = complete(stem)
            if ok:
                break
            q = d / 'checkpoints' / f'_incomplete_{stamp}'
            q.mkdir(exist_ok=True)
            for suf in ('.zip', '_vecnormalize.pkl', '_config.json'):
                p = Path(stem + suf)
                if p.exists():
                    p.rename(q / p.name)
            moved.append({'arm': a, 'checkpoint': z.stem, 'why': why, 'moved_to': str(q.relative_to(PKG)) if PKG in q.parents else str(q)})
    return moved


def report(runs, token, stamp=None, fix=False):
    seq, work, allp, cmd = v10_tree(token)
    st = [arm_status(runs, a) for a in ARMS]
    moved = quarantine(runs, stamp) if (fix and not allp) else []
    if moved:
        st = [arm_status(runs, a) for a in ARMS]
    print(f"V10 processes running: {len(allp)}" + (f"  (pids {allp})" if allp else '  -> STOPPED (no run_v10.sh, trainer, worker or caffeinate left)'))
    for s in st:
        if s['state'] == 'not started':
            print(f"  V10-{s['arm']}: not started")
            continue
        b = s['best']
        risk = f", trained steps seen {s['trained_steps_seen']:,} -> {s.get('steps_at_risk', 0):,} steps after the latest complete checkpoint" if s['state'] == 'partial' and s['trained_steps_seen'] else ''
        print(f"  V10-{s['arm']}: {s['state']:7s} | latest complete {s['latest_complete']} ({'evaluated' if s['latest_complete_evaluated'] else 'NOT yet evaluated - the resume evaluates it first'})"
              f"{risk} | best (existing rule) {b['checkpoint'] if b else None} score10 {b['score'] if b else float('nan'):.3f}"
              + (f" | INCOMPLETE newer files: {s['incomplete_newer']}" if s['incomplete_newer'] else ''))
    for m in moved:
        print(f"  moved incomplete {m['checkpoint']} of V10-{m['arm']} -> {m['moved_to']} ({'; '.join(m['why'])}); the resume uses the previous complete checkpoint")
    return allp, st


def stop(token):
    seq, work, allp, cmd = v10_tree(token)
    for sig, label in ((signal.SIGTERM, 'SIGTERM'),):
        for p in seq:                                    # the sequence first: it must not launch the next arm
            try:
                os.kill(p, sig)
            except ProcessLookupError:
                pass
        time.sleep(0.5)
        for p in allp:
            try:
                os.kill(p, sig)
            except ProcessLookupError:
                pass
    t0 = time.time()
    while time.time() - t0 < 20:
        left = [p for p in allp if _alive(p)]
        if not left:
            break
        time.sleep(0.5)
    left = [p for p in allp if _alive(p)]
    for p in left:
        try:
            os.kill(p, signal.SIGKILL)
        except ProcessLookupError:
            pass
    time.sleep(0.5)
    return allp, left


def _alive(p):
    try:
        os.kill(p, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        out = subprocess.run(['ps', '-o', 'stat=', '-p', str(p)], capture_output=True, text=True).stdout.strip()
        return bool(out) and not out.startswith('Z')
    except Exception:                                    # noqa: BLE001
        return True


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument('--now', action='store_true', help='stop immediately (loses the steps since the last saved checkpoint)')
    g.add_argument('--verify', action='store_true', help='do not stop anything: report processes, checkpoints, steps at risk; fix an incomplete newest checkpoint if stopped')
    g.add_argument('--status', action='store_true', help='do not stop anything: report what a stop now would lose')
    ap.add_argument('--runs', default=str(PKG / 'experiments' / 'walk_v10' / 'runs'))
    ap.add_argument('--token', default='walk_v10', help='(tests only) process-name token')
    ap.add_argument('--max-wait-min', type=float, default=25.0, help='SAFE mode: give up waiting after this long and stop anyway')
    ap.add_argument('--poll-s', type=float, default=5.0)
    a = ap.parse_args()
    runs = Path(a.runs)
    stamp = time.strftime('%Y%m%d_%H%M%S')
    if a.verify or a.status:
        allp, _ = report(runs, a.token, stamp, fix=a.verify)
        sys.exit(0)
    seq, work, allp, cmd = v10_tree(a.token)
    if not allp:
        print('V10 is not running - nothing to stop.')
        report(runs, a.token, stamp, fix=True)
        return
    arm = running_arm(cmd, allp)
    print(f"[{time.strftime('%H:%M:%S')}] V10 running: {'arm ' + arm if arm and arm != 'final' else arm or 'sequence (between arms)'}; processes {len(allp)}")
    if not a.now and arm in ARMS:
        sf = runs / f'v10_{arm}' / 'v10_state.json'
        n0 = len(json.loads(sf.read_text()).get('checkpoints', [])) if sf.exists() else 0
        s = arm_status(runs, arm)
        nxt = (s['latest_complete_steps'] // EVERY + 1) * EVERY
        print(f"  SAFE pause: waiting for checkpoint_{nxt // 1000}k of V10-{arm} to be saved and evaluated (trained steps seen {s['trained_steps_seen']:,}; "
              f"~{max(0, nxt - (s['trained_steps_seen'] or 0)) / 1370 / 60:.1f} min of training + ~1.5 min evaluation). Ctrl-C to cancel (nothing is stopped).", flush=True)
        t0 = time.time()
        while True:
            time.sleep(a.poll_s)
            if (runs / f'v10_{arm}' / 'DONE.json').exists():
                print(f"  V10-{arm} finished its budget (DONE.json) while waiting.", flush=True)
                seq2, work2, all2, cmd2 = v10_tree(a.token)
                arm2 = running_arm(cmd2, all2)
                if arm2 in ARMS and arm2 != arm:
                    print(f"  the sequence has started V10-{arm2}; stopping now (its few steps so far are not checkpointed; on resume it restarts from its own start).")
                break
            n = len(json.loads(sf.read_text()).get('checkpoints', [])) if sf.exists() else 0
            if n > n0:
                time.sleep(1.0)                             # state + monitor.csv are written together; let the write finish
                print(f"  [{time.strftime('%H:%M:%S')}] new checkpoint record written for V10-{arm}; stopping now.", flush=True)
                break
            if not v10_tree(a.token)[2]:
                print('  V10 exited by itself while waiting.')
                break
            if time.time() - t0 > a.max_wait_min * 60:
                print(f"  waited {a.max_wait_min} min without a new checkpoint record; stopping anyway (see steps at risk below).", flush=True)
                break
    else:
        s = arm_status(runs, arm) if arm in ARMS else None
        if s and s.get('steps_at_risk') is not None:
            print(f"  --now: about {s['steps_at_risk']:,} trained steps after {s['latest_complete']} will be lost (they are retrained on resume).")
    allp, left = stop(a.token)
    print(f"[{time.strftime('%H:%M:%S')}] sent SIGTERM to {len(allp)} processes" + (f"; SIGKILL to {left} survivors" if left else ''))
    time.sleep(1.0)
    print('--- verification')
    allp2, st = report(runs, a.token, stamp, fix=True)
    print('Resume later with the unchanged launch command (finished arms skipped; an unfinished arm continues from its latest complete checkpoint):')
    print('  cd ~/BlueBot-turning-20261127/BlueBot_models_20261123')
    print('  nohup caffeinate -i -m -s bash experiments/walk_v10/run_v10.sh >> experiments/walk_v10/runs/v10_sequence.log 2>&1 &')
    sys.exit(1 if allp2 else 0)


if __name__ == '__main__':
    main()
