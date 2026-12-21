"""Load-safe, incremental extraction of every real walker log into cache/<log>.json (READ-ONLY on the logs).

Safety for the walker (see the trial rules): the update refuses to start while a walker process is running or while
the walker's logs/ folder changed in the last QUIET_S seconds (a trial may be in progress), and it runs at nice 19.
It never opens the servo bus, the IMU or any device; it only reads finished JSON logs.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hwperf_extract as hx  # noqa: E402

LOGS = Path(os.path.expanduser('~/bluebot_walk_v13_ism330/logs'))
CACHE = HERE / 'cache'
QUIET_S = 120
MODES = ('ppo_floor_', 'ppo_rehearsal_', 'ppo_suspended_')
WALKER_PATTERNS = ('ppo_suspended_test.py', 'dry_run.py', 'motor_test.py', 'joint_check.py', 'bus_benchmark.py')


def walker_running():
    try:
        out = subprocess.run(['ps', '-eo', 'pid,args'], capture_output=True, text=True, timeout=5).stdout
    except Exception:
        return ['ps failed']
    me = str(os.getpid())
    return [ln.strip() for ln in out.splitlines()
            if any(p in ln for p in WALKER_PATTERNS) and not ln.strip().startswith(me)
            and 'grep' not in ln and 'hwperf' not in ln and 'shell-snapshots' not in ln]


def logs_quiet_for():
    newest = max((p.stat().st_mtime for p in LOGS.iterdir()), default=0)
    return time.time() - newest


def check_safe(force=False):
    procs = walker_running()
    if procs and not force:
        raise SystemExit('REFUSED: a walker / bus tool is running (a trial may be in progress):\n  ' + '\n  '.join(procs))
    q = logs_quiet_for()
    if q < QUIET_S and not force:
        raise SystemExit(f'REFUSED: the walker logs changed {q:.0f} s ago (< {QUIET_S} s): a trial may be in progress. '
                         'Run again when the session is over (or --force when you are sure nothing is running).')


def log_files():
    return sorted(p for p in LOGS.glob('*.json') if p.name.startswith(MODES))


def update(force=False, verbose=True):
    check_safe(force)
    try:
        os.nice(19)
    except OSError:
        pass
    CACHE.mkdir(exist_ok=True)
    done, skipped, failed = 0, 0, []
    for p in log_files():
        c = CACHE / p.name
        st = p.stat()
        key = {'size': st.st_size, 'mtime': st.st_mtime, 'v': hx.EXTRACT_VERSION}
        if c.exists():
            try:
                old = json.loads(c.read_text())
                if old.get('_key') == key:
                    skipped += 1
                    continue
            except ValueError:
                pass
        # a log that was written in the last QUIET_S seconds may be incomplete; leave it for the next update
        if time.time() - st.st_mtime < QUIET_S and not force:
            continue
        try:
            r = hx.extract(p)
        except Exception as e:  # one malformed log must not stop the report
            failed.append((p.name, repr(e)[:200]))
            r = {'file': p.name, 'error': repr(e)[:300]}
        if r is None:
            r = {'file': p.name, 'error': 'not a walker log dict'}
        r['_key'] = key
        c.write_text(json.dumps(r, separators=(',', ':')))
        done += 1
        if verbose and done % 20 == 0:
            print(f'  extracted {done} ...', flush=True)
        if done % 5 == 0:   # re-check between files: stop at once if a trial starts
            if walker_running() and not force:
                raise SystemExit('STOPPED: a walker started during the update; the cache is consistent, rerun later.')
    if verbose:
        print(f'extracted {done}, unchanged {skipped}, failed {len(failed)}')
        for f in failed:
            print('  FAILED', *f)
    return done, skipped, failed


def load_all():
    out = []
    for c in sorted(CACHE.glob('*.json')):
        try:
            out.append(json.loads(c.read_text()))
        except ValueError:
            pass
    return out


if __name__ == '__main__':
    update(force='--force' in sys.argv)
