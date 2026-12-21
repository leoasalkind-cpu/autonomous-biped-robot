"""50 Hz loop timing fix checks (2026-12-08). NOTHING MOVES: --fake simulated bus and IMU only, run in a TEMPORARY COPY of the walker
(its own logs/; the real logs/ that the floor gate reads is never written).

  1 gc_hold / gc_release: automatic collection off while held (all threads), restored afterwards (also when it was already off),
    idempotent, release returns the collected count.
  2 one --fake rehearsal per controller type that shares ppo_loop (V13 composite: Clearance and Straight; V19 session; V17 stop;
    V17 turn): exit 0, per-tick timing rows for every tick, NO garbage-collector pass inside the loop, the held collection runs
    after the loop (gc_after_run), the rehearsal still occupies the bus for the full simulated wire time per batch (sleep instead
    of the old GIL-holding spin), overruns reported.

Run: python3 tests/test_tick_timing.py"""
import gc
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
RESULTS = []
WIRE_MS_8 = 8 * 10 * 10 / 115200 * 1000            # 8 move frames on the wire: 6.94 ms


def check(name, ok, detail=''):
    RESULTS.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ''), flush=True)


def gc_checks():
    from bluebot_deploy import tick_timing as TT
    was = gc.isenabled()
    gc.enable()
    TT.gc_hold()
    TT.gc_hold()                                    # idempotent
    off = not gc.isenabled()
    r = TT.gc_release()
    check('gc_hold: automatic collection off while held', off)
    check('gc_release: restored to enabled, returns the collection result', gc.isenabled() and isinstance(r, dict)
          and 'collected_objects' in r, str(r))
    check('gc_release without a hold: no-op (None)', TT.gc_release() is None)
    gc.disable()
    TT.gc_hold()
    TT.gc_release()
    check('gc_release keeps collection OFF if it was off before the hold', not gc.isenabled())
    (gc.enable if was else gc.disable)()


def shadow_copy(tmp):
    d = Path(tmp) / 'walker'
    d.mkdir()
    for f in list(HERE.glob('*.py')) + list(HERE.glob('*.json')):
        shutil.copy2(f, d / f.name)
    shutil.copytree(HERE / 'bluebot_deploy', d / 'bluebot_deploy', ignore=shutil.ignore_patterns('__pycache__'))
    (d / 'artifacts').symlink_to(HERE / 'artifacts')
    (d / 'logs').mkdir()
    (d / 'run').mkdir()
    return d


RUNS = [('V13 composite (Clearance)', ['--walker', 'v13_cl_clr_3500k', '--seconds', '5', '--command', '0.025']),
        ('V13 composite (Straight)', ['--walker', 'v13_cl_str_4000k', '--seconds', '5', '--command', '0.025']),
        ('V19 session', ['--walker', 'v19_sess_t17p50', '--seconds', '5', '--command', '0.025', '--script', '3:Stop_and_Stand']),
        ('V17 stop', ['--walker', 'v17_stop_hres_3500k', '--seconds', '8', '--command', '0.025', '--stop-at', '4']),
        ('V17 turn', ['--walker', 'v17_turn_k3_2500k', '--seconds', '12', '--command', '0.025', '--turn', 'left'])]


def launcher_checks(tmp):
    d = shadow_copy(tmp)
    env = dict(os.environ, XDG_RUNTIME_DIR=str(d / 'run'), BLUEBOT_CMD_FIFO=str(d / 'run' / 'cmd.fifo'), PYTHONDONTWRITEBYTECODE='1')
    for k in ('BLUEBOT_AGENT_STATUS', 'BLUEBOT_SERVO_STATUS', 'BLUEBOT_MOTION_ENABLE'):
        env.pop(k, None)
    real_logs = sorted(p.name for p in (HERE / 'logs').glob('*.json'))
    for name, argv in RUNS:
        before = set((d / 'logs').glob('*.json'))
        r = subprocess.run([sys.executable, 'ppo_suspended_test.py', '--fake', *argv], cwd=str(d), env=env, stdin=subprocess.DEVNULL,
                           capture_output=True, text=True, timeout=300)
        new = sorted(set((d / 'logs').glob('*.json')) - before)
        L = json.loads(new[-1].read_text()) if new else {}
        tt, T = L.get('tick_timing') or {}, L.get('ticks') or []
        bus = (L.get('summary') or {}).get('bus') or {}
        wc = (bus.get('write_call_ms') or {}).get('p50') or 0
        line = next((x for x in (r.stdout + r.stderr).splitlines() if x.startswith('TICK TIMING')), '')
        ok = (r.returncode == 0 and len(tt.get('rows', [])) == len(T) > 0 and tt.get('gc') == [] and isinstance(L.get('gc_after_run'), dict)
              and wc >= WIRE_MS_8 - 0.05 and 'Traceback' not in r.stdout + r.stderr and line)
        check(f'{name}: timing rows for all {len(T)} ticks, no GC pass in the loop, GC after the run, bus held {wc:.2f} ms per batch',
              ok, f"exit {r.returncode}, overruns {(L.get('ppo') or {}).get('overruns')}, reads/tick {bus.get('reads_per_tick') or 0:.2f}, "
                  f"gc_after_run {L.get('gc_after_run')}, {line[:90]}" + ('' if r.returncode == 0 else ' | ' + (r.stdout + r.stderr)[-300:]))
    check('the real logs/ folder (floor gate input) was not written', sorted(p.name for p in (HERE / 'logs').glob('*.json')) == real_logs)


def main():
    gc_checks()
    tmp = tempfile.mkdtemp(prefix='bluebot_tick_timing_')
    try:
        launcher_checks(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    n, ok = len(RESULTS), sum(RESULTS)
    print(f"\n{ok}/{n} passed: {'ALL TICK-TIMING TESTS PASSED' if ok == n else 'FAILURES'}")
    sys.exit(0 if ok == n else 1)


if __name__ == '__main__':
    main()
