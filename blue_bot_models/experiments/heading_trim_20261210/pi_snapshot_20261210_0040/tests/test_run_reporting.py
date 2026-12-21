"""Run-end reporting and FIFO listener shutdown checks (2026-12-08). NOTHING MOVES: no serial port, no IMU, synthetic records and
the --fake simulated bus only.

  1 FifoListener shutdown, idle (no writer ever) and right after a command / during an abort: no thread exception
    (was 'OSError: [Errno 9] Bad file descriptor' at os.read), the FIFO's read end closes at once (a late client is refused),
    the reader thread exits and frees its descriptor within 0.2 s, __exit__ never waits (it runs before TORQUE OFF), a descriptor
    number reused by the next open() is never read, nothing is dispatched after the run ended.
  2 gate counters / outcome texts (synthetic records): a genuine timing failure (completed run, overruns 3), an early safety
    abort with incomplete counters, a missing counter (unavailable) and a clean run. The gate's PASS / FAIL is compared with the
    previous formula for every case: fail closed is unchanged (an aborted run can never pass).
  3 launcher end to end (--fake) in a TEMPORARY COPY of the walker (its own logs/; the real logs/ that the floor gate reads is
    never written): a safety-aborted fake floor session and a completed fake rehearsal with a measured stale-feedback failure.

Run: python3 tests/test_run_reporting.py   (add --quick to skip part 3)"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
RESULTS = []


def check(name, ok, detail=''):
    RESULTS.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ''), flush=True)


def fd_target(fd):
    try:
        return os.readlink(f'/proc/self/fd/{fd}')
    except OSError:
        return None


# ---------------------------------------------------------------------------------------------------------------- 1 FIFO
def fifo_checks(tmp):
    from bluebot_deploy.commands import FifoListener, send
    errs = []
    old_hook = threading.excepthook
    threading.excepthook = lambda a: errs.append(f'{a.exc_type.__name__}: {a.exc_value}')

    class H:
        def __init__(self):
            self.got = []

        def dispatch(self, line, source):
            self.got.append((line, source))
            return True

    try:
        for mode in ('idle', 'after a command', 'during an abort'):
            n, slow_exit, not_closed, read_reused, late, accepted_late = 150, 0, 0, 0, 0, 0
            errs.clear()
            for i in range(n):
                p = Path(tmp) / f'fifo_{mode.replace(" ", "_")}_{i}'
                h = H()
                L = FifoListener(h, p)
                L.__enter__()
                fd = L._fd
                if mode != 'idle':
                    send('Stop_and_Stand', p)
                    time.sleep(0.004)
                try:
                    if mode == 'during an abort':
                        raise RuntimeError('SAFETY STOP: synthetic')
                except RuntimeError:
                    pass
                finally:
                    t0 = time.perf_counter()
                    L.__exit__(None, None, None)
                    if time.perf_counter() - t0 > 0.005:
                        slow_exit += 1
                # the next open() (the log writer, in the real abort path) may get the same descriptor number
                reuse = Path(tmp) / f'reuse_{i}'
                reuse.write_bytes(b'x' * 64)
                f = open(reuse, 'rb')
                if mode != 'idle':
                    try:
                        send('Walk_Forward', p)          # after the run: refused at once (ENXIO), as before the fix
                        accepted_late += 1
                    except OSError:
                        pass
                L._t.join(timeout=0.2)
                if L._t.is_alive() or fd_target(fd) is not None and fd_target(fd).endswith(p.name):
                    not_closed += 1
                if f.tell() != 0:
                    read_reused += 1
                f.close()
                if any(c.startswith('Walk_Forward') for c, _ in h.got):
                    late += 1
            check(f'FIFO shutdown {mode}: no thread exception in {n} cycles', not errs, '; '.join(sorted(set(errs)))[:200])
            check(f'FIFO shutdown {mode}: __exit__ returns at once (never delays TORQUE OFF)', slow_exit == 0, f'{slow_exit} slow')
            check(f'FIFO shutdown {mode}: reader closed the FIFO and exited within 0.2 s', not_closed == 0, f'{not_closed} not closed')
            check(f'FIFO shutdown {mode}: a reused descriptor number is never read', read_reused == 0, f'{read_reused} read')
            if mode != 'idle':
                check(f'FIFO shutdown {mode}: nothing dispatched after the run ended', late == 0, f'{late} late dispatches')
                check(f'FIFO shutdown {mode}: a client right after __exit__ is refused (no reader left)', accepted_late == 0,
                      f'{accepted_late} accepted')
        # still a working listener while the run lasts
        h = H()
        p = Path(tmp) / 'fifo_live'
        with FifoListener(h, p):
            send('Stop_and_Stand #abc', p)
            t0 = time.time()
            while not h.got and time.time() - t0 < 1.0:
                time.sleep(0.01)
        check('FIFO listener still delivers a command during the run', h.got == [('Stop_and_Stand #abc', 'agent')], str(h.got))
    finally:
        threading.excepthook = old_hook


# --------------------------------------------------------------------------------------------------- 2 gate and outcomes
def old_pass(log, bus_ok=True):
    """the gate formula before 2026-12-08 (counters from 'ppo' only, default 1 = fail)"""
    ppo = log.get('ppo', {})
    return bus_ok and ppo.get('stale_fault_ticks', 1) == 0 and ppo.get('overruns', 1) == 0


def fake_runner(log, n=100):
    ticks = [{'t': 0.02 * k, 'age_ms': [30.0] * 8, 'cpu_ms': {'obs': 1, 'infer': 2, 'safety': 1, 'log': 0.2},
              'q_meas': [0.0] * 8, 'q_cmd': [0.0] * 8} for k in range(n)]
    stats = {'reads_per_tick': 2.8, 'same_joint_read_gap_ms': {'max': 70.0}, 'bus_error': None}
    return SimpleNamespace(ticks=ticks, log=log, sensors=SimpleNamespace(stats=lambda ticks: stats), sm=None)


def gate_checks():
    import ppo_suspended_test as P
    abort = 'SAFETY STOP: floor: heading off by 20 deg > 20.0 (slip / spin)'
    cases = {
        'clean completed run': ({'ppo': {'overruns': 0, 'stale_fault_ticks': 0}, 'events': [],
                                 'ppo_counters': {'ticks': 100, 'overruns': 0, 'stale_fault_ticks': 0, 'complete': True}}, True),
        'genuine timing failure (completed, 3 overruns)': ({'ppo': {'overruns': 3, 'stale_fault_ticks': 0}, 'events': [],
                                                            'ppo_counters': {'ticks': 100, 'overruns': 3, 'stale_fault_ticks': 0, 'complete': True}}, False),
        'early safety abort, incomplete counters': ({'events': [{'event': 'STOPPED', 'reason': abort}],
                                                     'ppo_counters': {'ticks': 129, 'overruns': 0, 'stale_fault_ticks': 0, 'complete': False}}, False),
        'early abort with a stale fault': ({'events': [{'event': 'STOPPED', 'reason': 'SAFETY STOP: stale servo 6 (left_knee) 121 ms'}],
                                            'ppo_counters': {'ticks': 81, 'overruns': 0, 'stale_fault_ticks': 1, 'complete': False}}, False),
        'counters unavailable (old log / loop never ran)': ({'events': [{'event': 'STOPPED', 'reason': ''}]}, False),
    }
    for name, (log, want) in cases.items():
        s = P.summarize(fake_runner(log), rehearse=True)
        g = s['gate']
        check(f'gate {name}: {"PASS" if want else "FAIL"}', g['pass'] is want, json.dumps(g['checks']))
        check(f'gate {name}: same PASS/FAIL as the previous formula (fail closed unchanged)', g['pass'] == old_pass(log))
        ov, st = g['counters']['overruns'], g['counters']['stale_fault_ticks']
        txt = f"overruns {P.counter_text(ov)}; stale fault ticks {P.counter_text(st)}; PPO LOOP: {g['run_end']}"
        if 'timing failure' in name:
            ok = (P.counter_text(ov) == '3' and g['run_end'] == 'completed' and not g['checks']['no overruns']
                  and [k for k, v in g['checks'].items() if not v] == ['no overruns'])
        elif 'safety abort' in name or 'stale fault' in name:
            ok = ('counted until the run ended early' in P.counter_text(ov) and g['run_end'].startswith('safety abort: SAFETY STOP')
                  and not g['checks']['run completed (counters cover the whole run)'] and 'None' not in txt)
        elif 'unavailable' in name:
            ok = (ov['value'] is None and P.counter_text(ov) == 'unavailable (not recorded)' and not g['checks']['no overruns']
                  and not g['checks']['no stale-feedback fault ticks'] and g['run_end'].startswith('aborted: no reason recorded'))
        else:
            ok = P.counter_text(ov) == '0' and g['run_end'] == 'completed'
        check(f'report {name}: counter and run end text distinguish it', ok, txt)
    # session outcome texts
    seg = lambda kind, why, stop=None, end=None: {'kind': kind, 'why': why, 'start_session_t': 0.0, 'end_session_t': end,
                                                  'stop_log': stop or {}}
    o = P.session_outcome({'segments': [seg('walk', 'session start (Enter 2)', end=2.58)]}, [], False, abort)
    check('session: a safety-aborted walk no longer reads "no stop"', 'ENDED BY SAFETY ABORT at 2.58 s: ' + abort in o['text']
          and o['segments'][0]['ended_by'] == 'safety abort' and 'no stop' not in o['text'].replace('no stop request', ''), o['text'])
    o = P.session_outcome({'segments': [seg('walk', 'session start (Enter 2)', {'source': 'timer', 'request_t': 3.0, 'settle_s': 1.44}, 4.6),
                                        seg('walk', 'Walk_Forward (timer)', end=9.0)]}, [], True, 'no torque-off event')
    check('session: a scripted stop and a run that reached its end are told apart',
          'stop by timer (scripted --script / --stop-at) at 3.0 s' in o['text'] and 'no stop request (ran to the end of the run)' in o['text']
          and [d['ended_by'] for d in o['segments']] == ['scripted stop', 'end of run'], o['text'])
    o = P.session_outcome({'segments': [seg('walk', 'session start (Enter 2)', {'source': 'keyboard', 'request_t': 4.5, 'settle_s': None}, 5.0)]},
                          [], False, '')
    check('session: an operator stop followed by an abort (e.g. Ctrl+C) shows both',
          'stop by keyboard (operator) at 4.5 s' in o['text'] and 'ENDED BY ABORT at 5.0 s' in o['text'] and 'Ctrl+C' in o['text'], o['text'])


# ------------------------------------------------------------------------------------------------------ 3 launcher (--fake)
def shadow_copy(tmp):
    """the walker code in a temporary folder: its own logs/ (the real logs/ is never written), artifacts linked read-only"""
    d = Path(tmp) / 'walker'
    d.mkdir()
    for f in HERE.glob('*.py'):
        shutil.copy2(f, d / f.name)
    for f in HERE.glob('*.json'):
        shutil.copy2(f, d / f.name)
    shutil.copytree(HERE / 'bluebot_deploy', d / 'bluebot_deploy', ignore=shutil.ignore_patterns('__pycache__'))
    (d / 'artifacts').symlink_to(HERE / 'artifacts')
    (d / 'logs').mkdir()
    (d / 'run').mkdir()
    return d


def launcher_checks(tmp):
    d = shadow_copy(tmp)
    env = dict(os.environ, XDG_RUNTIME_DIR=str(d / 'run'), BLUEBOT_CMD_FIFO=str(d / 'run' / 'cmd.fifo'), PYTHONDONTWRITEBYTECODE='1')
    for k in ('BLUEBOT_AGENT_STATUS', 'BLUEBOT_SERVO_STATUS', 'BLUEBOT_MOTION_ENABLE'):
        env.pop(k, None)
    real_logs = sorted(p.name for p in (HERE / 'logs').glob('*.json'))
    py = sys.executable
    # a) safety-aborted fake floor session: a simulated servo stops replying at 1.5 s of walking -> stale-feedback SAFETY STOP
    def fake_run(argv):
        # a SIMULATED run only: on a Pi that is swapping, the first tick of a --fake run can stall past the 300 ms heartbeat
        # watchdog before the scenario under test begins (seen on the unmodified launcher too). That run is reported and repeated
        # (at most 3 attempts); nothing here ever repeats a real run.
        for attempt in range(3):
            r = subprocess.run([py, 'ppo_suspended_test.py', '--fake', *argv], cwd=str(d), env=env, stdin=subprocess.DEVNULL,
                               capture_output=True, text=True, timeout=240)
            out = r.stdout + r.stderr
            if 'STOPPED: watchdog: no heartbeat' not in out:
                return r, out
            print(f'  (fake run attempt {attempt + 1}: stopped by the heartbeat watchdog before the scenario began - environment; repeated)',
                  flush=True)
        return r, out

    r, out = fake_run(['--floor', '--hold-for-lowering', '--enable-motion', '--cover', 'fake test', '--mass-kg', '1.0', '--walker',
                       'v19_sess_t17p50', '--seconds', '15', '--command', '0.025', '--fake-dead-servo', '6', '--fake-dead-at', '1.5'])
    line = lambda key: next((x for x in out.splitlines() if key in x), '')
    check('launcher abort: exit 1 through the normal STOPPED path', r.returncode == 1 and 'STOPPED: SAFETY STOP: stale servo 6' in out, f'exit {r.returncode}')
    check('launcher abort: no FIFO shutdown traceback', 'Bad file descriptor' not in out and 'Traceback' not in out)
    check('launcher abort: counters say "counted until the run ended early", never None',
          'overruns None' not in out and 'stale fault ticks None' not in out and 'counted until the run ended early' in line('overruns'),
          line('overruns')[:120])
    check('launcher abort: PPO LOOP line names the safety abort', line('PPO LOOP:').startswith('PPO LOOP: safety abort: SAFETY STOP: stale servo 6'),
          line('PPO LOOP:'))
    check('launcher abort: gate FAIL lists the incomplete run', 'POWERED-PPO GATE: FAIL' in out
          and 'run completed (counters cover the whole run)' in line('| failed:'), line('| failed:')[-160:])
    check('launcher abort: SESSION text says ENDED BY SAFETY ABORT (not "no stop")', 'ENDED BY SAFETY ABORT' in line('SESSION:')
          and line('SESSION:').rstrip() != 'SESSION: #0 walk (session start (Enter 2)): no stop', line('SESSION:'))
    logs = sorted((d / 'logs').glob('ppo_floor_*.json'))
    L = json.loads(logs[-1].read_text()) if logs else {}
    g = (L.get('summary') or {}).get('gate') or {}
    check('launcher abort log: ppo_counters complete False, gate counters + run_end recorded, no "ppo" (not completed)',
          (L.get('ppo_counters') or {}).get('complete') is False and 'ppo' not in L and g.get('run_end', '').startswith('safety abort')
          and g.get('pass') is False, json.dumps({k: L.get(k) for k in ('ppo_counters',)}))
    # b) completed fake rehearsal with a dead servo: a MEASURED stale-feedback failure of a run that ran to its end
    r, out = fake_run(['--walker', 'v19_sess_t17p50', '--seconds', '6', '--command', '0.025', '--fake-dead-servo', '6', '--fake-dead-at', '1.5'])
    st = line('stale fault ticks')
    check('launcher rehearsal (completed, dead servo): measured stale fault ticks printed as a number', r.returncode == 0
          and st.split('stale fault ticks ')[-1].strip().isdigit() and int(st.split('stale fault ticks ')[-1]) > 0, st[-60:])
    check('launcher rehearsal: PPO LOOP completed, gate FAIL on the measured checks only',
          line('PPO LOOP:') == 'PPO LOOP: completed' and 'run completed' not in line('| failed:').split('| failed:')[-1]
          and 'no stale-feedback fault ticks' in line('| failed:').split('| failed:')[-1],
          line('| failed:')[-160:])
    check('launcher rehearsal: no FIFO shutdown traceback', 'Bad file descriptor' not in out and 'Traceback' not in out)
    check('the real logs/ folder (floor gate input) was not written', sorted(p.name for p in (HERE / 'logs').glob('*.json')) == real_logs)


def main():
    tmp = tempfile.mkdtemp(prefix='bluebot_run_reporting_')
    try:
        fifo_checks(tmp)
        gate_checks()
        if '--quick' not in sys.argv:
            launcher_checks(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    n, ok = len(RESULTS), sum(RESULTS)
    print(f"\n{ok}/{n} passed: {'ALL RUN-REPORTING TESTS PASSED' if ok == n else 'FAILURES'}")
    sys.exit(0 if ok == n else 1)


if __name__ == '__main__':
    main()
