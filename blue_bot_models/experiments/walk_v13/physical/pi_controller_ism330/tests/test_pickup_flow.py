#!/usr/bin/env python3
"""Floor trial with pickup after IMU calibration (2026-12-05). NO HARDWARE: every launcher run is --fake (simulated servo
bus + IMU, motor output disabled) with --fake-stdin so the two Enter pauses are driven through a pipe exactly like a
keyboard. Runs in a THROW-AWAY COPY of this folder (no log reaches the real logs/).

    python3 tests/test_pickup_flow.py

Markers printed by the instrumented child: IMU_READER_CREATED (IMU reader constructed = start-up calibration),
IMU_THREAD_START (IMU sampling thread started), FIRST_MOVE_FRAME (first servo move frame written to the fake port).
"""
import json
import os
import queue
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
W = 'v13_cl_str_4000k'
R = []
P1 = 'Suspend Blue Bot with its feet clear, then press Enter to home.'
P2 = 'Lower robot onto floor, then press Enter to start the static check.'
CAL = 'IMU calibrated — you can pick up Blue Bot now.'


def check(name, cond, detail=''):
    R.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f' | {detail}' if detail and not cond else ''), flush=True)


CHILD = r'''
import math, os, runpy, sys
sys.path.insert(0, os.getcwd())
import bluebot_deploy.fakes as F
import bluebot_deploy.single_bus as SB
_init = F.FakeIMUReader.__init__
def init(self, *a, **k):
    print('IMU_READER_CREATED', flush=True)
    _init(self, *a, **k)
F.FakeIMUReader.__init__ = init
_read = F.FakeIMUReader.read
FAIL = os.environ.get('T_IMU_FAIL_FILE')
def read(self, *a, **k):
    if FAIL and os.path.exists(FAIL):
        raise OSError('simulated IMU loss')
    return _read(self, *a, **k)
F.FakeIMUReader.read = read
_start = SB.SingleBusSensors.start
def start(self):
    print('IMU_THREAD_START', flush=True)
    return _start(self)
SB.SingleBusSensors.start = start
tilt = float(os.environ.get('T_TILT_DEG', '0'))
if tilt:
    _r = SB.SingleBusSensors.read
    def sread(self, *a, **k):
        imu, servos = _r(self, *a, **k)
        if imu is not None:
            a_ = math.radians(tilt)
            imu = dict(imu, gravity_robot=[math.sin(a_), 0.0, -math.cos(a_)])
        return imu, servos
    SB.SingleBusSensors.read = sread
_w = F.FakeHiwonderPort.write
def write(self, data):
    n = len(self.written)
    out = _w(self, data)
    if not getattr(self, '_moved', False) and any(len(f) > 4 and f[4] == 1 for f in self.written[n:]):
        self._moved = True
        print('FIRST_MOVE_FRAME', flush=True)
    return out
F.FakeHiwonderPort.write = write
sys.argv = ['ppo_suspended_test.py'] + sys.argv[1:]
runpy.run_path('ppo_suspended_test.py', run_name='__main__')
'''

FLOOR = ['--enable-motion', '--floor', '--floor-speed', '0.025', '--floor-seconds', '2', '--hold-for-lowering', '--cover', 'both',
         '--mass-kg', '1.76', '--fake-stdin']


class Child:
    def __init__(self, work, args, env_extra=None, env_val='I_ACCEPT_THE_RISK'):
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1', **(env_extra or {}))
        env.pop('BLUEBOT_MOTION_ENABLE', None)
        if env_val is not None:
            env['BLUEBOT_MOTION_ENABLE'] = env_val
        self.work = work
        self.before = set((work / 'logs').glob('*.json'))
        self.p = subprocess.Popen([sys.executable, '-c', CHILD, '--walker', W, '--fake', '--fake-txn-ms', '2.8', *args], cwd=work,
                                  env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.lines, self.q = [], queue.Queue()
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self):
        for line in self.p.stdout:
            self.q.put(line.rstrip('\n'))
        self.q.put(None)

    def wait_for(self, text, timeout=60):
        t0 = time.monotonic()
        for ln in self.lines:
            if text in ln:
                return True
        while time.monotonic() - t0 < timeout:
            try:
                ln = self.q.get(timeout=0.2)
            except queue.Empty:
                continue
            if ln is None:
                return False
            self.lines.append(ln)
            if text in ln:
                return True
        return False

    def drain(self, seconds):
        t0 = time.monotonic()
        while time.monotonic() - t0 < seconds:
            try:
                ln = self.q.get(timeout=0.1)
            except queue.Empty:
                continue
            if ln is None:
                break
            self.lines.append(ln)

    def enter(self):
        self.p.stdin.write('\n')
        self.p.stdin.flush()

    def finish(self, timeout=120):
        try:
            self.p.stdin.close()
        except OSError:
            pass
        self.p.wait(timeout=timeout)
        self.wait_for('\x00never', timeout=2)
        new = sorted(set((self.work / 'logs').glob('*.json')) - self.before)
        self.log = json.loads(new[-1].read_text()) if new else {}
        self.out = '\n'.join(self.lines)
        return self

    def idx(self, text):
        return next((i for i, ln in enumerate(self.lines) if text in ln), None)


def no_move_before(c, text):
    m, t = c.idx('FIRST_MOVE_FRAME'), c.idx(text)
    return t is not None and (m is None or m > t)


def main():
    tmp = Path(tempfile.mkdtemp(prefix='pickup_'))
    work = tmp / 'launcher'
    shutil.copytree(SRC, work, ignore=shutil.ignore_patterns('logs', '__pycache__', 'trial_records', 'backup_*'))
    (work / 'logs').mkdir()
    fail = str(tmp / 'imu_fail')

    # A. happy path: exactly two Enter pauses
    c = Child(work, FLOOR)
    ok1 = c.wait_for(P1)
    c.drain(3.0)                                                  # it must WAIT here (no auto-continue, nothing moves)
    waited = not any('HOMING:' in ln for ln in c.lines) and 'FIRST_MOVE_FRAME' not in '\n'.join(c.lines)
    c.enter()
    ok2 = c.wait_for(P2)
    c.drain(2.0)
    held = 'static check:' not in '\n'.join(c.lines)
    c.enter()
    c.wait_for('FLOOR TRIAL complete')
    c.finish()
    o = c.out
    check('A calibration message, then pause 1', ok1 and c.idx(CAL) is not None and c.idx(CAL) < c.idx(P1), o[:1500])
    check('A IMU reader created once (calibration at launch) and IMU thread started once, before the calibration message',
          o.count('IMU_READER_CREATED') == 1 and o.count('IMU_THREAD_START') == 1 and c.idx('IMU_THREAD_START') < c.idx(CAL), o[:800])
    check('A pause 1 waits for Enter: no homing, no move frame for 3 s', waited)
    check('A no move frame before Enter 1; fresh joint readings (HOMING PLAN) and fresh IMU after Enter 1',
          no_move_before(c, P1) and c.idx('HOMING PLAN') > c.idx(P1) and c.idx('fresh IMU:') > c.idx(P1), o[-2500:])
    check('A homing verified, then pause 2 holds the crouch until Enter (no static check before it)',
          ok2 and held and c.idx('HOMING VERIFIED') < c.idx(P2), o[-2000:])
    check('A static check after Enter 2, walk, torque off read back, complete',
          c.idx('static check:') > c.idx(P2) and 'walking:' in o and 'FLOOR TRIAL complete' in o and 'all torque OFF' in o
          and c.p.returncode == 0, o[-1500:])
    check('A exactly two Enter prompts, no yes/no questions, no code',
          sum('press Enter' in ln for ln in c.lines) == 2 and not any(q in o for q in ('CONFIRM', 'type yes', 'Type the code')), o)
    ic = c.log.get('imu_continuity', {})
    check('A IMU continuous since calibration (logged; longest gap < 250 ms)',
          'IMU stream continuous since calibration: yes' in o and ic.get('max_gap_ms', 1e9) < 250 and ic.get('checks', 0) > 10, ic)
    check('A log has calibration, both Enter times and the authorization',
          all(k in c.log for k in ('imu_calibration', 'enter_home', 'enter_pressed', 'authorization')), list(c.log))

    # B/C/D. cancel at pause 1: Ctrl+C, closed input, IMU loss -> nothing powered, nothing moves
    c = Child(work, FLOOR)
    c.wait_for(P1)
    c.p.send_signal(signal.SIGINT)
    c.finish()
    check('B Ctrl+C at pause 1: stopped, never armed, no move frame',
          'STOPPED' in c.out and not c.log.get('commands_sent', {}).get('armed') and 'FIRST_MOVE_FRAME' not in c.out
          and 'HOMING:' not in c.out, c.out[-800:])
    c = Child(work, FLOOR)
    c.wait_for(P1)
    c.finish()                                                     # closes stdin (EOF)
    check('C input closed at pause 1: aborted, never armed, no move frame',
          'input closed while waiting' in c.out and 'FIRST_MOVE_FRAME' not in c.out and 'HOMING:' not in c.out, c.out[-800:])
    c = Child(work, FLOOR, {'T_IMU_FAIL_FILE': fail})
    c.wait_for(P1)
    Path(fail).touch()
    c.wait_for('STOPPED', 20)
    c.finish()
    os.remove(fail)
    check('D IMU stream lost during pause 1: abort with the set-down / recalibrate instruction; nothing moves',
          'IMU stream lost' in c.out and 'fresh IMU calibration' in c.out and 'FIRST_MOVE_FRAME' not in c.out
          and 'HOMING:' not in c.out, c.out[-800:])

    # E/F/G. cancel at pause 2 (homed, holding): Ctrl+C, closed input, IMU loss -> torque off, no walking
    for tag, act in (('E Ctrl+C', 'sigint'), ('F input closed', 'eof'), ('G IMU stream lost', 'imu')):
        c = Child(work, FLOOR, {'T_IMU_FAIL_FILE': fail})
        c.wait_for(P1)
        c.enter()
        c.wait_for(P2)
        c.drain(0.7)
        if act == 'sigint':
            c.p.send_signal(signal.SIGINT)
        elif act == 'imu':
            Path(fail).touch()
            c.wait_for('STOPPED', 20)
        c.finish()
        if os.path.exists(fail):
            os.remove(fail)
        extra = ('fresh IMU calibration' in c.out) if act == 'imu' else (act != 'eof' or 'input closed while holding' in c.out)
        check(f'{tag} at pause 2: stopped, torque off read back, no static check, no walking',
              'STOPPED' in c.out and 'all torque OFF' in c.out and 'walking:' not in c.out and 'static check:' not in c.out
              and extra, c.out[-1200:])

    # H. 12.1 deg static-check refusal in this flow
    c = Child(work, FLOOR, {'T_TILT_DEG': '12.1'})
    c.wait_for(P1)
    c.enter()
    c.wait_for(P2)
    c.enter()
    c.wait_for('STOPPED')
    c.finish()
    check('H static check refuses at 12.1 deg after Enter 2: no walking, torque off',
          'STATIC CHECK FAILED: standing tilt 12.1 deg (> 10.0)' in c.out and 'walking:' not in c.out and 'all torque OFF' in c.out,
          c.out[-1200:])

    # I. wrong env value: refused before calibration message / pauses
    c = Child(work, FLOOR, env_val='yes').finish()
    check('I wrong env value: refused before the calibration message, no pause, no move frame',
          'Refused: set BLUEBOT_MOTION_ENABLE' in c.out and CAL not in c.out and P1 not in c.out and 'FIRST_MOVE_FRAME' not in c.out,
          c.out[-800:])

    # J. unit checks: continuity monitor detects restart / re-calibration / thread stop / gap; pause-1 timeout
    code = r'''
import sys, os, time, threading, collections
sys.path.insert(0, os.getcwd())
import numpy as np
from bluebot_deploy.pickup import ImuContinuity, ImuStreamLost, wait_for_enter
class Rd:
    def __init__(s): s.bias = np.array([0.01, 0.0, -0.02]); s.startup = {'samples': 208}
class S:
    def __init__(s):
        s.imu, s.imu_trace, s._run = Rd(), collections.deque(maxlen=1000), True
        s.ok = True
        s._threads = [threading.Thread(target=s.loop, daemon=True, name='imu')]; s._threads[0].start()
    def loop(s):
        while s._run:
            t = time.monotonic(); s.imu_trace.append((t, t + 0.002, 'ok' if s.ok else 'read_error:OSError', {})); time.sleep(0.01)
def run(name, mutate):
    s = S(); time.sleep(0.05); c = ImuContinuity(s); time.sleep(0.1); c.check()
    mutate(s); time.sleep(0.4)
    try:
        c.check('unit'); print(name, 'NOT DETECTED')
    except ImuStreamLost as e:
        print(name, 'DETECTED', 'fresh IMU calibration' in str(e))
    s._run = False
run('replaced', lambda s: setattr(s, 'imu', Rd()))
run('recalibrated', lambda s: setattr(s.imu, 'bias', np.array([0.02, 0.0, 0.0])))
run('thread_stopped', lambda s: setattr(s, '_run', False))
def restart(s):
    s._run = False; time.sleep(0.05); s._run = True
    s._threads = [threading.Thread(target=s.loop, daemon=True, name='imu')]; s._threads[0].start()
run('thread_restarted', restart)
run('read_errors_300ms', lambda s: setattr(s, 'ok', False))
s = S(); time.sleep(0.05); c = ImuContinuity(s); time.sleep(1.0); c.check(); print('healthy_1s OK', round(c.max_seen_gap * 1000))
s._run = False
r, w = os.pipe()
sys.stdin = os.fdopen(r)
try:
    wait_for_enter('prompt', 0.5)
    print('timeout NOT ENFORCED')
except RuntimeError as e:
    print('timeout ABORTED', 'not confirmed within' in str(e))
'''
    p = subprocess.run([sys.executable, '-c', code], cwd=work, capture_output=True, text=True, timeout=60)
    o = p.stdout + p.stderr
    for nm in ('replaced', 'recalibrated', 'thread_stopped', 'thread_restarted', 'read_errors_300ms'):
        check(f'J continuity monitor detects IMU {nm} (with the recalibration instruction)', f'{nm} DETECTED True' in o, o)
    check('J healthy stream passes the monitor', 'healthy_1s OK' in o, o)
    check('J pause timeout aborts', 'timeout ABORTED True' in o, o)

    # K. unchanged modes: rehearsal with --hold-for-lowering, and --home-only
    c = Child(work, [a for a in FLOOR if a != '--enable-motion']).finish()
    check('K rehearsal (no --enable-motion) unchanged: no calibration message, no pause, nothing armed',
          'REHEARSAL' in c.out and CAL not in c.out and P1 not in c.out and not c.log.get('commands_sent', {}).get('armed')
          and 'FIRST_MOVE_FRAME' not in c.out, c.out[-800:])
    c = Child(work, ['--home-only', '--enable-motion']).finish()
    check('K --home-only unchanged: no pause, homes and turns torque off', 'HOMING TEST complete' in c.out and P1 not in c.out
          and 'press Enter' not in c.out and 'all torque OFF' in c.out, c.out[-800:])

    shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{sum(R)}/{len(R)} passed: " + ('ALL PICKUP-FLOW TESTS PASSED' if all(R) else 'SOME TESTS FAILED'))
    sys.exit(0 if all(R) else 1)


if __name__ == '__main__':
    main()
