#!/usr/bin/env python3
"""Command-line authorization for --floor and --home-only (2026-12-05). NO HARDWARE: every launcher run uses --fake (simulated
bus + IMU; motor output disabled). Runs in a THROW-AWAY COPY of this folder so no log (in particular no fake ppo_rehearsal log,
which the floor gate would trust) is written to the real logs/.

    python3 tests/test_cmdline_auth.py

Checks:
  1. floor + --hold-for-lowering, env + flag, stdin closed: no yes/no question, no code; plan says
     home suspended -> lower -> static check -> walk; the lowering prompt text; completes; torque off read back.
  2. floor with a WRONG env value: refused before anything is armed; no move frame written.
  3. floor without --enable-motion: rehearsal only (nothing armed, no move frames).
  4. --home-only, env + flag, stdin closed: no questions, no lowering stage, homing + read-back, torque off.
  5. static check refusal: fake IMU tilted 12.1 deg -> STATIC CHECK FAILED standing tilt 12.1 deg (> 10), torque off, no walking.
  6. hold_until_enter (real stdin path, fake=False): Enter -> returns; no Enter -> aborts after its timeout; EOF -> aborts.
  7. the suspended PPO test (neither --floor nor --home-only) still goes through the interactive checklist + code.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
W = 'v13_cl_str_4000k'
R = []


def check(name, cond, detail=''):
    R.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f' | {detail}' if detail and not cond else ''), flush=True)


CHILD = r'''
import math, os, runpy, sys
sys.path.insert(0, os.getcwd())
tilt = float(os.environ.get('T_TILT_DEG', '0'))
import bluebot_deploy.fakes as F
import bluebot_deploy.motor as M
if tilt:                              # tilt injected in the ROBOT frame (what the static check reads): pitch forward
    import bluebot_deploy.single_bus as SB
    _r = SB.SingleBusSensors.read
    def read(self, *a, **k):
        imu, servos = _r(self, *a, **k)
        if imu is not None:
            a_ = math.radians(tilt)
            imu = dict(imu, gravity_robot=[math.sin(a_), 0.0, -math.cos(a_)])
        return imu, servos
    SB.SingleBusSensors.read = read
asked = []
_arm = M.arm
def arm(*a, **k):                     # record whether the interactive checklist path is used at all
    asked.append('arm')
    print('INTERACTIVE_ARM_CALLED', flush=True)
    return _arm(*a, **k)
M.arm = arm
import motor_test
motor_test.arm = arm
sys.argv = ['ppo_suspended_test.py'] + sys.argv[1:]
runpy.run_path('ppo_suspended_test.py', run_name='__main__')
'''


def run(work, args, env_val='I_ACCEPT_THE_RISK', tilt=0.0, stdin=subprocess.DEVNULL):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', T_TILT_DEG=str(tilt))
    env.pop('BLUEBOT_MOTION_ENABLE', None)
    if env_val is not None:
        env['BLUEBOT_MOTION_ENABLE'] = env_val
    before = set((work / 'logs').glob('*.json'))
    p = subprocess.run([sys.executable, '-c', CHILD, '--walker', W, '--fake', '--fake-txn-ms', '2.8', *args], cwd=work, env=env,
                       stdin=stdin, capture_output=True, text=True, timeout=240)
    new = sorted(set((work / 'logs').glob('*.json')) - before)
    log = json.loads(new[-1].read_text()) if new else {}
    return p.stdout + p.stderr, log, p.returncode


def moves(log):
    return log.get('fake_move_frames', None)


def main():
    tmp = Path(tempfile.mkdtemp(prefix='cmdauth_'))
    work = tmp / 'launcher'
    shutil.copytree(SRC, work, ignore=shutil.ignore_patterns('logs', '__pycache__', 'trial_records'))
    (work / 'logs').mkdir()
    hw = json.loads((work / 'hardware_config.json').read_text())
    if not hw['imu'].get('frame_verified'):
        print('note: hardware_config frame_verified=false in this copy (fake runs skip that check)')
    FLOOR = ['--floor', '--floor-speed', '0.025', '--floor-seconds', '2', '--cover', 'both', '--mass-kg', '1.76']
    Q = ('CONFIRM', 'type yes', 'Type the code', 'INTERACTIVE_ARM_CALLED')

    out, log, rc = run(work, FLOOR + ['--hold-for-lowering', '--enable-motion'])
    check('1 floor+hold: no yes/no question, no code, interactive arm never called', not any(q in out for q in Q), out[-1500:])
    check('1 floor+hold: authorized by the command line', 'AUTHORIZED for this run by the command line' in out, out[-800:])
    check('1 floor+hold: plan reads suspend -> Enter 1 home -> lower -> Enter 2 static check -> walk',
          'pick up and suspend' in out and 'Enter 1: fresh joint + IMU checks, home' in out and '-> lower onto the start line' in out
          and 'Enter 2: static check' in out and '-> walk' in out, out[:1500])
    check('1 floor+hold: lowering prompt text',
          'Lower robot onto floor, then press Enter to start the static check.' in out, out[-1500:])
    check('1 floor+hold: completes (static check, walk, torque off read back)',
          'FLOOR TRIAL complete' in out and 'static check:' in out and 'all torque OFF' in out and rc == 0, out[-1500:])
    check('1 floor+hold: authorization recorded in the log',
          log.get('authorization', {}).get('method', '').startswith('command line') and log.get('mode') == 'ppo_floor', log.get('authorization'))

    out, log, rc = run(work, FLOOR + ['--hold-for-lowering', '--enable-motion'], env_val='yes')
    check('2 wrong env value: refused, nothing armed, no move frames',
          'Refused: set BLUEBOT_MOTION_ENABLE' in out and not log.get('commands_sent', {}).get('armed') and moves(log) in (0, None)
          and 'HOMING:' not in out, out[-1200:])

    out, log, rc = run(work, FLOOR + ['--hold-for-lowering'])
    check('3 no --enable-motion: rehearsal, nothing armed',
          'REHEARSAL' in out and log.get('mode') == 'ppo_rehearsal' and not log.get('commands_sent', {}).get('armed')
          and 'HOMING:' not in out, out[-1200:])

    out, log, rc = run(work, ['--home-only', '--enable-motion'])
    check('4 home-only: no questions, no lowering stage, completes with torque off',
          not any(q in out for q in Q) and 'Lower robot onto floor' not in out and 'HOMING TEST complete' in out
          and 'all torque OFF' in out and log.get('mode') == 'home_only' and rc == 0, out[-1500:])
    check('4 home-only: authorization recorded', log.get('authorization', {}).get('mode') == 'home_only', log.get('authorization'))

    out, log, rc = run(work, FLOOR + ['--hold-for-lowering', '--enable-motion'], tilt=12.1)
    sc = log.get('static_check', {})
    check('5 static check REFUSES at 12.1 deg tilt (limit 10)',
          'STATIC CHECK FAILED' in out and 'standing tilt 12.1 deg (> 10.0)' in out and 'walking:' not in out
          and 'FLOOR TRIAL complete' not in out and rc == 1, out[-1500:])
    check('5 refusal: torque off read back on all 8, no PPO ticks',
          'all torque OFF' in out and not log.get('ticks') and abs(sc.get('tilt_deg', 0) - 12.1) < 0.2, f"{sc} ticks={len(log.get('ticks', []))}")

    # 6. the Enter path itself (fake=False branch), with a stub run object; stdin is a pipe (not a tty)
    code = r'''
import sys, time, os
sys.path.insert(0, os.getcwd())
import bluebot_deploy.homing as H
H._imu_check = lambda *a, **k: (None, {})
class Run:
    home = None
    def stream(self, j, f, s, check=None):
        time.sleep(s)
t = time.monotonic()
try:
    H.hold_until_enter(Run(), max_s=float(sys.argv[1]), fake=False)
    print('RETURNED after %.1f s' % (time.monotonic() - t))
except RuntimeError as e:
    print('ABORTED:', e)
'''
    p = subprocess.Popen([sys.executable, '-c', code, '20'], cwd=work, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    import time
    time.sleep(1.2)
    p.stdin.write('\n')
    p.stdin.flush()
    o = p.communicate(timeout=30)[0]
    check('6 Enter after lowering -> static check starts', 'Lower robot onto floor, then press Enter' in o and 'RETURNED' in o, o)
    p = subprocess.Popen([sys.executable, '-c', code, '1.5'], cwd=work, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    p.wait(timeout=30)                         # stdin stays OPEN and silent: only the timeout can end the hold
    o = p.stdout.read()
    p.stdin.close()
    check('6 no Enter (input open, silent) -> abort after the timeout', 'ABORTED: not confirmed within 2 s' in o, o)
    p = subprocess.Popen([sys.executable, '-c', code, '20'], cwd=work, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    time.sleep(1.2)
    o = p.communicate(timeout=30)[0]          # closes stdin = EOF, no Enter
    check('6 input closed (EOF) is not an Enter -> abort', 'ABORTED: input closed while holding' in o, o)

    out, log, rc = run(work, ['--seconds', '1', '--command', '0.025', '--enable-motion'])
    check('7 suspended PPO test still uses the interactive checklist + code', 'INTERACTIVE_ARM_CALLED' in out, out[-1000:])

    shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{sum(R)}/{len(R)} passed: " + ('ALL COMMAND-LINE AUTH TESTS PASSED' if all(R) else 'SOME TESTS FAILED'))
    sys.exit(0 if all(R) else 1)


if __name__ == '__main__':
    main()
