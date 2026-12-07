#!/usr/bin/env python3
"""Motor-layer safety tests with a SIMULATED bus (Mac or Pi, no hardware).

    python3 tests/test_motor.py
"""
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from bluebot_deploy.fakes import FakeHiwonderPort  # noqa: E402
from bluebot_deploy.motor import (MotionGuard, MotionWindows, MotorBus, Watchdog, frame, move_frame,  # noqa: E402
                                  stop_frame, unload_frame)
from bluebot_deploy.servo_map import ServoMap  # noqa: E402

OK = []


def check(name, cond, detail=''):
    OK.append(bool(cond))
    print(f'[{"PASS" if cond else "FAIL"}] {name} {detail}')


def main():
    cfg = json.loads((HERE / 'artifacts' / 'deploy_config.json').read_text())
    hw = json.loads((HERE / 'hardware_config.json').read_text())
    sm = ServoMap(cfg)
    win = MotionWindows(sm)
    home = {int(i): int(c) for i, c in zip(sm.ids, np.rint(sm.rad_to_counts(cfg['home_rad'])))}

    class Sink:
        def __init__(self):
            self.sent = []

        def write(self, b):
            self.sent.append(b)

    g = MotionGuard(Sink(), win)

    def passes(f):
        try:
            g.write(f)
            return True
        except PermissionError:
            return False

    lo1, hi1 = win.by_id[1]
    check('move inside the window passes', passes(move_frame(1, (lo1 + hi1) // 2, 100)))
    check('move outside the window blocked', not passes(move_frame(1, hi1 + 1, 100)) and not passes(move_frame(1, lo1 - 1, 100)))
    check('move time < 20 ms or > 3 s blocked', not passes(move_frame(1, lo1 + 5, 0)) and not passes(move_frame(1, lo1 + 5, 5000)))
    check('broadcast ID 254 blocked', not passes(move_frame(254, 500, 100)) and not passes(unload_frame(254)))
    config_writes = {'ID write (13)': frame(1, 13, b'\x02'), 'offset adjust (17)': frame(1, 17, b'\x05'),
                     'offset write (18)': frame(1, 18), 'angle limit (20)': frame(1, 20, b'\x00\x00\xe8\x03'),
                     'vin limit (22)': frame(1, 22, b'\x00\x00\x00\x00'), 'mode (29)': frame(1, 29, b'\x01\x00\x00\x00'),
                     'load (31, 1)': frame(1, 31, b'\x01'), 'move start (11)': frame(1, 11),
                     'move-time-wait (7)': frame(1, 7, b'\xf4\x01\xe8\x03'), 'stop with params (12)': frame(1, 12, b'\x00')}
    blocked = {k: not passes(f) for k, f in config_writes.items()}
    check('every configuration / other write blocked', all(blocked.values()), json.dumps(blocked))
    check('unload (torque off) passes for IDs 1-8', all(passes(unload_frame(i)) for i in range(1, 9)))
    check('MOVE_STOP passes for IDs 1-8 (part of the dashboard safe stop)', all(passes(stop_frame(i)) for i in range(1, 9)))
    bad = bytearray(move_frame(1, (lo1 + hi1) // 2, 100))
    bad[-1] ^= 1
    check('bad checksum blocked', not passes(bytes(bad)))
    # ankle window respects the extra ID 1 margin (>= -19.8 deg)
    a_lo = min(sm.counts_to_rad(np.full(8, c))[7] for c in win.by_id[1])
    check('ID 1 (right ankle) window keeps >= -19.8 deg', math.degrees(a_lo) >= -19.8 - 0.25, f'({math.degrees(a_lo):.2f} deg)')

    # watchdog: a stalled loop releases torque on all 8 servos
    port = FakeHiwonderPort(home, txn_ms=1.0)
    bus = MotorBus(hw, sm, win, raw=port)
    bus.move(2, home[2] + 10, 200)
    n0 = len(port.written)
    wd = Watchdog(lambda: bus.unload_all(), timeout_s=0.2)
    time.sleep(0.5)
    unloads = [f for f in port.written[n0:] if f[4] == 31]
    check('watchdog trips after 200 ms without heartbeat and sends torque-off to all 8', wd.tripped and
          len({f[2] for f in unloads}) == 8, f'({len(unloads)} unload frames)')
    wd.close()
    # safe stop = MOVE_STOP + release on all 8, then torque state read back (dashboard procedure)
    port2 = FakeHiwonderPort(home, txn_ms=0.5)
    bus2 = MotorBus(hw, sm, win, raw=port2)
    bus2.move(4, home[4] + 5, 200)
    on_before = bus2.torque_on(4)
    res = bus2.unload_all()
    cmds = [(f[2], f[4]) for f in port2.written]
    check('safe stop sends MOVE_STOP and release to all 8, then confirms torque OFF by reading cmd 32',
          on_before is True and all((i, 12) in cmds and (i, 31) in cmds for i in range(1, 9))
          and all(v is False for v in res['torque_on'].values()), f'({res["frames"]} frames)')

    # byte-for-byte identity with Blue Bot's calibration dashboard protocol.py (if present)
    import importlib.util
    cands = [HERE.parents[1] / 'pi_reference' / 'blue_bot_calibration' / 'protocol.py',
             Path.home() / 'blue_bot_calibration' / 'protocol.py']
    proto_path = next((c for c in cands if c.exists()), None)
    if proto_path is None:
        print('[SKIP] dashboard protocol.py not found - byte comparison skipped')
    else:
        sys.path.insert(0, str(proto_path.parent))
        spec = importlib.util.spec_from_file_location('dash_protocol', proto_path)
        P = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(P)                     # defines functions only; opens nothing
        sys.path.pop(0)
        mism = [(i, c, ms) for i in range(1, 9) for c in (0, 1, 255, 256, 387, 400, 491, 557, 999, 1000)
                for ms in (20, 100, 1000, 3000) if move_frame(i, c, ms) != P.build_move_packet(i, c, ms)]
        check(f'move frames identical to {proto_path} (8 IDs x 10 targets x 4 durations)', not mism, str(mism[:3]))
        check('MOVE_STOP and release frames identical to the dashboard',
              all(stop_frame(i) == P.build_stop_packet(i) and unload_frame(i) == P.build_release_packet(i) for i in range(1, 9)))
        check('read frames (26/27/28/32) identical to the dashboard',
              all(frame(i, c) == P.build_read_packet(i, c) for i in range(1, 9) for c in (26, 27, 28, 32)))
        check('hand vector: move ID 1 to 557 in 1000 ms = 55 55 01 07 01 2d 02 e8 03 dc',
              move_frame(1, 557, 1000).hex(' ') == '55 55 01 07 01 2d 02 e8 03 dc')

    # first powered test: servo 4 = physical RIGHT hip roll, +3 deg (outward = toward the robot's right)
    vexp = json.loads((HERE / 'artifacts' / 'blue_bot_mujoco_calibration_model_verified.json').read_text())
    j4 = next(j for j in vexp['joints'] if j['servo_id'] == 4)
    i4 = list(int(x) for x in sm.ids).index(4)
    import motor_test
    sign = motor_test.Run.safe_sign(sm.names[i4])
    c0 = 400
    q0 = sm.counts_to_rad(np.full(8, c0))[i4]
    c1 = round(sm.rad_to_counts(np.full(8, q0 + sign * math.radians(3)))[i4])
    check('servo 4 is the physical RIGHT hip roll in the policy map and the verified export',
          sm.names[i4] == 'right_hip_roll' and j4['physical_joint'] == 'right_hip_roll')
    deltas = []
    for c0 in range(330, 640):                                   # every start inside servo 4's window
        q0 = sm.counts_to_rad(np.full(8, c0))[i4]
        deltas.append(round(sm.rad_to_counts(np.full(8, q0 + sign * math.radians(3)))[i4]) - c0)
    check('+3 deg outward on servo 4 = +12..13 counts, toward the robot RIGHT ("increasing counts = right")',
          sign == 1 and set(deltas) <= {12, 13} and j4['verified_direction'] == 'increasing counts = right',
          f'(deltas {sorted(set(deltas))}, i.e. 2.88-3.12 deg)')

    # batched writes (single-bus 50 Hz PPO): every frame checked, one bad frame -> nothing sent
    sink = Sink()
    gb = MotionGuard(sink, win)
    mid = {sid: (lo + hi) // 2 for sid, (lo, hi) in win.by_id.items()}
    batch = b''.join(move_frame(sid, c, 20) for sid, c in mid.items())
    gb.write(batch)
    check('batch of 8 in-window moves = one write, bytes = the 8 single frames', sink.sent == [batch] and len(batch) == 80)
    for name, bad_frame in (('out-of-window move', move_frame(1, hi1 + 1, 20)), ('config write', frame(1, 20, b'\x00\x00\xe8\x03')),
                            ('LOAD 0x01', frame(1, 31, b'\x01'))):
        n = len(sink.sent)
        try:
            gb.write(batch + bad_frame)
            refused = False
        except PermissionError:
            refused = True
        check(f'batch containing a {name} is refused as a whole (nothing sent)', refused and len(sink.sent) == n)
    try:
        gb.write(batch[:-3])
        trunc = False
    except PermissionError:
        trunc = True
    check('truncated / malformed batch refused', trunc)
    port3 = FakeHiwonderPort(home, txn_ms=0.5)
    bus3 = MotorBus(hw, sm, win, raw=port3)
    bus3.move_many({sid: home[sid] for sid in range(1, 9)}, 20)
    try:
        bus3.move_many({1: hi1 + 1, 2: home[2]}, 20)
        mm_block = False
    except PermissionError:
        mm_block = True
    check('MotorBus.move_many: 8 targets reach the servos; an out-of-window target blocks the whole batch',
          len([f for f in port3.written if f[4] == 1]) == 8 and mm_block)

    # torque-off latch: after unload_all no move can be sent (protects against a batch queued in the bus thread)
    bus3.unload_all()
    n = len(port3.written)
    latched = []
    for fn in (lambda: bus3.move(2, home[2], 100), lambda: bus3.move_many({2: home[2]}, 20)):
        try:
            fn()
            latched.append(False)
        except PermissionError:
            latched.append(True)
    check('after a torque-off, move() and move_many() are refused and nothing is written', all(latched) and len(port3.written) == n)

    # dry run never imports the motor layer and still asserts motion is unsupported
    src = (HERE / 'dry_run.py').read_text()
    check('dry_run.py does not import the motor layer', 'bluebot_deploy.motor' not in src and 'assert MOTION_SUPPORTED is False' in src)
    print('ALL MOTOR TESTS PASSED' if all(OK) else 'SOME MOTOR TESTS FAILED')
    sys.exit(0 if all(OK) else 1)


if __name__ == '__main__':
    main()
