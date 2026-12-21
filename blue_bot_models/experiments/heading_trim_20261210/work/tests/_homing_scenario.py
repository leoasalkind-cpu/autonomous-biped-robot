"""Helper for tests/test_homing.py: run ppo_suspended_test.main() on the SIMULATED bus with one injected fault.
Never used with hardware (always passes --fake)."""
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
scenario, extra = sys.argv[1], sys.argv[2:]

import numpy as np  # noqa: E402

import bluebot_deploy.fakes as F  # noqa: E402

orig_init = F.FakeHiwonderPort.__init__


def patched_init(self, counts_by_id, *a, **k):
    if scenario == 'outside_window':                       # right knee (ID 2) pushed beyond its window
        counts_by_id = dict(counts_by_id)
        import json
        cfg = json.loads((HERE / 'artifacts' / 'deploy_config.json').read_text())
        from bluebot_deploy.motor import MotionWindows
        from bluebot_deploy.servo_map import ServoMap
        win = MotionWindows(ServoMap(cfg))
        lo, hi = win.by_id[2]
        counts_by_id[2] = hi + 4
    if scenario == 'hot':
        k['temp_c'] = 40
    rs = __import__('os').environ.get('RECOVER_START')
    if rs:                                                   # displaced start pose for the recovery tests (deg)
        import json
        cfg = json.loads((HERE / 'artifacts' / 'deploy_config.json').read_text())
        from bluebot_deploy.servo_map import ServoMap
        sm = ServoMap(cfg)
        pose = {'id1': {1: -26.9},
                'all': {1: -26.9, 5: -23.0, 2: -2.0, 8: 14.0, 3: -30.0, 4: 8.0, 6: 45.0, 7: 5.0},
                'id5_id4': {5: -30.5, 4: -11.5},                  # the 2026-11-21 report
                'id5_beyond': {5: -31.3, 4: -11.5}}[rs]           # ID5 past the hard bound (raw end - 6 counts = -30.96)
        q = np.array(cfg['home_rad'], float)
        ids = [int(x) for x in sm.ids]
        for sid, deg in pose.items():
            q[ids.index(sid)] = math.radians(deg)
        c = np.rint(sm.rad_to_counts(q))
        counts_by_id = {sid: int(c[ids.index(sid)]) if sid in pose else v for sid, v in counts_by_id.items()}
    orig_init(self, counts_by_id, *a, **k)
    if scenario == 'hot':
        self.temp_by_id = {1: 58}


F.FakeHiwonderPort.__init__ = patched_init
if scenario == 'hot':                                       # per-servo temperature reply
    orig_frame = F.FakeHiwonderPort._frame

    def frame(self, fr):
        n = orig_frame(self, fr)
        if fr[4] == 26 and fr[2] in getattr(self, 'temp_by_id', {}):
            sid, t = fr[2], self.temp_by_id[fr[2]]
            body = bytes([sid, 4, 26, t])
            self.pending = b'\x55\x55' + body + bytes([(~sum(body)) & 0xFF])
        return n
    F.FakeHiwonderPort._frame = frame
if scenario == 'short':                                     # ID 6 (left knee) stops 4 deg short of every goal
    orig_adv = F.FakeHiwonderPort._advance

    def adv(self):
        orig_adv(self)
        if 6 in self.goal:
            g, _ = self.goal[6]
            c0 = getattr(self, '_c6', self.counts[6])
            lim = g - math.copysign(4 / 0.24, g - c0)
            if (g - c0) * (self.counts[6] - lim) > 0:
                self.counts[6] = lim
    F.FakeHiwonderPort._advance = adv
if scenario == 'imu_stale':                                 # IMU reads fail 1.5 s after the first read
    t0 = [None]
    orig_read = F.FakeIMUReader.read

    def read(self, with_calibration=True):
        t0[0] = t0[0] or time.monotonic()
        if time.monotonic() - t0[0] > 1.5:              # i.e. during the homing move
            raise OSError('simulated I2C failure')
        return orig_read(self, with_calibration)
    F.FakeIMUReader.read = read
if scenario == 'gravity_glitch_walk':                      # 6 corrupted GRAVITY readings 0.4 s into walking, gyro valid
    import bluebot_deploy.single_bus as SB2
    t_pp = [None]
    orig_sb2 = SB2.SingleBusSensors.start_bus

    def start_bus2(self):
        t_pp[0] = time.monotonic()
        return orig_sb2(self)
    SB2.SingleBusSensors.start_bus = start_bus2
    orig_read5 = F.FakeIMUReader.read
    n_bad = [0]

    def read5(self, with_calibration=True):
        g, w, e, c = orig_read5(self, with_calibration)
        if t_pp[0] is not None and time.monotonic() - t_pp[0] > 0.4 and n_bad[0] < 6:
            n_bad[0] += 1
            a = math.radians(25.0)
            g = (9.81 * math.sin(a) + 0.01 * n_bad[0], g[1], 9.81 * math.cos(a))
        return g, w, e, c
    F.FakeIMUReader.read = read5
if scenario == 'imu_dropout_walk':                          # every IMU read fails from 0.4 s into the PPO loop
    import bluebot_deploy.single_bus as SB
    t_ppo = [None]
    orig_start_bus = SB.SingleBusSensors.start_bus

    def start_bus(self):
        t_ppo[0] = time.monotonic()
        return orig_start_bus(self)
    SB.SingleBusSensors.start_bus = start_bus
    orig_read3 = F.FakeIMUReader.read

    def read3(self, with_calibration=True):
        late = t_ppo[0] is not None and time.monotonic() - t_ppo[0] > 0.4
        if late:
            time.sleep(self.read_s)
            raise OSError(121, 'Remote I/O error (simulated)')
        return orig_read3(self, with_calibration)
    F.FakeIMUReader.read = read3
if scenario in ('imu_late', 'ctrl_c_late', 'resist'):      # faults 1.0 s after the FIRST move frame (= during recovery)
    t_mv = [None]
    orig_frame4 = F.FakeHiwonderPort._frame

    def frame4(self, fr):
        if fr[4] == 1 and t_mv[0] is None:
            t_mv[0] = time.monotonic()
        n = orig_frame4(self, fr)
        return n
    F.FakeHiwonderPort._frame = frame4
    late_mv = lambda: t_mv[0] is not None and time.monotonic() - t_mv[0] > 1.0
    if scenario in ('imu_late', 'ctrl_c_late'):
        orig_read4 = F.FakeIMUReader.read

        def read4(self, with_calibration=True):
            if late_mv():
                if scenario == 'ctrl_c_late':
                    raise KeyboardInterrupt
                time.sleep(self.read_s)
                raise OSError(121, 'Remote I/O error (simulated)')
            return orig_read4(self, with_calibration)
        F.FakeIMUReader.read = read4
    if scenario == 'resist':                                 # ID 1 meets resistance: it moves at 1/20 speed after 1 s
        orig_adv4 = F.FakeHiwonderPort._advance

        def adv4(self):
            c_before = self.counts.get(1)
            orig_adv4(self)
            if late_mv() and c_before is not None:
                self.counts[1] = c_before + 0.05 * (self.counts[1] - c_before)
        F.FakeHiwonderPort._advance = adv4
LATE = {'servo_loss', 'frozen_feedback', 'hot_motion', 'vin_sag', 'power_cut'}
if scenario in LATE:                                        # faults that start 1.5 s after the FIRST move frame
    orig_frame2 = F.FakeHiwonderPort._frame
    start_counts = {}

    def frame2(self, fr):
        sid, cmd = fr[2], fr[4]
        if cmd == 1 and not hasattr(self, '_t_move'):
            self._t_move = time.monotonic()
        late = hasattr(self, '_t_move') and time.monotonic() - self._t_move > 1.5
        start_counts.setdefault(sid, self.counts.get(sid))
        if late and scenario == 'servo_loss':
            self.dead.add(5)                                # ID 5 stops answering (cable / connector)
        if late and scenario == 'power_cut':
            self.dead.update(range(1, 9))                   # servo power switch opened: nobody answers any more
        if late and scenario == 'vin_sag':
            self.vin = 8000                                 # 8.0 V < 9.5 V minimum
        n = orig_frame2(self, fr)
        if late and scenario == 'hot_motion' and cmd == 26 and sid == 1:
            body = bytes([1, 4, 26, 64])                    # ID 1 at 64 C (fault limit 63 C)
            self.pending = b'\x55\x55' + body + bytes([(~sum(body)) & 0xFF])
        if scenario == 'frozen_feedback' and cmd == 28 and sid == 6 and start_counts.get(6) is not None:
            params = int(round(start_counts[6])).to_bytes(2, 'little', signed=True)   # ID 6 keeps reporting its start
            body = bytes([6, 5, 28]) + params
            self.pending = b'\x55\x55' + body + bytes([(~sum(body)) & 0xFF])
        return n
    F.FakeHiwonderPort._frame = frame2
if scenario == 'ctrl_c':                                    # operator presses Ctrl+C during the homing move
    t1 = [None]
    orig_read2 = F.FakeIMUReader.read

    def read2(self, with_calibration=True):
        t1[0] = t1[0] or time.monotonic()
        if time.monotonic() - t1[0] > 1.5:
            raise KeyboardInterrupt
        return orig_read2(self, with_calibration)
    F.FakeIMUReader.read = read2
if scenario == 'timeout':
    import bluebot_deploy.homing as H
    H.TIMEOUT_MARGIN_S = -1.5                               # budget shorter than the planned move

args = ['x', '--fake', '--fake-txn-ms', '2.8', *extra]
if '--walker' not in extra:                                 # walk_floor_compare_stage: --walker is required
    args += ['--walker', 'goal_v2']
if '--floor' in extra and '--cover' not in extra:          # floor runs need the trial record
    args += ['--cover', 'simulated test', '--mass-kg', '1.71']
if scenario in ('limp', 'frozen_feedback'):
    args.append('--fake-limp')
if scenario == 'blocked':
    args += ['--fake-limp', '--fake-blocked', '6']
sys.argv = args
import ppo_suspended_test  # noqa: E402

orig_save = None
_main_finally_log = {}
orig_stop = ppo_suspended_test.PPORun.stop


def main():
    try:
        ppo_suspended_test.main()
    except SystemExit:
        pass


# count move frames actually written by the fake port, recorded into the log by a wrapper around json writing
import json as _json  # noqa: E402

_orig_write_text = Path.write_text


def write_text(self, data, *a, **k):
    if self.parent.name == 'logs' and self.suffix == '.json' and not self.name.startswith('summary_'):
        try:
            d = _json.loads(data)
            port = _PORT[0]
            if port is not None:
                d['fake_move_frames'] = sum(1 for f in port.written if f[4] == 1)
            data = _json.dumps(d, indent=1)
        except Exception:   # noqa: BLE001
            pass
    return _orig_write_text(self, data, *a, **k)


_PORT = [None]
_orig_ppo_init = ppo_suspended_test.PPORun.__init__


def ppo_init(self, a):
    _orig_ppo_init(self, a)
    _PORT[0] = self.fake_port


ppo_suspended_test.PPORun.__init__ = ppo_init
Path.write_text = write_text
main()
