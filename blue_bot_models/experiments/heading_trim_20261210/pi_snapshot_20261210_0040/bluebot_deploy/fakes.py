"""SIMULATED hardware for testing the live code path without a robot (Mac or Pi). Not used unless explicitly
requested (dry_run.py --live --fake-bus-ms N, tests/test_acquisition.py).

FakeHiwonderPort answers the verified READ frames (55 55 ID 03 CMD CHK, CMD 26/27/28) with valid Hiwonder replies
after `txn_ms` (plus `flush_ms` when flush() is called); anything else is never reached because TransmitGuard
blocks it first. `dead_ids` never reply (timeout). FakeIMUReader returns a level, still BNO055 after `read_ms`."""
import time

import numpy as np


class FakeHiwonderPort:
    def __init__(self, counts_by_id, txn_ms=2.5, flush_ms=1.0, dead_ids=(), temp_c=40, vin_mv=11400, timeout_s=0.02,
                 write_ms=1.0, blocked_ids=(), speed_counts_per_s=1000):
        self.counts = {k: float(v) for k, v in counts_by_id.items()}
        self.txn, self.flush_s, self.write_s = txn_ms / 1000, flush_ms / 1000, write_ms / 1000
        self.dead, self.temp, self.vin, self.timeout = set(dead_ids), temp_c, vin_mv, timeout_s
        self.pending, self.written = b'', []
        self.goal, self.loaded, self.blocked, self.speed = {}, set(), set(blocked_ids), speed_counts_per_s
        self.t_last = time.monotonic()
        self.model_wire, self.wire_free = False, 0.0          # True: bytes written occupy the wire (10 bits/byte)

    def _advance(self):
        now = time.monotonic()
        dt, self.t_last = now - self.t_last, now
        for sid, (goal, rate) in list(self.goal.items()):
            if sid in self.blocked or sid not in self.loaded:
                continue
            step = min(rate, self.speed) * dt
            c = self.counts[sid]
            self.counts[sid] = goal if abs(goal - c) <= step else c + step * np.sign(goal - c)

    def reset_input_buffer(self):
        self.pending = b''

    def write(self, data):
        data, i, n = bytes(data), 0, 0
        if self.model_wire:
            self.wire_free = max(self.wire_free, time.monotonic()) + len(data) * 10 / 115200
        while i < len(data):                                    # a write may hold several concatenated frames
            ln = data[i + 3] + 3
            n += self._frame(data[i:i + ln])
            i += ln
        return n

    def _frame(self, frame):
        self.written.append(bytes(frame))
        self._advance()
        sid, cmd = frame[2], frame[4]
        if cmd == 1:                                            # SERVO_MOVE_TIME_WRITE: no reply
            goal, ms = int.from_bytes(frame[5:7], 'little'), int.from_bytes(frame[7:9], 'little')
            self.goal[sid] = (goal, abs(goal - self.counts[sid]) / max(ms / 1000, 1e-3) + 1e-6)
            self.loaded.add(sid)
            self.pending = b''
            time.sleep(self.write_s)
            return len(frame)
        if cmd == 12:                                           # MOVE_STOP: no reply, hold the current position
            if sid in self.goal:
                self.goal[sid] = (self.counts[sid], 1.0)
            self.pending = b''
            time.sleep(self.write_s)
            return len(frame)
        if cmd == 31:                                           # LOAD_OR_UNLOAD_WRITE: no reply
            (self.loaded.add if frame[5] else self.loaded.discard)(sid)
            self.pending = b''
            time.sleep(self.write_s)
            return len(frame)
        if sid in self.dead:
            self.pending = b''
            return len(frame)
        if cmd == 28:
            params = int(round(self.counts[sid])).to_bytes(2, 'little', signed=True)
        elif cmd == 27:
            params = int(self.vin).to_bytes(2, 'little')
        elif cmd == 32:
            params = bytes([1 if sid in self.loaded else 0])
        else:
            params = bytes([int(self.temp)])
        body = bytes([sid, len(params) + 3, cmd]) + params
        self.pending = b'\x55\x55' + body + bytes([(~sum(body)) & 0xFF])
        return len(frame)

    def flush(self):
        time.sleep(self.flush_s)

    def read(self, n):
        if self.model_wire:
            wait = self.wire_free - time.monotonic()
            if wait > 0:
                time.sleep(wait)
        if not self.pending:
            time.sleep(self.timeout)
            return b''
        time.sleep(self.txn)
        out, self.pending = self.pending[:n], self.pending[n:]
        return out

    def close(self):
        pass


class FakeIMUReader:
    """Still, level robot. Real BNO055 readings always vary by a few LSB (gravity 0.01 m/s^2, gyro 1/900 rad/s); the
    v2 filter rejects bit-identical repeats as 'no new data', so the fake reproduces that small noise."""

    TILT_RATE_DPS = 20.0

    def __init__(self, read_ms=6.0, seed=0):
        self.read_s = read_ms / 1000
        self._rng = np.random.default_rng(seed)
        self.tilt_target_deg = 0.0          # tests only (--fake-static-tilt-deg): ramp to this tilt about sensor x
        self._tilt, self._t = 0.0, None

    def read(self, with_calibration=True):
        time.sleep(self.read_s)
        now = time.monotonic()
        dt = 0.0 if self._t is None else min(now - self._t, 0.05)
        self._t = now
        step = float(np.clip(self.tilt_target_deg - self._tilt, -self.TILT_RATE_DPS * dt, self.TILT_RATE_DPS * dt))
        self._tilt += step
        rate = np.radians(step / dt) if dt > 0 else 0.0     # gyro consistent with the gravity change (the filter checks it)
        a = np.radians(self._tilt)
        lsb_g, lsb_w = 0.01, 1.0 / 900.0
        g = tuple(float(x) for x in np.round(9.81 * np.array([0.0, np.sin(a), np.cos(a)]) + self._rng.normal(0, 2 * lsb_g, 3), 2))
        w = tuple(float(x) for x in np.round((np.array([rate, 0.0, 0.0]) + self._rng.normal(0, 3 * lsb_w, 3)) / lsb_w) * lsb_w)
        return g, w, (10.0, 0.0, 0.0), ((3, 3, 3, 3) if with_calibration else None)
