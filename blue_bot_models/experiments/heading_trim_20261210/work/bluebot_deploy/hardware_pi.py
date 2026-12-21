"""Live, READ-ONLY sensors on the Raspberry Pi. Reuses the verified code (copies in pi_reference/):
  * servo bus: ~/biped_servo_monitor.py - Hiwonder direct bus protocol on /dev/ttyUSB0 @ 115200,
    read frame 55 55 ID 03 CMD CHK (CMD 28 position, 27 voltage, 26 temperature), same reply validation.
    (That script runs at import time, so its read_servo() is reproduced here byte-for-byte, plus a guard.)
  * IMU: ~/autonomous-biped-robot/hardware/imu/imu_test.py - adafruit_bno055.BNO055_I2C(board.I2C(), 0x28).
Every byte written to the servo bus passes TransmitGuard, which only accepts the three read-request frames
above for IDs 1-8. Position/movement/torque/configuration frames are impossible from this module.
"""
import collections
import time
from pathlib import Path

import numpy as np

from .motion_gate import TransmitGuard
from .sensors import ImuFilter

READ_CMDS = {28: 2, 27: 2, 26: 1}          # command -> reply payload bytes (verified monitor)
SERVO_IDS = range(1, 9)


def read_frame(servo_id, command):
    fields = [servo_id, 3, command]
    return bytes([0x55, 0x55, *fields, (~sum(fields)) & 0xFF])


ALLOWED_FRAMES = {read_frame(i, c) for i in SERVO_IDS for c in READ_CMDS}


def allow_read_only(frame):
    return frame in ALLOWED_FRAMES


class ServoReader:
    """Read-only Hiwonder bus transactions with per-transaction timing. `flush` = call tcdrain after the write
    as biped_servo_monitor does; it does not change the bytes, only waits for the USB TX buffer (an extra USB
    round trip). `raw` lets tests inject a fake port."""

    def __init__(self, port='/dev/ttyUSB0', baud=115200, timeout=0.02, flush=False, raw=None):
        if raw is None:
            import serial
            from .agent_bridge import claim_servo_bus    # agent state bridge v2: the hub's read-only telemetry hands the bus over
            claim_servo_bus(port)
            raw = serial.Serial(port, baud, timeout=timeout, exclusive=True)   # like the dashboard: one owner only
        self.raw, self.flush_after_write = raw, bool(flush)
        self.bus = TransmitGuard(self.raw, allow=allow_read_only)
        self.txn_s = {}                     # (servo_id, command) -> list of transaction durations [s]
        self.failures = {}

    def read(self, servo_id, command):
        """Verbatim protocol of biped_servo_monitor.read_servo (same request bytes, same reply validation)."""
        n = READ_CMDS[command]
        t0 = time.perf_counter()
        self.bus.reset_input_buffer()
        self.bus.write(read_frame(servo_id, command))
        if self.flush_after_write:
            self.bus.flush()
        reply = self.bus.read(n + 6)
        self.txn_s.setdefault((servo_id, command), []).append(time.perf_counter() - t0)
        if (len(reply) != n + 6 or reply[:2] != b'\x55\x55' or reply[2] != servo_id or reply[3] != n + 3
                or reply[4] != command or sum(reply[2:]) % 256 != 255):
            self.failures[(servo_id, command)] = self.failures.get((servo_id, command), 0) + 1
            raise RuntimeError('Invalid or missing response')
        return reply[5:5 + n]

    def stats_ms(self):
        names = {28: 'position', 27: 'voltage', 26: 'temperature'}
        out = {}
        for (sid, cmd), v in sorted(self.txn_s.items()):
            a = np.array(v) * 1000
            out[f'id{sid}_{names[cmd]}'] = {'n': len(a), 'p50': float(np.percentile(a, 50)), 'p95': float(np.percentile(a, 95)),
                                            'max': float(a.max()), 'failures': self.failures.get((sid, cmd), 0)}
        return out

    def position_counts(self, sid):
        return int.from_bytes(self.read(sid, 28), 'little', signed=True)

    def voltage_v(self, sid):
        return int.from_bytes(self.read(sid, 27), 'little') / 1000

    def temperature_c(self, sid):
        return self.read(sid, 26)[0]

    def close(self):
        self.raw.close()


class IMUReader:
    def __init__(self, address=0x28, bus=None):
        import adafruit_bno055
        from .i2c_bus import open_i2c, resolve_bus
        if bus is None:                                  # i2c_bus.resolve_bus: imu_i2c.json / i2c-gpio on GPIO 2/3 / bus 1
            bus, self.bus_info = resolve_bus(Path(__file__).resolve().parents[1])
        else:
            from .i2c_bus import adapter_info
            self.bus_info = dict(adapter_info(bus), reason='argument')
        self.bus = bus
        self.sensor = adafruit_bno055.BNO055_I2C(open_i2c(bus), address=address)

    def read(self, with_calibration=True, with_euler=True):
        """gravity, gyro, euler (+ calibration status, an extra I2C transaction - not needed every tick)."""
        s, pc = self.sensor, time.perf_counter
        t0 = pc()
        g = s.gravity
        t1 = pc()
        w = s.gyro
        t2 = pc()
        e = s.euler if with_euler else None            # heading: only every EULER_EVERY reads (yaw comes from the gyro)
        t3 = pc()
        c = s.calibration_status if with_calibration else None
        # per-transaction durations [ms]: separates a slow I2C transaction from the thread waiting to run in between
        self.last_parts_ms = [round(1000 * (t1 - t0), 2), round(1000 * (t2 - t1), 2), round(1000 * (t3 - t2), 2),
                              round(1000 * (pc() - t3), 2) if with_calibration else None]
        return g, w, e, c


EULER_EVERY = 10          # BNO055 heading read every 10th sample (one of three I2C transactions; yaw_source 'gyro')
IMU_RETRY_S = 0.001       # after an I2C read error, retry after 1 ms instead of waiting for the next 10 ms slot
STATUS_PERIOD_S = 0.1      # one temperature-or-voltage transaction every 0.1 s -> each servo's temp every 1.6 s


def _pct(v):
    a = np.array(v) * 1000 if len(v) else np.array([np.nan])
    return {'n': len(v), 'p50': float(np.nanpercentile(a, 50)), 'p95': float(np.nanpercentile(a, 95)), 'max': float(np.nanmax(a))}


class _Base:
    """Shared: filtered IMU read, slow status round robin, warm-up, stats. Servo sample dicts carry their own
    timestamps: 'stamp' (position), 'temp_stamp', 'vin_stamp' - stale data is never re-stamped."""

    def __init__(self, hw, servo_map, servo=None, imu=None):
        self.hw, self.map = hw, servo_map
        bus = hw['servo_bus']
        self.servo = servo or ServoReader(bus['port'], bus['baud'], bus['timeout_s'], flush=bus.get('flush_after_write', False))
        if imu is None and hw['imu'].get('driver') == 'ism330dhcx_spi':   # V13: BNO055 replaced by the ISM330DHCX (ism330.py)
            from .ism330 import ISM330Reader
            imu = ISM330Reader(hw['imu']['spi_device'])
        self.imu = imu or IMUReader(int(hw['imu']['i2c_address'], 16))
        self.filter = ImuFilter(hw)
        self.errors = {'imu': 0, 'servo': 0}
        self.warmup = None
        self.imu_calib = None
        self.n_imu = 0
        self.ids = [int(i) for i in servo_map.ids]
        self.samples = {sid: {'stamp': None, 'counts': None, 'temp_c': None, 'temp_stamp': None,
                              'vin_v': None, 'vin_stamp': None} for sid in self.ids}
        self.status_k, self.last_status = 0, 0.0
        from .agent_bridge import publish_servo_health    # agent state bridge v2: servo health samples -> servo_status.json
        publish_servo_health(self)
        self.t_imu, self.t_sweep = [], []
        # every IMU read ATTEMPT: (start, end, outcome, details); outcome 'ok', 'read_error:<Exception>' or the filter's
        # reject reason. Bounded (~10 min at 100 Hz). Diagnostics only: nothing reads it during control.
        self.imu_trace = collections.deque(maxlen=60000)
        self._imu_due, self._imu_consec = None, 0     # scheduled start of the next attempt; failed attempts in a row
        # 'gyro': yaw integrated from the gyro about the measured up direction (no magnetometer: the BNO055 NDOF
        # heading can be disturbed by the powered servos). The BNO055 heading is kept as 'yaw_mag' for logging.
        self.yaw_source = 'bno055'
        self._yaw_int, self._yaw_t = None, None

    def read_imu(self):
        """One filtered IMU sample (dict) or None (read failure or rejected: see self.filter.rejects).
        Every attempt goes to self.imu_trace: start/end, outcome, raw values, per-transaction times, the number of
        consecutive failed attempts and how late the IMU thread started this attempt (scheduler delay)."""
        t0, m0 = time.perf_counter(), time.monotonic()
        due = self._imu_due
        late = None if due is None else round(1000 * max(m0 - due, 0.0), 2)
        with_euler = self.yaw_source != 'gyro' or self.n_imu % EULER_EVERY == 0
        try:
            try:
                grav_s, gyro_s, euler, cal = self.imu.read(with_calibration=self.n_imu % 50 == 0, with_euler=with_euler)
            except TypeError:                                   # readers without the with_euler option (fakes)
                grav_s, gyro_s, euler, cal = self.imu.read(with_calibration=self.n_imu % 50 == 0)
        except (OSError, RuntimeError, ValueError, TypeError) as e:
            self.filter.rejects['read_error'] = self.filter.rejects.get('read_error', 0) + 1
            self.t_imu.append(time.perf_counter() - t0)
            self._imu_consec += 1
            self._last_why = 'read_error'
            self.imu_trace.append((m0, time.monotonic(), f'read_error:{type(e).__name__}',
                                   {'msg': str(e)[:80], 'consec': self._imu_consec, 'late_ms': late}))
            return None
        self.t_imu.append(time.perf_counter() - t0)
        self.n_imu += 1
        if cal is not None:
            self.imu_calib = cal
        if euler is not None and len(euler) == 3:
            heading = euler[0]
        else:                                                   # heading not read this time: keep the last valid one
            heading = self.filter.last_heading if not with_euler else None
        stamp = time.monotonic()
        imu, why = self.filter.accept(grav_s, gyro_s, heading, stamp)
        self._last_why = why
        self._imu_consec = 0 if why == 'ok' else self._imu_consec + 1
        extra = dict(self.filter.last_detail or {}) if why in ('gravity_jump', 'ok') else {}

        def rnd(v):
            try:
                return [None if x is None else round(float(x), 4) for x in v]
            except (TypeError, ValueError):
                return None
        extra.update({'g': rnd(grav_s), 'w': rnd(gyro_s), 'hd': None if heading is None else round(float(heading), 3),
                      'consec': self._imu_consec, 'late_ms': late, 'parts_ms': getattr(self.imu, 'last_parts_ms', None)})
        try:
            extra['g_norm'] = round(float(np.linalg.norm(np.asarray(grav_s, float))), 3)
        except (TypeError, ValueError):
            extra['g_norm'] = None
        self.imu_trace.append((m0, stamp, why, extra))
        if imu is not None and self.yaw_source == 'gyro':
            imu = self._gyro_yaw(imu)
        return imu

    def _gyro_yaw(self, imu):
        """yaw += (gyro . up) dt between accepted samples (dt capped at 0.05 s); starts at the BNO055 yaw."""
        up = -np.asarray(imu['gravity_robot'], float)
        rate = float(np.asarray(imu['gyro_robot'], float) @ (up / max(np.linalg.norm(up), 1e-9)))
        if self._yaw_int is None:
            self._yaw_int = float(imu['yaw'])
        else:
            self._yaw_int += rate * min(max(imu['stamp'] - self._yaw_t, 0.0), 0.05)
        self._yaw_t = imu['stamp']
        return {**imu, 'yaw_mag': imu['yaw'], 'yaw': self._yaw_int}

    def read_positions(self):
        t0 = time.perf_counter()
        for sid in self.ids:
            try:
                c = self.servo.position_counts(sid)
                self.samples[sid] = {**self.samples[sid], 'counts': c, 'stamp': time.monotonic()}   # atomic swap
            except (OSError, RuntimeError):
                self.errors['servo'] += 1          # keep the OLD sample and its OLD stamp: staleness stays visible
        self.t_sweep.append(time.perf_counter() - t0)

    def read_status(self, force=False):
        """One temperature OR voltage transaction, round robin over servos, at most every STATUS_PERIOD_S."""
        now = time.monotonic()
        if not force and now - self.last_status < STATUS_PERIOD_S:
            return
        self.last_status = now
        sid = self.ids[(self.status_k // 2) % len(self.ids)]
        try:
            if self.status_k % 2 == 0:
                t = float(self.servo.temperature_c(sid))
                self.samples[sid] = {**self.samples[sid], 'temp_c': t, 'temp_stamp': time.monotonic()}
            else:
                v = self.servo.voltage_v(sid)
                self.samples[sid] = {**self.samples[sid], 'vin_v': v, 'vin_stamp': time.monotonic()}
        except (OSError, RuntimeError):
            self.errors['servo'] += 1
        self.status_k += 1

    def read_all_status(self):
        """Startup: temperature and voltage of every servo once, so safety has fresh values from tick 0."""
        for _ in range(2 * len(self.ids)):
            self.read_status(force=True)

    def snapshot_servos(self):
        return [dict(self.samples[sid]) if self.samples[sid]['counts'] is not None else None for sid in self.ids]

    def imu_attempts(self, t0, t1, ref=None):
        """IMU read attempts that STARTED in [t0, t1] (monotonic), times relative to `ref` (default t0), in ms."""
        ref = t0 if ref is None else ref
        return [{'t_start_ms': round(1000 * (a - ref), 2), 't_end_ms': round(1000 * (b - ref), 2),
                 'read_ms': round(1000 * (b - a), 2), 'outcome': why, **extra}
                for a, b, why, extra in list(self.imu_trace) if t0 <= a <= t1]

    def stats(self):
        sw = np.array(self.t_sweep)
        return {'imu_read_ms': _pct(self.t_imu), 'position_sweep_ms': _pct(self.t_sweep),
                'position_feedback_hz': float(1.0 / np.mean(sw)) if len(sw) else None,
                'transactions_ms': self.servo.stats_ms(), 'flush_after_write': self.servo.flush_after_write}

    def warm_up(self, need=5, timeout_s=2.0):
        """The BNO055 often fails the first read after init: require `need` consecutive valid samples."""
        ok, fails, t0 = 0, 0, time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            if self.read_imu() is not None:
                ok += 1
                if ok >= need:
                    self.read_all_status()
                    return True, fails
            else:
                ok, fails = 0, fails + 1
            time.sleep(0.02)
        return False, fails

    def close(self):
        try:
            self.servo.close()
        finally:
            if hasattr(self.imu, 'close'):
                self.imu.close()                 # V13: releases the IMU lock / restores the chip registers


class PiSensors(_Base):
    """SEQUENTIAL (the original structure, kept for comparison: --sync-sensors): IMU read, then 8 position reads,
    then at most one status transaction, all inside the control tick."""

    def read(self, last_target=None):
        imu = self.read_imu()
        if imu is None:
            self.errors['imu'] += 1
        self.read_positions()
        self.read_status()
        return imu, self.snapshot_servos()


class AsyncPiSensors(_Base):
    """ASYNCHRONOUS acquisition: the IMU (I2C) and the servo bus (serial) are independent, so each runs in its own
    thread as fast as its bus allows; the 50 Hz control loop takes the latest timestamped samples without waiting.
    Nothing is re-stamped: every reading keeps the time it was actually measured, ages are reported per tick,
    and the safety monitor faults on stale data. The achieved servo feedback rate is measured, not assumed."""

    IMU_PERIOD_S = 0.01

    def __init__(self, hw, servo_map, servo=None, imu=None):
        super().__init__(hw, servo_map, servo, imu)
        import threading
        self._lock = threading.Lock()
        self._imu_latest = None
        self._run = False
        self._threads = []
        self.imu_ok_streak = 0

    imu_split = None          # imu_freshness.json (mode 'split'): publish the gyro-propagated estimate

    def _imu_loop(self):
        while self._run:
            t0 = time.perf_counter()
            s = self.read_imu()
            if self.imu_split:
                if s is not None:
                    self._last_processed = s                      # carries the gyro-integrated yaw
                est = self.filter.estimate()
                lp = getattr(self, '_last_processed', None)
                if est is not None and lp is not None:
                    est.update({k: lp[k] for k in ('yaw', 'yaw_mag') if k in lp})
                    with self._lock:
                        self._imu_latest = est                     # 'stamp' = trusted gravity time (never refreshed)
                        if s is not None:
                            self.imu_ok_streak += 1
                        else:
                            self.errors['imu'] += 1
                            self.imu_ok_streak = 0
                    s = est if s is not None else None
                    spare = self.IMU_PERIOD_S - (time.perf_counter() - t0)
                    if s is None and getattr(self, '_last_why', '') == 'read_error':
                        spare = min(spare, IMU_RETRY_S)
                    if spare > 0:
                        self._imu_due = time.monotonic() + spare
                        time.sleep(spare)
                    else:
                        self._imu_due = time.monotonic()
                    continue
            with self._lock:
                if s is not None:
                    self._imu_latest = s
                    self.imu_ok_streak += 1
                else:
                    self.errors['imu'] += 1
                    self.imu_ok_streak = 0
            spare = self.IMU_PERIOD_S - (time.perf_counter() - t0)
            if s is None and getattr(self, '_last_why', '') == 'read_error':
                spare = min(spare, IMU_RETRY_S)                 # no data obtained: retry soon instead of waiting the slot
            if spare > 0:
                self._imu_due = time.monotonic() + spare     # lateness of the next start = scheduler / sleep delay
                time.sleep(spare)
            else:
                self._imu_due = time.monotonic()             # read longer than the period: due immediately

    def _servo_loop(self):
        while self._run:
            self.read_positions()       # updates self.samples per servo with its own stamp
            self.read_status()
            time.sleep(0)               # yield

    def start(self):
        import threading
        self._run = True
        self._threads = [threading.Thread(target=self._imu_loop, daemon=True, name='imu'),
                         threading.Thread(target=self._servo_loop, daemon=True, name='servo')]
        for t in self._threads:
            t.start()

    def warm_up(self, need=5, timeout_s=2.0):
        """Read every servo's temperature/voltage once (synchronously), start both threads, then wait for `need`
        consecutive valid IMU samples and a position from every servo."""
        for _ in range(3):              # absorb the BNO055 first-read failure before the thread starts
            self.read_imu()
        self.read_all_status()
        self.start()
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            with self._lock:
                ready = self.imu_ok_streak >= need and all(v['counts'] is not None for v in self.samples.values())
            if ready:
                return True, self.filter.rejects.get('read_error', 0)
            time.sleep(0.01)
        return False, self.filter.rejects.get('read_error', 0)

    def read(self, last_target=None):
        with self._lock:
            imu = dict(self._imu_latest) if self._imu_latest is not None else None
            servos = self.snapshot_servos()
        return imu, servos

    def close(self):
        self._run = False
        for t in self._threads:
            t.join(timeout=0.5)
        super().close()
