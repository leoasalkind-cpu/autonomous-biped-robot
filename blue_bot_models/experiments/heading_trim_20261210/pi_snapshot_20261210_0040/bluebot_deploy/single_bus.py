"""Single-bus 50 Hz I/O for the suspended PPO test (tests/sim_single_bus_50hz.py is the MuJoCo model of it).

One half-duplex serial bus carries all 8 servos (the two leg connectors share /dev/ttyUSB0). During the PPO loop it is
owned by ONE bus thread (nothing else touches the port, so a read can never interleave with a write). That thread
keeps the bus continuously busy:
    - a new batch of targets from the 50 Hz control loop is written FIRST, as soon as the transaction in progress ends
      (MotorBus.move_many: 8 frames = 80 bytes = 6.9 ms on the wire; the next read request queues behind them);
    - otherwise one temperature-or-voltage read when due (every STATUS_PERIOD_S = 0.1 s, unchanged);
    - otherwise the next position read, round robin over the 8 servos.
The control loop's CPU work (observation, inference, safety, logging) overlaps the bus traffic instead of leaving the
bus idle. Every sample keeps its own timestamp; the per-joint feedback rate is measured from those timestamps.
The IMU runs in its own thread on I2C (independent bus).
"""
import threading
import time

import numpy as np

from .hardware_pi import AsyncPiSensors, _pct

WIRE_S_PER_MOVE_FRAME = 10 * 10 / 115200        # 10 bytes, 10 bits each


class SingleBusSensors(AsyncPiSensors):
    def __init__(self, hw, servo_map, motor_bus, imu=None):
        super().__init__(hw, servo_map, servo=motor_bus.reader, imu=imu)
        self.mbus = motor_bus
        self.rr = 0
        self._job, self._job_lock = None, threading.Lock()
        self._bus_run, self._bus_thread, self.bus_error = False, None, None
        self.t_read = []                                  # position read durations [s]
        self.read_stamps = {sid: [] for sid in self.ids}  # monotonic time of every successful position read
        self.write_delay, self.write_call = [], []        # submit -> write started; write() call duration [s]
        self.busy = {'write': 0.0, 'position': 0.0, 'status': 0.0, 'idle': 0.0}
        self.wire_s = 0.0          # time the batched move bytes occupy the wire AFTER write() returns (overlaps the next read)
        self.n_status, self.n_writes, self.n_dropped = 0, 0, 0
        self.bus_t0 = self.bus_t1 = None

    # ------------------------------------------------------------------ setup (single-threaded, before the loop)
    def start(self):                    # IMU thread only; the bus thread is started by start_bus()
        self._run = True
        self._threads = [threading.Thread(target=self._imu_loop, daemon=True, name='imu')]
        self._threads[0].start()

    def warm_up(self, need=5, timeout_s=2.0):
        for sid in self.ids:
            self.read_position(sid)
        return super().warm_up(need, timeout_s)

    def read_status(self, force=False):
        with self.mbus.lock:
            super().read_status(force)

    def read_position(self, sid):
        t0 = time.perf_counter()
        try:
            c = self.mbus.read_counts(sid)
            now = time.monotonic()
            self.samples[sid] = {**self.samples[sid], 'counts': c, 'stamp': now}
            if self._bus_run:
                self.read_stamps[sid].append(now)
            ok = True
        except (OSError, RuntimeError):
            self.errors['servo'] += 1           # old sample and old stamp kept: staleness stays visible
            ok = False
        self.t_read.append(time.perf_counter() - t0)
        return ok

    # ------------------------------------------------------------------ bus thread
    def start_bus(self):
        self._bus_run, self.bus_error = True, None
        self.bus_t0 = time.monotonic()
        self._bus_thread = threading.Thread(target=self._bus_loop, daemon=True, name='bus')
        self._bus_thread.start()

    def stop_bus(self):
        """Stop the bus thread and wait for its transaction in progress (call before any other bus use)."""
        self._bus_run = False
        with self._job_lock:
            self._job = None
        if self._bus_thread is not None:
            self._bus_thread.join(timeout=0.5)
        self.bus_t1 = time.monotonic()

    def submit(self, counts_by_id, ms, rehearse=False):
        """Hand the newest targets to the bus thread (written before its next transaction). An unsent older batch
        is replaced (counted in n_dropped) - only the newest targets matter."""
        if self.bus_error:
            raise RuntimeError(f'bus thread stopped: {self.bus_error}')
        with self._job_lock:
            if self._job is not None:
                self.n_dropped += 1
            self._job = (dict(counts_by_id), ms, rehearse, time.perf_counter())

    def _bus_loop(self):
        try:
            while self._bus_run:
                with self._job_lock:
                    job, self._job = self._job, None
                t0 = time.perf_counter()
                if job is not None:
                    counts, ms, rehearse, t_sub = job
                    self.write_delay.append(t0 - t_sub)
                    wire = WIRE_S_PER_MOVE_FRAME * len(counts)
                    if rehearse:                # no frame sent: occupy the bus for the same wire time
                        # 2026-12-08: sleep, not a busy-wait. The spin held the GIL for the whole 6.9 ms every tick, which a
                        # powered write never does (write() and the next read wait in the kernel, GIL released): rehearsal
                        # ticks were slowed by GIL waits (14-20 vs 4-5 voluntary switches) and one core stayed busy.
                        # The bus thread is still occupied for the wire time (no read starts during it).
                        time.sleep(wire)
                        self.write_call.append(time.perf_counter() - t0)
                        self.busy['write'] += time.perf_counter() - t0
                    else:
                        self.mbus.move_many(counts, ms)
                        self.write_call.append(time.perf_counter() - t0)
                        # count the thread's ACTUAL time only: the wire time of these bytes is spent inside the next
                        # read (it waits for them) - adding it here too double-counted it (idle came out negative)
                        self.busy['write'] += time.perf_counter() - t0
                        self.wire_s += wire
                    self.n_writes += 1
                    continue
                if time.monotonic() - self.last_status >= 0.1:
                    self.read_status()                       # self-limited to one per STATUS_PERIOD_S
                    self.n_status += 1
                    self.busy['status'] += time.perf_counter() - t0
                    continue
                self.read_position(self.ids[self.rr])
                self.rr = (self.rr + 1) % len(self.ids)
                self.busy['position'] += time.perf_counter() - t0
        except Exception as e:   # noqa: BLE001 - e.g. MotionGuard refusal or bus halted by a safety stop
            self.bus_error = f'{type(e).__name__}: {e}'
            self._bus_run = False

    # ------------------------------------------------------------------ statistics
    def stats(self, ticks=None):
        dur = (self.bus_t1 or time.monotonic()) - (self.bus_t0 or time.monotonic())
        tr = np.array(self.t_read) * 1000 if self.t_read else np.array([np.nan])
        n_pos = sum(len(v) for v in self.read_stamps.values())
        hz = {sid: (len(v) - 1) / (v[-1] - v[0]) if len(v) > 2 else 0.0 for sid, v in self.read_stamps.items()}
        gaps = [1000 * g for v in self.read_stamps.values() for g in np.diff(v)] or [np.nan]
        busy = dict(self.busy)
        accounted = busy['write'] + busy['position'] + busy['status']
        pct = {k: 100 * v / dur for k, v in busy.items() if k != 'idle'} if dur > 0 else {}
        if pct:
            pct['idle_or_overhead'] = 100 - sum(pct.values())       # >= 0 up to timing noise: shares are disjoint
            pct['wire_occupancy_of_writes'] = 100 * self.wire_s / dur  # informative: overlaps the 'position' share
            # the reader polls continuously by design, so this is normally True; capacity is judged by reads/tick and
            # the write wait (submit -> on the wire), which are reported separately
            pct['saturated'] = bool(pct['idle_or_overhead'] < 5.0)
        p = lambda v, q: float(np.nanpercentile(np.array(v) * 1000, q)) if len(v) else float('nan')
        return {'bus_seconds': dur, 'position_reads': n_pos, 'status_reads': self.n_status, 'batches_written': self.n_writes,
                'batches_replaced_unsent': self.n_dropped,
                'reads_per_tick': n_pos / ticks if ticks else None,
                'per_joint_feedback_hz_measured': {int(k): round(v, 1) for k, v in hz.items()},
                'per_joint_feedback_hz_min': float(min(hz.values())) if hz else None,
                'same_joint_read_gap_ms': {'p50': float(np.nanpercentile(gaps, 50)), 'p95': float(np.nanpercentile(gaps, 95)),
                                           'max': float(np.nanmax(gaps))},
                'position_read_ms': {'p50': float(np.nanpercentile(tr, 50)), 'p90': float(np.nanpercentile(tr, 90)),
                                     'max': float(np.nanmax(tr))},
                'bus_time_pct': {k: (v if isinstance(v, bool) else round(v, 1)) for k, v in pct.items()} if pct else None,
                'bus_time_s': {k: round(v, 3) for k, v in busy.items() if k != 'idle'}, 'accounted_s': round(accounted, 3),
                'write_wait_ms (submit -> on the wire)': {'p50': p(self.write_delay, 50), 'p99': p(self.write_delay, 99),
                                                          'max': p(self.write_delay, 100)},
                'write_call_ms': {'p50': p(self.write_call, 50), 'max': p(self.write_call, 100)},
                'servo_errors': self.errors['servo'], 'imu_errors': self.errors['imu'], 'bus_error': self.bus_error,
                # whole session (warm-up, homing, hold, PPO); the PPO window alone is in the log's 'imu_attempts'
                'imu_rejects_session': dict(self.filter.rejects), 'imu_read_ms_session': _pct(self.t_imu)}
