"""Floor trial with pickup after IMU calibration (2026-12-05, operator request).

The IMU reader is created ONCE at launch, while Blue Bot rests still on a stable surface: its existing start-up calibration
(ISM330 gyro bias over 1 s, refused if not still) runs then, and the IMU thread is started immediately and keeps sampling
through pickup, homing, lowering and walking. Nothing may re-create, re-open or re-calibrate it afterwards.

ImuContinuity enforces that: the same reader object, the same gyro bias, the same IMU thread still alive, and no gap longer
than MAX_GAP_S between successful IMU reads anywhere since calibration (normal: 10-25 ms; worst seen in a rehearsal 58 ms).
A violation raises ImuStreamLost, whose message tells the operator to set the robot down for a fresh calibration.
Filter rejections (e.g. fast handling during pickup) are successful READS and do not count as loss; read errors do.

2026-12-13 diagnostics (no new reads, no bus traffic, nothing in the 50 Hz loop): the longest gap is located (start / end
relative to calibration, the check labels before and after it) and, when the log is written, classified from the existing
imu_trace: read errors inside it (SPI failures), how late the first attempt after it started (scheduler / GIL starvation:
the thread could not run), and the thread names alive. A failure before walking otherwise left no per-attempt record
(imu_attempts covers only the PPO window).
"""
import select
import sys
import time

import numpy as np

MAX_GAP_S = 0.25
RECAL = 'set Blue Bot down still on a stable surface and restart the launcher for a fresh IMU calibration'


class ImuStreamLost(RuntimeError):
    pass


class ImuContinuity:
    def __init__(self, sensors, max_gap_s=MAX_GAP_S):
        self.s, self.max_gap = sensors, max_gap_s
        self.reader = sensors.imu
        bias = getattr(self.reader, 'bias', None)
        self.bias = None if bias is None else np.array(bias, float).copy()
        self.startup = dict(getattr(self.reader, 'startup', None) or {})
        threads = [t for t in getattr(sensors, '_threads', []) if t.name == 'imu']
        if len(threads) != 1 or not threads[0].is_alive():
            raise ImuStreamLost(f'IMU thread not running at calibration: {RECAL}')
        self.thread = threads[0]
        self.t0 = time.monotonic()
        self.last_ok = None            # end time of the newest successful IMU read seen so far
        self.seen_until = self.t0      # trace entries that started before this were already scanned
        self.max_seen_gap = 0.0
        self.checks = 0
        self.last_where = 'calibration'   # label of the previous check (locates a gap between two checks)
        self.gap_at = None                # where the longest gap lies: {'from', 'to', 'open', 'after_check', 'at_check'}

    def _trace(self):
        for _ in range(5):                                   # the IMU thread appends concurrently
            try:
                return list(self.s.imu_trace)
            except RuntimeError:
                time.sleep(0.001)
        return list(self.s.imu_trace)

    def _gap(self, a, b, where, still_open):
        if b - a > self.max_seen_gap:
            self.max_seen_gap = b - a
            self.gap_at = {'from': a, 'to': b, 'open': still_open, 'after_check': self.last_where, 'at_check': where}

    def status(self, where=''):
        """-> (ok, why). Never raises."""
        s = self.s
        if s.imu is not self.reader:
            return False, 'IMU reader was replaced (restarted) after calibration'
        bias = getattr(s.imu, 'bias', None)
        if (self.bias is None) != (bias is None) or (bias is not None and not np.array_equal(np.asarray(bias, float), self.bias)):
            return False, 'IMU gyro bias changed after calibration (re-calibrated)'
        if dict(getattr(s.imu, 'startup', None) or {}) != self.startup:
            return False, 'IMU start-up record changed after calibration (restarted)'
        imu_threads = [t for t in getattr(s, '_threads', []) if t.name == 'imu']
        if imu_threads != [self.thread]:
            return False, 'IMU sampling thread was restarted after calibration'
        if not self.thread.is_alive() or not getattr(s, '_run', False):
            return False, 'IMU sampling thread stopped'
        now = time.monotonic()
        for a, b, why, _extra in self._trace():
            if a < self.seen_until:
                continue
            if not str(why).startswith('read_error'):
                if self.last_ok is not None:
                    self._gap(self.last_ok, b, where, False)
                self.last_ok = b
            self.seen_until = a + 1e-9
        ref = self.last_ok if self.last_ok is not None else self.t0
        self._gap(ref, now, where, True)
        self.checks += 1
        self.last_where = where or 'status'
        if self.max_seen_gap > self.max_gap:
            return False, (f'IMU stream lost: {1000 * self.max_seen_gap:.0f} ms without a successful IMU read '
                           f'(limit {1000 * self.max_gap:.0f} ms)')
        return True, 'ok'

    def check(self, where=''):
        ok, why = self.status(where)
        if not ok:
            raise ImuStreamLost(f'{why}{" (" + where + ")" if where else ""}: {RECAL}')

    def record(self):
        return {'max_gap_ms': round(1000 * self.max_seen_gap, 1), 'limit_ms': 1000 * self.max_gap, 'checks': self.checks,
                'bias_dps': None if self.bias is None else np.degrees(self.bias).round(3).tolist(), 'startup': self.startup,
                'reader': type(self.reader).__name__, 'longest_gap': self.gap_detail()}

    def gap_detail(self, margin_s=0.05):
        """Where the longest gap was and what the IMU thread did around it, from the existing trace. Never raises."""
        g = self.gap_at
        if g is None:
            return None
        try:
            a, b = g['from'], g['to']
            near = [(s, e, str(w), x) for s, e, w, x in self._trace() if a - margin_s <= s <= b + margin_s]
            inside = [t for t in near if a < t[1] < b]
            after = next((t for t in near if t[1] >= b and t[0] > a - 1e-9), None)
            errs = [t for t in inside if t[2].startswith('read_error')]
            if g['open']:
                kind = 'open at the check: no attempt finished between the newest read and the check'
            elif errs:
                kind = f'{len(errs)} failed IMU read(s) (read_error) inside the gap'
            elif not inside:
                kind = 'no IMU attempt at all inside the gap: the IMU thread did not run (GIL / scheduler starvation)'
            else:
                kind = 'attempts inside the gap, none successful'
            out = {'ms': round(1000 * (b - a), 1), 'from_s': round(a - self.t0, 4), 'to_s': round(b - self.t0, 4),
                   'from_monotonic': round(a, 4), 'between_checks': [g['after_check'], g['at_check']],
                   'attempts_inside': len(inside), 'read_errors_inside': len(errs), 'classification': kind,
                   'outcomes_inside': sorted({t[2] for t in inside})}
            if after is not None:
                x = after[3] if isinstance(after[3], dict) else {}
                out['next_attempt'] = {'start_late_ms': x.get('late_ms'), 'read_ms': round(1000 * (after[1] - after[0]), 2),
                                       'outcome': after[2], 'parts_ms': x.get('parts_ms')}
            import threading
            out['threads'] = sorted(t.name for t in threading.enumerate())
            return out
        except Exception as e:   # noqa: BLE001 - diagnostics must never cost the log itself
            return {'error': f'{type(e).__name__}: {e}'}


def wait_for_enter(prompt, max_s, monitor=None, use_stdin=True, auto_after_s=None, poll_s=0.1):
    """Print `prompt`, then wait for Enter (nothing is commanded while waiting). Keys typed before the prompt are discarded;
    EOF (input closed) and the timeout abort; `monitor()` runs every poll (raises to abort). auto_after_s: simulated
    hardware without keyboard (continue after that many seconds)."""
    if use_stdin and sys.stdin.isatty():
        import termios
        termios.tcflush(sys.stdin, termios.TCIFLUSH)
    print(prompt, flush=True)
    start = time.monotonic()
    while True:
        if monitor is not None:
            monitor()
        if not use_stdin:
            if auto_after_s is not None and time.monotonic() - start > auto_after_s:
                return time.monotonic() - start
            time.sleep(poll_s)
            continue
        if select.select([sys.stdin], [], [], poll_s)[0]:
            if sys.stdin.readline() == '':
                raise RuntimeError('input closed while waiting (no Enter): not confirmed')
            if monitor is not None:
                monitor()
            return time.monotonic() - start
        if time.monotonic() - start > max_s:
            raise RuntimeError(f'not confirmed within {max_s:.0f} s')
