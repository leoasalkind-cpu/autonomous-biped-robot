"""Separately-enabled motor control for supported (suspended) tests. NOT used by dry_run.py.

PROTOCOL: identical to Blue Bot's calibration dashboard (~/blue_bot_calibration/protocol.py) - the DIRECT
Hiwonder bus-servo protocol on /dev/ttyUSB0 @ 115200 (55 55 ID LEN CMD params CHK), not a controller-board
protocol. tests/test_motor.py compares every frame byte-for-byte with that protocol.py when it is present.
    SERVO_MOVE_TIME_WRITE      cmd 1,  len 7: counts u16 LE + time ms u16 LE  (hardware evidence: dashboard jog log)
    SERVO_MOVE_STOP            cmd 12, len 3                                   (bytes match the original scripts)
    SERVO_LOAD_OR_UNLOAD_WRITE cmd 31, len 4, param 0x00 = release torque     (no hardware evidence yet ->
    SERVO_LOAD_OR_UNLOAD_READ  cmd 32, 1-byte reply 0/1                        confirmed by reading cmd 32 back)
Batched moves: several MOVE frames concatenated in one write (MotorBus.move_many); MotionGuard checks every frame.
Safe stop = dashboard procedure: MOVE_STOP + release for every servo (twice), then read the torque state back.
No other write (ID, offset, angle limits, mode, LOAD 0x01, MOVE_START, ...) can be sent: MotionGuard rejects every
other frame, and move frames only pass if the target lies inside that servo's motion window.

Safety layers (all active during motion):
  * arming: --enable-motion + env BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK + spoken checklist + typed code,
    once per run;
  * motion windows: verified permitted counts, intersected with the TRAINING limits, minus a margin; ankles
    (ID 1 overheated at full dorsiflexion) limited to >= -19.8 deg (3 deg extra margin, validated in MuJoCo);
  * velocity limit on every commanded step; the tests also pass each move's time to the servo;
  * watchdog: no heartbeat for `timeout_s` -> torque off on all servos;
  * tracking / collision: measured position far from the command for several reads -> stop (blocked joint);
  * communication: a servo not answering twice in a row -> stop;
  * temperature: read before arming and during the test (ID 1 stricter) -> stop;
  * Ctrl+C / SIGTERM / exception / normal exit -> torque off (unload) on all 8 servos, sent twice.
  A torque release makes the robot go limp: it must be suspended. The physical servo-power switch remains the
  real emergency stop (the software cannot stop a servo if the bus or the Pi hangs).
"""
import math
import os
import random
import signal
import threading
import time

import numpy as np

from .hardware_pi import ALLOWED_FRAMES as READ_FRAMES
from .hardware_pi import ServoReader
from .motion_gate import TransmitGuard

MOVE, STOP, UNLOAD, TORQUE_READ = 1, 12, 31, 32
SERVO_IDS = range(1, 9)
ANKLE_MIN_DEG = -19.8          # both ankles (symmetric policy); ID 1 overheated at the -22.8 deg limit
LIMIT_MARGIN_DEG = 2.0         # inside the training limits for every joint
ENV_KEY, ENV_VALUE = 'BLUEBOT_MOTION_ENABLE', 'I_ACCEPT_THE_RISK'


def frame(servo_id, cmd, params=b''):
    body = bytes([servo_id, len(params) + 3, cmd]) + bytes(params)
    return b'\x55\x55' + body + bytes([(~sum(body)) & 0xFF])


def move_frame(servo_id, counts, ms):
    return frame(servo_id, MOVE, int(counts).to_bytes(2, 'little') + int(ms).to_bytes(2, 'little'))


def unload_frame(servo_id):
    return frame(servo_id, UNLOAD, b'\x00')


def stop_frame(servo_id):
    return frame(servo_id, STOP)


TORQUE_READ_FRAMES = {frame(i, TORQUE_READ) for i in SERVO_IDS}


def split_frames(data):
    """Concatenated protocol frames -> list of frames; raises ValueError if the bytes are not whole frames."""
    out, i = [], 0
    while i < len(data):
        if data[i:i + 2] != b'\x55\x55' or i + 4 > len(data):
            raise ValueError(f'not a frame boundary at byte {i}')
        n = data[i + 3] + 3
        if i + n > len(data):
            raise ValueError('truncated frame')
        out.append(bytes(data[i:i + n]))
        i += n
    return out


class MotionWindows:
    """Per-servo allowed target counts: permitted counts AND training limits minus LIMIT_MARGIN_DEG, ankles >= -19.8."""

    def __init__(self, servo_map, extra_margin_deg=0.0):
        sm = servo_map
        lo = sm.lo + math.radians(LIMIT_MARGIN_DEG + extra_margin_deg)
        hi = sm.hi - math.radians(LIMIT_MARGIN_DEG + extra_margin_deg)
        for i in (3, 7):
            lo[i] = max(lo[i], math.radians(ANKLE_MIN_DEG))
        self.lo_rad, self.hi_rad = lo, hi
        c1, c2 = sm.rad_to_counts(lo), sm.rad_to_counts(hi)
        pc = sm.perm_counts
        self.by_id = {}
        for i, sid in enumerate(sm.ids):
            a, b = sorted((c1[i], c2[i]))
            self.by_id[int(sid)] = (int(math.ceil(max(a, pc[i].min()))), int(math.floor(min(b, pc[i].max()))))

    def ok(self, sid, counts):
        lo, hi = self.by_id.get(sid, (1, 0))
        return lo <= counts <= hi


class MotionGuard(TransmitGuard):
    """Accepts: the 24 verified read frames + torque-state reads (cmd 32); move frames (ID 1-8, counts inside that
    servo's window, time 20..3000 ms); MOVE_STOP and release (31, 0x00) frames for ID 1-8. Everything else raises."""

    def __init__(self, port, windows, log=None):
        def allow(f):
            if f in READ_FRAMES or f in TORQUE_READ_FRAMES:
                return True
            if len(f) < 6 or f[:2] != b'\x55\x55' or f[2] not in SERVO_IDS or (sum(f[2:]) % 256) != 255:
                return False
            sid, ln, cmd = f[2], f[3], f[4]
            if cmd == UNLOAD:
                return ln == 4 and f[5] == 0
            if cmd == STOP:
                return ln == 3 and len(f) == 6
            if cmd == MOVE and ln == 7:
                counts, ms = int.from_bytes(f[5:7], 'little'), int.from_bytes(f[7:9], 'little')
                return windows.ok(sid, counts) and 20 <= ms <= 3000
            return False
        super().__init__(port, allow=allow, log=log)

    def write(self, data):
        """A write may hold several frames (batched moves): EVERY frame is checked, and if any one is not allowed
        nothing at all is sent."""
        data = bytes(data)
        try:
            frames = split_frames(data)
        except ValueError as e:
            self.blocked += 1
            self._log.append(data.hex())
            raise PermissionError(f'MotionGuard blocked a malformed write ({e}): {data.hex()}') from None
        for f in frames:
            if not self._allow(f):
                self.blocked += 1
                self._log.append(data.hex())
                raise PermissionError(f'MotionGuard blocked frame {f.hex()} (whole write of {len(frames)} frames refused)')
        return self._port.write(data)


class MotorBus:
    """Reads and writes on ONE serial bus, serialized by a lock, every write through MotionGuard and timed."""

    def __init__(self, hw, servo_map, windows, raw=None):
        bus = hw['servo_bus']
        self.reader = ServoReader(bus['port'], bus['baud'], bus['timeout_s'], flush=bus.get('flush_after_write', False), raw=raw)
        self.reader.bus = MotionGuard(self.reader.raw, windows)
        self.map, self.windows = servo_map, windows
        self.lock = threading.RLock()
        self.write_s = []
        self.last_cmd = {}
        self.halted = False         # latched by unload_all(): no move can follow a torque-off in this run

    def read_counts(self, sid):
        with self.lock:
            return self.reader.position_counts(sid)

    def read_all(self):
        out = {}
        for sid in SERVO_IDS:
            try:
                out[sid] = self.read_counts(sid)
            except (OSError, RuntimeError):
                out[sid] = None
        return out

    def status(self, sid):
        with self.lock:
            return float(self.reader.temperature_c(sid)), self.reader.voltage_v(sid)

    def move(self, sid, counts, ms):
        if self.halted:
            raise PermissionError('bus halted by a torque-off: no further moves in this run')
        if not self.windows.ok(sid, counts):
            raise PermissionError(f'target {counts} for servo {sid} outside its motion window {self.windows.by_id[sid]}')
        with self.lock:
            if self.halted:     # re-checked under the lock: a torque-off can never be followed by this move
                raise PermissionError('bus halted by a torque-off: no further moves in this run')
            t0 = time.perf_counter()
            self.reader.bus.write(move_frame(sid, counts, ms))
            self.write_s.append(time.perf_counter() - t0)
        self.last_cmd[sid] = counts

    def move_many(self, counts_by_id, ms):
        """All targets in ONE serial write (the frames concatenated, as Juan's hiwonder.Bus.move_many). Same bytes on
        the wire as separate writes (8 x 10 bytes = 6.9 ms at 115200 baud), one system call. Every frame must lie
        inside its servo's motion window, or nothing is sent."""
        if self.halted:
            raise PermissionError('bus halted by a torque-off: no further moves in this run')
        for sid, c in counts_by_id.items():
            if not self.windows.ok(sid, c):
                raise PermissionError(f'target {c} for servo {sid} outside its motion window {self.windows.by_id[sid]}')
        data = b''.join(move_frame(sid, c, ms) for sid, c in counts_by_id.items())
        with self.lock:
            if self.halted:
                raise PermissionError('bus halted by a torque-off: no further moves in this run')
            t0 = time.perf_counter()
            self.reader.bus.write(data)
            self.write_s.append(time.perf_counter() - t0)
        self.last_cmd.update(counts_by_id)

    def torque_on(self, sid):
        """SERVO_LOAD_OR_UNLOAD_READ (cmd 32): True/False, or None if the servo does not answer."""
        with self.lock:
            bus = self.reader.bus
            try:
                bus.reset_input_buffer()
                bus.write(frame(sid, TORQUE_READ))
                if self.reader.flush_after_write:
                    bus.flush()
                r = bus.read(7)
            except Exception:   # noqa: BLE001
                return None
        if len(r) != 7 or r[:2] != b'\x55\x55' or r[2] != sid or r[3] != 4 or r[4] != TORQUE_READ or sum(r[2:]) % 256 != 255:
            return None
        return r[5] == 1

    def unload_all(self, repeats=2, verify=True):
        """Dashboard safe-stop: MOVE_STOP + release torque on all 8 servos (twice), then read the torque state back.
        The robot goes LIMP. Never raises. Returns {'frames': n, 'torque_on': {sid: True/False/None}, 'timing': {...}}.
        2026-12-08 'timing' (time.monotonic(), logging only; frames, order and read-back unchanged): called, first_frame
        (first frame written), release_sent (the first full MOVE_STOP + release round to all 8 written to the port),
        frames_done (both rounds), readback_done (torque state read back; None without verify)."""
        t_called = time.monotonic()
        with self.lock:             # first, under the lock: a move queued in another thread can no longer pass
            self.halted = True
        sent, t_first, t_round1 = 0, None, None
        for rep in range(repeats):
            for sid in SERVO_IDS:
                for f in (stop_frame(sid), unload_frame(sid)):
                    try:
                        with self.lock:
                            self.reader.bus.write(f)
                        sent += 1
                        if t_first is None:
                            t_first = time.monotonic()
                    except Exception:   # noqa: BLE001 - keep trying the others
                        pass
            if rep == 0:
                t_round1 = time.monotonic()
            time.sleep(0.01)
        t_frames = time.monotonic()
        state = {sid: self.torque_on(sid) for sid in SERVO_IDS} if verify else {}
        timing = {'called': round(t_called, 4), 'first_frame': None if t_first is None else round(t_first, 4),
                  'release_sent': None if t_round1 is None or sent == 0 else round(t_round1, 4), 'frames_done': round(t_frames, 4),
                  'readback_done': round(time.monotonic(), 4) if verify else None}
        return {'frames': sent, 'torque_on': state, 'timing': timing}

    def close(self):
        try:
            self.reader.close()
        except Exception:   # noqa: BLE001
            pass


class Watchdog:
    """Calls `on_trip` (torque off) if feed() is not called for `timeout_s`, or on stop_now()."""

    def __init__(self, on_trip, timeout_s=0.3):
        self.on_trip, self.timeout = on_trip, timeout_s
        self.last, self.tripped, self.reason = time.monotonic(), False, None
        self._run = True
        self._t = threading.Thread(target=self._loop, daemon=True, name='watchdog')
        self._t.start()

    def feed(self):
        self.last = time.monotonic()

    def _loop(self):
        while self._run and not self.tripped:
            if time.monotonic() - self.last > self.timeout:
                self.stop_now(f'watchdog: no heartbeat for {self.timeout * 1000:.0f} ms')
            time.sleep(0.02)

    def stop_now(self, reason):
        if not self.tripped:
            self.tripped, self.reason = True, reason
            self.tripped_at = time.monotonic()           # 2026-12-08: decision time for the floor plot (logging only)
            self.on_trip()

    def close(self):
        self._run = False


def arm(enable_flag, ask=input, say=print, checklist=None):
    """Explicit, per-run authorization. Returns True only if every condition holds."""
    if not enable_flag:
        say('Motion not requested (--enable-motion missing): nothing will move.')
        return False
    if os.environ.get(ENV_KEY) != ENV_VALUE:
        say(f'Refused: set {ENV_KEY}={ENV_VALUE} in this shell to authorize powered motion.')
        return False
    items = checklist or [
        'Blue Bot is SUSPENDED (feet cannot touch anything) and secured against swinging into objects',
        'You can reach the PHYSICAL servo-power switch / plug and have tested that it cuts servo power',
        'People and cables are clear of the legs',
        'You will stop with Ctrl+C or the power switch if anything looks wrong',
    ]
    for it in items:
        if ask(f'  CONFIRM: {it}? type yes: ').strip().lower() != 'yes':
            say('Refused: checklist not confirmed.')
            return False
    code = f'{random.randint(0, 9999):04d}'
    if ask(f'  Type the code {code} to start powered motion: ').strip() != code:
        say('Refused: wrong code.')
        return False
    return True


def command_line_authorized(enable_flag, say=print):
    """Per-run authorization taken from the operator's own command line (2026-12-05 operator decision, used by
    ppo_suspended_test.py for --floor and --home-only): BOTH --enable-motion AND BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK,
    typed by the operator for this run, authorize it. No checklist questions, no random code. Every other gate (rehearsal
    gate, homing read-back, static check, limits, watchdogs, torque off) is unchanged and still runs after this."""
    if not enable_flag:
        say('Motion not requested (--enable-motion missing): nothing will move.')
        return False
    if os.environ.get(ENV_KEY) != ENV_VALUE:
        say(f'Refused: set {ENV_KEY}={ENV_VALUE} in this command to authorize powered motion.')
        return False
    say(f'AUTHORIZED for this run by the command line (--enable-motion + {ENV_KEY}={ENV_VALUE}); proceeding while '
        'the automatic checks pass. Ctrl+C or the servo-power switch stops it.')
    return True


def install_stop_handlers(stop):
    def handler(signum, _frame):
        stop(f'signal {signum}')
        raise KeyboardInterrupt
    signal.signal(signal.SIGINT, handler)
    signal.signal(signal.SIGTERM, handler)
