"""Live state bridge from a running V19 session walker to the Blue-Bot agent (stdlib only).

Installed into the walker as bluebot_deploy/agent_bridge.py by walker_bridge/apply_bridge.py.
Items 1-3 are inert unless BLUEBOT_AGENT_STATUS is set; items 4-5 (servo bus hand-over, servo health) run in every launch.

What it adds (all inside the walker process, so it holds even if the hub or agent dies):
  1. STATUS   an atomic JSON file (BLUEBOT_AGENT_STATUS) written at 10 Hz and on every phase change:
              phase (walk / braking / standing / turn / finish), segment, session time and limit, measured
              IMU yaw / tilt, joint tracking, faults, the controller's command records (accepted / why /
              responded), and at the end the stop reason (e.g. the SAFETY STOP text).
  2. BOUND    a walk segment started by an agent command is stopped by the walker after
              BLUEBOT_AGENT_MAX_WALK_S (default 8 s) of walking (source 'agent-bound').
  3. LEASE    while such a walk segment walks, the agent must touch BLUEBOT_AGENT_HEARTBEAT at least every
              BLUEBOT_AGENT_HEARTBEAT_S (default 3 s); otherwise the walker stops it (source 'agent-lost').
Stops go through the existing CommandHandler, so they are logged and handled exactly like 's' or the FIFO.
Nothing here starts motion, homes, or changes torque.

Servo bus hand-over and servo health (bridge v2, active in every launch, not only with BLUEBOT_AGENT_STATUS):
  4. CLAIM    ServoReader calls claim_servo_bus(port) before it opens a REAL port (fakes pass raw= and skip it).
              The hub's read-only telemetry holds the same flock ($XDG_RUNTIME_DIR/bluebot/servo bus.lock) while
              it has the port open; it sees the request file, closes the port, then releases the lock. The walker
              keeps the lock until it exits, so the two processes never have the port open together. If the
              lock is not released within CLAIM_TIMEOUT_S the walker refuses to start (nothing has moved yet).
  5. HEALTH   publish_servo_health(sensors) writes the controller's own samples (temperature, supply voltage,
              position counts, each with its own monotonic stamp) to servo_status.json at 5 Hz from a daemon
              thread. It only reads the samples dict; the bus traffic and the safety checks are unchanged.
"""
import fcntl
import json
import math
import os
import sys
import threading
import time
from pathlib import Path

CLAIM_TIMEOUT_S = 5.0
HEALTH_EVERY_S = 0.2
_bus_lock = None            # kept open for the life of the process: the flock is released when the walker exits


def runtime_dir():
    """Same rule as the hub's devices.py: XDG_RUNTIME_DIR, else /run/user/<uid>, else /tmp."""
    xdg = os.environ.get('XDG_RUNTIME_DIR')
    if xdg:
        return Path(xdg)
    run = Path(f'/run/user/{os.getuid()}')
    return run if run.is_dir() else Path('/tmp')


def claim_servo_bus(port, timeout_s=CLAIM_TIMEOUT_S):
    """Take the servo-bus lock before opening `port`; ask the hub's read-only telemetry to hand it over."""
    global _bus_lock
    if _bus_lock is not None:
        return
    lock_dir = runtime_dir() / 'bluebot'
    try:
        lock_dir.mkdir(parents=True, exist_ok=True)
        handle = open(lock_dir / 'servo bus.lock', 'a+')
    except OSError:
        return                                       # no lock directory: exclusive open still refuses a second owner
    request = lock_dir / 'servo bus.request'
    me = f'V19 walker pid {os.getpid()} ({Path(sys.argv[0]).name})'
    try:
        request.write_text(json.dumps({'pid': os.getpid(), 'who': me, 'port': str(port), 'wall_ts': time.time()}))
    except OSError:
        pass
    end = time.monotonic() + timeout_s
    try:
        while True:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() > end:
                    handle.seek(0)
                    holder = handle.read().strip() or 'another process'
                    handle.close()
                    raise RuntimeError(f'servo bus still held by {holder} after {timeout_s:g} s; stop it, then start '
                                       f'the walker again (nothing was moved)') from None
                time.sleep(0.02)
    finally:
        try:
            if json.loads(request.read_text()).get('pid') == os.getpid():
                request.unlink()
        except (OSError, ValueError):
            pass
    handle.seek(0)
    handle.truncate()
    handle.write(f'{me}; servo health published via the agent bridge')
    handle.flush()
    _bus_lock = handle


def _health_path():
    p = os.environ.get('BLUEBOT_SERVO_STATUS')
    if p:
        return None if p.lower() in ('off', 'none', '0') else Path(p)
    a = os.environ.get('BLUEBOT_AGENT_STATUS')
    return Path(a).with_name('servo_status.json') if a else runtime_dir() / 'bluebot' / 'agent' / 'servo_status.json'


def publish_servo_health(sensors, fake=None):
    """Daemon thread: the walker's own servo samples -> servo_status.json (5 Hz). Never raises into the walker."""
    path = _health_path()
    if fake is None:
        fake = _bus_lock is None
    explicit = bool(os.environ.get('BLUEBOT_SERVO_STATUS') or os.environ.get('BLUEBOT_AGENT_STATUS'))
    if path is None or (fake and not explicit):      # fake ports (unit tests) never write the default runtime file
        return None
    try:
        names = list(getattr(sensors.map, 'names', []))
        ids = list(sensors.ids)
    except Exception:                                # noqa: BLE001 - display only
        return None
    base = {'v': 2, 'pid': os.getpid(), 'source': 'V19 walker (controller samples)', 'fake': bool(fake),
            'names': dict(zip([str(i) for i in ids], names)), 'started_wall': time.time()}

    def run():
        tmp = path.with_name('.' + path.name + '.tmp')
        while True:
            try:
                now_m, now_w = time.monotonic(), time.time()
                servos = {}
                for sid in ids:
                    smp = dict(sensors.samples.get(sid) or {})
                    servos[str(sid)] = {'counts': smp.get('counts'), 'pos_mono': smp.get('stamp'),
                                        'temp_c': smp.get('temp_c'), 'temp_mono': smp.get('temp_stamp'),
                                        'vin_v': smp.get('vin_v'), 'vin_mono': smp.get('vin_stamp')}
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp.write_text(json.dumps(dict(base, wall_ts=now_w, mono=now_m, servos=servos), separators=(',', ':'),
                                          default=str))
                os.replace(tmp, path)
            except Exception:                        # noqa: BLE001 - a status write must never stop the walker
                pass
            time.sleep(HEALTH_EVERY_S)

    t = threading.Thread(target=run, daemon=True, name='agent-servo-health')
    t.start()
    return t

PUBLISH_EVERY = 5           # ticks (50 Hz loop -> 10 Hz)

# ---------------------------------------------------------------------- dashboard-controlled session (2026-12-09)
# A walker launched by the hub with --dashboard-session publishes its SETUP steps (IMU calibration, waiting for Home,
# homing, waiting for Stand, static check) and its FINAL record (torque read-back, log, plot, exit) to the same status
# file, so the dashboard can show each step and "Torque off confirmed" only after the servos read back OFF.
_SESSION = {}               # merged into every status record: session_id, torque state, walker identity


def session_base(**kw):
    """fields carried in every later status record (e.g. torque='on' once homing starts)."""
    _SESSION.update({k: v for k, v in kw.items()})


def write_status(extra, merge=False):
    """atomic write of the status file (BLUEBOT_AGENT_STATUS); merge=True keeps the previous record's fields."""
    path = os.environ.get('BLUEBOT_AGENT_STATUS')
    if not path:
        return
    p = Path(path)
    rec = {}
    if merge:
        try:
            rec = json.loads(p.read_text())
        except (OSError, ValueError):
            rec = {}
    rec.update({'v': 1, 'pid': os.getpid()})
    rec.update(_SESSION)
    rec.update(extra)
    rec.update({'wall_ts': time.time(), 'mono': round(time.monotonic(), 4)})
    tmp = p.with_name('.' + p.name + '.tmp')
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(rec, separators=(',', ':'), default=str))
        os.replace(tmp, p)
    except OSError:
        pass                                     # a status write must never stop the walker


def setup_status(step, detail, **extra):
    """a setup step before the walking loop: state 'setup' (the agent can send no command)."""
    write_status({'state': 'setup', 'phase': 'setup', 'standing': False,
                  'setup': {'step': step, 'detail': detail, 'since_wall': time.time()}, **extra})


def final_status(**extra):
    """after the loop / on any exit: merged into the last record (state stays 'ended' so the agent stops waiting)."""
    write_status(extra, merge=True)


def _f(x, nd=3):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if v != v else round(v, nd)


class AgentBridge:
    @classmethod
    def from_env(cls, **kw):
        path = os.environ.get('BLUEBOT_AGENT_STATUS')
        return cls(Path(path), **kw) if path else None

    def __init__(self, path, walker='', bundle_sha256='', session_limit_s=None, mode='', fake=False, motion_enabled=False,
                 joint_names=()):
        self.path = Path(path)
        self.max_walk_s = float(os.environ.get('BLUEBOT_AGENT_MAX_WALK_S', '8'))
        hb = os.environ.get('BLUEBOT_AGENT_HEARTBEAT')
        self.heartbeat = Path(hb) if hb else None
        self.heartbeat_s = float(os.environ.get('BLUEBOT_AGENT_HEARTBEAT_S', '3'))
        self.base = {'v': 1, 'pid': os.getpid(), 'walker': walker, 'bundle_sha256': bundle_sha256, 'mode': mode, 'fake': bool(fake),
                     'motion_enabled': bool(motion_enabled), 'session_limit_s': _f(session_limit_s, 2), 'joint_names': list(joint_names),
                     'agent_limits': {'max_walk_s': self.max_walk_s, 'heartbeat': str(self.heartbeat) if self.heartbeat else None,
                                      'heartbeat_s': self.heartbeat_s}}
        self.auto_stops = []
        self._stopped_seg = None
        self._last_key = None
        self.started_wall = time.time()
        self._write({'state': 'starting', 'phase': 'idle'})

    # ------------------------------------------------------------------ helpers
    def _write(self, extra):
        rec = dict(self.base, **_SESSION)
        rec.update(extra, wall_ts=time.time(), mono=round(time.monotonic(), 4))
        tmp = self.path.with_name('.' + self.path.name + '.tmp')
        try:
            tmp.write_text(json.dumps(rec, separators=(',', ':'), default=str))
            os.replace(tmp, self.path)
        except OSError:
            pass                                     # a status write must never stop the walker

    def _heartbeat_age(self):
        if self.heartbeat is None:
            return None
        try:
            return time.time() - self.heartbeat.stat().st_mtime
        except OSError:
            return float('inf')

    # ------------------------------------------------------------------ per tick (main loop, after the commands of this tick)
    def tick(self, k, ctl, handler, imu=None, q_meas=None, q_cmd=None, faults=(), cmd_dist_m=None):
        seg = ctl.segments[-1] if getattr(ctl, 'segments', None) else None
        phase = ctl.phase_name
        agent_walk = (seg is not None and seg['kind'] == 'walk' and phase == 'walk' and 'agent' in str(seg.get('why', '')))
        if agent_walk and self._stopped_seg != seg['i']:
            walked = float(ctl.seg.t)
            hb = self._heartbeat_age()
            why = None
            if walked >= self.max_walk_s:
                why = ('agent-bound', f'walk bound {self.max_walk_s:g} s reached')
            elif hb is not None and hb > self.heartbeat_s:
                why = ('agent-lost', f'agent heartbeat {hb:.1f} s old (> {self.heartbeat_s:g} s)')
            if why is not None:
                ok = handler.dispatch('Stop_and_Stand', source=why[0])
                self._stopped_seg = seg['i']
                self.auto_stops.append({'segment': seg['i'], 'source': why[0], 'why': why[1], 'walked_s': round(walked, 3),
                                        'session_t': round(float(ctl.session_t), 3), 'accepted': bool(ok)})
        key = (len(ctl.segments), phase)
        if k % PUBLISH_EVERY and key == self._last_key:
            return
        self._last_key = key
        g = None if imu is None else imu.get('gravity_robot')
        tilt = pitch = roll = None
        if g is not None:
            gx, gy, gz = (float(v) for v in g)
            n = math.sqrt(gx * gx + gy * gy + gz * gz) or 1.0
            tilt = math.degrees(math.acos(max(-1.0, min(1.0, -gz / n))))
            pitch = math.degrees(math.atan2(gx, -gz))  # + = leaning forward (nose down); the walker's pitch_roll_deg
            roll = math.degrees(math.atan2(-gy, -gz))  # + = right side down
        track = None
        if q_meas is not None and q_cmd is not None:
            track = max(abs(float(a) - float(b)) for a, b in zip(q_meas, q_cmd))
        try:
            ref = math.degrees(ctl.watchdog_heading())
            err = ctl.tracking_error_deg()
        except Exception:                            # noqa: BLE001 - display only
            ref = err = None
        self._write({
            'state': 'running', 'tick': k, 'phase': phase, 'standing': phase == 'standing',
            'session_t': _f(ctl.session_t), 'segment_t': _f(getattr(ctl.seg, 't', None)),
            'segment': None if seg is None else {key_: seg.get(key_) for key_ in ('i', 'kind', 'why', 'start_session_t', 'heading_target_deg')},
            'segments': len(ctl.segments),
            'pending': None if getattr(ctl, '_pending', None) is None else ctl._pending.get('command'),
            'imu': None if imu is None else {'yaw_deg': _f(math.degrees(float(imu['yaw'])), 2),
                                             'sample_age_ms': _f(1000 * (time.monotonic() - float(imu['stamp'])), 1),
                                             'tilt_deg': _f(tilt, 2), 'pitch_deg': _f(pitch, 2), 'roll_deg': _f(roll, 2),
                                             'gyro_norm_rad_s': _f(math.sqrt(sum(float(v) ** 2 for v in imu['gyro_robot'])), 3),
                                             'reference': 'walker IMU yaw since its launch calibration (measured, drifts)'},
            'heading_reference_deg': _f(ref, 2), 'heading_error_deg': _f(err, 2),
            'joints': None if q_meas is None else {'q_meas_rad': [_f(v, 4) for v in q_meas],
                                                   'max_tracking_error_deg': _f(None if track is None else math.degrees(track), 2)},
            'faults': list(faults)[:3],
            'commanded_distance_m_not_measured': _f(cmd_dist_m, 4),
            'commands': [dict(c) for c in ctl.commands[-12:]],
            'auto_stops': self.auto_stops[-6:],
            'heartbeat_age_s': _f(self._heartbeat_age(), 2),
        })

    def ended(self, reason, ctl=None):
        """the PPO loop ended (session time up, Ctrl+C or a SAFETY STOP). The walker will now home and torque off."""
        req = getattr(ctl, 'end_request', None) if ctl is not None else None
        if not reason and req:
            reason_text = f"{req.get('source')} at session t {req.get('session_t')} s (normal shutdown)"
        else:
            reason_text = str(reason) if reason else 'session time ended'
        extra = {'state': 'ended', 'phase': 'ended', 'standing': False, 'end_reason': reason_text, 'end_request': req,
                 'safety_stop': bool(reason) and 'SAFETY STOP' in str(reason), 'auto_stops': self.auto_stops[-6:]}
        if ctl is not None and getattr(ctl, 'segments', None):
            extra['commands'] = [dict(c) for c in ctl.commands[-12:]]
            extra['session_t'] = _f(ctl.session_t)
            seg = ctl.segments[-1]
            extra['segment'] = {key_: seg.get(key_) for key_ in ('i', 'kind', 'why', 'start_session_t', 'heading_target_deg')}
        self._write(extra)
