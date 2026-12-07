"""stop_and_stand_v1 - Blue Bot motion commands move_forward(distance_m) and stop_and_stand(), pure NumPy (Pi-portable).

    from sas_controller import StopAndStandV1
    ctl = StopAndStandV1()                       # walker = frozen V06-B3-A 300K composite (portable NumPy export, read-only)
    ctl.begin(obs, yaw)                          # once, while standing in the homed crouch (captures the upright IMU reference)
    ctl.move_forward(0.5)                        # -> {'accepted': True, 'command_id': ...}
    ctl.stop_and_stand()                         # cancels the active walking goal; controlled stop from the current gait phase
    req = ctl.pre_tick(dt)                       # clock / heading resets the plant must apply before observing
    out = ctl.tick(obs, yaw, dt)                 # -> {'cmd': m/s, 'amp': reference amplitude scale, 'action': residual (8), 'status': ...}

INPUTS (all exist on the Pi): the walker's 106-entry actor observation (IMU gravity + low-passed gyro, servo angle / speed
feedback, own past actions, command, gait clock, IMU heading error, reference offsets), the IMU yaw, the controller's own time
and gait clock. Nothing here reads the simulator state. The joint target is formed downstream exactly as the deployed
controller does: target = clip(ref(phase, cmd, t, ref_amp * amp) + 0.25 * lowpass_0.6(action), training limits).

BEHAVIOUR (the controlled braking-and-standing baseline):
  WALKING   frozen V06-B3-A residual on the stepping reference; command ramps 0 -> 0.070 m/s at 0.014 m/s^2 (the trained ramp);
            the reference ramps in over 1 s after every (re)start and the composite's startup window restarts (t_walk = 0, gait
            phase 0, heading target = current IMU yaw) exactly like the trained robot start.
            Distance (move_forward): ODOMETRY = odo_gain x integral of the commanded speed along the start heading (the
            only distance estimate the Pi has; the robot has no position sensor). Braking begins when
            est + v_cmd x stop_time_s >= distance (stop_time_s = calibrated travel after a stop request / speed).
  STOPPING  stop_and_stand() (or the goal's own braking) cancels the goal at once: the command brakes at brake_decel to 0,
            the stepping reference's amplitude fades to 0 over fade_s starting at the next double-support midpoint of the CURRENT
            gait phase (phase 0 or 0.5: no foot scheduled in the air, sway crossing zero) - so the swing in progress finishes and
            the sway decays smoothly instead of stopping at peak lateral velocity; the walker's residual cross-fades
            (blend_s) to the STAND controller. 'stopping' is reported.
  STANDING  reference amplitude 0 = both feet in the home crouch (equal knees, flat soles, torso upright); the stand
            controller keeps balancing (ankle-pitch PD on IMU pitch / pitch rate, hip-roll damping on roll rate). 'standing' is
            reported once settled (IMU rate < settle_gyro and every servo speed < settle_qd for settle_hold_s after the fade).
            Standing persists until a FRESH move_forward arrives: silence, timers, repeated stops and re-delivered (duplicate
            command_id) commands never start motion. A fresh move_forward received while still stopping is queued and starts once
            standing is reached (clean restart from rest).
SAFETY: emergency_stop() latches (torque-off request, nothing is accepted afterwards). The protective floor rules (tilt 15 deg,
rotation 3 rad/s, heading error 20 deg), the joint/training limits, the -19.8 deg ankle floor and the stall-lag rule are enforced
downstream (simulator env / Pi safety layer) and are never relaxed here; protective() mirrors the IMU rules for the controller's
own logging. A control-loop watchdog trips if two ticks are more than watchdog_s apart.
"""
import math
import sys
import uuid
from pathlib import Path

import numpy as np

VERSION = 'stop_and_stand_v1'
PKG = Path(__file__).resolve().parents[3]
WALKER_DIR = PKG / 'portable' / 'v06b3a_300k'
if str(PKG / 'portable') not in sys.path:
    sys.path.insert(0, str(PKG / 'portable'))

# V2 actor observation (history 3): frames [sensor(22) | action(8)] x 3, newest LAST
I_GRAV, I_GYRO, I_Q, I_QD = slice(60, 63), slice(63, 66), slice(66, 74), slice(74, 82)
I_CMD, I_CLOCK, I_YAWERR = slice(90, 93), slice(93, 95), slice(95, 97)
ANKLES, HIP_ROLLS, KNEES = (3, 7), (0, 4), (2, 6)
RES_SCALE = 0.25                     # 1 action unit = 0.25 rad of residual (deploy_config residual_scale)
THIGH, SHIN = 0.08075, 0.09825       # hip-pitch -> knee -> ankle axes (MJCF; identical to reference.py / deploy reference.py)
SWING = ((0.25, 0.35), (0.75, 0.35))  # (mid-swing phase, swing fraction) of the physical LEFT / RIGHT leg (reference schedule)


def ankle_fwd(hip, knee):
    """fore-aft ankle position relative to the hip-pitch axis (+ forward), sagittal 2-link FK (reference.leg_fk)."""
    return -THIGH * math.sin(hip) - SHIN * math.sin(hip + knee)


def in_swing(phase, leg):
    c, f = SWING[leg]
    return abs(((phase - c + 0.5) % 1.0) - 0.5) <= 0.5 * f

DEFAULTS = dict(
    v_cruise=0.070, accel=0.014,                          # promoted command, V05/B3 time-scaled ramp (0.01 x v / 0.05)
    brake_decel=0.12,                                     # m/s^2 on a stop request (0.070 -> 0 in 0.58 s)
    fade_s=0.6, fade_align=True, fade_after_brake=False,  # reference amplitude fade (one gait cycle)
    fade_wait_max_s=0.35,
    inplace_s=0.0,                                        # step in place (stride 0) this long after the command reaches 0, so
                                                          # each foot is set down at its home position before the fade                                 # fade starts at the latest this long after the request (> half a cycle)
    blend_s=0.4, blend_delay_s=0.0,                       # walker residual -> stand controller cross-fade
    ramp_s=1.0,                                           # reference ramp-in after a (re)start (= reference.ramp_s)
    settle_gyro=0.10, settle_qd=0.30, settle_hold_s=0.5,  # 'standing' report: 0.5 s mean of the IMU rate (rad/s)
    settle_avg_s=0.5,                                     # and every servo speed reading (rad/s) below these for settle_hold_s
    stand_kp_pitch=0.0, stand_kd_pitch=0.02, stand_kd_roll=0.0, stand_limit=0.3,   # ankle pitch-rate damping (DEV sign check)
    odo_gain=1.0, stop_time_s=0.5,                        # calibrated on DEV seeds (see sas_calibrate.py)
    odo_mode='command',                                   # 'command': odo_gain x integral of the command; 'kinematic': stance-leg
    kin_gain=1.0,                                         # FK from servo angles + gait-clock stance schedule, x kin_gain
    max_distance_m=5.0, goal_timeout_pad_s=15.0, watchdog_s=0.1,
    tilt_max_deg=15.0, gyro_max=3.0, heading_max_deg=20.0,
)


def smooth(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


def pitch_roll(grav):
    g = np.asarray(grav, float)
    return math.atan2(g[0], -g[2]), math.atan2(-g[1], -g[2])


class StopAndStandV1:
    WALKING, STOPPING, STANDING, ESTOP = 'walking', 'stopping', 'standing', 'estop'

    def __init__(self, params=None, walker=None, stand_policy=None):
        from bluebot_portable import Controller
        self.p = {**DEFAULTS, **(params or {})}
        self.walker = walker or Controller(WALKER_DIR)
        import json as _json
        self.walker_home = np.array(_json.loads((PKG / 'calibration' / 'deploy_config.json').read_text())['home_rad'], float)
        self.stand_policy = stand_policy           # optional learned stop/stand residual (PPO pilot); None = scripted baseline
        self.mode = self.STANDING
        self.seen_ids, self.cancelled, self.completed = set(), set(), set()
        self.events, self.goal, self.pending = [], None, None
        self.t = 0.0
        self.v = 0.0
        self.t_walk = 0.0
        self.est = 0.0
        self.amp_walk = 0.0
        self.stop = None
        self.settle_t = 0.0
        self.pitch_ref = self.roll_ref = 0.0
        self.gyro_win = []
        self.kin, self.kin_prev = 0.0, None
        self.last_tick_t = None
        self.watchdog_tripped = False
        self._reset_req = False

    # ------------------------------------------------------------------ commands (from the higher-level model)
    def _new_id(self, command_id):
        cid = command_id if command_id is not None else uuid.uuid4().hex[:12]
        dup = cid in self.seen_ids
        self.seen_ids.add(cid)
        return cid, dup

    def move_forward(self, distance_m, command_id=None):
        cid, dup = self._new_id(command_id)
        if self.mode == self.ESTOP:
            return self._log('move_forward', cid, accepted=False, why='emergency stop latched')
        if dup:
            return self._log('move_forward', cid, accepted=False, why='duplicate command_id (already received / cancelled / completed)')
        d = float(distance_m)
        if not (0.0 < d <= self.p['max_distance_m']) or not math.isfinite(d):
            return self._log('move_forward', cid, accepted=False, why=f'distance {d} outside (0, {self.p["max_distance_m"]}] m')
        goal = {'id': cid, 'distance_m': d, 'received_t': self.t}
        if self.mode == self.STANDING:
            self._start_walk(goal)
            return self._log('move_forward', cid, accepted=True, why='started from standing')
        if self.mode == self.STOPPING:
            self.pending = goal
            return self._log('move_forward', cid, accepted=True, why='queued: starts when standing is reached')
        # walking: a fresh goal replaces the active one without stopping (new start pose = the current pose)
        self.cancelled.add(self.goal['id'])
        self.goal = {**goal, 'start_est': self.odo()}
        return self._log('move_forward', cid, accepted=True, why='replaced the active goal while walking')

    def stop_and_stand(self, command_id=None):
        cid, dup = self._new_id(command_id)
        if dup:
            return self._log('stop_and_stand', cid, accepted=False, why='duplicate command_id')
        if self.pending is not None:
            self.cancelled.add(self.pending['id'])
            self.pending = None
        if self.mode == self.WALKING:
            self._begin_stop('stop_and_stand')
            return self._log('stop_and_stand', cid, accepted=True, why='walking goal cancelled, controlled stop begun')
        return self._log('stop_and_stand', cid, accepted=True, why=f'already {self.mode}: no change')

    def emergency_stop(self, why='operator'):
        self.mode = self.ESTOP
        self.goal, self.pending = None, None
        return self._log('emergency_stop', None, accepted=True, why=why)

    def status(self):
        return self.mode

    def _log(self, kind, cid, accepted, why):
        e = {'t': round(self.t, 4), 'kind': kind, 'command_id': cid, 'accepted': bool(accepted), 'why': why, 'mode': self.mode}
        self.events.append(e)
        return e

    # ------------------------------------------------------------------ transitions
    def _start_walk(self, goal):
        self.goal = {**goal, 'start_est': 0.0}
        self.mode = self.WALKING
        self.v, self.t_walk, self.est, self.stop, self.settle_t = 0.0, 0.0, 0.0, None, 0.0
        self.kin, self.kin_prev = 0.0, None
        self._reset_req = True                     # plant: gait phase 0, heading target = IMU yaw, start pose recorded
        self.events.append({'t': round(self.t, 4), 'kind': 'walk_start', 'command_id': goal['id'], 'distance_m': goal['distance_m']})

    def _begin_stop(self, reason):
        if self.goal is not None:
            (self.completed if reason == 'goal' else self.cancelled).add(self.goal['id'])
        self.stop = {'reason': reason, 't0': self.t, 'v0': self.v, 'fade_t0': None, 'blend_t0': None, 'phase_prev': None,
                     'goal_id': self.goal['id'] if self.goal else None, 'est0': self.odo(), 'est0_cmd': self.est,
                     'est0_kin': self.p['kin_gain'] * self.kin}
        self.goal = None
        self.mode = self.STOPPING
        self.settle_t = 0.0
        self.gyro_win = []
        self.events.append({'t': round(self.t, 4), 'kind': 'stop_begin', 'reason': reason, 'v_cmd': self.v})

    # ------------------------------------------------------------------ control tick
    def begin(self, obs, yaw):
        """call once while standing still in the homed crouch: the upright IMU reference for the stand controller."""
        o = np.asarray(obs, float)
        self.pitch_ref, self.roll_ref = pitch_roll(o[I_GRAV])
        self.gyro_win = []                            # settle test: 0.5 s mean of the IMU rate (vibration is zero-mean; the
                                                      # modelled bias, ~0.02 rad/s per axis, stays well below the threshold)

    def pre_tick(self, dt):
        """-> resets the plant must apply BEFORE building this tick's observation (gait clock / heading at a (re)start)."""
        if self.mode == self.STANDING and self.pending is not None:
            g, self.pending = self.pending, None
            self._start_walk(g)
        req = {'reset_clock': self._reset_req}
        self._reset_req = False
        return req

    def stand_action(self, obs, a_walk=None):
        """scripted balance in the home crouch (+ the optional learned stop/stand residual, which sees only Pi inputs)."""
        o = np.asarray(obs, float)
        p, r = pitch_roll(o[I_GRAV])
        gy = o[I_GYRO]
        P = self.p
        a = np.zeros(8)
        d_ankle = P['stand_kp_pitch'] * (p - self.pitch_ref) + P['stand_kd_pitch'] * gy[1]
        a[list(ANKLES)] = d_ankle / RES_SCALE
        d_roll = P['stand_kd_roll'] * gy[0]
        a[list(HIP_ROLLS)] = d_roll / RES_SCALE
        lim = P['stand_limit']
        a = np.clip(a, -lim, lim)
        self.last_pd = a.copy()
        if self.stand_policy is not None:
            aw = np.zeros(8) if a_walk is None else np.asarray(a_walk, float)
            self.last_learn = np.asarray(self.stand_policy(o, self.stand_features(), aw, a), float)
            a = a + self.last_learn
        return a

    def stand_features(self):
        s = self.stop or {}
        ts = self.t - s['t0'] if s else 10.0
        return np.array([min(ts, 3.0) / 3.0, self.amp_walk, self.v / max(self.p['v_cruise'], 1e-6)])

    def odo(self):
        return self.p['kin_gain'] * self.kin if self.p['odo_mode'] == 'kinematic' else self.est

    def _kin_update(self, obs, ph):
        """leg odometry: body advance = backward motion of the stance ankle(s) relative to the hip (servo readings only)."""
        q = obs[I_Q] + self.walker_home
        x = np.array([ankle_fwd(q[1], q[2]), ankle_fwd(q[5], q[6])])
        if self.kin_prev is not None:
            st = [leg for leg in (0, 1) if not in_swing(ph, leg)]
            if st:
                self.kin += -float(np.mean([x[l] - self.kin_prev[l] for l in st]))
        self.kin_prev = x

    def protective(self, obs):
        o = np.asarray(obs, float)
        g = o[I_GRAV]
        tilt = math.degrees(math.acos(float(np.clip(-g[2] / max(np.linalg.norm(g), 1e-9), -1, 1))))
        if tilt > self.p['tilt_max_deg']:
            return f'tilt {tilt:.1f} deg'
        if float(np.linalg.norm(o[I_GYRO])) > self.p['gyro_max']:
            return 'rotation rate'
        return None

    def tick(self, obs, yaw, dt):
        P = self.p
        if self.last_tick_t is not None and self.t - self.last_tick_t > P['watchdog_s'] + 1e-9:
            self.watchdog_tripped = True
            self.emergency_stop('control-loop watchdog')
        self.last_tick_t = self.t
        obs = np.asarray(obs, float)
        info = {}
        if self.mode == self.ESTOP:
            out = {'cmd': 0.0, 'amp': 0.0, 'action': np.zeros(8), 'status': self.mode, 'torque_off': True}
            self.t += dt
            return out
        ph = (math.atan2(obs[I_CLOCK][0], obs[I_CLOCK][1]) / (2 * math.pi)) % 1.0
        if self.mode == self.WALKING:
            self.v = min(P['v_cruise'], self.v + P['accel'] * dt)
            g = self.goal
            if g is not None and self.odo() - g['start_est'] + self.v * P['stop_time_s'] >= g['distance_m']:
                self._begin_stop('goal')
            elif g is not None and self.t_walk > g['distance_m'] / P['v_cruise'] + P['v_cruise'] / P['accel'] + P['goal_timeout_pad_s']:
                self._begin_stop('goal_timeout')
        ramp = smooth(self.t_walk / P['ramp_s']) if P['ramp_s'] > 0 else 1.0
        if self.mode == self.WALKING:
            a = self.walker.act(obs, self.t_walk)
            amp, beta = ramp, 0.0
            self.t_walk += dt
        elif self.mode == self.STOPPING:
            s = self.stop
            self.v = max(0.0, self.v - P['brake_decel'] * dt)
            # fade starts at the next double-support midpoint (phase 0 / 0.5) of the current gait cycle
            if self.v <= 0.0 and s.get('v0_t') is None:
                s['v0_t'] = self.t
            ready = (not P['fade_after_brake'] and P['inplace_s'] <= 0.0) or \
                (s.get('v0_t') is not None and self.t - s['v0_t'] >= P['inplace_s'] - 1e-9)
            if s['fade_t0'] is None and ready:
                if not P['fade_align']:
                    s['fade_t0'] = self.t
                elif self.t - s.setdefault('elig_t', self.t) >= P['fade_wait_max_s']:   # fallback: never wait > half a cycle
                    s['fade_t0'] = self.t
                elif s['phase_prev'] is not None:
                    a0, a1 = s['phase_prev'], ph
                    crossed = (a1 < a0) or (a0 < 0.5 <= a1)
                    if crossed:
                        s['fade_t0'] = self.t
                s['phase_prev'] = ph
            fade = smooth((self.t - s['fade_t0']) / P['fade_s']) if s['fade_t0'] is not None else 0.0
            if s['fade_t0'] is not None and s['blend_t0'] is None and self.t - s['fade_t0'] >= P['blend_delay_s']:
                s['blend_t0'] = self.t
            beta = smooth((self.t - s['blend_t0']) / P['blend_s']) if s['blend_t0'] is not None else 0.0
            amp = ramp * (1.0 - fade)
            a_w = self.walker.act(obs, self.t_walk) if beta < 1.0 else np.zeros(8)
            a = (1.0 - beta) * a_w + beta * self.stand_action(obs, a_w)
            self.t_walk += dt
            if fade >= 1.0 and beta >= 1.0:
                self.gyro_win.append(obs[I_GYRO].copy())
                self.gyro_win = self.gyro_win[-max(1, int(round(P['settle_avg_s'] / dt))):]
                g_avg = float(np.linalg.norm(np.mean(self.gyro_win, axis=0)))
                full = len(self.gyro_win) * dt >= P['settle_avg_s'] - 1e-9
                quiet = full and g_avg < P['settle_gyro'] and float(np.abs(10.0 * obs[I_QD]).max()) < P['settle_qd']
                self.settle_t = self.settle_t + dt if quiet else 0.0
                if self.settle_t >= P['settle_hold_s']:
                    self.mode = self.STANDING
                    self.events.append({'t': round(self.t + dt, 4), 'kind': 'standing', 'settle_s': round(self.t + dt - s['t0'], 4)})
            info = {'fade': fade, 'beta': beta}
        else:                                       # STANDING: active balance in the home crouch
            self.v, amp, beta = 0.0, 0.0, 1.0
            a = self.stand_action(obs)
        self.est += P['odo_gain'] * self.v * dt
        if self.mode in (self.WALKING, self.STOPPING):
            self._kin_update(obs, ph)
        self.amp_walk = amp
        self.t += dt
        return {'cmd': self.v, 'amp': amp, 'action': np.clip(a, -1.0, 1.0), 'status': self.mode, 'phase': ph, 'torque_off': False,
                'est_m': self.est - (self.goal['start_est'] if self.goal else 0.0), **info}
