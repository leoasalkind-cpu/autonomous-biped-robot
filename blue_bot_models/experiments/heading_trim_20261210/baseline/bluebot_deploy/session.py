"""V19 presentation SESSION controller for the Pi launcher (NumPy only): one controller session, command-driven transitions, no re-homing,
repositioning or process restart. Port of experiments/turn_models/turn_90_v4/t4/env4.Pres4Env (the simulator in which the V19 combination
completed 78/128 held-out presentation sequences), tick for tick.

Bundle type 'v19_session' (controller.json): frozen V05-A base + V06-A2 startup (as every walker) and THREE residuals:
  walk_residual_actor.npz   the walker (116 inputs; V13 CL clearance 3500k for the selected combination)
  stop_residual_actor.npz   V17 S_hybrid_res 3500k (121 = 116 + 5 stop inputs): brake / fade / stand blend / fixed 0.8 s handoff (stop.py)
  turn_residual_actor.npz   the turn policy (125 = 116 + 5 stop + 4 turn inputs; V3 best 15418k for the selected combination)
  turn block: heading profile (turn.py profile_frac: 'late' = the 14 s slow-finish profile), turn_rate / min_rate / lead / extra_s, the K3 finish,
  v_cmd (the arc command during a turn, 0.015 m/s), turn_stop_policy ('turn' = the turn residual acts through its own stop as trained).

SEGMENTS (each its own clock t = 0 at its start, as a fresh Pi controller):
  walk   WalkController + Stop_and_Stand(): the walk residual walks at walk_v_cmd; on STOP the S_hybrid_res residual brakes and stands
         (stop.StopWalkController, unchanged).
  turn   Turn_Left(90) / Turn_Right(90) FROM A STANDING HOLD: turn.TurnWalkController with the command latched on the first tick
         (heading at the start of the turn = the IMU yaw at the restart), the profile + K3 finish, its automatic stop and hold.
COMMANDS (one handler, bluebot_deploy/commands.py; sources keyboard / agent / timer):
  Stop_and_Stand()  accepted while a walk segment walks (a turn segment stops by itself)
  Walk_Forward()    accepted while STANDING: new walk segment on the current heading (after a turn: the commanded final heading)
  Turn_Left(90) / Turn_Right(90)  accepted while STANDING: new turn segment
SOFT RESTART (env4._restart): t = 0, gait phase 0, observation history = copies of the newest sensor frame (the gyro low-pass keeps its state),
previous actions 0, residual filter 0, command ramp from 0 at command_accel_mps2, heading target as above. The robot's pose, the servos, the
IMU and its yaw integration are untouched (same process, same bus).
WATCHDOG reference (heading_watchdog.heading_check): walk segments the segment's heading target; turn segments the clock-anchored plan, then
the commanded final heading. Every other protection is the launcher's, unchanged.
"""
import hashlib
import json
import math
from collections import deque
from pathlib import Path

import numpy as np

from .composite import N_BASE, _Mlp, window
from .stop import N_FEAT, STOP_KEYS, StopWalkController
from .turn import FIN_KEYS, N_TURN, TURN_KEYS, TurnWalkController, wrap

N_WALK, N_STOP, N_TURNR = N_BASE + 10, N_BASE + 10 + N_FEAT, N_BASE + 10 + N_FEAT + N_TURN
FILES = ('controller.json', 'base_norm.npz', 'base_actor.npz', 'startup_actor.npz', 'walk_residual_actor.npz', 'stop_residual_actor.npz',
         'turn_residual_actor.npz')
COMMANDS = ('Stop_and_Stand', 'Walk_Forward', 'Turn_Left', 'Turn_Right')


def is_session_bundle(folder):
    p = Path(folder) / 'controller.json'
    return p.exists() and json.loads(p.read_text()).get('type') == 'v19_session'


class SessionComposite:
    """view 'walk' (walk residual; the stop residual once the stop inputs are set) or 'turn' (turn residual; after the brake the turn residual
    again for turn_stop_policy 'turn', else the stop residual). feats / turn_feats / lam / mode are set by the segment controllers."""
    needs_time = True

    def __init__(self, folder):
        f = Path(folder)
        self.spec = json.loads((f / 'controller.json').read_text())
        if self.spec.get('type') != 'v19_session':
            raise ValueError(f'{f}: not a v19_session bundle')
        for blk, keys in (('stop', STOP_KEYS), ('turn', TURN_KEYS), ('finish', FIN_KEYS)):
            miss = [k for k in keys if k not in self.spec.get(blk, {})]
            if miss:
                raise ValueError(f'{f}: controller.json {blk} block lacks {miss}')
        z = np.load(f / 'base_norm.npz')
        self.mean, self.var = z['mean'][:N_BASE], z['var'][:N_BASE]
        self.clip, self.eps = float(z['clip_obs']), float(z['epsilon'])
        self.base, self.su = _Mlp(f / 'base_actor.npz'), _Mlp(f / 'startup_actor.npz')
        self.res_walk, self.res_stop, self.res_turn = (_Mlp(f / 'walk_residual_actor.npz'), _Mlp(f / 'stop_residual_actor.npz'),
                                                       _Mlp(f / 'turn_residual_actor.npz'))
        dims = (self.res_walk.W[0].shape[1], self.res_stop.W[0].shape[1], self.res_turn.W[0].shape[1])
        if dims != (N_WALK, N_STOP, N_TURNR):
            raise ValueError(f'{f}: residual inputs {dims}, expected {(N_WALK, N_STOP, N_TURNR)}')
        self.ks, self.k8 = float(self.spec['k_startup']), float(self.spec['k8'])
        self.full, self.end = self.spec.get('window_s', [1.5, 2.5])
        self.obs_dim = N_BASE
        self.view, self.mode = 'walk', 'walk'
        self.feats, self.turn_feats, self.lam = np.zeros(N_FEAT), np.zeros(N_TURN), 1.0
        self.last = {}
        h = hashlib.sha256()
        for name in FILES:
            h.update(hashlib.sha256((f / name).read_bytes()).digest())
        self.bundle_sha256 = h.hexdigest()

    def which(self):
        if self.view == 'walk':
            return 'walk' if not np.any(self.feats) else 'stop'
        if self.mode == 'stop' and self.spec.get('turn_stop_policy', 'turn') != 'turn':
            return 'stop'
        return 'turn'

    def __call__(self, obs, t):
        obs = np.asarray(obs, float)
        if obs.shape != (N_BASE,):
            raise ValueError(f'observation has shape {obs.shape}, expected ({N_BASE},)')
        bn = np.clip((obs - self.mean) / np.sqrt(self.var + self.eps), -self.clip, self.clip)
        a_b = np.clip(self.base(bn), -1, 1)
        w = window(t, self.full, self.end)
        x0 = np.concatenate([bn, [w, min(t, self.end) / self.end], a_b])
        d = np.clip(self.su(x0), -1, 1) if w > 0 else np.zeros(8)
        net = self.which()
        if net == 'walk':
            e = np.clip(self.res_walk(x0), -1, 1)
        elif net == 'stop':
            e = np.clip(self.res_stop(np.concatenate([x0, self.feats])), -1, 1)
        else:
            e = np.clip(self.res_turn(np.concatenate([x0, self.feats, self.turn_feats])), -1, 1)
        el = np.clip(self.lam * e, -1, 1)
        raw = a_b + self.ks * w * d + self.k8 * el
        a = np.clip(raw, -1, 1)
        self.last = {'t': t, 'w': w, 'a_base': a_b, 'd_s': d, 'e': e, 'e_l': el, 'a': a, 'feats': self.feats.copy(), 'turn_feats': self.turn_feats.copy(),
                     'lam': self.lam, 'mode': net}
        return a, raw


class _RestTurn(TurnWalkController):
    """TurnWalkController with the command on the first tick after a soft restart (turn_at 0: from the standing hold)."""
    def __init__(self, cfg, actor, turn_deg):
        super().__init__(cfg, actor, turn_deg, 3.0)        # (3.0 only satisfies the walking-start check; replaced below)
        self.turn_at = 0.0


def soft_start(ctl, prev, grav, gyro, q, qd, yaw, heading):
    """the env4 soft restart on a fresh segment controller, continuing from prev (same process / bus / IMU)."""
    if hasattr(ctl, '_reset_stop'):
        ctl._reset_stop()
    ctl.gyro_f = None if prev.gyro_f is None else np.array(prev.gyro_f, float)
    frame = ctl._frame(grav, gyro, q, qd)
    ctl.sensor_buf = deque([frame] * (ctl.H + 1), maxlen=ctl.H + 1)
    ctl.action_buf = deque([np.zeros(8)] * ctl.H, maxlen=ctl.H)
    ctl.res_f = np.zeros(8)
    ctl.t, ctl.phase = 0.0, 0.0
    ctl.heading_target = float(heading)
    ctl.yaw = float(yaw)
    ctl.cmd = 0.0
    ctl.started = True
    ctl.obs = ctl.observation()
    return ctl.obs


class HoldSegment:
    """Dashboard session start (2026-12-09, --dashboard-session): the verified home crouch the static check has just held,
    kept as the session's first segment, with NO policy and command 0. Its targets are EXACTLY the home targets the static
    check streamed, so entering the hold changes no joint target and makes no step. 'standing' once the stop controller's
    own settle test passes on the same signals (0.5 s mean of the low-pass gyro < settle_gyro and every joint speed <
    settle_qd, held settle_hold_s). From here only Walk_Forward is accepted, and it opens a FRESH walk segment exactly as
    Enter 2 does in the terminal session (start-up hand-over, command ramp from 0): the first walking step is the agent's
    Walk_Forward. Every launcher protection (tilt rule, rotation, heading, stale data, stall, temperature, watchdog,
    bridge bound and lease) runs on every hold tick, unchanged."""

    def __init__(self, cfg, actor, home):
        self._walk = StopWalkController(cfg, actor, None)        # only for params / ref (the reference record) and alpha_gyro
        self.params, self.ref = self._walk.params, self._walk.ref
        self.alpha_gyro = float(self._walk.alpha_gyro)
        self.home = np.array(home, float)
        self.dt = float(cfg['dt'])
        self.S = dict(actor.spec['stop'])
        self.n_avg = max(1, int(round(self.S['settle_avg_s'] / self.dt)))
        self.t, self.cmd, self.phase, self.yaw, self.heading_target = 0.0, 0.0, 0.0, 0.0, 0.0
        self.req_t, self.standing, self.obs, self.gyro_f = None, False, None, None
        self._gwin, self._settle = deque(maxlen=self.n_avg), 0.0
        self.stop_log = {'hold': 'dashboard session start: home crouch held, no policy', 'standing_t': None, 'source': None,
                         'request_t': None, 'settle_s': None}

    @property
    def phase_name(self):
        return 'standing' if self.standing else 'settling'

    def _settle_on(self, gyro, qd):
        g = np.asarray(gyro, float)
        self.gyro_f = g if self.gyro_f is None else self.gyro_f + self.alpha_gyro * (g - self.gyro_f)
        self._gwin.append(self.gyro_f.copy())
        quiet = (len(self._gwin) >= self.n_avg and float(np.linalg.norm(np.mean(self._gwin, axis=0))) < self.S['settle_gyro']
                 and float(np.abs(np.asarray(qd, float)).max()) < self.S['settle_qd'])
        self._settle = self._settle + self.dt if quiet else 0.0
        if not self.standing and self._settle >= self.S['settle_hold_s'] - 1e-9:
            self.standing = True
            self.stop_log['standing_t'] = round(self.t, 4)
            self.stop_log['settle_s'] = round(self.t, 4)

    def start(self, grav, gyro, q, qd, yaw):
        self.t, self.yaw, self.heading_target = 0.0, float(yaw), float(yaw)
        self._settle_on(gyro, qd)
        return None

    def set_command(self, vx):
        self.cmd = 0.0                                           # the hold never walks: command stays 0

    def act(self):
        return self.home.copy(), {'action': np.zeros(8), 'raw_action': np.zeros(8), 'q_ref': self.home.copy(), 'phase': 0.0,
                                  't': self.t, 'stop': self.tick_info()}

    def advance(self, grav, gyro, q, qd, yaw):
        self.t += self.dt
        self.yaw = float(yaw)
        self._settle_on(gyro, qd)
        return None

    def tick_info(self):
        return {'state': self.phase_name, 'hold': True, 'standing': bool(self.standing), 'settle_s': round(self._settle, 3)}


class SessionController:
    """the launcher's controller interface (start / act / set_command / advance, t, yaw, heading_target, cmd, phase_name, obs ...) over a
    sequence of segment controllers."""

    def __init__(self, cfg, actor, hold_first=False, home=None):
        if not isinstance(actor, SessionComposite):
            raise TypeError('SessionController needs a SessionComposite')
        if hold_first and home is None:
            raise ValueError('hold_first needs the home targets')
        self.hold_first, self.home = bool(hold_first), None if home is None else np.array(home, float)
        self.end_request, self.end_now = None, False      # End Session (dashboard) / link loss: end from a standing hold
        self.cfg, self.actor = cfg, actor
        self.spec = actor.spec
        self.dt = float(cfg['dt'])
        self.accel = float(cfg['command_accel_mps2'])
        self.v_walk = float(self.spec['walk_v_cmd'])
        self.v_turn = float(self.spec['turn']['v_cmd'])
        self.seg, self.seg_kind, self.segments, self.commands = None, None, [], []
        self.T_off = 0.0
        self._pending = None              # restart command waiting for the next advance()
        self._target_v = self.v_walk

    # ------------------------------------------------------------------ segments
    def _new_walk(self):
        self.actor.view, self.actor.mode = 'walk', 'walk'
        return StopWalkController(self.cfg, self.actor, None)

    def _new_turn(self, deg):
        self.actor.view, self.actor.mode = 'turn', 'turn'
        return _RestTurn(self.cfg, self.actor, deg)

    def _open(self, kind, ctl, why, heading_deg):
        self.seg, self.seg_kind = ctl, kind
        self.segments.append({'i': len(self.segments), 'kind': kind, 'start_session_t': round(self.T_off, 4), 'why': why,
                              'heading_target_deg': round(heading_deg, 3)})
        self._target_v = 0.0 if kind == 'hold' else self.v_turn if kind.startswith('turn') else self.v_walk

    def _close(self, why, end_t):
        S = self.segments[-1]
        if 'end_session_t' in S:
            return
        S.update({'end_session_t': round(end_t, 4), 'end': why, 'stop_log': dict(self.seg.stop_log)})
        if hasattr(self.seg, 'turn_log'):
            S['turn_log'] = dict(self.seg.turn_log)

    def start(self, grav, gyro, q, qd, yaw, command_mps=0.0, phase0=0.0):
        self.actor.view = 'walk'
        if self.hold_first:                               # dashboard session: the standing hold first, no walk
            ctl = HoldSegment(self.cfg, self.actor, self.home)
            self._open('hold', ctl, 'session start (dashboard Stand: standing hold, no walk)', math.degrees(yaw))
            return ctl.start(grav, gyro, q, qd, yaw)
        ctl = self._new_walk()
        self._open('walk', ctl, 'session start (Enter 2)', math.degrees(yaw))
        return ctl.start(grav, gyro, q, qd, yaw, 0.0, phase0)

    # ------------------------------------------------------------------ commands (bluebot_deploy/commands.CommandHandler)
    def _cmd_log(self, name, source, accepted, why=''):
        rec = {'command': name, 'source': source, 'session_t': round(self.session_t, 4), 'segment': len(self.segments) - 1,
               'state': self.phase_name, 'accepted': bool(accepted), 'why': why, 'responded_session_t': None}
        self.commands.append(rec)
        return rec

    def request_stop(self, source):
        if self.seg_kind != 'walk':
            self._cmd_log('Stop_and_Stand', source, False, 'a turn stops by itself (Ctrl+C aborts)' if self.seg_kind and self.seg_kind.startswith('turn')
                          else 'not walking')
            return False
        ok = self.seg.request_stop(source)
        rec = self._cmd_log('Stop_and_Stand', source, ok, '' if ok else 'already stopping / standing')
        if ok:
            self._stop_rec = rec
        return ok

    def request_command(self, name, source):
        if name == 'Stop_and_Stand':
            return self.request_stop(source)
        if name not in COMMANDS:
            self._cmd_log(name, source, False, 'unknown command')
            return False
        if self._pending is not None:
            self._cmd_log(name, source, False, f'{self._pending["command"]} already pending')
            return False
        if not self.seg.standing:
            self._cmd_log(name, source, False, 'not standing yet (a new command starts only from the standing hold)')
            return False
        if self.seg_kind == 'hold' and name != 'Walk_Forward':
            self._cmd_log(name, source, False, 'from the initial standing hold only Walk_Forward (a fresh session start, as Enter 2)')
            return False
        if self.end_request is not None:
            self._cmd_log(name, source, False, f"session ending ({self.end_request['source']})")
            return False
        rec = self._cmd_log(name, source, True)
        self._pending = rec
        return True

    def request_end(self, source):
        """End Session (dashboard) or link loss: the loop ends at the next standing hold (at once from a hold; a walk is
        first stopped with Stop_and_Stand, a turn finishes and stands). Logged like a command."""
        if self.end_request is not None:
            self._cmd_log('End_Session', source, False, 'already ending')
            return False
        self.end_request = {'source': str(source), 'session_t': round(self.session_t, 4), 'phase': self.phase_name}
        self._cmd_log('End_Session', source, True, '')
        if self.seg_kind == 'walk' and self.phase_name == 'walk':
            self.request_stop(f'{source} (end)')
        self._check_end()
        return True

    def _check_end(self):
        if self.end_request is not None and not self.end_now and self._pending is None and self.seg is not None \
                and bool(getattr(self.seg, 'standing', False)):
            self.end_now = True
            self.end_request['ended_session_t'] = round(self.session_t, 4)

    # ------------------------------------------------------------------ the launcher's controller interface
    @property
    def session_t(self):
        return self.T_off + (self.seg.t if self.seg is not None else 0.0)

    def __getattr__(self, k):                           # t, yaw, heading_target, cmd, obs, params, ref, stop_log, standing, ...
        if k in ('seg',):
            raise AttributeError(k)
        return getattr(self.seg, k)

    @property
    def phase_name(self):
        if self.seg is None:
            return 'idle'
        p = self.seg.phase_name
        return {'stopping': 'braking'}.get(p, p)

    def set_command(self, vx):
        """the launcher's ramp value is ignored: the session ramps toward the active segment's command (walk 0.025, turn arc v_cmd)."""
        v = min(self._target_v, float(self.seg.cmd) + self.accel * self.dt) if self.seg.req_t is None else self.seg.cmd
        self.seg.set_command(v)

    def act(self):
        target, info = self.seg.act()
        st = info.get('stop') or {}
        st.update({'session_t': round(self.session_t, 4), 'segment': len(self.segments) - 1, 'segment_kind': self.seg_kind,
                   'session_phase': self.phase_name, 'net': None if self.seg_kind == 'hold' else self.actor.last.get('mode')})
        if self.seg_kind == 'walk':
            st.update({'watchdog_ref': 'segment heading target', 'planned_deg': round(math.degrees(wrap(self.seg.heading_target)), 3),
                       'measured_deg': round(math.degrees(wrap(self.seg.yaw)), 3), 'track_err_deg': round(self.tracking_error_deg(), 3)})
        info['stop'] = st
        return target, info

    def advance(self, grav, gyro, q, qd, yaw):
        P = self._pending
        if P is not None:                                   # SOFT RESTART into the commanded segment
            prev, prev_kind = self.seg, self.seg_kind
            end_t = self.T_off + prev.t + self.dt
            self._close(f"{P['command']} ({P['source']})", end_t)
            self.T_off = end_t
            if P['command'] == 'Walk_Forward' and prev_kind == 'hold':     # FRESH start from the hold, exactly as Enter 2
                ctl, kind = self._new_walk(), 'walk'
                self._open(kind, ctl, f"{P['command']} ({P['source']})", math.degrees(yaw))
                obs = ctl.start(grav, gyro, q, np.zeros(8), yaw, 0.0, 0.0)
                P['responded_session_t'] = round(self.T_off, 4)
                self._pending = None
                return obs
            if P['command'] == 'Walk_Forward':
                heading = float(prev.tr['h_final']) if (prev_kind or '').startswith('turn') and getattr(prev, 'tr', None) else float(yaw)
                ctl, kind = self._new_walk(), 'walk'
            else:
                heading = float(yaw)
                ctl, kind = self._new_turn(90.0 if P['command'] == 'Turn_Left' else -90.0), 'turn_' + ('left' if P['command'] == 'Turn_Left' else 'right')
            self._open(kind, ctl, f"{P['command']} ({P['source']})", math.degrees(heading))
            obs = soft_start(ctl, prev, grav, gyro, q, qd, yaw, heading)
            P['responded_session_t'] = round(self.T_off, 4)
            self._pending = None
            return obs
        obs = self.seg.advance(grav, gyro, q, qd, yaw)
        self._check_end()
        rec = getattr(self, '_stop_rec', None)
        if rec is not None and rec['responded_session_t'] is None and self.seg.req_t is not None:
            rec['responded_session_t'] = round(self.T_off + self.seg.req_t, 4)      # the first braking tick acts at this time
        return obs

    # ------------------------------------------------------------------ heading watchdog (heading_watchdog.heading_check)
    def watchdog_heading(self):
        if self.seg_kind and self.seg_kind.startswith('turn'):
            return self.seg.watchdog_heading()
        return float(self.seg.heading_target)

    def heading_reference(self):
        if self.seg_kind and self.seg_kind.startswith('turn'):
            return self.seg.heading_reference()
        return {'kind': 'starting yaw' if len(self.segments) <= 1 else 'segment heading target', 'target_rad': self.watchdog_heading()}

    def tracking_error_deg(self):
        return math.degrees(wrap(self.seg.yaw - self.watchdog_heading()))

    def record(self):
        if self.seg is not None and 'end_session_t' not in self.segments[-1]:
            S = dict(self.segments[-1])
            S.update({'end_session_t': round(self.session_t, 4), 'end': 'session end', 'stop_log': dict(self.seg.stop_log)})
            if hasattr(self.seg, 'turn_log'):
                S['turn_log'] = dict(self.seg.turn_log)
            segs = self.segments[:-1] + [S]
        else:
            segs = list(self.segments)
        return {'segments': segs, 'commands': list(self.commands), 'bundle_sha256': self.actor.bundle_sha256,
                'hold_first': self.hold_first, 'end_request': self.end_request}
