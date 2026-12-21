"""Stop_and_Stand() adapter for the Pi launcher (V15 stop walkers and the V17 hybrid stop). NumPy only.

Bundle type 'v15_stop' (controller.json): the V8-stack composite (frozen V05-A base + V06-A2 startup + the trained residual) whose
residual takes 121 inputs = the walker's 116 + 5 stop inputs [request, min(t since request, 3) / 3, reference amplitude, stand blend,
standing]. Port of experiments/stop_and_stand_v15/s15/env_s15.V15Env (+ night_v17/n17/env_s17.HybridStop with the V18 fixed-delay
trigger, v18_followups/f18/stop18.TriggerStop kind 'delay'), tick for tick:

  REQUEST   latched when the observation of the first tick with t >= stop_at is assembled (advance); that observation already carries
            it and the brake starts on that tick (simulator: latched in _learner_obs at the end of the previous step).
  BRAKE     command -> 0 at brake_decel (from the command in force at the request); the operator ramp is ignored afterwards.
  FADE      the stepping reference's amplitude x (1 - fade), fade = smoothstep(ts / fade_s); observation and targets alike (RefProxy).
            The observation's ref_amp entry is unchanged (as in the simulator).
  BLEND     action = clip((1 - beta) a_walk + beta stand), beta = smoothstep(ts / blend_s);
            stand = ankle pitch-rate damping (kd x filtered gyro_y / 0.25, +-stand_limit) + k_learn_stand x lambda e.
  HANDOFF   (V17 hybrid only, controller.json 'handoff') fixed delay_s after the request (Pi clock only; the servos report no load):
            lambda = 1 - (1 - k_post) smoothstep((t - t_handoff) / handoff_s); lambda scales the learner output e everywhere.
  STANDING  after fade and blend: 0.5 s mean filtered gyro |.| < settle_gyro and every servo speed < settle_qd, continuously for
            settle_hold_s (the v1 test). Policy input and log only; it changes no command.
Everything downstream (residual filter, reference, TRAINING-limit clip, servo map, motion windows, every safety stop) is the launcher's
unchanged pipeline. No safety limit and no watchdog is changed here.
"""
import hashlib
import json
import math
from collections import deque
from pathlib import Path

import numpy as np

from .composite import N_BASE, _Mlp, window
from .controller import WalkController

N_FEAT = 5
N_RES = N_BASE + 10 + N_FEAT                     # 121 residual inputs
I_GYRO, I_QD = slice(63, 66), slice(74, 82)       # newest history frame: filtered gyro, 0.1 x joint speed
ANKLES = (3, 7)
MIN_STOP_AT_S = 3.0                               # after the 2.5 s start-up hand-over and the command ramp (evaluated 3 .. 12 s)
STOP_KEYS = ('brake_decel', 'fade_s', 'blend_s', 'stand_kd_pitch', 'stand_limit', 'settle_gyro', 'settle_qd', 'settle_avg_s',
             'settle_hold_s', 'k_learn_stand')


def smooth(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


def is_stop_bundle(folder):
    p = Path(folder) / 'controller.json'
    return p.exists() and json.loads(p.read_text()).get('type') == 'v15_stop'


class StopComposite:
    """The composite walker with the 121-input residual; feats and lam are set by StopWalkController before each call."""
    needs_time = True

    def __init__(self, folder):
        f = Path(folder)
        self.spec = json.loads((f / 'controller.json').read_text())
        if self.spec.get('type') != 'v15_stop':
            raise ValueError(f'{f}: not a v15_stop bundle')
        missing = [k for k in STOP_KEYS if k not in self.spec.get('stop', {})]
        if missing:
            raise ValueError(f'{f}: controller.json stop block lacks {missing}')
        z = np.load(f / 'base_norm.npz')
        self.mean, self.var = z['mean'][:N_BASE], z['var'][:N_BASE]
        self.clip, self.eps = float(z['clip_obs']), float(z['epsilon'])
        self.base, self.su, self.res = _Mlp(f / 'base_actor.npz'), _Mlp(f / 'startup_actor.npz'), _Mlp(f / 'residual_actor.npz')
        if self.res.W[0].shape[1] != N_RES:
            raise ValueError(f'{f}: residual takes {self.res.W[0].shape[1]} inputs, expected {N_RES}')
        self.ks, self.k8 = float(self.spec['k_startup']), float(self.spec['k8'])
        self.full, self.end = self.spec.get('window_s', [1.5, 2.5])
        self.obs_dim = N_BASE
        self.feats, self.lam = np.zeros(N_FEAT), 1.0
        self.last = {}
        h = hashlib.sha256()
        for name in ('controller.json', 'base_norm.npz', 'base_actor.npz', 'startup_actor.npz', 'residual_actor.npz'):
            h.update(hashlib.sha256((f / name).read_bytes()).digest())
        self.bundle_sha256 = h.hexdigest()

    def __call__(self, obs, t):
        obs = np.asarray(obs, float)
        if obs.shape != (N_BASE,):
            raise ValueError(f'observation has shape {obs.shape}, expected ({N_BASE},)')
        bn = np.clip((obs - self.mean) / np.sqrt(self.var + self.eps), -self.clip, self.clip)
        a_b = np.clip(self.base(bn), -1, 1)
        w = window(t, self.full, self.end)
        x = np.concatenate([bn, [w, min(t, self.end) / self.end], a_b, self.feats])
        d = np.clip(self.su(x[:N_BASE + 10]), -1, 1) if w > 0 else np.zeros(8)
        e = np.clip(self.res(x), -1, 1)
        el = np.clip(self.lam * e, -1, 1)                         # simulator: clip(lambda x action) (HybridStop -> V15 _stop_step)
        raw = a_b + self.ks * w * d + self.k8 * el
        a = np.clip(raw, -1, 1)
        self.last = {'t': t, 'w': w, 'a_base': a_b, 'd_s': d, 'e': e, 'e_l': el, 'a': a, 'feats': self.feats.copy(), 'lam': self.lam}
        return a, raw


class StopWalkController(WalkController):
    """WalkController + Stop_and_Stand() at stop_at seconds of walking time (t = 0 at the first walking tick)."""

    def __init__(self, cfg, actor, stop_at_s):
        if not (hasattr(actor, 'feats') and hasattr(actor, 'lam') and 'stop' in getattr(actor, 'spec', {})):
            raise TypeError('StopWalkController needs a stop-capable actor (StopComposite / TurnComposite)')
        super().__init__(cfg, actor)
        self.S = dict(actor.spec['stop'])
        self.HO = actor.spec.get('handoff')
        if self.HO is not None and self.HO.get('kind') != 'delay':
            raise ValueError(f"handoff kind {self.HO.get('kind')!r}: only the fixed delay runs on the Pi (no foot-load signal)")
        self.stop_at = float('inf') if stop_at_s is None else float(stop_at_s)      # None = live requests only (request_stop)
        if self.stop_at < MIN_STOP_AT_S:
            raise ValueError(f'stop at {self.stop_at:g} s refused: at least {MIN_STOP_AT_S:g} s of walking first')
        self.n_avg = max(1, int(round(self.S['settle_avg_s'] / self.dt)))
        self._reset_stop()

    def _reset_stop(self):
        self.req_t, self.fade, self.beta, self.standing = None, 0.0, 0.0, False
        self.lam, self.handoff_t, self.brake_v = 1.0, None, 0.0
        self._gwin, self._settle = deque(maxlen=self.n_avg), 0.0
        self._pending = None
        self.stop_log = {'stop_at_s': None if self.stop_at == float('inf') else self.stop_at, 'request_t': None, 'request_cmd_mps': None,
                         'handoff_t': None, 'standing_t': None, 'settle_s': None, 'fade_done_t': None, 'blend_done_t': None,
                         'handoff': dict(self.HO) if self.HO else None, 'source': None, 'received_t': None, 'deferred_to_min_walk': False,
                         'receipt_to_braking_s': None, 'ignored_requests': []}

    # ------------------------------------------------------------------ live requests (keyboard / agent; bluebot_deploy/commands.py)
    def request_stop(self, source):
        """Stop_and_Stand() from the command handler (any thread). Latched at the next observation (<= 1 tick); a request in the first
        MIN_STOP_AT_S of walking (start-up hand-over and command ramp) waits until then. Later requests are ignored and logged."""
        if self.req_t is not None or self._pending is not None:
            self.stop_log['ignored_requests'].append({'source': source, 't': round(self.t, 4)})
            return False
        self.stop_log['received_t'] = round(self.t, 4)
        self._pending = (str(source), float(self.t))
        return True

    # ------------------------------------------------------------------ overrides
    def start(self, grav, gyro, q, qd, yaw, command_mps=0.0, phase0=0.0):
        self._reset_stop()
        return super().start(grav, gyro, q, qd, yaw, command_mps, phase0)

    def set_command(self, vx):
        if getattr(self, 'req_t', None) is not None:                # after the request the brake owns the command
            return
        super().set_command(vx)

    def ref_targets(self, phase, t):
        return self.ref.targets(phase % 1.0, speed=self.cmd, t=t, amplitude=self.ref_amp * (1.0 - self.fade))

    def features(self):
        if self.req_t is None:
            return np.zeros(N_FEAT)
        return np.array([1.0, min(self.t - self.req_t, 3.0) / 3.0, 1.0 - self.fade, self.beta, float(self.standing)])

    @property
    def phase_name(self):
        if self.req_t is None:
            return 'walk'
        return 'standing' if self.standing else 'stopping'

    def act(self):
        if self.req_t is None:
            self.actor.feats, self.actor.lam = np.zeros(N_FEAT), 1.0
            target, info = super().act()
            info['stop'] = self.tick_info()
            return target, info
        S, HO = self.S, self.HO
        ts = self.t - self.req_t
        if HO is not None:
            if self.handoff_t is None and ts >= HO['delay_s'] - 1e-9:
                self.handoff_t = self.t
                self.stop_log['handoff_t'] = round(self.t, 4)
            if self.handoff_t is not None:
                self.lam = 1.0 - (1.0 - HO['k_post']) * smooth((self.t - self.handoff_t) / HO['handoff_s'])
        self.actor.feats, self.actor.lam = self.features(), self.lam   # = the observation assembled at the end of the last tick
        self.fade = smooth(ts / S['fade_s'])
        self.beta = smooth(ts / S['blend_s'])
        if self.fade >= 1.0 and self.stop_log['fade_done_t'] is None:
            self.stop_log['fade_done_t'] = round(self.t, 4)
        if self.beta >= 1.0 and self.stop_log['blend_done_t'] is None:
            self.stop_log['blend_done_t'] = round(self.t, 4)
        a_walk, raw_walk = self.actor(self.obs, self.t)
        el = self.actor.last['e_l']
        stand = np.zeros(8)
        stand[list(ANKLES)] = S['stand_kd_pitch'] * float(self.obs[I_GYRO][1]) / 0.25
        stand = np.clip(stand, -S['stand_limit'], S['stand_limit']) + S['k_learn_stand'] * el
        raw = (1.0 - self.beta) * raw_walk + self.beta * stand
        action = np.clip((1.0 - self.beta) * a_walk + self.beta * stand, -1.0, 1.0)
        self.brake_v = max(0.0, self.brake_v - S['brake_decel'] * self.dt)       # the brake sets this tick's command
        self.cmd = self.brake_v
        self.last_action = action
        self.res_f = self.res_filter * action + (1 - self.res_filter) * self.res_f
        q_ref = self.ref_targets(self.phase, self.t)
        target = np.clip(q_ref + self.res_scale * self.res_f, self.lo, self.hi)
        return target, {'action': action, 'raw_action': raw, 'q_ref': q_ref, 'phase': self.phase % 1.0, 't': self.t,
                        'stop': self.tick_info()}

    def advance(self, grav, gyro, q, qd, yaw):
        obs = super().advance(grav, gyro, q, qd, yaw)
        S = self.S
        if self.req_t is not None and self.fade >= 1.0 and self.beta >= 1.0:          # the v1 standing test on the new observation
            self._gwin.append(obs[I_GYRO].copy())
            full = len(self._gwin) >= self.n_avg
            quiet = (full and float(np.linalg.norm(np.mean(self._gwin, axis=0))) < S['settle_gyro']
                     and float(np.abs(10.0 * obs[I_QD]).max()) < S['settle_qd'])
            self._settle = self._settle + self.dt if quiet else 0.0
            if not self.standing and self._settle >= S['settle_hold_s'] - 1e-9:
                self.standing = True
                self.stop_log['standing_t'] = round(self.t, 4)
                self.stop_log['settle_s'] = round(self.t - self.req_t, 4)
        due_timer = self.t >= self.stop_at - 1e-9
        due_live = self._pending is not None and self.t >= MIN_STOP_AT_S - 1e-9
        if self.req_t is None and (due_timer or due_live):                          # REQUEST: visible in this observation
            if self._pending is not None:
                src, t_rx = self._pending
                self.stop_log['deferred_to_min_walk'] = t_rx < MIN_STOP_AT_S - 1e-9
            else:
                src, t_rx = 'timer', self.t
                self.stop_log['received_t'] = round(self.t, 4)
            self.stop_log['source'] = src
            self.stop_log['receipt_to_braking_s'] = round(self.t - t_rx, 4)     # the brake acts in the very next act() (this tick)
            self.req_t = self.t
            self.brake_v = self.cmd
            self.stop_log['request_t'] = round(self.t, 4)
            self.stop_log['request_cmd_mps'] = round(self.cmd, 5)
            self.stop_log['request_phase'] = round(self.phase % 1.0, 4)
        return obs

    def tick_info(self):
        return {'state': self.phase_name, 'feats_in': np.round(self.actor.feats, 5).tolist(), 'fade': round(self.fade, 5),
                'beta': round(self.beta, 5), 'lam': round(self.lam, 5), 'standing': bool(self.standing)}


RULES = {'settle_max_s': 4.0, 'hold_gyro_avg_max_rad_s': 0.1, 'hold_tilt_change_max_deg': 3.0}   # V15 frozen success rules (Pi-measurable)


def stop_outcome(ticks, stop_log, dt, completed=None):
    """Pi-measurable part of the frozen V15 success rules from the launcher's per-tick log. The rest (no foot lift-off, each sole
    slides <= 5 mm, torso drift <= 30 mm, 0.5 s mean torso speed <= 10 mm/s) needs the side video / tape."""
    req, st = stop_log.get('request_t'), stop_log.get('standing_t')
    hold = [t for t in ticks if (t.get('stop') or {}).get('state') == 'standing']
    out = {'rules': RULES, 'request_t': req, 'standing_t': st, 'settle_s': stop_log.get('settle_s'), 'handoff_t': stop_log.get('handoff_t'),
           'ran_to_end_without_safety_stop': completed, 'hold_s': round(len(hold) * dt, 3)}
    if hold:
        g = np.array([np.linalg.norm(t['gyro']) for t in hold])
        n = max(1, int(round(0.5 / dt)))
        avg = np.convolve(g, np.ones(n) / n, mode='valid') if len(g) >= n else np.array([g.mean()])
        def pr(t):
            gv = np.asarray(t['grav'], float)
            return math.degrees(math.atan2(gv[0], -gv[2])), math.degrees(math.atan2(-gv[1], -gv[2]))
        p0, r0 = pr(hold[0])
        tilt = max(math.hypot(pr(t)[0] - p0, pr(t)[1] - r0) for t in hold)
        out.update({'hold_gyro_avg_max_rad_s': round(float(avg.max()), 4), 'hold_tilt_change_max_deg': round(tilt, 2)})
    checks = {'stop commanded': req is not None,
              f"standing within {RULES['settle_max_s']:g} s of the request": out['settle_s'] is not None and out['settle_s'] <= RULES['settle_max_s'] + 1e-9,
              'held to the end without a safety stop': bool(completed) and bool(hold),
              f"0.5 s mean rotation <= {RULES['hold_gyro_avg_max_rad_s']:g} rad/s while standing":
                  out.get('hold_gyro_avg_max_rad_s', 9.0) <= RULES['hold_gyro_avg_max_rad_s'],
              f"tilt change <= {RULES['hold_tilt_change_max_deg']:g} deg while standing":
                  out.get('hold_tilt_change_max_deg', 99.0) <= RULES['hold_tilt_change_max_deg']}
    out['checks'] = checks
    out['pi_part_pass'] = all(checks.values())
    fmt = lambda v, f: ('-' if v is None else format(v, f))
    out['text'] = (f"request at t = {fmt(req, '.2f')} s; handoff {fmt(out['handoff_t'], '.2f')} s; standing at {fmt(st, '.2f')} s "
                   f"({fmt(out['settle_s'], '.2f')} s after the request, limit {RULES['settle_max_s']:g} s); held {out['hold_s']:.1f} s, 0.5 s mean "
                   f"rotation max {fmt(out.get('hold_gyro_avg_max_rad_s'), '.3f')} rad/s (limit 0.1), tilt change max "
                   f"{fmt(out.get('hold_tilt_change_max_deg'), '.1f')} deg (limit 3); Pi-measured part "
                   f"{'PASS' if out['pi_part_pass'] else 'FAIL ' + str([k for k, v in checks.items() if not v])}. From the video: no foot lift-off, "
                   f"each sole slides <= 5 mm, torso drift <= 30 mm.")
    return out


def load_actor(folder):
    """CompositeActor for v8_composite bundles, StopComposite for v15_stop bundles, TurnComposite / SessionComposite for v17_turn / v19_session."""
    if is_stop_bundle(folder):
        return StopComposite(folder)
    from .session import SessionComposite, is_session_bundle
    if is_session_bundle(folder):
        return SessionComposite(folder)
    from .turn import TurnComposite, is_turn_bundle
    if is_turn_bundle(folder):
        return TurnComposite(folder)
    from .composite import CompositeActor
    return CompositeActor(folder)
