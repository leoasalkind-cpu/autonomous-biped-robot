#!/usr/bin/env python3
"""In-memory patch of blue_bot_rl.v2.env_robust.BlueBotRobustEnv (the servo-bus layer every V13 / line / V19 walker runs on) for the
dual-controller study. Nothing on disk is changed; the patch is applied inside the evaluation worker processes only.

STATE['cfg'] = None      -> the simulator's EXISTING single-bus model, untouched ('legacy': evenly spaced reads, no jitter)
STATE['cfg'] = 'A'..'D'  -> bus_model.BusTimeline per controller: continuous round-robin reads with the measured read-time mixture,
                            status reads, writes that wait for the read in progress, random phase between the two controllers,
                            the servo samples at the start of the read and the reply (stamp) arrives at its end.
Unchanged in every configuration: the servo DEAD time (per-episode draw 30-70 ms), the motor model, torque / speed limits, the Pi
observation estimator (newest read + speed x age, capped 80 ms, speed from the last two reads), IMU, 50 Hz policy.
Pairing: the episode's existing bus draws (dead, rpt, compute) are made first exactly as before; rpt's position in its range picks
the configuration's rate inside its range; one extra integer from the env RNG seeds the bus jitter (the same draw in A-D).
The Pi's stale-servo protection (any servo's feedback older than 120 ms at a tick) is recorded in env.stale_fault.
Diagnostics (12-11, after the core grid): STATE['vel_win'] = None (default, the Pi estimator: speed from the last two reads) or a window in
seconds: speed = difference to the newest read at least that much older (a longer baseline, to separate fresher positions from noisier
speed). Every tick also records the observation's estimation error vs the simulation truth (position after extrapolation, joint speed)."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from bus_model import CONFIGS, BusTimeline  # noqa: E402

STATE = {'cfg': None, 'vel_win': None}
SERVO_MAX_AGE_S = 0.12                       # the Pi launcher's stale-servo limit (ppo_suspended_test.py SERVO_MAX_AGE_S)
_P = {}


def install(env):
    """patch the BlueBotRobustEnv class that `env` (the harness's inner env) actually inherits from (once per process)."""
    if _P:
        return
    cls = next(c for c in type(env).__mro__ if c.__name__ == 'BlueBotRobustEnv')
    R = sys.modules[cls.__module__]
    _P['R'], _P['cls'] = R, cls
    orig_start, orig_torque = cls._start_episode, cls.servo_torque
    RES = R.RES

    def _start_episode(self, options):
        out = orig_start(self, options)
        self.dual, self.stale_fault = None, None
        cfg = STATE['cfg']
        if cfg is None or self.bus is None:
            return out
        C = CONFIGS[cfg]
        u = min(max((float(self.bus['rpt']) - 2.4) / 0.7, 0.0), 1.0)
        hz = C['hz'][0] + u * (C['hz'][1] - C['hz'][0])
        rng = np.random.default_rng(int(self.np_random.integers(2 ** 31)))
        t0 = float(self.data.time)
        buses = [BusTimeline(s, hz * (1.0 + rng.uniform(-0.03, 0.03)), rng, t0) for s in C['controllers']]
        self.dual = {'cfg': cfg, 'hz': hz, 'buses': buses, 'reads': [], 'fb': [], 'stamps': [[] for _ in range(self.nu)], 'ages': [], 'ww': [],
                     't0': t0, 'age_max': 0.0, 'hist': [[] for _ in range(self.nu)], 'qe2': 0.0, 'qde2': 0.0, 'ne': 0}
        self.fb_t = np.full(self.nu, t0)
        return out

    def servo_torque(self, target, slack, inv_speed):
        D = getattr(self, 'dual', None)
        if D is None or self.bus is None or self.episode is None:
            return orig_torque(self, target, slack, inv_speed)
        t = float(self.data.time)
        if self.tick_t0 is None or t >= self.tick_t0 + self.dt - 1e-9:
            first = self.tick_t0 is None               # first tick: feedback is still being primed (the harness may settle first)
            self.tick_t0 = t if self.tick_t0 is None else self.tick_t0 + self.dt
            new = self.episode.target_buf[-1].copy()
            tw = self.tick_t0 + self.bus['compute']
            for b in D['buses']:
                reads, writes, ww = b.tick(self.tick_t0, self.dt, tw, new, self.bus['dead'])
                D['reads'] += reads
                for ta, j, v in writes:
                    self.pending[j].append((ta, v))
                D['ww'].append(ww)
            D['reads'].sort()
            if first:
                self.fb_t = np.maximum(self.fb_t, self.tick_t0 - self.dt)
            age = self.tick_t0 - self.fb_t
            D['ages'].append(age.copy())
            amax = float(age.max())
            D['age_max'] = max(D['age_max'], amax)
            if amax > SERVO_MAX_AGE_S and self.stale_fault is None:
                j = int(np.argmax(age))
                self.stale_fault = {'t': self.tick_t0 - D['t0'], 'joint': j, 'age_ms': 1000 * amax}
            if not first:                              # observation error at the tick (what read_sensors builds) vs the truth
                qtrue = self.data.qpos[self.qpos_idx] - self.servo.joint_offset
                qest = self.fb_q + self.fb_qd * np.minimum(age, self.rb['extrap_cap_s'])
                D['qe2'] += float(np.sum((qest - qtrue) ** 2))
                D['qde2'] += float(np.sum((self.fb_qd - self.data.qvel[self.dof_idx]) ** 2))
                D['ne'] += self.nu
        q = self.data.qpos[self.qpos_idx]
        Rd = D['reads']
        while Rd and t >= Rd[0][0]:
            ts, tst, j = Rd.pop(0)
            D['fb'].append((tst, j, np.round((q[j] - self.servo.joint_offset[j]) / RES) * RES))   # what the servo reports
        if D['fb']:
            D['fb'].sort(key=lambda r: r[0])
            while D['fb'] and t >= D['fb'][0][0]:
                tst, j, qr = D['fb'].pop(0)
                win = STATE.get('vel_win')
                if win:                                # diagnostic: speed over a longer baseline
                    H = D['hist'][j]
                    H.append((tst, qr))
                    ref = next(((th_, qh) for th_, qh in reversed(H[:-1]) if tst - th_ >= win), H[0] if len(H) > 1 else None)
                    dtt = tst - ref[0] if ref else 0.0
                    self.fb_qd[j] = (qr - ref[1]) / dtt if ref and 1e-4 < dtt < 0.25 else 0.0
                    while len(H) > 2 and tst - H[1][0] >= win:
                        H.pop(0)
                else:
                    dtt = tst - self.fb_t[j]
                    self.fb_qd[j] = (qr - self.fb_q[j]) / dtt if 1e-4 < dtt < 0.15 else 0.0
                self.fb_q[j], self.fb_t[j] = qr, tst
                D['stamps'][j].append(tst)
        for j in range(self.nu):
            while self.pending[j] and t >= self.pending[j][0][0]:
                self.applied[j] = self.pending[j].pop(0)[1]
        return super(cls, self).servo_torque(self.applied, slack, inv_speed)

    cls._start_episode, cls.servo_torque = _start_episode, servo_torque


def bus_stats(env):
    """per-episode communication statistics (simulated): effective feedback Hz per servo, feedback age at the policy tick, write waits."""
    D = getattr(env, 'dual', None)
    if not D:
        return None
    dur = max(float(env.data.time) - D['t0'], 1e-6)
    hz = [len(s) / dur for s in D['stamps']]
    gaps = np.concatenate([np.diff(np.asarray(s)) for s in D['stamps'] if len(s) > 1]) * 1000 if any(len(s) > 1 for s in D['stamps']) else np.array([np.nan])
    ages = np.concatenate(D['ages']) * 1000 if D['ages'] else np.array([np.nan])
    ww = np.asarray([w for w in D['ww'] if w is not None]) * 1000
    return {'cfg': D['cfg'], 'hz_target': D['hz'], 'hz_mean': float(np.mean(hz)), 'hz_min': float(np.min(hz)), 'gap_p50_ms': float(np.nanpercentile(gaps, 50)),
            'gap_p95_ms': float(np.nanpercentile(gaps, 95)), 'gap_max_ms': float(np.nanmax(gaps)), 'age_p50_ms': float(np.nanpercentile(ages, 50)),
            'age_p95_ms': float(np.nanpercentile(ages, 95)), 'age_max_ms': 1000 * D['age_max'], 'write_wait_p50_ms': float(np.percentile(ww, 50)) if len(ww) else None,
            'write_wait_p99_ms': float(np.percentile(ww, 99)) if len(ww) else None, 'vel_win': STATE.get('vel_win'),
            'q_err_rms_deg': float(np.degrees(np.sqrt(D['qe2'] / D['ne']))) if D.get('ne') else None,
            'qd_err_rms_rad_s': float(np.sqrt(D['qde2'] / D['ne'])) if D.get('ne') else None}
