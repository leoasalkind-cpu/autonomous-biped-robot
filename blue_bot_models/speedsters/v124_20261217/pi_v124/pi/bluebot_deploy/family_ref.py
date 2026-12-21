"""V124 walk -> jog -> run walker (2026-12-17): the teacher SPEED FAMILY as the reference of the 50 Hz WalkController, with a speed plan
from standing. NumPy only, no hardware. Self-contained (does not need table_ref.py).

V124 / V124b / V124c (speedsters/v124_20261217, train_v124.py) learned in imit124.RunRampEnv, which differs from V122's RunImitEnv in:
  * the reference = a speed-blended family of teacher cycles (walks with double support -> runs with flight, at the real servo speed),
    blended on a stance-normalised phase; the gait clock runs at the blended period; targets = blend(phase + 80 ms);
  * standing start: the reference fades in from the home crouch over blend_s; the speed plan starts at the slowest walk;
  * speed plan: 'time' = slowest walk for hold_s, then + accel m/s^2 up to the top speed; 'self' (V124c, user 12-17: "the speed should
    increase naturally") = speed_gov.Governor on speed_gov.LegSpeed (servo angles + IMU pitch + the gait clock's stance schedule):
    the robot's own estimated speed + 0.06 m/s, so walk / jog / run come at the speed the robot actually reaches;
  * the command input (observation) = planned speed / cmd_div.
The table is rebuilt when the planned speed moved more than 0.004 m/s (as in training). Observation, actor, residual filter (0.6),
residual scale (0.25) and the TRAINING-limit clip are the deployed pipeline (controller.WalkController), unchanged; knee upper limit 85 deg
as trained (the user's 12-17 recording: left 104.2 / right 113.0 deg by hand).

A walker folder holding run_family.json is a 'family walker'; it runs only through ppo_run_v124.py.
"""
import copy
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .controller import WalkController
from .speed_gov import Governor, LegSpeed

FAMILY_FILE = 'run_family.json'
KNEES = (('left', 2), ('right', 6))
NB = 400


def is_family_bundle(walker_dir):
    return (Path(walker_dir) / FAMILY_FILE).exists()


def load_family(walker_dir):
    d = Path(walker_dir)
    F = json.loads((d / FAMILY_FILE).read_text())
    L = np.asarray(F['L'], float)
    if L.ndim != 3 or L.shape[0] != len(F['v']) or L.shape[2] != 3 or not np.all(np.isfinite(L)):
        raise SystemExit(f'{d / FAMILY_FILE}: L must be a finite teachers x {F.get("NU")} x 3 array')
    if not (0.05 <= min(F['v']) and max(F['v']) <= 1.0 and 0.2 <= min(F['T']) and max(F['T']) <= 2.0 and 0.0 <= F['lead_s'] <= 0.2):
        raise SystemExit(f'{d / FAMILY_FILE}: speeds / periods / lead out of range')
    if not 0.0 < F['v_top_mps'] <= 0.8:
        raise SystemExit(f'{d / FAMILY_FILE}: top speed {F["v_top_mps"]} m/s out of range')
    sha = hashlib.sha256((d / 'actor.npz').read_bytes()).hexdigest()
    if sha != F['actor_sha256']:
        raise SystemExit(f'{d}: actor.npz sha256 {sha[:12]} does not match run_family.json ({F["actor_sha256"][:12]}): refused')
    return F


def at(A, phase):
    """the simulator's interpolation (imit120.at): linear between bin centres, periodic"""
    nb = A.shape[0]
    x = (phase % 1.0) * nb - 0.5
    i0 = int(math.floor(x))
    f = x - i0
    return (1.0 - f) * A[i0 % nb] + f * A[(i0 + 1) % nb]


def nearest(A, phase):
    nb = A.shape[0]
    return A[int((phase % 1.0) * nb) % nb]


def phi_to_u(phi, duty):
    phi = np.mod(phi, 1.0)
    return np.where(phi < duty, 0.5 * phi / duty, 0.5 + 0.5 * (phi - duty) / (1.0 - duty))


class PiFamily:
    """imit124.Family.blend / tables (the joint part), from the exported arrays"""

    def __init__(self, F):
        self.v = np.asarray(F['v'], float)
        self.duty = np.asarray(F['duty'], float)
        self.T = np.asarray(F['T'], float)
        self.L = np.asarray(F['L'], float)
        nu = self.L.shape[1]
        self.ug = (np.arange(nu) + 0.5) / nu

    def blend(self, v):
        v = float(np.clip(v, self.v[0], self.v[-1]))
        if len(self.v) == 1:
            return self.L[0], self.duty[0], self.T[0]
        k = int(np.clip(np.searchsorted(self.v, v) - 1, 0, len(self.v) - 2))
        w = (v - self.v[k]) / (self.v[k + 1] - self.v[k])
        lerp = lambda a: (1 - w) * a[k] + w * a[k + 1]          # noqa: E731
        return lerp(self.L), lerp(self.duty), lerp(self.T)

    def tables(self, v):
        L, duty, T = self.blend(v)
        ph = (np.arange(NB) + 0.5) / NB
        uL, uR = phi_to_u(ph, duty), phi_to_u(ph + 0.5, duty)
        q = np.zeros((NB, 8))
        for j in range(3):
            q[:, 1 + j] = np.interp(uL, self.ug, L[:, j], period=1.0)
            q[:, 5 + j] = np.interp(uR, self.ug, L[:, j], period=1.0)
        stance = np.stack([uL < 0.5, uR < 0.5], 1).astype(float)
        return {'q': q, 'stance': stance, 'period_s': float(T), 'duty': float(duty)}


class FamilyWalkController(WalkController):
    """WalkController with the speed family as the reference, the blended period as the gait clock and the speed plan setting the
    command input. The launcher's set_command() is ignored: the plan owns the command."""

    def __init__(self, cfg, actor, F, pace=None, accel=None):
        super().__init__(cfg, actor)
        self.F = F
        self.fam = PiFamily(F)
        self.lead = float(F['lead_s'])
        self.cmd_div = float(F['cmd_div'])
        self.hold_s, self.blend_s = float(F['hold_s']), float(F['blend_s'])
        self.v0, self.v_top = float(self.fam.v[0]), float(F['v_top_mps'])
        self.pace = str(pace or F['pace_default'])
        if self.pace not in ('self', 'time'):
            raise SystemExit(f'pace {self.pace}: use self or time')
        self.accel = float(F['accel_default_mps2'] if accel is None else accel)
        if not 0.02 <= self.accel <= 0.5:
            raise SystemExit(f'accel {self.accel} m/s^2 outside 0.02 .. 0.5')
        self.ref_amp = float(F['ref_amp_obs'])
        self.gov = Governor(self.v0, max(self.v_top, self.v0), lead=float(F['gov_lead']), a_max=float(F['gov_a_max']), d_max=float(F['gov_d_max']))
        self.legspeed = LegSpeed(self.home, tau_s=float(F['est_tau']))
        self.v_est = 0.0
        self.v_built = None
        self._apply_speed(self.v0)

    def _apply_speed(self, v):
        if self.v_built is None or abs(v - self.v_built) > 0.004:
            tb = self.fam.tables(v)
            self.Xq, self.Xst, self.period = tb['q'], tb['stance'], tb['period_s']
            self.v_built = v
        self.v_plan = float(v)
        self.cmd = self.v_plan / self.cmd_div

    def set_command(self, vx):
        self.requested_command = float(vx)          # ignored: the speed plan sets the command input

    def v_sched(self):
        if self.pace == 'self':
            return float(self.gov.v)
        return float(min(max(self.v_top, self.v0), self.v0 + self.accel * max(0.0, self.t - self.hold_s)))

    def ref_targets(self, phase, t):
        q = at(self.Xq, phase + self.lead / self.period)
        b = float(min(1.0, t / max(self.blend_s, 1e-3)))
        return (self.home + b * (q - self.home)).copy() if b < 1.0 else q.copy()

    def start(self, grav, gyro, q, qd, yaw, command_mps=0.0, phase0=0.0):
        self.gov.reset(self.v0)
        self.legspeed.reset(0.0)
        self.v_est = 0.0
        self.v_built = None
        self._apply_speed(self.v0)
        return super().start(grav, gyro, q, qd, yaw, 0.0, phase0)

    def act(self):
        self._apply_speed(self.v_sched())
        target, info = super().act()
        info.update({'v_plan': self.v_plan, 'v_est': self.v_est, 'period': self.period})
        return target, info

    def advance(self, grav, gyro, q, qd, yaw):
        self.t += self.dt
        self.phase += self.dt / self.period
        self.yaw = float(yaw)
        self.sensor_buf.append(self._frame(grav, gyro, q, qd))
        self.action_buf.append(self.last_action)
        self.obs = self.observation()
        self.v_est = self.legspeed.update(self.obs, nearest(self.Xst, self.phase), self.dt)   # logged in 'time' pace too
        if self.pace == 'self':
            self.gov.update(self.v_est, self.dt, active=self.t >= self.hold_s + self.blend_s)
        return self.obs


def widen_cfg(cfg, F):
    """this walker's controller config: knee upper limit = the trained knee limit. Copy; deploy_config.json is not touched."""
    c = copy.deepcopy(cfg)
    kh = math.radians(float(F['knee_hi_deg']))
    for key in ('training_limits_rad', 'controller_limits_rad'):
        if key in c:
            for _, j in KNEES:
                c[key][j][1] = max(float(c[key][j][1]), kh)
    return c


def widen_hardware(sm, win, F):
    """THIS RUN ONLY, in memory: the two knees' servo-map training limit, permitted counts and motion window, so a knee target up to
    knee_hi_deg reaches the servo; permitted counts widened to the user's measured bend minus 3 deg, never past 0..1000 counts.
    (Same as table_ref.widen_hardware for V122.) Returns a record for the log."""
    kh_deg = float(F['knee_hi_deg'])
    rec = {'knee_hi_deg': kh_deg, 'knees': {}}
    for side, j in KNEES:
        sid = int(sm.ids[j])
        perm_deg = float(F['knee_permitted_deg'][side])
        if perm_deg < kh_deg:
            raise SystemExit(f'{side} knee: permitted {perm_deg} deg is below the trained knee limit {kh_deg} deg (refused)')

        def counts_at(deg):
            q = np.zeros(8)
            q[j] = math.radians(deg)
            return float(sm.rad_to_counts(q)[j])
        before = {'training_hi_deg': math.degrees(float(sm.hi[j])), 'permitted_counts': [int(x) for x in sm.perm_counts[j]],
                  'window_counts': list(win.by_id[sid])}
        sm.hi[j] = max(float(sm.hi[j]), math.radians(kh_deg))
        c_perm = int(np.clip(round(counts_at(perm_deg)), 0, 1000))
        c_bend_side = int(np.argmax([sm.sign[j] * (c - sm.neutral[j]) for c in sm.perm_counts[j]]))
        pc = sm.perm_counts[j].copy()
        if sm.sign[j] * (c_perm - pc[c_bend_side]) > 0:
            pc[c_bend_side] = c_perm
        sm.perm_counts[j] = pc
        c_kh = counts_at(kh_deg)
        lo, hi = win.by_id[sid]
        pmin, pmax = float(pc.min()), float(pc.max())
        if sm.sign[j] > 0:
            hi = int(math.floor(min(max(hi, c_kh), pmax)))
        else:
            lo = int(math.ceil(max(min(lo, c_kh), pmin)))
        win.by_id[sid] = (lo, hi)
        after = {'training_hi_deg': math.degrees(float(sm.hi[j])), 'permitted_counts': [int(x) for x in sm.perm_counts[j]],
                 'window_counts': list(win.by_id[sid])}
        rec['knees'][side] = {'servo_id': sid, 'before': before, 'after': after, 'measured_minus_margin_deg': perm_deg}
    return rec
