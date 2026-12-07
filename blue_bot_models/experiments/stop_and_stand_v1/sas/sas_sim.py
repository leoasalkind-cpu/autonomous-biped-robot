"""stop_and_stand_v1 simulation plant + scorer (SIMULATION ONLY; never talks to the robot).

The plant is the existing evaluation stack, used read-only: v06_common.make -> the Goal V3 env with the V05/V06 robust single-bus
hardware model, the stress cells (mass variants, CoM shifts, stiff/slow servos), the 'robot' start (servos hold home 1.5 s, gait
phase 0) and every existing stop rule (tilt 15 deg, rotation 3 rad/s, heading 20 deg, fall, 3 BW impact / loaded over-speed
'broke'), joint training limits and the -19.8 deg ankle floor. The plant only routes the controller's outputs into it:
  command      -> env.ctrl (the env's own per-step command hook)
  amplitude    -> env.gate.s (the Goal V3 reference-amplitude gate; total = ref_amp x gate x the env's own 1 s start ramp)
  clock reset  -> gait phase 0, heading target = current yaw (what the Pi controller does at a start)
  action       -> env.step (residual, 0.6 low-pass, 0.25 rad scale, clipped to the training limits - unchanged)
Added protective rule (the Pi floor rule, floor_limits.json): stall lag - any joint > 6 deg behind its commanded target for 0.6 s.

SCORING uses SIMULATOR-ONLY measurements (labelled sim_*): true torso position / heading, true body tilt, foot contact loads and
lift-offs, true joint angles. The controller never sees them.
"""
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
PKG = EXP.parents[1]
REPO = PKG / 'repo'
V6 = REPO / 'v06_stable_start'
for _p in (REPO, REPO / 'juan_imitation', REPO / 'ss10m_exp', REPO / 'v03_balance_juan', REPO / 'v04_impact_robust',
           REPO / 'v05_safe_acceleration', V6, V6 / 'a2', V6 / 'b', V6 / 'b3', HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

CELLS = ['nominal', 'm_shell', 'm_cad', 'com_fwd15', 'com_fwd22', 'com_back15', 'stiff_slow']
SEEDS = {'SAS_DEV': 12_100_000, 'SAS_SELECT': 12_300_000, 'SAS_FINAL': 12_600_000, 'SAS_TRAIN': 12_900_000}
STALL_DEG, STALL_S = 6.0, 0.6


def seed_list(name, cell, n, offset=0):
    base = SEEDS[name] + 1000 * CELLS.index(cell) + offset
    return list(range(base, base + n))


class CmdHook:
    """env.ctrl replacement: the speed command is whatever the controller decided for this tick."""
    def __init__(self):
        self.v, self.est, self.D = 0.0, 0.0, 1e3
        self.g = {}

    def step(self, dt):
        self.est += self.v * dt
        return self.v


class GateHook:
    def __init__(self):
        self.s = 1.0

    def step(self, cmd, dt):
        return self.s

    @property
    def standing(self):
        return self.s <= 0.0


def _smooth(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


class SimPlant:
    def __init__(self, cell='nominal', seed=0, seconds=600.0, start='robot'):
        import v06_common as C
        env, obs, cfg_d = C.make(dict(ref='v2', cell=cell, seed=seed, seconds=seconds, start=start, target=0.07))
        self.env, self.obs, self.cfg_d = env, obs, cfg_d
        env._max_steps = int(1e9)
        env.mode = 'velocity'                                   # no goal success / truncation inside the env
        env.target = env.start_xy + 1e3 * env.ahead
        env.ctrl = self.ctrl = CmdHook()
        env.gate = self.gate = GateHook()
        self.dt = env.dt
        self.ramp_s = float(env.reference.p.ramp_s)
        self.standable = getattr(env, '_v06_standable', True)
        self.done, self.reason, self.stall_t = False, None, np.zeros(env.nu)
        self.walk_origin = None
        m = env.model
        self.sole_geoms = [next(g for g in gs if 'sole' in m.geom(g).name) for gs in env.foot_geoms]

    # ------------------------------------------------------------------ controller I/O (Pi-available signals only)
    def yaw(self):
        return self.env.yaw()                                   # BNO055 heading on the robot

    def apply_reset(self, req):
        e = self.env
        if not req.get('reset_clock'):
            return self.obs
        if e.episode.t > 1e-9:                                  # at t = 0 the 'robot' start already set phase 0 / heading
            e.command.phase = 0.0
            h = e.yaw()
            e.command.heading_target = h
            e.command.ref_xy = e.data.qpos[0:2].copy()
            e.ahead = np.array([math.cos(h), math.sin(h)])
            self.obs = e.observe()
        return self.obs

    def step(self, out):
        e = self.env
        self.ctrl.v = float(out['cmd'])
        env_ramp = _smooth(e.episode.t / self.ramp_s) if self.ramp_s > 0 else 1.0
        amp = float(out['amp'])
        if env_ramp >= 1.0 - 1e-12:
            self.gate.s = amp
        elif env_ramp <= 1e-12:
            self.gate.s = 1.0 if amp >= 0.0 else 0.0
        else:
            self.gate.s = 1.0 if abs(amp - env_ramp) < 1e-12 else min(amp / env_ramp, 1.0)
        if out.get('torque_off'):
            self.done, self.reason = True, 'estop'
            return self.obs, {}
        obs, _, term, trunc, info = e.step(out['action'])
        self.obs = obs
        # stall-lag floor rule (floor_limits.json; same measurement as deploy/.../tests/sim_floor_trial.py): the target the servo
        # has received (after the bus delay) vs the servo position
        q_servo = e.data.qpos[e.qpos_idx] - e.servo.joint_offset
        err = np.degrees(np.abs((e.applied if getattr(e, 'bus', None) is not None else e.episode.target) - q_servo))
        self.stall_t = np.where(err > STALL_DEG, self.stall_t + self.dt, 0.0)
        if term:
            mm = info.get('episode_metrics', {})
            self.reason = next((k for k in ('tilt', 'gyro', 'heading') if mm.get(f'stop_{k}')), '') or \
                ('fell' if mm.get('fell') else 'broke' if mm.get('broke') else 'term')
            self.done = True
        elif float(self.stall_t.max()) >= STALL_S:
            self.reason, self.done = 'stall_lag', True
        return obs, info

    # ------------------------------------------------------------------ SIMULATOR-ONLY measurements (scoring)
    def sim_state(self):
        e, d, tr = self.env, self.env.data, self.env.tracker
        g = e.gravity_robot()
        loads = np.asarray(tr.loads, float) / e.weight
        return {'t': e.episode.t, 'xy': d.qpos[0:2].copy(), 'yaw': e.yaw(),
                'pitch': math.degrees(math.atan2(g[0], -g[2])), 'roll': math.degrees(math.atan2(-g[1], -g[2])),
                'load_l': float(loads[0]), 'load_r': float(loads[1]), 'loaded_thr': float(tr.load / e.weight),
                'air_thr': float(tr.unload / e.weight),
                'feet_xy': d.geom_xpos[self.sole_geoms, :2].copy(),       # sole centres (what touches the floor)
                'q': (d.qpos[e.qpos_idx]).copy(),
                'new_step': bool(tr.new_step.any()), 'com': d.subtree_com[e.root].copy()}
