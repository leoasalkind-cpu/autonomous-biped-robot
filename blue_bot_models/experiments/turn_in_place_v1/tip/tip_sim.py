"""turn_in_place_v1 simulation plant + scorer (SIMULATION ONLY; never talks to the robot).

The plant is the stop_and_stand_v1 plant (itself the read-only evaluation stack: v06_common.make -> Goal V3 env with the robust
single-bus hardware model, every existing stop rule - tilt 15 deg, rotation 3 rad/s, heading 20 deg, fall, 3 BW impact / loaded
over-speed 'broke' - the joint training limits, the -19.8 deg ankle floor, plus the Pi stall-lag floor rule) with:
  * LEVEL FLOOR: the randomized physics' floor tilt (up to 2 deg, applied as a gravity tilt) is removed BEFORE the 'robot' start
    (servos hold home 1.5 s, gait phase 0), so the robot settles on the level floor;
  * the pilot's GRIP / SERVO cells (CELLS below);
  * the turn reference (tip_reference.TurnReference) installed behind the env's gate (env._ref_targets);
  * HEADING GUARD anchored to the start: the env's 20 deg heading stop compares the true yaw with command.heading_target, and the
    plant sets heading_target = (true yaw when the turn began) + (the controller's commanded relative heading), every tick. The
    commanded heading moves gradually (the controller's smooth profile), so the guard follows the turn instead of tripping at 20 deg;
  * IMU YAW as the Pi sees it (BNO055 fused heading): true yaw x (1 + scale error) + slow drift + noise, per-episode random. The
    controller only ever receives this value.
SCORING uses SIMULATOR-ONLY measurements (sim_state(): true torso position, true yaw, foot loads / slip, sole positions).
"""
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
PKG = EXP.parents[1]
SAS = PKG / 'experiments' / 'stop_and_stand_v1' / 'sas'
for _p in (SAS, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import sas_sim as SIM  # noqa: E402  (adds the repo folders to sys.path)
from tip_reference import TurnReference  # noqa: E402

# name -> (v06_common cell, extra stress applied on top before the settle)
CELLS = {
    'nominal':    ('nominal', None),                                  # nominal physics, friction 1.0
    'rand':       ('m_shell', None),                                  # randomized: friction x0.5-1.2, kp x0.55-1.15, 30-70 ms dead time
    'grip_low':   ('fric_low', None),                                 # randomized, friction x0.6 on top (0.30-0.72)
    'grip_high':  ('m_shell', {'friction': 1.4}),                     # randomized, friction x1.4 on top (0.70-1.68)
    'stiff_slow': ('stiff_slow', None),                               # randomized, kp x1.15, 80 ms dead time
    'soft':       ('m_shell', {'kp': 0.75}),                          # randomized, kp x0.75 (0.41-0.86: soft, slow response)
}
CELL_NAMES = list(CELLS)
SEEDS = {'TIP_DEV': 13_100_000, 'TIP_SELECT': 13_300_000, 'TIP_FINAL': 13_600_000, 'TIP_TRAIN': 13_900_000}
TRACK_HALF = 0.0655                     # half the sole-centre track [m]
IMU = dict(scale=0.02, drift_deg_min=0.5, noise_deg=0.2)


def seed_list(name, cell, n, offset=0):
    base = SEEDS[name] + 1000 * CELL_NAMES.index(cell) + offset
    return list(range(base, base + n))


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class TurnPlant(SIM.SimPlant):
    def __init__(self, cell='nominal', seed=0, seconds=600.0, level=True, imu=True):
        import v06_common as C
        import ss_eval as E
        base_cell, extra = CELLS[cell]
        env, obs, cfg_d = C.make(dict(ref='v2', cell=base_cell, seed=seed, seconds=seconds, start='std', target=0.07))
        if level:
            g = float(np.linalg.norm(env.model.opt.gravity))
            env.model.opt.gravity[:] = [0.0, 0.0, -g]
        if extra:
            E._apply_stress(env, extra)
        obs = C.apply_start(env, obs, 'robot')
        self.env, self.obs, self.cfg_d = env, obs, cfg_d
        env._max_steps = int(1e9)
        env.mode = 'velocity'
        env.target = env.start_xy + 1e3 * env.ahead
        env.ctrl = self.ctrl = SIM.CmdHook()
        env.gate = self.gate = SIM.GateHook()
        self.tref = TurnReference.install(env)
        self.dt = env.dt
        self.ramp_s = float(env.reference.p.ramp_s)
        self.standable = getattr(env, '_v06_standable', True)
        self.done, self.reason, self.stall_t = False, None, np.zeros(env.nu)
        self.walk_origin = None
        m = env.model
        self.sole_geoms = [next(g for g in gs if 'sole' in m.geom(g).name) for gs in env.foot_geoms]
        self.cell, self.seed = cell, seed
        self.friction = float(m.geom_friction[:, 0].max())
        self.kp_mean = float(np.mean(env.servo.kp))
        # true yaw, unwrapped; Pi IMU yaw model
        self._yaw_prev = env.yaw()
        self.yaw_true = self._yaw_prev
        rng = np.random.default_rng([seed, 77])
        self.imu = {'scale': float(rng.uniform(-1, 1) * IMU['scale']) if imu else 0.0,
                    'drift': float(math.radians(rng.uniform(-1, 1) * IMU['drift_deg_min']) / 60.0) if imu else 0.0,
                    'noise': math.radians(IMU['noise_deg']) if imu else 0.0, 'off': float(rng.uniform(-math.pi, math.pi))}
        self._imu_rng = np.random.default_rng([seed, 78])
        self.anchor = None                                     # true yaw at the start of the current turn (heading guard anchor)

    # ------------------------------------------------------------------ Pi-available signals
    def yaw(self):
        """BNO055-like fused heading (rad, unwrapped): what the Pi controller sees. Never the simulator truth."""
        i = self.imu
        return i['off'] + (1.0 + i['scale']) * self.yaw_true + i['drift'] * self.env.episode.t + \
            (float(self._imu_rng.normal(0.0, i['noise'])) if i['noise'] > 0 else 0.0)

    def apply_reset(self, req):
        obs = super().apply_reset(req)
        if req.get('reset_clock') and req.get('phase0', 0.0) != 0.0 and self.env.episode.t > 1e-9:
            self.env.command.phase = float(req['phase0'])          # gait clock start (0 = left foot first, 0.5 = right foot first)
            self.obs = obs = self.env.observe()
        if req.get('turn_anchor'):
            self.anchor = self.yaw_true
        return obs

    def step(self, out):
        e = self.env
        self.tref.turn_s = float(out.get('turn_s', 0.0))
        fo = out.get('foot_off')
        self.tref.foot_off = np.zeros(2) if fo is None else np.asarray(fo, float)
        rel = out.get('heading_rel')
        if rel is not None and self.anchor is not None:
            e.command.heading_target = wrap(self.anchor + float(rel))
        obs, info = super().step(out)
        y = e.yaw()
        self.yaw_true += wrap(y - self._yaw_prev)
        self._yaw_prev = y
        return obs, info

    # ------------------------------------------------------------------ SIMULATOR-ONLY measurements (scoring)
    def sim_state(self):
        s = super().sim_state()
        tr = self.env.tracker
        s['yaw_u'] = self.yaw_true
        s['slip_m'] = np.asarray(tr.slip_m, float).copy()          # cumulative loaded-foot slip per foot (material point)
        s['heading_err'] = float(self.env.heading_error())
        return s
