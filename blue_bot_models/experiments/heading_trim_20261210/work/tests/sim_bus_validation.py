#!/usr/bin/env python3
"""MuJoCo validation of the trained walk_v2_speed_control policy under the REAL single-bus timing (Mac only).
The checkpoint is only read.

Bus model (one half-duplex serial bus, sequential request/reply):
  cycle = READ phase (8 position reads, measured 32.1 ms on the Pi: servo i is sampled at (i+0.5)*R/8)
        + WRITE phase (8 move commands, w ms each; servo j receives its target at R + (j+0.5)*w)
  A servo starts tracking a written target `servo_latency_ms` later and holds it until its next write.
  The policy keeps running at 50 Hz (as trained) on the newest bus readings: positions held between reads,
  joint speeds from finite differences of successive reads (as on the robot). IMU fresh (own I2C bus).
Optional restricted ankle range (ID 1 right ankle overheated at its dorsiflexion limit; both ankles kept
symmetric for the mirror-symmetric policy).

    .venv/bin/python deploy/walk_v2_pi/tests/sim_bus_validation.py            # ~2 min
"""
import json
import math
import multiprocessing as mp
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

RUN = ROOT / 'runs_v2' / 'walk_v2_speed_control'
READ_MS = 32.1


def make_env(bus, ankle_min_deg, seconds):
    from blue_bot_rl.v2.config_v2 import V2Config
    from blue_bot_rl.v2.env_v2 import BlueBotV2Env

    class BusLimitedEnv(BlueBotV2Env):
        def _bus_reset(self):
            n = self.nu
            self.bus_q = self.data.qpos[self.qpos_idx].copy()
            self.bus_qd = np.zeros(n)
            self.bus_t = np.full(n, self.data.time)
            self.bus_applied = self.data.qpos[self.qpos_idx].copy()
            self.bus_pending = [None] * n
            self.cycle_t0 = self.data.time
            self.read_done = np.zeros(n, bool)
            self.write_done = np.zeros(n, bool)

        def _start_episode(self, options):
            if bus:
                self._bus_reset()             # robot already placed by reset(): first bus reading = its pose
            out = super()._start_episode(options)
            if bus:
                self.bus_applied = self.episode.target.copy()
            return out

        def servo_torque(self, target, slack, inv_speed):
            if not bus:
                return super().servo_torque(target, slack, inv_speed)
            R, w, C = bus['read_ms'] / 1000, bus['write_ms'] / 1000, (bus['read_ms'] + 8 * bus['write_ms']) / 1000
            lat = bus['servo_latency_ms'] / 1000
            t = self.data.time
            if t - self.cycle_t0 >= C:
                self.cycle_t0 += C
                self.read_done[:] = False
                self.write_done[:] = False
            u = t - self.cycle_t0
            q = self.data.qpos[self.qpos_idx]
            for i in range(self.nu):
                if not self.read_done[i] and u >= (i + 0.5) * R / 8:
                    dt = t - self.bus_t[i]
                    self.bus_qd[i] = (q[i] - self.bus_q[i]) / dt if dt > 1e-4 else self.bus_qd[i]
                    self.bus_q[i], self.bus_t[i] = q[i], t
                    self.read_done[i] = True
                if not self.write_done[i] and u >= R + (i + 0.5) * w:
                    self.bus_pending[i] = (t + lat, self.episode.target_buf[-1][i])   # newest controller target
                    self.write_done[i] = True
                if self.bus_pending[i] is not None and t >= self.bus_pending[i][0]:
                    self.bus_applied[i] = self.bus_pending[i][1]
                    self.bus_pending[i] = None
            return super().servo_torque(self.bus_applied, slack, inv_speed)

        def read_sensors(self):
            base = super().read_sensors()
            if not bus:
                return base
            res = math.radians(0.24)                      # HTD-35H position resolution (training used exact angles)
            base[6:14] = np.round(self.bus_q / res) * res - self.home_joint
            base[14:22] = 0.1 * self.bus_qd
            return base

    cfg = V2Config.load(RUN)
    cfg.base.episode_seconds = seconds
    cfg.residual.reliance_curriculum = False
    if bus:   # the bus model replaces the generic 10 ms latency + 1-step delay of the training servo model
        cfg.base.robot.nominal_latency_s = 0.0
        cfg.base.robot.nominal_action_delay_steps = 0
    env = BusLimitedEnv(cfg.to_dict())
    env.ref_amp = json.loads((RUN / 'curriculum.json').read_text())['ref_amp']
    if ankle_min_deg is not None:
        for i in (3, 7):
            env.joint_lo[i] = max(env.joint_lo[i], math.radians(ankle_min_deg))
        env.reference.lo = env.joint_lo.copy()
    return env, cfg


_CACHE = {}


def episode(task):
    name, bus, ankle, speed, seed, seconds = task
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    key = (name, speed)
    if 'model' not in _CACHE:
        _CACHE['model'] = PPO.load(str(RUN / 'final_model.zip'), device='cpu')
    env, cfg = make_env(bus, ankle, seconds)
    if 'vn' not in _CACHE:
        from blue_bot_rl.v2.env_v2 import BlueBotV2Env
        vn = VecNormalize.load(str(RUN / 'vecnormalize.pkl'), DummyVecEnv([lambda: BlueBotV2Env(cfg.to_dict())]))
        vn.training = False
        _CACHE['vn'] = vn
    model, vn = _CACHE['model'], _CACHE['vn']
    obs, _ = env.reset(seed=seed, options={'speed': speed})
    ankle_min = np.inf
    while True:
        a, _ = model.predict(vn.normalize_obs(obs[None]), deterministic=True)
        obs, _, term, trunc, info = env.step(a[0])
        ankle_min = min(ankle_min, float(np.degrees(env.data.qpos[env.qpos_idx][[3, 7]].min())))
        if term or trunc:
            m = info['episode_metrics']
            m['ankle_min_deg'] = ankle_min
            return key, m


CONFIGS_FIRST = [
    ('A trained timing (50 Hz, ideal)', None, None),
    ('B trained timing + ankle >= -16.8 deg', None, -16.8),
    ('C bus, 1 ms writes (cycle 40 ms, 25 Hz) + ankle', {'read_ms': READ_MS, 'write_ms': 1.0, 'servo_latency_ms': 10}, -16.8),
    ('D bus, 2 ms writes (cycle 48 ms, 21 Hz) + ankle', {'read_ms': READ_MS, 'write_ms': 2.0, 'servo_latency_ms': 10}, -16.8),
    ('E bus, 3 ms writes (cycle 56 ms, 18 Hz) + ankle', {'read_ms': READ_MS, 'write_ms': 3.0, 'servo_latency_ms': 10}, -16.8),
]


CONFIGS = CONFIGS_FIRST + [
    ('F bus, 1 ms writes (cycle 40 ms), full ankle range', {'read_ms': READ_MS, 'write_ms': 1.0, 'servo_latency_ms': 10}, None),
    ('G bus, 2 ms writes (cycle 48 ms), full ankle range', {'read_ms': READ_MS, 'write_ms': 2.0, 'servo_latency_ms': 10}, None),
    ('H trained timing + ankle >= -19.8 deg (3 deg margin)', None, -19.8),
    ('I bus, 1 ms writes + ankle >= -19.8 deg', {'read_ms': READ_MS, 'write_ms': 1.0, 'servo_latency_ms': 10}, -19.8),
    ('J ideal 50 Hz bus (20 ms cycle) + 10 ms servo latency', {'read_ms': 12.0, 'write_ms': 1.0, 'servo_latency_ms': 10}, None),
]


def main():
    seeds, seconds, speeds = range(900000, 900008), 20.0, (0.0, 0.025)
    tasks = [(n, b, a, sp, s, seconds) for n, b, a in CONFIGS for sp in speeds for s in seeds]
    with mp.get_context('spawn').Pool(10) as pool:
        res = pool.map(episode, tasks, chunksize=2)
    table = {}
    for (name, speed), m in res:
        table.setdefault((name, speed), []).append(m)
    out = []
    print(f'{len(seeds)} episodes x {seconds:.0f} s per row, deterministic policy, nominal physics')
    print(f'{"config":52s} {"cmd":>5s} {"surv":>5s} {"m/s":>6s} {"alt/s":>5s} {"clr mm":>6s} {"tilt":>5s} {"imp":>4s} {"ankle min":>9s}')
    for n, _, _ in CONFIGS:
        for sp in speeds:
            ms = table[(n, sp)]
            c = lambda k: float(np.mean([m[k] for m in ms]))
            row = {'config': n, 'cmd': sp, 'survival': c('survived'), 'speed': c('forward_speed_mps'), 'alt_per_s': c('alt_steps_per_s'),
                   'clear_mm': c('mean_step_clearance_mm'), 'max_tilt': float(max(m['max_tilt_deg'] for m in ms)),
                   'impact_bw': float(max(m['max_impact_bw'] for m in ms)), 'ankle_min_deg': float(min(m['ankle_min_deg'] for m in ms)),
                   'falls': int(sum(m['fell'] for m in ms)), 'stops': int(sum(m['broke'] for m in ms))}
            out.append(row)
            print(f'{n:52s} {sp:5.3f} {row["survival"]:5.2f} {row["speed"]:6.3f} {row["alt_per_s"]:5.2f} {row["clear_mm"]:6.1f} '
                  f'{row["max_tilt"]:5.1f} {row["impact_bw"]:4.1f} {row["ankle_min_deg"]:9.1f}')
    p = HERE / 'logs' / 'sim_bus_validation.json'
    p.parent.mkdir(exist_ok=True)
    p.write_text(json.dumps(out, indent=2) + '\n')
    print(f'saved {p}')


if __name__ == '__main__':
    main()
