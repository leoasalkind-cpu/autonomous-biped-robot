#!/usr/bin/env python3
"""MuJoCo test of the SINGLE-BUS 50 Hz architecture for walk_v2_speed_control (Mac only; checkpoint only read).

One half-duplex bus (/dev/ttyUSB0, 115200 baud, 10 bits/byte), owned by ONE scheduler thread, every 20 ms tick:
  t=0              policy inference on the newest timestamped feedback (compute_ms)
  then             ONE batched write of 8 MOVE_TIME_WRITE frames (8 x 10 bytes = 6.94 ms on the wire; servo j
                   receives its target when its frame has been transmitted, + servo_latency_ms)
  then             position reads (measured 4.0 ms each) round-robin over the 8 servos, as many as fit before
                   the next tick (`reads_per_tick`); every `slow_every` ticks one slot is a temperature/voltage read
Feedback per joint is a (counts, timestamp) pair at 0.24 deg resolution. Estimators between reads:
  hold   q = last read, qd = difference of the joint's last two reads at THEIR timestamps (Juan's dashboard)
  extrap q = last read + qd * age (age capped at 80 ms)
50 Hz motor commands != 50 Hz feedback: per-joint feedback here is ~11-17 Hz.

    .venv/bin/python deploy/walk_v2_pi/tests/sim_single_bus_50hz.py        # ~2 min, 10 processes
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
FRAME_MS = 10 * 10 / 115200 * 1000          # one 10-byte move frame on the wire: 0.868 ms
ANKLE_MIN_DEG = -19.8
RES = math.radians(0.24)


def make_env(bus, seconds):
    from blue_bot_rl.v2.config_v2 import V2Config
    from blue_bot_rl.v2.env_v2 import BlueBotV2Env

    class SingleBusEnv(BlueBotV2Env):
        def _bus_reset(self):
            n = self.nu
            q = self.data.qpos[self.qpos_idx].copy()
            self.fb_q, self.fb_t = q.copy(), np.full(n, self.data.time)       # newest read per joint
            self.fb_qd = np.zeros(n)
            self.applied = q.copy()
            self.pending = [[] for _ in range(n)]                              # (apply_time, target) FIFO
            self.rr, self.tick_n = 0, 0
            self.tick_t0, self.tick_events = None, []
            self.acc = {'track': [], 'fb_err': [], 'age': [], 'age_max': 0.0}

        def _start_episode(self, options):
            if bus:
                self._bus_reset()
            out = super()._start_episode(options)
            if bus:
                self.applied = self.episode.target.copy()
            return out

        def _plan_tick(self, t0):
            """Bus schedule for the tick that starts at t0 (absolute sim time)."""
            ev = []
            c, lat = bus['compute_ms'] / 1000, bus['servo_latency_ms'] / 1000
            new = self.episode.target_buf[-1].copy()
            for j in range(self.nu):                     # batched write, frames in servo order
                self.pending[j].append((t0 + c + (j + 1) * FRAME_MS / 1000 + lat, new[j]))
            t = t0 + c + 8 * FRAME_MS / 1000
            r = bus['reads_per_tick']                    # fractional = mixed (2.5 -> 3, 2, 3, 2, ...)
            slots = int((self.tick_n + 1) * r + 1e-9) - int(self.tick_n * r + 1e-9)
            if bus['slow_every'] and self.tick_n % bus['slow_every'] == 0:
                slots -= 1                               # one slot spent on temperature / voltage
            for _ in range(slots):
                t += bus['read_ms'] / 1000
                ev.append((t - 0.001, self.rr))           # servo samples ~1 ms before the reply is complete
                self.rr = (self.rr + 1) % self.nu
            self.tick_n += 1
            return ev

        def servo_torque(self, target, slack, inv_speed):
            if not bus:
                return super().servo_torque(target, slack, inv_speed)
            t = self.data.time
            if self.tick_t0 is None or t >= self.tick_t0 + self.dt - 1e-9:
                self.tick_t0 = t if self.tick_t0 is None else self.tick_t0 + self.dt
                # a read still in progress at the tick boundary completes (it was dropped before 2026-11-20,
                # which made "2.75 reads/tick" behave like ~2: earlier results were pessimistic)
                self.tick_events = self.tick_events + self._plan_tick(self.tick_t0)
            q = self.data.qpos[self.qpos_idx]
            while self.tick_events and t >= self.tick_events[0][0]:
                _, j = self.tick_events.pop(0)
                qr = np.round(q[j] / RES) * RES
                dt = t - self.fb_t[j]
                self.fb_qd[j] = (qr - self.fb_q[j]) / dt if 1e-4 < dt < 0.15 else 0.0
                self.fb_q[j], self.fb_t[j] = qr, t
            for j in range(self.nu):
                while self.pending[j] and t >= self.pending[j][0][0]:
                    self.applied[j] = self.pending[j].pop(0)[1]
            return super().servo_torque(self.applied, slack, inv_speed)

        def read_sensors(self):
            base = super().read_sensors()
            if not bus or not hasattr(self, 'fb_q'):
                return base
            t = self.data.time
            age = t - self.fb_t
            q = self.fb_q.copy()
            if bus['estimator'] == 'extrap':
                q = q + self.fb_qd * np.minimum(age, 0.08)
            base[6:14] = q - self.home_joint
            base[14:22] = 0.1 * self.fb_qd
            true_q = self.data.qpos[self.qpos_idx]
            self.acc['fb_err'].append(float(np.degrees(np.abs(q - true_q)).mean()))
            self.acc['age'].append(float(age.mean()))
            self.acc['age_max'] = max(self.acc['age_max'], float(age.max()))
            return base

    cfg = V2Config.load(RUN)
    cfg.base.episode_seconds = seconds
    cfg.residual.reliance_curriculum = False
    if bus and 'trained_delay_steps' in bus:   # trained servo model, longer action delay (policy sensitivity only)
        cfg.base.robot.nominal_action_delay_steps = bus['trained_delay_steps']
        bus = None
    if bus:   # the bus schedule replaces the generic 10 ms latency + 1-step delay of the training servo model
        cfg.base.robot.nominal_latency_s = 0.0
        cfg.base.robot.nominal_action_delay_steps = 0
    env = SingleBusEnv(cfg.to_dict())
    env.ref_amp = json.loads((RUN / 'curriculum.json').read_text())['ref_amp']
    for i in (3, 7):
        env.joint_lo[i] = max(env.joint_lo[i], math.radians(ANKLE_MIN_DEG))
    env.reference.lo = env.joint_lo.copy()
    return env, cfg


_CACHE = {}


def episode(task):
    name, bus, speed, seed, seconds = task
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    if 'model' not in _CACHE:
        _CACHE['model'] = PPO.load(str(RUN / 'final_model.zip'), device='cpu')
    env, cfg = make_env(bus, seconds)
    if 'vn' not in _CACHE:
        from blue_bot_rl.v2.env_v2 import BlueBotV2Env
        vn = VecNormalize.load(str(RUN / 'vecnormalize.pkl'), DummyVecEnv([lambda: BlueBotV2Env(cfg.to_dict())]))
        vn.training = False
        _CACHE['vn'] = vn
    model, vn = _CACHE['model'], _CACHE['vn']
    obs, _ = env.reset(seed=seed, options={'speed': speed})
    track = []
    while True:
        a, _ = model.predict(vn.normalize_obs(obs[None]), deterministic=True)
        obs, _, term, trunc, info = env.step(a[0])
        track.append(float(np.degrees(np.abs(env.data.qpos[env.qpos_idx] - env.episode.target_buf[-1])).mean()))
        if term or trunc:
            m = dict(info['episode_metrics'])
            m['track_deg'] = float(np.mean(track))
            if hasattr(env, 'acc'):
                m['fb_err_deg'] = float(np.mean(env.acc['fb_err']))
                m['fb_age_ms'] = 1000 * float(np.mean(env.acc['age']))
                m['fb_age_max_ms'] = 1000 * env.acc['age_max']
            return (name, speed), m


def B(reads, est, lat):
    return {'compute_ms': 1.0, 'read_ms': 4.0, 'reads_per_tick': reads, 'slow_every': 5, 'estimator': est,
            'servo_latency_ms': lat}


CONFIGS = [
    ('A trained 50 Hz timing (baseline)', None),
    ('B 1-bus: 3 reads/tick, hold, servo 20 ms', B(3, 'hold', 20)),
    ('C 1-bus: 3 reads/tick, extrap, servo 20 ms', B(3, 'extrap', 20)),
    ('D 1-bus: 2 reads/tick, hold, servo 20 ms', B(2, 'hold', 20)),
    ('E 1-bus: 3 reads/tick, hold, servo 40 ms', B(3, 'hold', 40)),
    ('F 1-bus: 3 reads/tick, hold, servo 10 ms', B(3, 'hold', 10)),
    ('G 1-bus: 3 reads/tick, hold, servo 30 ms', B(3, 'hold', 30)),
    ('H trained timing + 1 extra 20 ms step (50 ms)', {'trained_delay_steps': 2}),
    ('I 1-bus: 2.5 reads/tick (3,2,..), hold, servo 20 ms', B(2.5, 'hold', 20)),
    ('J trained timing + 2 extra steps (70 ms)', {'trained_delay_steps': 3}),
    ('K 1-bus: 2.5 reads/tick, extrap, servo 20 ms', B(2.5, 'extrap', 20)),
]


def main():
    seeds, seconds, speeds = range(900000, 900008), 20.0, (0.0, 0.025)
    only = sys.argv[1:]
    cfgs = [c for c in CONFIGS if not only or c[0][0] in only]
    tasks = [(n, b, sp, s, seconds) for n, b in cfgs for sp in speeds for s in seeds]
    with mp.get_context('spawn').Pool(10) as pool:
        res = pool.map(episode, tasks, chunksize=2)
    table = {}
    for key, m in res:
        table.setdefault(key, []).append(m)
    out = []
    print(f'{len(seeds)} episodes x {seconds:.0f} s per row, deterministic policy, nominal physics, ankles >= {ANKLE_MIN_DEG} deg')
    print(f'{"config":44s} {"cmd":>5s} {"surv":>5s} {"m/s":>6s} {"alt/s":>5s} {"track":>5s} {"fbErr":>5s} {"age":>4s} {"ageMx":>5s} '
          f'{"imp":>4s} {"stop":>4s} {"fall":>4s}')
    for n, _ in cfgs:
        for sp in speeds:
            ms = table[(n, sp)]
            c = lambda k: float(np.mean([m.get(k, float('nan')) for m in ms]))
            row = {'config': n, 'cmd': sp, 'survival': c('survived'), 'speed': c('forward_speed_mps'),
                   'alt_per_s': c('alt_steps_per_s'), 'track_deg': c('track_deg'), 'fb_err_deg': c('fb_err_deg'),
                   'fb_age_ms': c('fb_age_ms'), 'fb_age_max_ms': float(max(m.get('fb_age_max_ms', 0) for m in ms)),
                   'impact_bw': float(max(m['max_impact_bw'] for m in ms)), 'max_tilt': float(max(m['max_tilt_deg'] for m in ms)),
                   'stops': int(sum(m['broke'] for m in ms)), 'falls': int(sum(m['fell'] for m in ms)), 'n': len(ms)}
            out.append(row)
            print(f'{n:44s} {sp:5.3f} {row["survival"]:5.2f} {row["speed"]:6.3f} {row["alt_per_s"]:5.2f} {row["track_deg"]:5.2f} '
                  f'{row["fb_err_deg"]:5.2f} {row["fb_age_ms"]:4.0f} {row["fb_age_max_ms"]:5.0f} {row["impact_bw"]:4.1f} '
                  f'{row["stops"]:4d} {row["falls"]:4d}')
    p = HERE / 'logs' / 'sim_single_bus_50hz.json'
    p.parent.mkdir(exist_ok=True)
    p.write_text(json.dumps(out, indent=2) + '\n')
    print(f'saved {p}')


if __name__ == '__main__':
    main()
