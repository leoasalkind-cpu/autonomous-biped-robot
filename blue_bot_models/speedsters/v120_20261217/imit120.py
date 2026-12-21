"""V120 RUN IMITATION environment (SIMULATION ONLY), 12-17. The student copies expert B (results/expert_v120_B_robot.json, built from
the Muybridge photo by expert_v120.py) on the realistic BlueBot simulator: BlueBotRobustEnv (servo dead time 30-70 ms, round-robin
position reads ~16 Hz, soft servos, ankle >= -19.8 deg, physics randomization) + the measured Pi servo bus (dual_env cfg 'A').

Action, as on the Pi walkers: servo target = REFERENCE(phase) + 0.25 rad x lowpass(action) (residual_scale 0.25, filter 0.6), but the
reference is the EXPERT's joint cycle (period 0.5 s) instead of the walking reference. The gait clock runs at the expert's period. The
actor sees what the robot can sense (IMU, servo readings, past actions, clock, the expert's joint offsets); the critic also sees
privileged state. Mirror-symmetric policy (no favoured leg).

Episodes start at a RANDOM point of the running cycle in the expert's pose and speed (reference state initialisation), 10 s long,
ended early by a fall / breakage (base env: tilt > 53 deg, body contact, impact > 3 body weights, overspeed under load) and by the Pi's
own stops: tilt > 30 deg, gyro > 3 rad/s (training curriculum: the gyro stop starts at 6 rad/s and the trainer tightens it to 3).
Targets are sent REF_LEAD_S = 80 ms ahead of the expert's phase (servo dead time + soft servos: halves the tracking error). The Pi's per-tick target step limit (0.12 rad) is a soft cost here (+ a hard stop at 0.24).

Reward per tick (all terms 0..1, weights sum to 1; DeepMimic-style imitation + the speed the user wants):
  0.40 pose     exp(-2 sum (q - q_exp)^2)          joint angles, rad
  0.05 velocity exp(-0.1 sum (qd - qd_exp)^2)       joint speeds, rad/s
  0.15 contact  share of feet whose ground contact matches the expert (both feet off the ground in the expert's flight = the jumps)
  0.05 lean     exp(-20 (pitch - lean_exp)^2)
  0.05 heading  exp(-(heading error / 0.15 rad)^2)
  0.30 speed    exp(-(max(0, v_tgt - v) / 0.08)^2), v = forward speed (EMA over 0.25 s); v_tgt starts at the expert's speed and
                the trainer raises it while the student keeps up (it may lengthen its stride with the residual)
minus K_J min(1, ((step deg - 4.5) / 2.38)^2) + K_JX (step deg - 6.88)+  (the Pi's 6.88 deg = 0.12 rad step limit, soft)."""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SPEED = HERE.parent
sys.path.insert(0, str(SPEED))
os.environ.setdefault('SPEED_RUNS', str(SPEED / 'v111_20261216' / 'runs'))

EXPERT = Path(os.environ['V120_EXPERT']) if os.environ.get('V120_EXPERT') else HERE / 'results' / 'expert_v120_B_robot.json'   # 12-17 V122: teacher A7
KNEE_HI_DEG = float(os.environ['V120_KNEE_HI_DEG']) if os.environ.get('V120_KNEE_HI_DEG') else None   # 12-17 V122: 85 (user: the real knee goes well past 67.7)
J_SOFT_DEG = float(os.environ.get('V120_J_SOFT_DEG', '4.5'))       # soft Pi-step cost starts here (V122: 6.0; A7 itself peaks at 6.7 deg/tick)
EP_S = 10.0
CMD = 0.05                                  # command input (the Pi's top command); the clock and reference come from the expert
W = dict(pose=0.40, vel=0.05, contact=0.15, lean=0.05, heading=0.05, speed=0.30)
K_J, K_JX = 0.3, 0.05
PI_TILT_DEG, PI_GYRO = 30.0, 3.0
GYRO_START = 6.0
HARD_STEP = 0.24
REF_LEAD_S = float(os.environ.get('V120_LEAD_S', '0.08'))   # targets sent this much ahead (servo dead time + soft servos)
RSI_VEL = os.environ.get('V120_RSI_VEL', '1') == '1'


def load_expert(path=EXPERT):
    R = json.loads(Path(path).read_text())
    out = {k: np.asarray(R[k], float) for k in ('q', 'qd', 'root_vx', 'root_vz', 'root_z', 'stance', 'sole_z')}
    out.update({k: R[k] for k in ('period_s', 'duty', 'speed_mps', 'pitch_rad', 'bins', 'flight_s_per_step', 'step_m')})
    return out


def at(A, phase):
    nb = A.shape[0]
    x = (phase % 1.0) * nb - 0.5
    i0 = int(math.floor(x))
    f = x - i0
    return (1.0 - f) * A[i0 % nb] + f * A[(i0 + 1) % nb]


def nearest(A, phase):
    nb = A.shape[0]
    return A[int((phase % 1.0) * nb) % nb]


class ExpertReference:
    """stands in for SteppingReference: targets() = the expert's joint angles at the phase"""
    def __init__(self, base, X):
        self.base, self.X = base, X
        self.last_clipped = np.zeros(8, bool)
        self.lo = getattr(base, 'lo', None)

    def targets(self, phase, speed=None, t=0.0, amplitude=1.0):
        return at(self.X['q'], phase + REF_LEAD_S / float(self.X['period_s'])).copy()

    def desired_clearance(self, phase, t=0.0):
        return np.maximum(at(self.X['sole_z'], phase) - self.X['sole_z'].min(), 0.0)

    def __getattr__(self, k):
        return getattr(self.base, k)


def env_class():
    import speed as V  # noqa: F401  (repo paths)
    import common132  # noqa: F401
    import common13  # noqa: F401
    import mujoco
    from blue_bot_rl.v2.env_robust import BlueBotRobustEnv
    from blue_bot_rl import robot as R

    class RunImitEnv(BlueBotRobustEnv):
        def __init__(self, config=None, expert=EXPERT, v_tgt=None, rsi=True):
            super().__init__(config)
            if KNEE_HI_DEG is not None:                  # simulation only: training limit AND the model's knee range (left MJCF range stops at 67.7)
                kh = math.radians(KNEE_HI_DEG)
                for j in (2, 6):
                    self.joint_hi[j] = max(self.joint_hi[j], kh)
                    jid = int(self.joint_ids[j])
                    self.model.jnt_range[jid, 1] = max(float(self.model.jnt_range[jid, 1]), kh + 0.05)
            self.X = load_expert(expert)
            self.reference = ExpertReference(self.reference, self.X)
            self.reference.lo = self.joint_lo.copy()
            self.T = float(self.X['period_s'])
            self._max_steps = int(round(EP_S / self.dt))
            self.v_tgt = float(v_tgt if v_tgt is not None else self.X['speed_mps'])
            self.rsi = rsi
            self.pi_gyro = GYRO_START
            self.phi0 = 0.0
            self.stats = None

        def gait_period(self):
            return self.T

        def set_vtgt(self, v):
            self.v_tgt = float(v)
            return self.v_tgt

        def set_limits(self, gyro=None, v_tgt=None):
            """trainer curriculum: the gyro stop starts lenient and tightens to the Pi's 3 rad/s; the speed target rises"""
            if gyro is not None:
                self.pi_gyro = float(gyro)
            if v_tgt is not None:
                self.v_tgt = float(v_tgt)
            return self.pi_gyro, self.v_tgt

        # ---------------------------------------------------------- reference state initialisation
        def _fwd(self):
            f = self.root_rot()[:, 0]
            f = np.array([f[0], f[1], 0.0])
            return f / max(np.linalg.norm(f), 1e-9)

        def ground(self):
            if self.rsi:
                d, rng, X = self.data, self.np_random, self.X
                phi = float(rng.uniform())
                self.phi0 = phi
                q = at(X['q'], phi) + rng.uniform(-0.02, 0.02, self.nu)
                d.qpos[self.qpos_idx] = np.clip(q, self.joint_lo, self.joint_hi)
                fwd = self._fwd()
                ax = np.cross([0.0, 0.0, 1.0], fwd)
                p = float(X['pitch_rad'])
                qp = np.concatenate([[math.cos(p / 2)], math.sin(p / 2) * ax])
                qn = np.empty(4)
                mujoco.mju_mulQuat(qn, qp, d.qpos[3:7].copy())
                d.qpos[3:7] = qn
                d.qvel[:] = 0.0
                if RSI_VEL:
                    d.qvel[0:3] = float(at(X['root_vx'], phi)) * fwd + np.array([0.0, 0.0, float(at(X['root_vz'], phi))])
                    d.qvel[self.dof_idx] = at(X['qd'], phi)
                mujoco.mj_forward(self.model, d)
            super().ground()
            if self.rsi and nearest(self.X['stance'], self.phi0).max() < 0.5:
                self.data.qpos[2] += 0.002                                   # flight start: a hair above the floor
                mujoco.mj_forward(self.model, self.data)

        def _start_episode(self, options):
            options = dict(options or {})
            options.setdefault('speed', CMD)
            out = super()._start_episode(options)
            if self.rsi:
                ep = self.episode
                q0 = self.reference.targets(self.phi0)
                self.command.phase = self.phi0
                ep.target = q0.copy()
                ep.target_buf.clear()
                ep.target_buf.extend([q0.copy()] * ep.target_buf.maxlen)
                self.applied = q0.copy()
                self.v2.q_ref = q0.copy()
                self.v2.res_f[:] = 0.0
            self.stats = {'n': 0, 'v_ema': float(at(self.X['root_vx'], self.phi0)), 'r': {k: 0.0 for k in W}, 'flight_exp': 0,
                          'flight_hit': 0, 'contact_ok': 0.0, 'v_sum': 0.0, 'v_n': 0, 'pose_sq': 0.0, 'step_over': 0, 'jcost': 0.0,
                          'x0': self.data.qpos[0:2].copy(), 'stop': None, 'both_off': 0}
            return self.observe(), out[1] if isinstance(out, tuple) else {}

        # ---------------------------------------------------------- reward
        def step(self, action):
            obs, _r, term, trunc, info = super().step(action)
            d, X, S = self.data, self.X, self.stats
            ph = self.phase()
            q = d.qpos[self.qpos_idx]
            qd = d.qvel[self.dof_idx]
            qe, qde = at(X['q'], ph), at(X['qd'], ph)
            e_pose = float(np.sum((q - qe) ** 2))
            e_vel = float(np.sum((qd - qde) ** 2))
            h = self.command.heading_target
            hv = np.array([math.cos(h), math.sin(h)])
            v = float(d.qvel[0:2] @ hv)
            S['v_ema'] += (v - S['v_ema']) * self.dt / 0.25
            loads = self.foot_forces()
            on = loads > 0.05 * self.weight
            exp_on = nearest(X['stance'], ph) > 0.5
            contact = float(np.mean(on == exp_on))
            g = self.gravity_robot()
            pitch = math.atan2(g[0], -g[2])
            her = float(self.heading_error())
            tb = self.episode.target_buf
            js = float(np.abs(np.asarray(tb[-1]) - np.asarray(tb[-2])).max()) if len(tb) >= 2 else 0.0
            jdeg = math.degrees(js)
            r_terms = {'pose': math.exp(-2.0 * e_pose), 'vel': math.exp(-0.1 * e_vel), 'contact': contact,
                       'lean': math.exp(-20.0 * (pitch - X['pitch_rad']) ** 2), 'heading': math.exp(-(her / 0.15) ** 2),
                       'speed': math.exp(-(max(0.0, self.v_tgt - S['v_ema']) / 0.08) ** 2)}
            r = sum(W[k] * r_terms[k] for k in W)
            cj = K_J * min(1.0, (max(0.0, jdeg - J_SOFT_DEG) / max(6.88 - J_SOFT_DEG, 0.1)) ** 2) + K_JX * max(0.0, jdeg - 6.88)
            r -= cj
            tilt = math.degrees(math.acos(max(-1.0, min(1.0, -g[2]))))
            gyro = float(np.linalg.norm(self.gyro_robot()))
            stop = None
            if not term:
                if tilt > PI_TILT_DEG:
                    stop = 'pi_tilt'
                elif gyro > self.pi_gyro:
                    stop = 'pi_gyro'
                elif js > HARD_STEP:
                    stop = 'step_hard'
            if term and S['stop'] is None:
                stop = 'broke' if info.get('broke') else 'fell'
            if stop:
                S['stop'] = stop
                term = True
            S['n'] += 1
            for k in W:
                S['r'][k] += r_terms[k]
            if not exp_on.any():
                S['flight_exp'] += 1
                S['flight_hit'] += int(not on.any())
            S['both_off'] += int(not on.any())
            S['contact_ok'] += contact
            S['pose_sq'] += e_pose
            S['step_over'] += int(js > 0.12)
            S['jcost'] += cj
            if self.episode.t >= 1.0:
                S['v_sum'] += v
                S['v_n'] += 1
            info = dict(info)
            if term or trunc:
                n = max(S['n'], 1)
                dx = d.qpos[0:2] - S['x0']
                info['imit'] = {'len_s': S['n'] * self.dt, 'completed': bool(trunc and not term), 'stop': S['stop'],
                                'v': S['v_sum'] / S['v_n'] if S['v_n'] else None, 'dist_m': float(dx @ hv),
                                'flight_match': S['flight_hit'] / S['flight_exp'] if S['flight_exp'] else None,
                                'both_off_share': S['both_off'] / n, 'contact': S['contact_ok'] / n,
                                'pose_rms_deg': math.degrees(math.sqrt(S['pose_sq'] / n / self.nu)), 'step_over_share': S['step_over'] / n,
                                'jcost': S['jcost'] / n, 'v_tgt': self.v_tgt, 'gyro_stop': self.pi_gyro, **{f'r_{k}': S['r'][k] / n for k in W}}
            return obs, float(r), bool(term), bool(trunc), info

    return RunImitEnv


def make_env(rank, seed, v_tgt=None, rsi=True):
    def _init():
        import speed as V
        import common132  # noqa: F401
        import common13  # noqa: F401
        import dual_env as DE
        from stable_baselines3.common.monitor import Monitor
        Env = env_class()
        e = Env(V.cfg_d('v113'), v_tgt=v_tgt, rsi=rsi)
        DE.install(e)
        DE.STATE['cfg'] = 'A'
        e.reset(seed=seed)
        return Monitor(e)
    return _init
