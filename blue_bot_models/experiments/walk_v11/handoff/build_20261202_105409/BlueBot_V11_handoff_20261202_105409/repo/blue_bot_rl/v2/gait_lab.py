"""Gait lab: slower / longer-stride variations of the Goal V2 stepping reference, evaluated with the UNCHANGED Goal V2
policy. SIMULATION ONLY - never trains, never writes into a run directory, never talks to the robot.

A variation only edits the reference / gait clock of a fresh evaluation config (config_v2.json files are never
touched):
  freq    stepping-frequency scale: period = period_V2 / freq   (0.8 = 20 % slower; the gait clock in the policy
          observation and the reference phase both follow it)
  stride  fore-aft stride scale on top of the reference's own speed law (speed_gain *= stride). The reference stride
          per step is  ref_amp * speed_gain * v * (1 - swing_frac) * period, so at a FIXED speed a slower cadence
          already lengthens each step by 1/freq; `stride` lengthens it further (the stance foot then moves at
          stride x v, i.e. the reference asks for a faster walk than commanded)
  swing   swing_frac (share of the cycle each foot is scheduled airborne; double support = 1 - 2 swing_frac)
Stance width (hip-roll sway / abduction) is never changed. Joint targets are still clipped to the training limits
and the -19.8 deg ankle floor; all evaluation stop rules (tilt 15 deg, rotation 3 rad/s, heading 20 deg) are kept.

Evaluation environment: the same Goal V3 evaluation env used by scripts/v31_select.py (Goal V2 physics, V3 hardware
model) with the gait gate OFF (Goal V2 stepped in place at 0 m/s, as trained). Physics cases: nominal (no
randomization), randomized (physics level 1), backfall (the fitted real backward-fall case). Modes: 'speed' (constant
command after a 0.01 m/s^2 ramp) and 'goal' (the complete 1 m goal-reaching task, Goal V2's 0.05 m/s profile).
"""
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
V2_BEST = ROOT / 'runs_v2' / 'walk_v2_goal2_5m' / 'best_goal_policy'
REF_AMP = 0.7325                       # Goal V2's curriculum reliance on the reference (curriculum.json)
ANKLE_FLOOR_DEG = -19.8
SKIP_S = 2.0                           # gait statistics ignore the ramp-in / settling
VARIANTS = {
    'baseline': {},
    'slow20': {'freq': 0.8},
    'slow30': {'freq': 0.7},
    'stride15': {'stride': 1.15},
    'stride25': {'stride': 1.25},
    'slow20_stride15': {'freq': 0.8, 'stride': 1.15},
    'swing44': {'swing': 0.44},
    'slow20_stride15_swing44': {'freq': 0.8, 'stride': 1.15, 'swing': 0.44},
    # boundary probes (added after the first sweep: 20 % slower was not tolerated)
    'slow10': {'freq': 0.9},
    'slow10_stride15': {'freq': 0.9, 'stride': 1.15},
    'stride15_swing44': {'stride': 1.15, 'swing': 0.44},
}
CASES = ('nominal', 'randomized', 'backfall')


def base_config(policy_dir=V2_BEST):
    from blue_bot_rl.v2.config_v2 import V2Config
    from blue_bot_rl.v2.env_goal3 import make_goal3
    cfg = V2Config.load(policy_dir)
    make_goal3(cfg)
    return cfg


def apply_gait(cfg2, freq=1.0, stride=1.0, swing=None, ref=None):
    """ref: optional other ReferenceParams overrides (e.g. crouch_m, foot_fwd_m) for evaluated proposals."""
    r, c = cfg2.reference, cfg2.base.command
    for k, v in (ref or {}).items():
        setattr(r, k, float(v))
    r.period = r.period / float(freq)
    r.speed_gain = r.speed_gain * float(stride)
    if swing is not None:
        r.swing_frac = float(swing)
    c.gait_period = c.gait_period_fast = r.period
    c.swing_ratio = r.swing_frac
    return cfg2


def variant_config(name_or_spec, policy_dir=V2_BEST):
    spec = VARIANTS[name_or_spec] if isinstance(name_or_spec, str) else name_or_spec
    return apply_gait(base_config(policy_dir), **spec).to_dict()


def set_gait_live(env, period=None, speed_gain=None, swing_frac=None):
    """Change the running env's gait (viewer keys). The reference holds the env's own ReferenceParams object."""
    p, c = env.reference.p, env.cfg.command
    if period is not None:
        p.period = c.gait_period = c.gait_period_fast = float(period)
    if speed_gain is not None:
        p.speed_gain = float(speed_gain)
    if swing_frac is not None:
        p.swing_frac = c.swing_ratio = float(swing_frac)


# ---------------------------------------------------------------------- reference kinematics (no physics)
def reference_profile(cfg_d, speed=0.05, ref_amp=REF_AMP, n=400):
    """Joint trajectories of the scripted reference over one cycle at `speed` (amplitude ref_amp)."""
    from blue_bot_rl.v2.env_goal3 import BlueBotGoal3Env
    from blue_bot_rl.v2.reference import leg_fk
    env = BlueBotGoal3Env(cfg_d)
    ref, p = env.reference, env.reference.p
    targets = env._ref_targets                           # the reference itself (without the Goal V3 gait gate)
    ph = np.linspace(0, 1, n, endpoint=False)
    Q, clipped = [], []
    for x in ph:
        Q.append(targets(x, speed=speed, t=1e9, amplitude=ref_amp))
        clipped.append(ref.last_clipped.any())
        clipped[-1] = ref.last_clipped.copy()
    Q, clipped = np.array(Q), np.array(clipped)
    dq = np.gradient(np.unwrap(Q, axis=0), axis=0) * n / p.period                  # rad/s
    fwd = np.array([[leg_fk(q[1], q[2])[0], leg_fk(q[5], q[6])[0]] for q in Q])  # ankle fore-aft vs hip, per leg
    deg = np.degrees(Q)
    rng = lambda i: float(deg[:, i].max() - deg[:, i].min())
    return {'period_s': p.period, 'cycle_hz': 1 / p.period, 'scheduled_steps_per_s': 2 / p.period, 'step_s': p.period / 2,
            'swing_s': p.swing_frac * p.period, 'stance_s': (1 - p.swing_frac) * p.period, 'duty_factor': 1 - p.swing_frac,
            'double_support_share': max(1 - 2 * p.swing_frac, 0.0), 'control_ticks_per_step': p.period / 2 / env.dt,
            'ref_stance_sweep_mm': 1000 * ref_amp * p.speed_gain * speed * (1 - p.swing_frac) * p.period,
            'ref_cycle_travel_mm': 1000 * ref_amp * p.speed_gain * speed * p.period,
            'ankle_fore_aft_excursion_mm': 1000 * float(fwd[:, 0].max() - fwd[:, 0].min()),
            'foot_separation_max_mm': 1000 * float(np.abs(fwd[:, 0] - fwd[:, 1]).max()),
            'lift_mm': 1000 * ref_amp * p.lift_m,
            'range_deg': {'hip_pitch': rng(1), 'knee': rng(2), 'ankle': rng(3), 'hip_roll': rng(0)},
            'ankle_min_deg': float(deg[:, [3, 7]].min()), 'ankle_floor_margin_deg': float(deg[:, [3, 7]].min() - ANKLE_FLOOR_DEG),
            'peak_joint_speed_rad_s': float(np.abs(dq).max()), 'servo_no_load_speed_rad_s': float(env.cfg.robot.no_load_speed),
            'ankle_at_floor_share': float(clipped[:, [3, 7]].mean()), 'clipped_share_any': float(clipped.any(axis=1).mean())}


# ---------------------------------------------------------------------- one evaluated episode
class Recorder:
    """Per-step gait / body measurements on top of the env's own GaitTracker."""

    def __init__(self, env):
        self.env = env
        self.state = np.zeros(2, int)        # 0 stance, 1 air (load hysteresis, same thresholds as GaitTracker)
        self.t_change = np.zeros(2)
        self.swing, self.stance = [], []
        self.td_x = [None, None]
        self.strides, self.step_len = [], []
        self.n = self.n_double = self.n_air_any = 0
        self.sep = []
        self.pitch, self.roll = [], []
        self.res, self.ref_dev, self.q = [], [], []

    def _x(self, pos):
        e = self.env
        return float(e.ahead @ (pos[:2] - e.start_xy))

    def step(self):
        e = self.env
        t = e.episode.t
        tr = e.tracker
        sole = e.data.xpos[e.foot_bodies]                # foot BODY origins (soles() returns the lowest corner, which
        g = e.gravity_robot()                            # jumps between toe and heel on a flat foot)
        self.pitch.append(math.degrees(math.atan2(g[0], -g[2])))
        self.roll.append(math.degrees(math.atan2(g[1], -g[2])))
        self.q.append(e.data.qpos[e.qpos_idx].copy())
        self.res.append(e.cfg2.residual.residual_scale * e.v2.res_f.copy())
        self.ref_dev.append(e.v2.q_ref - e.home_joint)
        for leg in (0, 1):
            if tr.new_step[leg]:                         # a REAL step landed (lift-off + airtime + clearance)
                x = self._x(sole[leg])
                if t > SKIP_S:
                    if self.td_x[leg] is not None:
                        self.strides.append(x - self.td_x[leg])
                    self.step_len.append(x - self._x(sole[1 - leg]))
                self.td_x[leg] = x
            air = tr.loads[leg] < tr.unload
            ground = tr.loads[leg] > tr.load
            if self.state[leg] == 0 and air:
                if t > SKIP_S:
                    self.stance.append(t - self.t_change[leg])
                self.state[leg], self.t_change[leg] = 1, t
            elif self.state[leg] == 1 and ground:
                if t > SKIP_S and t - self.t_change[leg] >= tr.min_air:
                    self.swing.append(t - self.t_change[leg])
                self.state[leg], self.t_change[leg] = 0, t
        if t > SKIP_S:
            self.n += 1
            loaded = tr.loads > tr.load
            self.n_double += int(loaded.all())
            self.n_air_any += int(not loaded.all())
            self.sep.append(1000 * abs(self._x(sole[0]) - self._x(sole[1])))

    def summary(self):
        q, res, dev = np.array(self.q), np.array(self.res), np.array(self.ref_dev)
        k = int(SKIP_S / self.env.dt)
        q, res, dev = (a[k:] if len(a) > k else a[:0] for a in (q, res, dev))
        med = lambda xs: float(np.median(xs)) if len(xs) else float('nan')
        rngd = lambda i: float(np.degrees(q[:, i].max() - q[:, i].min())) if len(q) else float('nan')
        return {'stride_mm': 1000 * med(self.strides), 'n_strides': len(self.strides), 'step_len_mm': 1000 * med(self.step_len),
                'swing_s': med(self.swing), 'stance_s': med(self.stance),
                'duty_factor': med(self.stance) / (med(self.stance) + med(self.swing)) if self.swing and self.stance else float('nan'),
                'double_support_share': self.n_double / self.n if self.n else float('nan'),
                'foot_sep_mean_mm': float(np.mean(self.sep)) if self.sep else float('nan'),
                'foot_sep_p95_mm': float(np.percentile(self.sep, 95)) if self.sep else float('nan'),
                'pitch_mean_deg': float(np.mean(self.pitch)), 'pitch_absmax_deg': float(np.max(np.abs(self.pitch))),
                'roll_absmax_deg': float(np.max(np.abs(self.roll))),
                'q_range_deg': {'hip_pitch': rngd(1), 'knee': rngd(2), 'ankle': rngd(3)},
                'residual_rms_deg': float(np.degrees(np.sqrt(np.mean(res ** 2)))) if len(res) else float('nan'),
                'reference_dev_rms_deg': float(np.degrees(np.sqrt(np.mean(dev ** 2)))) if len(dev) else float('nan'),
                'ankle_min_deg': float(np.degrees(q[:, [3, 7]].min())) if len(q) else float('nan')}


def make_env(cfg_d, case, mode, target=1.0, speed=0.05, seed=0, policy_gate=False):
    from blue_bot_rl.v2.env_goal3 import BlueBotGoal3Env
    env = BlueBotGoal3Env(cfg_d)
    return env, reset_episode(env, case, mode, target, speed, seed, policy_gate)


def reset_episode(env, case, mode, target=1.0, speed=0.05, seed=0, policy_gate=False):
    """Start an evaluation episode on an existing env (the viewer keeps one env / one MuJoCo model)."""
    from blue_bot_rl.v2.command_seq import CommandSequence
    from blue_bot_rl.v2.env_goal3 import _SeqCtrl
    env.ref_amp = REF_AMP
    env.eval_case, env.eval_gate, env.eval_distance = case, policy_gate, target
    env.eval_mode = 'goal'
    env.cfg.randomization.enabled = case == 'randomized'
    obs, _ = env.reset(seed=seed, options={'target_m': target, 'mode': 'goal'})
    if mode == 'speed':                                # constant forward command (0.01 m/s^2 ramp), no goal
        seq = CommandSequence(env.np_random, env.cfg.episode_seconds, accel=(0.01, 0.01))
        seq.segments, seq.pattern = [(0.0, 0.5), (speed, 1e9)], 'constant'
        env.ctrl = _SeqCtrl(seq)
        env.mode = 'velocity'
        env.target = env.start_xy + 1e3 * env.ahead
    return obs


_CACHE = {}


def load_policy(policy_dir, cfg_d):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from blue_bot_rl.v2.env_goal3 import BlueBotGoal3Env
    key = str(policy_dir)
    if isinstance(policy_dir, (tuple, list)):          # (checkpoint .zip, its _vecnormalize.pkl)
        mz, vz = (str(x) for x in policy_dir)
    else:
        mz, vz = str(Path(policy_dir) / 'final_model.zip'), str(Path(policy_dir) / 'vecnormalize.pkl')
    if key not in _CACHE:
        _CACHE.clear()
        vn = VecNormalize.load(vz, DummyVecEnv([lambda: BlueBotGoal3Env(cfg_d)]))
        vn.training = False
        _CACHE[key] = (PPO.load(mz, device='cpu'), vn)
    return _CACHE[key]


def run_episode(task):
    """task = (variant name or spec dict, case, mode, seed, seconds, policy_dir or None (reference only), speed)."""
    variant, case, mode, seed, seconds, policy_dir, speed = task
    cfg_d = variant_config(variant)
    cfg_d['base']['episode_seconds'] = seconds
    env, obs = make_env(cfg_d, case, mode, seed=seed, speed=speed)
    env._max_steps = int(seconds / env.dt)
    act = (lambda o: np.zeros(env.nu)) if policy_dir is None else None
    if policy_dir is not None:
        model, vn = load_policy(policy_dir, cfg_d)
        act = lambda o: model.predict(vn.normalize_obs(o[None]), deterministic=True)[0][0]
    rec = Recorder(env)
    while True:
        obs, _, term, trunc, info = env.step(act(obs))
        rec.step()
        if term or trunc:
            m = info['episode_metrics']
            secs = max(m['seconds'], 1e-9)
            gait_s = max(secs - SKIP_S, 1e-9)
            stop = next((k for k in ('tilt', 'gyro', 'heading') if m.get(f'stop_{k}')), '')
            fwd = m['forward_disp_m']
            s = rec.summary()
            return {'variant': variant if isinstance(variant, str) else str(variant), 'case': case, 'mode': mode, 'seed': seed,
                    'policy': 'reference_only' if policy_dir is None else 'goal_v2', 'seconds': secs,
                    'unsafe': float(bool(stop) or m['fell'] > 0 or m['broke'] > 0), 'stop': stop or ('fell' if m['fell'] else 'broke' if m['broke'] else ''),
                    'reached': m['reached'], 'forward_m': fwd, 'speed_mm_s': 1000 * fwd / secs, 'lateral_m': m['lateral_disp_m'],
                    'lat_rate_mm_s': 1000 * m['lateral_disp_m'] / secs, 'yaw_drift_deg': m['yaw_drift_deg'], 'heading_dev_deg': m['max_heading_dev_deg'],
                    'alt_per_s': m['alternating_steps'] / secs, 'alt_share': m['alternating_share'], 'real_steps': m['real_steps'],
                    'clear_mm': m['mean_step_clearance_mm'], 'slip_mm_s': 1000 * m['stance_slip_m'] / secs,
                    'slip_per_forward': m['stance_slip_m'] / max(abs(fwd), 1e-3), 'lim_ticks': m['lim_viol_ticks'],
                    'scheduled_steps_per_s': 2 / env.reference.p.period, 'gait_s': gait_s, **s}


def aggregate(rows):
    keys = [k for k, v in rows[0].items() if isinstance(v, (int, float)) and k not in ('seed',)]
    fin = lambda xs: [x for x in xs if x is not None and math.isfinite(x)]
    out = {'n': len(rows), **{k: (float(np.mean(fin([r[k] for r in rows]))) if fin([r[k] for r in rows]) else float('nan')) for k in keys}}
    sp = fin([r['slip_per_forward'] for r in rows])
    out['slip_per_forward'] = float(np.median(sp)) if sp else float('nan')   # median: one short episode must not dominate
    for j in ('hip_pitch', 'knee', 'ankle'):
        out[f'q_range_{j}_deg'] = float(np.nanmean([r['q_range_deg'][j] for r in rows]))
    out['lim_episodes'] = float(np.mean([r['lim_ticks'] > 0 for r in rows]))
    out['stops'] = {s: sum(r['stop'] == s for r in rows) for s in {r['stop'] for r in rows}}
    out['ankle_min_deg'] = float(np.nanmin([r['ankle_min_deg'] for r in rows]))
    return out


def classify(a, ref_cycle_travel_mm):
    """Genuine forward stepping: alternating steps near the schedule, real clearance, strides that move the body
    (not just leg motion or sliding feet), safe and inside the joint limits."""
    why = []
    if a['alt_per_s'] < 0.7 * a['scheduled_steps_per_s']:
        why.append(f'alternating {a["alt_per_s"]:.2f}/s < 70 % of schedule {a["scheduled_steps_per_s"]:.2f}/s')
    if a['clear_mm'] < 5.0:
        why.append(f'clearance {a["clear_mm"]:.1f} mm < 5')
    if not a['stride_mm'] >= 0.5 * ref_cycle_travel_mm:
        why.append(f'true stride {a["stride_mm"]:.1f} mm < half the reference travel per cycle ({ref_cycle_travel_mm:.1f} mm)')
    if a['slip_per_forward'] > 0.5:
        why.append(f'stance slip {100 * a["slip_per_forward"]:.0f} % of forward travel (sliding)')
    if a['unsafe'] > 0.10:
        why.append(f'unsafe {100 * a["unsafe"]:.0f} %')
    if a['lim_episodes'] > 0:
        why.append(f'joint-limit violations in {100 * a["lim_episodes"]:.0f} % of episodes')
    return {'genuine_forward_stepping': not why, 'reasons': why}
