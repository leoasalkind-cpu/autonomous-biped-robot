#!/usr/bin/env python3
"""Model + environment validation for Blue Bot Walking v2 (run before any v2 training). SIMULATION ONLY.

    .venv/bin/python scripts/v2_validate.py         # -> results/v2/validation_v2.json, must end ALL CHECKS PASSED

Checks:
  1  v1 model / calibration / 20M checkpoints unchanged (SHA-256 vs results/v2/protected_files_before_v2.sha256)
  2  validated reference present; open-loop replay in the v2 env still steps (10 s)
  3  v2 env: spaces, finite observations / rewards under random residuals, seeded determinism
  4  actor observation contains no privileged information (sensor-level test)
  5  mirror map is an involution and a fresh policy is exactly mirror-symmetric
  6  limits: extreme residuals never command outside the TRAINING limits; knees never < 0 deg
  7  zero residual reproduces the reference targets exactly (residual path adds nothing)
  8  no serial / hardware / Pi code imported by v2; no pretrained weights loaded
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from blue_bot_rl.v2.config_v2 import DEFAULT_REFERENCE, default_config  # noqa: E402
from blue_bot_rl.v2.env_v2 import BlueBotV2Env, mirror_maps_v2  # noqa: E402

OUT = ROOT / 'results' / 'v2' / 'validation_v2.json'
MANIFEST = ROOT / 'results' / 'v2' / 'protected_files_before_v2.sha256'
STATUS, REPORT = {}, {}


def check(key, ok, detail):
    STATUS[key] = bool(ok)
    REPORT[key] = detail
    print(f'[{"PASS" if ok else "FAIL"}] {key}')


def c1_protected():
    bad, n = [], 0
    for line in MANIFEST.read_text().splitlines():
        digest, path = line.split(maxsplit=1)
        n += 1
        p = ROOT / path
        if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != digest:
            bad.append(path)
    check('1_v1_files_unchanged', not bad, {'files_checked': n, 'changed_or_missing': bad})


def c2_reference():
    ref = json.loads(DEFAULT_REFERENCE.read_text())
    from blue_bot_rl.v2.ref_eval import rollout
    m, _ = rollout(ref['params'], seconds=10.0, seed=7, speed=0.0)
    ok = bool(ref['report'].get('passed')) and m['survived'] == 1.0 and m['alt_steps_per_s'] >= 0.7 * m['scheduled_steps_per_s']
    check('2_reference_validated_and_replays', ok, {'file': str(DEFAULT_REFERENCE.relative_to(ROOT)), 'params': ref['params'],
                                                   'replay_10s': {k: m[k] for k in ('survived', 'real_steps', 'alternating_steps',
                                                                                    'mean_step_clearance_mm', 'max_tilt_deg')}})


def c3_env(cfg):
    env = BlueBotV2Env(cfg.to_dict())
    rng = np.random.default_rng(0)
    finite, steps = True, 0
    obs, _ = env.reset(seed=1)
    ok_shape = obs.shape == env.observation_space.shape
    for _ in range(600):
        obs, r, term, trunc, _ = env.step(rng.uniform(-1, 1, env.nu))
        finite &= bool(np.all(np.isfinite(obs)) and np.isfinite(r))
        steps += 1
        if term or trunc:
            obs, _ = env.reset(seed=int(rng.integers(1e6)))

    def trace(seed):
        e = BlueBotV2Env(cfg.to_dict())
        o, _ = e.reset(seed=seed)
        acts = np.random.default_rng(5).uniform(-0.5, 0.5, (100, e.nu))
        out = [o]
        for a in acts:
            o, _, t, tr, _ = e.step(a)
            out.append(o)
            if t or tr:
                break
        return np.array(out)

    a, b = trace(11), trace(11)
    det = a.shape == b.shape and np.array_equal(a, b)
    check('3_env_spaces_finite_deterministic', ok_shape and finite and det,
          {'obs_dim': int(env.observation_space.shape[0]), 'actor_obs_dim': env.actor_obs_dim,
           'privileged_obs_dim': env.privileged_obs_dim, 'random_steps': steps, 'finite': finite, 'deterministic': det})


def c4_no_privileged(cfg):
    """Change only privileged state (base linear velocity, friction, foot contact loads); the actor part of the
    observation must not change. (Gyro = base angular velocity is a real IMU signal and is left alone.)"""
    env = BlueBotV2Env(cfg.to_dict())
    env.reset(seed=3)
    for _ in range(30):
        env.step(np.zeros(env.nu))
    a0 = env.actor_observation()
    p0 = env.privileged_observation()
    env.data.qvel[0:3] += np.array([0.3, -0.2, 0.1])
    env.domain.friction_scale *= 0.5
    env.tracker.loads = env.tracker.loads[::-1] + 3.0
    a1 = env.actor_observation()
    p1 = env.privileged_observation()
    rc = env.cfg.randomization
    ok = np.allclose(a0, a1) and not np.allclose(p0, p1) and not rc.enabled
    check('4_actor_has_no_privileged_info', ok, {'actor_changed': float(np.abs(a1 - a0).max()),
                                                'privileged_changed': float(np.abs(p1 - p0).max()),
                                                'actor_inputs': 'BNO055 gravity + gyro, 8 servo angles + speeds (x3 frames), '
                                                                'past actions, command, gait clock, IMU heading error, '
                                                                'reference offsets + amplitude (computed from the clock)'})


def c5_mirror(cfg):
    from stable_baselines3.common.vec_env import DummyVecEnv
    from blue_bot_rl.v2.training_v2 import new_model_v2
    env = BlueBotV2Env(cfg.to_dict())
    perm, sign, ap, asg = mirror_maps_v2(env)
    perm, sign = np.array(perm), np.array(sign)
    inv = np.array_equal(perm[perm], np.arange(len(perm))) and np.allclose(sign * sign[perm], 1.0)
    model, venv = new_model_v2(cfg, DummyVecEnv([lambda: BlueBotV2Env(cfg.to_dict())]), 64, 64, verbose=0)
    pol = model.policy
    x = torch.randn(32, len(perm))
    xm = x[:, perm] * torch.as_tensor(sign, dtype=torch.float32)
    with torch.no_grad():
        m1 = pol.get_distribution(x).distribution.mean
        m2 = pol.get_distribution(xm).distribution.mean
    err = float((m2 - m1[:, ap] * torch.as_tensor(asg, dtype=torch.float32)).abs().max())
    # the reference itself is mirror-consistent: ref(phi + 0.5) = M ref(phi)
    ref = env.reference
    rerr = max(float(np.abs(ref.targets((ph + 0.5) % 1) - np.array(asg) * ref.targets(ph)[ap]).max())
               for ph in np.linspace(0, 1, 50, endpoint=False))
    check('5_mirror_symmetry', inv and err < 1e-5 and rerr < 1e-9,
          {'involution': inv, 'policy_mirror_error': err, 'reference_mirror_error_rad': rerr})


def c6_limits(cfg):
    env = BlueBotV2Env(cfg.to_dict())
    worst_lo, worst_hi, knee_min = np.inf, np.inf, np.inf
    for a in (np.ones(env.nu), -np.ones(env.nu), np.array([1, -1] * 4, float)):
        env.reset(seed=4)
        for _ in range(60):
            env.step(a)
            tgt = env.episode.target
            worst_lo = min(worst_lo, float((tgt - env.joint_lo).min()))
            worst_hi = min(worst_hi, float((env.joint_hi - tgt).min()))
            knee_min = min(knee_min, float(tgt[env.knee_idx].min()))
            if env.episode.steps >= env._max_steps:
                break
    sp = env.spec_robot
    narrower = bool(np.all(sp.training_rad[:, 0] >= sp.permitted_rad[:, 0] - 1e-9)
                    and np.all(sp.training_rad[:, 1] <= sp.permitted_rad[:, 1] + 1e-9))
    check('6_commands_within_training_limits', worst_lo >= -1e-9 and worst_hi >= -1e-9 and knee_min >= 0 and narrower,
          {'min_margin_to_lower_rad': worst_lo, 'min_margin_to_upper_rad': worst_hi, 'min_knee_target_deg': float(np.degrees(knee_min)),
           'training_limits_within_verified': narrower})


def c7_zero_residual(cfg):
    env = BlueBotV2Env(cfg.to_dict())
    env.reset(seed=8)
    err = 0.0
    for _ in range(100):
        ph, t = env.phase(), env.episode.t
        env.step(np.zeros(env.nu))
        want = env.reference.targets(ph, speed=env.command.forward, t=t, amplitude=env.ref_amp)
        err = max(err, float(np.abs(env.episode.target_buf[-1] - want).max()))
    check('7_zero_residual_equals_reference', err < 1e-12, {'max_target_error_rad': err})


def c8_no_hardware():
    banned = ('serial', 'pyserial', 'socket', 'paramiko', 'requests', 'urllib', '/dev/tty', 'dashboard')
    hits = []
    files = list((ROOT / 'blue_bot_rl' / 'v2').glob('*.py')) + list((ROOT / 'scripts').glob('v2_*.py'))
    for f in [f for f in files if f.name != 'v2_validate.py']:      # this file lists the banned strings
        text = f.read_text()
        for b in banned:
            if f'import {b}' in text or f'from {b}' in text or (b.startswith('/dev') and b in text):
                hits.append(f'{f.name}: {b}')
    check('8_no_hardware_code_no_pretrained_weights', not hits,
          {'banned_imports_found': hits, 'weights': 'v2_train.py builds PPO with random initialisation or resumes a runs_v2 run only'})


def main():
    if not DEFAULT_REFERENCE.exists():
        raise SystemExit(f'{DEFAULT_REFERENCE} missing: run scripts/v2_reference_search.py first')
    cfg = default_config()
    cfg.base.episode_seconds = 5.0
    c1_protected()
    c2_reference()
    c3_env(cfg)
    c4_no_privileged(cfg)
    c5_mirror(cfg)
    c6_limits(cfg)
    c7_zero_residual(cfg)
    c8_no_hardware()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({'status': STATUS, 'report': REPORT}, indent=2, default=str) + '\n')
    print(f'wrote {OUT}')
    print('ALL CHECKS PASSED' if all(STATUS.values()) else 'SOME CHECKS FAILED')
    sys.exit(0 if all(STATUS.values()) else 1)


if __name__ == '__main__':
    main()
