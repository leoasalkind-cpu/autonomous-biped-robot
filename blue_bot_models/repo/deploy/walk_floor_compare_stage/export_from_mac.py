#!/usr/bin/env python3
"""Export the trained v2 policy into a numpy-only deployment bundle (run on the Mac; reads the run, writes
only deploy/walk_v2_goal2_pi/artifacts/). SIMULATION / OFFLINE ONLY.

    .venv/bin/python deploy/walk_v2_goal2_pi/export_from_mac.py [--run runs_v2/walk_v2_goal2_5m/best_goal_policy]

artifacts/actor.npz          actor MLP weights (actor columns only), obs normalization, mirror maps
artifacts/deploy_config.json control constants, joint order, home pose, TRAINING limits, reference params,
                             per-servo calibration (ID, sign, neutral, permitted counts), safety thresholds
artifacts/blue_bot_mujoco_calibration_model_verified.json   copy of the verified calibration
"""
import argparse
import hashlib
import json
import pickle
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def controller_limits(cfg, training_rad):
    lim = np.array(training_rad, float).copy()
    if cfg.robust:
        import math
        lo = math.radians(cfg.robust.get('ankle_min_deg', -19.8))
        for i in (3, 7):
            lim[i, 0] = max(lim[i, 0], lo)
    return lim


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default=str(ROOT / 'runs_v2' / 'walk_v2_goal2_5m' / 'best_goal_policy'))
    ap.add_argument('--yaw-source', choices=('gyro', 'bno055'), default='gyro',
                    help='policy yaw: gyro-integrated (default; no magnetometer) or the BNO055 fused heading')
    ap.add_argument('--model', default='final_model.zip')
    args = ap.parse_args()
    run = Path(args.run)
    from stable_baselines3 import PPO
    from blue_bot_rl import robot as R
    from blue_bot_rl.v2.config_v2 import V2Config
    from blue_bot_rl.v2.env_v2 import BlueBotV2Env, mirror_maps_v2

    cfg = V2Config.load(run)
    cur = json.loads((run / 'curriculum.json').read_text())
    env = BlueBotV2Env(cfg.to_dict())
    model = PPO.load(str(run / args.model), device='cpu')
    pol = model.policy
    vn = pickle.load(open(run / 'vecnormalize.pkl', 'rb'))
    A = env.actor_obs_dim
    lin = [m for m in pol.mlp_extractor.policy_net if hasattr(m, 'weight')] + [pol.action_net]
    w = {}
    for i, layer in enumerate(lin):
        W = layer.weight.detach().numpy().astype(np.float64)
        w[f'W{i}'] = W[:, :A] if i == 0 else W        # privileged inputs are masked to 0 by the actor
        w[f'b{i}'] = layer.bias.detach().numpy().astype(np.float64)
    perm, sign, aperm, asign = mirror_maps_v2(env)
    out = HERE / 'artifacts'
    out.mkdir(exist_ok=True)
    np.savez(out / 'actor.npz', **w, obs_mean=vn.obs_rms.mean[:A], obs_var=vn.obs_rms.var[:A],
             clip_obs=np.array(vn.clip_obs), epsilon=np.array(vn.epsilon),
             obs_perm=np.array(perm[:A]), obs_sign=np.array(sign[:A]), act_perm=np.array(aperm), act_sign=np.array(asign),
             mirror=np.array(bool(pol.mirror)), n_layers=np.array(len(lin)))
    sp = env.spec_robot
    cal = sp.calibration
    by_phys = {j['physical_joint']: j for j in cal['joints']}
    servos = [{'physical_joint': p, 'servo_id': by_phys[p]['servo_id'], 'mjcf_joint': by_phys[p]['mjcf_joint'],
               'direction_sign': by_phys[p]['direction_sign'], 'neutral_counts': by_phys[p]['neutral_counts'],
               'permitted_counts': by_phys[p]['permitted_counts'], 'raw_limit_counts': by_phys[p]['raw_limit_counts'],
               'permitted_qpos_rad': by_phys[p]['permitted_qpos_rad']} for p in sp.physical]
    c = cfg.base
    dcfg = {
        'source_run': str(run.relative_to(ROOT)), 'model_file': args.model, 'model_sha256': sha(run / args.model),
        'vecnormalize_sha256': sha(run / 'vecnormalize.pkl'), 'calibration_sha256': sha(R.CALIBRATION_COPY),
        'control_hz': c.control_hz, 'dt': env.dt, 'history': c.history, 'actor_obs_dim': A,
        'obs_layout': ['per history frame (oldest first, 3 frames): gravity_robot[3], gyro_robot_lowpassed[3], '
                       'q_minus_home[8], 0.1*qd[8], previous_action[8]', 'command[vx, vy, wz]',
                       'clock[sin(2 pi phase), cos(2 pi phase)]', 'heading[sin(yaw_err), cos(yaw_err)]',
                       'reference_minus_home[8]', 'ref_amp[1]'],
        'robot_frame': 'x forward, y left, z up; gravity_robot = unit gravity direction (upright = [0, 0, -1])',
        'gyro_lowpass_hz': c.randomization.gyro_lowpass_hz,
        'yaw_source': args.yaw_source,
        'trained_with_robust_hardware_model': bool(cfg.robust),
        # goal-trained policies: the speed command always ramped at this rate in training (goal controller)
        'command_accel_mps2': float(cfg.robust.get('goal', {}).get('accel', 0.0)) if cfg.robust.get('goal') else 0.0,
        'goal_version': cfg.robust.get('goal', {}).get('version'),
        'selection': (json.loads((run / 'selection.json').read_text()).get('winner') if (run / 'selection.json').exists() else None),
        'joint_order_physical': sp.physical, 'home_rad': env.home_joint.tolist(),   # MJCF keyframe values, as trained
        'training_limits_rad': sp.training_rad.tolist(), 'roll_out_sign': env.roll_out_sign.tolist(),
        # limits the POLICY was trained with (reference + target clipping in the controller). Robust runs were
        # trained with both ankles >= ankle_min_deg (ID 1 protection); servo_map / motion windows keep
        # training_limits_rad (and their own -19.8 deg ankle floor and 2 deg margins).
        'controller_limits_rad': controller_limits(cfg, sp.training_rad).tolist(),
        'residual_scale': cfg.residual.residual_scale, 'residual_filter': cfg.residual.residual_filter,
        'ref_amp': float(cur['ref_amp']), 'reference_params': cfg.reference.to_dict(),
        'command_range_mps': [0.0, cfg.residual.speed_target],
        'sim_servo_model': {'kp': c.robot.kp, 'kd': c.robot.kd, 'stall_nm': c.robot.stall_torque,
                            'latency_s': c.robot.nominal_latency_s, 'action_delay_steps': c.robot.nominal_action_delay_steps},
        'servos': servos, 'degrees_per_count': cal['degrees_per_count'],
        'safety': {
            # Hip collision: feet/shins of the two legs touch from 16.4 deg COMBINED inward hip roll (thigh
            # covers from 26.9). Training limits alone allow 2 x 13.44 = 26.9, so cap the combined inward roll.
            'max_combined_inward_roll_deg': 14.0,
            'imu_max_age_s': 0.05, 'servo_max_age_s': 0.06, 'max_tilt_deg': 30.0,
            'temp_warn_c': 60.0, 'temp_fault_c': 70.0,
            # right ankle (servo ID 1) overheated previously: stricter thresholds
            'temp_overrides': {'1': {'warn_c': 55.0, 'fault_c': 63.0}},
            'max_target_step_rad': 0.12, 'mapping_tolerance_counts': 6,
            'startup_max_home_error_rad': 0.35, 'vin_min_v': 9.5},
    }
    (out / 'deploy_config.json').write_text(json.dumps(dcfg, indent=2) + '\n')
    shutil.copy(R.CALIBRATION_COPY, out / R.CALIBRATION_COPY.name)
    print(f'exported {run}/{args.model} -> {out}  (actor obs {A}, ref_amp {dcfg["ref_amp"]:.4f})')


if __name__ == '__main__':
    main()
