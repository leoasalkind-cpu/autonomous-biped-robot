#!/usr/bin/env python3
"""Mac-only verification of the deployment runtime against the training stack (SIMULATION ONLY).

    .venv/bin/python deploy/walk_v2_pi/tests/test_against_sim.py

1. Closed loop "simulator as the robot": the numpy WalkController drives BlueBotV2Env, fed with the env's own
   sensor values; every tick its observation must equal the env's actor observation and its action must equal
   SB3 PPO.predict on the VecNormalize'd env observation; the targets must equal the env's servo targets.
   Then the robot must walk as in the evaluation (survival, steps, speed) at 0 / 0.025 / 0.05 m/s.
2. Counts conversion round trip and limits (training limits, permitted counts, hip-collision cap).
3. TransmitGuard: only the 24 verified read frames pass; a position-write frame is blocked.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from bluebot_deploy.actor import NumpyActor  # noqa: E402
from bluebot_deploy.controller import WalkController  # noqa: E402
from bluebot_deploy.hardware_pi import ALLOWED_FRAMES, allow_read_only, read_frame  # noqa: E402
from bluebot_deploy.motion_gate import MotionDisabledError, MotionGate, TransmitGuard  # noqa: E402
from bluebot_deploy.servo_map import ServoMap  # noqa: E402

RESULTS = {}


def check(name, ok, detail):
    RESULTS[name] = {'pass': bool(ok), **detail}
    print(f'[{"PASS" if ok else "FAIL"}] {name}: {json.dumps(detail, default=float)}')


def closed_loop(cfg, seconds=20.0, speeds=(0.0, 0.025, 0.05), seeds=(900000, 900001, 900002)):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from blue_bot_rl.v2.config_v2 import V2Config
    from blue_bot_rl.v2.env_v2 import BlueBotV2Env
    run = ROOT / cfg['source_run']
    c2 = V2Config.load(run)
    robust = bool(c2.robust)
    if robust:            # trained in the robust hardware model: same env, randomization OFF (no training noise)
        from blue_bot_rl.v2.env_robust import BlueBotRobustEnv as BlueBotV2Env  # noqa: N814
        c2.base.randomization.enabled = False
    c2.base.episode_seconds = seconds
    c2.residual.reliance_curriculum = False
    model = PPO.load(str(run / cfg['model_file']), device='cpu')
    vn = VecNormalize.load(str(run / 'vecnormalize.pkl'), DummyVecEnv([lambda: BlueBotV2Env(c2.to_dict())]))
    vn.training = False
    actor = NumpyActor(HERE / 'artifacts' / 'actor.npz')
    worst = {'obs': 0.0, 'action_vs_sb3': 0.0, 'target': 0.0}
    walk = {}
    for sp in speeds:
        ms = []
        for seed in seeds:
            env = BlueBotV2Env(c2.to_dict())
            env.ref_amp = cfg['ref_amp']
            env.reset(seed=seed, options={'speed': sp})
            A = env.actor_obs_dim
            if robust:    # the controller gets what the robot gets: newest timestamped reads + speed x age (deployed estimator)
                def sens():
                    age = env.data.time - env.fb_t
                    q = env.fb_q + env.fb_qd * np.minimum(age, env.rb['extrap_cap_s'])
                    return env.gravity_robot(), env.gyro_robot(), q.copy(), env.fb_qd.copy(), env.yaw()
            else:
                sens = lambda: (env.gravity_robot(), env.gyro_robot(), env.data.qpos[env.qpos_idx].copy(),
                                env.data.qvel[env.dof_idx].copy(), env.yaw())
            ctl = WalkController(cfg, actor)
            g, w, q, qd, yaw = sens()
            # the env's yaw reference is its heading at reset; the controller uses the first yaw it sees
            ctl.start(g, w, q, qd, env.command.heading_target, command_mps=sp, phase0=env.phase())
            while True:
                full = env.observe()
                worst['obs'] = max(worst['obs'], float(np.abs(ctl.obs - full[:A]).max()))
                target, info = ctl.act()
                a_sb3, _ = model.predict(vn.normalize_obs(full[None]), deterministic=True)
                worst['action_vs_sb3'] = max(worst['action_vs_sb3'], float(np.abs(info['action'] - a_sb3[0]).max()))
                _, _, term, trunc, inf = env.step(info['action'])
                worst['target'] = max(worst['target'], float(np.abs(env.episode.target_buf[-1] - target).max()))
                if term or trunc:
                    ms.append(inf['episode_metrics'])
                    break
                ctl.advance(*sens())
        col = lambda k: float(np.mean([m[k] for m in ms]))
        walk[f'{sp:.3f}'] = {'survival': col('survived'), 'speed_mps': col('forward_speed_mps'), 'alt_steps_per_s': col('alt_steps_per_s'),
                             'clear_mm': col('mean_step_clearance_mm'), 'leg_contact_steps': col('leg_contact_steps')}
    ok = worst['obs'] < 1e-9 and worst['action_vs_sb3'] < 1e-5 and worst['target'] < 1e-9 and \
        all(v['survival'] == 1.0 and v['alt_steps_per_s'] > (2.0 if robust else 3.0) and v['leg_contact_steps'] == 0
            for v in walk.values())
    check('1_closed_loop_matches_training_stack', ok, {'max_abs_error': worst, 'walking': walk})


def conversion(cfg):
    sm = ServoMap(cfg)
    q = np.random.default_rng(0).uniform(sm.lo, sm.hi, (200, 8))
    rt = max(float(np.abs(sm.counts_to_rad(np.rint(sm.rad_to_counts(x))) - x).max()) for x in q)
    # mapping spot check against the calibration formula for the right ankle (ID 1): q=0 -> neutral 491
    i = list(sm.ids).index(1)
    zero = sm.rad_to_counts(np.zeros(8))[i]
    extreme = np.full(8, 5.0)
    c, sq, ev = sm.safe_targets(extreme)
    inside = all(min(p) <= cc <= max(p) for cc, p in zip(c, sm.perm_counts))
    roll = np.array(cfg['home_rad'])
    roll[0], roll[4] = np.radians(13.0), -np.radians(13.0)          # both legs 13 deg inward (26 combined)
    _, sq2, ev2 = sm.safe_targets(roll)
    inward = float(np.degrees(sq2[0] - sq2[4]))
    ok = rt <= np.radians(0.12) + 1e-9 and zero == 491 and inside and 'hip_collision_cap' in ev2 and inward <= 14.0 + 1e-6
    check('2_counts_conversion_and_limits', ok, {'round_trip_err_deg': float(np.degrees(rt)), 'id1_neutral_counts': float(zero),
                                                 'extreme_targets_clamped_inside_permitted': inside, 'events_extreme': ev,
                                                 'combined_inward_after_cap_deg': inward})


def guard():
    class Port:
        sent = []

        def write(self, b):
            self.sent.append(b)
            return len(b)

    p = Port()
    g = TransmitGuard(p, allow=allow_read_only)
    g.write(read_frame(1, 28))
    blocked = []
    move = bytes([0x55, 0x55, 1, 7, 1, 0xF4, 0x01, 0xE8, 0x03])
    move = move + bytes([(~sum(move[2:])) & 0xFF])                 # SERVO_MOVE_TIME_WRITE (cmd 1) to ID 1
    unload = bytes([0x55, 0x55, 1, 4, 31, 0, (~(1 + 4 + 31)) & 0xFF])   # torque off (cmd 31)
    for frame in (move, unload, read_frame(9, 28), b'\x00'):
        try:
            g.write(frame)
        except PermissionError:
            blocked.append(frame.hex())
    try:
        MotionGate().arm()
        armed = True
    except MotionDisabledError:
        armed = False
    ok = len(p.sent) == 1 and len(blocked) == 4 and len(ALLOWED_FRAMES) == 24 and not armed
    check('3_transmit_guard_read_only', ok, {'frames_sent': [b.hex() for b in p.sent], 'blocked': blocked,
                                             'allowed_frame_count': len(ALLOWED_FRAMES), 'motion_gate_armable': armed})


def imu_signs_vs_mujoco():
    """The EXPECTED_SIGNS used by orientation_test.py, re-derived from the MuJoCo model and env sensor functions."""
    import mujoco
    from blue_bot_rl.config import EnvConfig
    from blue_bot_rl.env import BlueBotEnv
    from bluebot_deploy.sensors import imu_to_robot
    e = BlueBotEnv(EnvConfig().to_dict())
    e.reset_to_home()
    d = e.data
    Rr = e.root_rot()
    fwd, left, up = Rr[:, 0], Rr[:, 1], Rr[:, 2]

    def pose(axis, ang):
        e.reset_to_home()
        q, qq = np.zeros(4), np.zeros(4)
        mujoco.mju_axisAngle2Quat(q, axis, ang)
        mujoco.mju_mulQuat(qq, q, d.qpos[3:7].copy())
        d.qpos[3:7] = qq
        mujoco.mj_forward(e.model, d)
        return e.gravity_robot(), e.yaw()

    feet_y = ((d.xpos[e.foot_bodies] - d.xpos[e.root]) @ Rr)[:, 1]     # physical (left, right) feet
    g_nose, _ = pose(left, np.radians(20))
    g_left, _ = pose(fwd, np.radians(-20))
    _, yaw0 = pose(up, 0.0)
    _, yaw1 = pose(up, np.radians(10))
    yaw = yaw1 - yaw0                                                 # change for a 10 deg CCW turn
    e.reset_to_home()
    gyro = {}
    for name, w in (('turn_ccw', up), ('nose_down', left), ('left_down', -fwd)):
        d.qvel[3:6] = d.xmat[e.root].reshape(3, 3).T @ w
        gyro[name] = e.gyro_robot().copy()
    # a sensor mounted aligned with the robot frame, BNO055 up-convention, reproduces the env's gravity_robot
    hw = {'imu': {'sensor_to_robot': np.eye(3).tolist(), 'gyro_units': 'rad/s', 'heading_units': 'deg', 'yaw_sign': -1}}
    g_dep, _, _ = imu_to_robot(hw, -9.81 * g_nose, [0, 0, 0], 0.0)
    ok = (feet_y[0] > 0 > feet_y[1] and g_nose[0] > 0.3 and g_left[1] > 0.3 and abs(yaw - np.radians(10)) < 1e-6
          and gyro['turn_ccw'][2] > 0.99 and gyro['nose_down'][1] > 0.99 and gyro['left_down'][0] < -0.99
          and np.allclose(g_dep, g_nose))
    check('4_imu_expected_signs_match_mujoco', ok, {'physical_left_foot_robot_y': float(feet_y[0]),
                                                    'nose_down_gravity': g_nose.round(3).tolist(),
                                                    'left_side_down_gravity': g_left.round(3).tolist(),
                                                    'gyro': {k: v.round(3).tolist() for k, v in gyro.items()},
                                                    'yaw_change_for_10deg_ccw': float(np.degrees(yaw)),
                                                    'deploy_transform_reproduces_env': bool(np.allclose(g_dep, g_nose))})


def main():
    cfg = json.loads((HERE / 'artifacts' / 'deploy_config.json').read_text())
    conversion(cfg)
    guard()
    imu_signs_vs_mujoco()
    closed_loop(cfg)
    (HERE / 'artifacts' / 'test_results.json').write_text(json.dumps(RESULTS, indent=2, default=float) + '\n')
    print('ALL TESTS PASSED' if all(r['pass'] for r in RESULTS.values()) else 'SOME TESTS FAILED')


if __name__ == '__main__':
    main()
