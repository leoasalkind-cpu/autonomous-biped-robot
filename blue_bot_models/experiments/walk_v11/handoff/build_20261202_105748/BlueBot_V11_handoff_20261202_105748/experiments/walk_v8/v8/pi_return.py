"""The Pi's return-to-crouch sequence, reproduced in simulation (no policy acts during it).

Reconstructed from the V06-A2 floor trial records of 2026-11-29 (bluebot_walk_v06a2_tracked, launcher walk_from_home.py; the Pi source
is not on this Mac, so the sequence is taken from what the Pi actually wrote, samples.jsonl 'written' events and events.csv phases):
  * phase 'return to crouch' starts right after the 250th policy tick (t = 5.00 s)
  * every 0.100 s one target per servo is written: q_k = q_last + (q_home - q_last) * min(k, 15) / 15, k = 0, 1, ... - a synchronized
    LINEAR ramp from the last walking target to home over 1.5 s for every joint regardless of distance (runs 233948, 234047: all 8
    joints reach home at 1.50 s; 15.2 deg/s for the right knee's 22.8 deg, 4.6 deg/s for the left hip roll's 7.0 deg), then home held
    to 2.0 s, then torque release
  * the floor attitude check stays active (run 234619 tripped 'Floor attitude check failed: tilt 17.1 deg (limit 15.0), rotation
    1.17 rad/s (limit 3.0)' 0.65 s into the return); limits = the floor limits (tilt 15 deg, rotation 3 rad/s)
Simulated with the episode's own servo and single-bus model (dead time, per-joint frame offsets) through the env's servo_torque, at
50 Hz ticks of physics, holding each 10 Hz write for 5 ticks. Success = the 2.0 s complete without a tilt / rotation trip or a fall.
"""
import math

import numpy as np

RAMP_S, HOLD_S, WRITE_DT, N_RAMP = 1.5, 0.5, 0.1, 15
TILT_MAX_DEG, GYRO_MAX = 15.0, 3.0


def run_return(e, q_last, record=None, frame=None):
    """e: the inner robust env after the last walking tick; q_last: the last commanded walking target (rad, commanded frame);
    frame = (xy0, fwd, p0, r0) of the episode start, so a record continues the walking traces (travel, pitch / roll change).
    -> dict(success, reason, t_trip, tilt_max, final_tilt, pitch/roll extremes, slide_mm per foot, n_ticks)"""
    import mujoco
    from blue_bot_rl.env import BlueBotEnv
    m, d, ep, sv = e.model, e.data, e.episode, e.servo
    home = e.home_joint.copy()
    q_last = np.asarray(q_last, float).copy()
    slack = sv.backlash if np.any(sv.backlash) else None
    inv = 1.0 / sv.speed
    n_ticks = int(round((RAMP_S + HOLD_S) / e.dt))
    per_write = int(round(WRITE_DT / e.dt))
    out = {'success': True, 'reason': '', 't_trip': None, 'tilt_max': 0.0, 'pitch_min': 0.0, 'pitch_max': 0.0, 'roll_absmax': 0.0,
           'gyro_max': 0.0, 'slide_mm': [0.0, 0.0]}
    g0 = e.gravity_robot()
    p0 = math.degrees(math.atan2(g0[0], -g0[2]))
    r0 = math.degrees(math.atan2(-g0[1], -g0[2]))
    for tick in range(n_ticks):
        k = tick // per_write
        tgt = q_last + (home - q_last) * min(k, N_RAMP) / N_RAMP
        tgt = np.clip(tgt, e.joint_lo, e.joint_hi)
        ep.target_buf.append(tgt.copy())
        ep.target = tgt.copy()
        for _ in range(e.frame_skip):
            _, _, tau_c = e.servo_torque(ep.target, slack, inv) if hasattr(e, 'bus') else BlueBotEnv.servo_torque(e, ep.target, slack, inv)
            d.ctrl[e.act_ids] = tau_c
            mujoco.mj_step(m, d)
        ep.t += e.dt
        g = e.gravity_robot()
        tilt = math.degrees(math.acos(float(np.clip(-g[2], -1, 1))))
        pitch = math.degrees(math.atan2(g[0], -g[2]))
        roll = math.degrees(math.atan2(-g[1], -g[2]))
        gyro = float(np.linalg.norm(e.gyro_robot()))
        pts, vel = e.soles()
        loads = np.asarray(e.foot_forces(), float) / e.weight
        for f in range(2):
            if loads[f] >= 0.25:
                out['slide_mm'][f] += 1000 * float(np.linalg.norm(vel[f, :2])) * e.dt
        out['tilt_max'] = max(out['tilt_max'], tilt)
        out['pitch_min'], out['pitch_max'] = min(out['pitch_min'], pitch - p0), max(out['pitch_max'], pitch - p0)
        out['roll_absmax'] = max(out['roll_absmax'], abs(roll - r0))
        out['gyro_max'] = max(out['gyro_max'], gyro)
        if record is not None:
            xy0, fwd, pr0, rr0 = frame if frame is not None else (d.xpos[e.root][:2] * 0, np.array([1.0, 0.0]), 0.0, 0.0)
            record.append({'t_ret': (tick + 1) * e.dt, 'q_cmd': tgt.copy(), 'q_meas': (d.qpos[e.qpos_idx] - sv.joint_offset).copy(),
                           'pitch': pitch - pr0, 'roll': roll - rr0, 'tilt': tilt, 'loads': loads.copy(), 'clear': pts[:, 2].copy(),
                           'x': float((d.xpos[e.root][:2] - xy0) @ fwd), 'slide_mm': float(sum(out['slide_mm']))})
        fell = g[2] > -0.6 or e.com_height() < 0.5 * e.home_height
        if tilt > TILT_MAX_DEG or gyro > GYRO_MAX or fell:
            out.update(success=False, reason='tilt' if tilt > TILT_MAX_DEG else 'gyro' if gyro > GYRO_MAX else 'fell', t_trip=(tick + 1) * e.dt)
            break
    g = e.gravity_robot()
    out['final_tilt'] = math.degrees(math.acos(float(np.clip(-g[2], -1, 1))))
    out['n_ticks'] = tick + 1
    return out
