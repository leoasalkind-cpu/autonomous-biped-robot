#!/usr/bin/env python3
"""MAC ONLY (simulation). The DEPLOYED Pi pipeline for a composite walker vs the TRAINING simulator, matched episodes, closed loop.

    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python experiments/walk_v13/physical/pi_controller_ism330/tests/composite_vs_sim.py \
        v12_cl_4000k v13_cl_wid_4000k [--seconds 5] [--seeds 4]

The deployed side is exactly what ppo_suspended_test.ppo_loop runs: WalkController(deploy_config of the walker) + CompositeActor
(artifacts/walkers/<walker>), started at command 0 and ramped by deploy_config command_accel_mps2 per tick before advance(),
fed with the robust env's own sensor feed (gravity, gyro, newest timestamped joint reads extrapolated by speed x age capped at
the launcher's EXTRAP_CAP_S, joint speeds, yaw), phase 0, heading target = first yaw; then servo_map.safe_targets + the motion
windows give the targets that would reach the servos. The deployed residual e DRIVES the training env (V10Env, the V8 stack
the V12 / V13 walkers were trained and evaluated in; 'pi' profile = the Pi floor launcher), whose own frozen base / startup /
composite / residual filter / reference / clip produce the training targets. Per tick it compares:
    obs        deployed observation (106) vs the env's raw observation [:106], per block (order and units)
    time       deployed controller t and startup weight w(t) vs the env's, through the 2.5 s hand-over
    actions    base a_b, startup d, residual e, composite a
    targets    deployed joint targets vs the env's servo targets (rad, physical order)
    servo      what would reach the servos (after the hip-collision cap, permitted counts, motion windows, integer counts)
               vs the training target, per joint (deliberate hardware clamps are listed, not hidden)
Writes tests/composite_vs_sim_<time>.json.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
PKG = HERE.parents[3]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PKG / 'experiments' / 'walk_v10' / 'physical'))
sys.path.insert(0, str(PKG / 'experiments' / 'walk_v10' / 'v10'))

import numpy as np  # noqa: E402

from bluebot_deploy.composite import CompositeActor  # noqa: E402
from bluebot_deploy.controller import WalkController  # noqa: E402
from bluebot_deploy.motor import MotionWindows  # noqa: E402
from bluebot_deploy.servo_map import ServoMap  # noqa: E402

EXTRAP_CAP_S = 0.08            # ppo_suspended_test.EXTRAP_CAP_S
BLOCKS = {'history_frames(grav,gyro,q-home,0.1qd,prev_action)x3': slice(0, 90), 'command[vx,vy,wz]': slice(90, 93),
          'clock[sin,cos]': slice(93, 95), 'heading[sin,cos]': slice(95, 97), 'reference-home[8]': slice(97, 105), 'ref_amp': slice(105, 106)}
JOINTS = ['L hip roll', 'L hip pitch', 'L knee', 'L ankle', 'R hip roll', 'R hip pitch', 'R knee', 'R ankle']


def episode(env, walker, seed, mu, placement, kg, dbg=None):
    wdir = HERE / 'artifacts' / 'walkers' / walker
    cfg = json.loads((wdir / 'deploy_config.json').read_text())
    actor = CompositeActor(wdir)
    from bluebot_deploy.ref_override import effective_config
    cfg, ref_rec = effective_config(walker, wdir, cfg, actor.bundle_sha256)      # exactly what the launcher runs with
    sm = ServoMap(cfg)
    win = MotionWindows(sm)
    env.set_eval(placement, kg, 'pi', mu)
    if hasattr(env, 'set_cmd'):
        env.set_cmd(0.025)
    if hasattr(env, 'set_push'):
        env.set_push(None)
    e = env.env
    # Simulated-robot effects with no counterpart in the deployed code (on the robot they come from the hardware): disabled for
    # an exact pipeline comparison and reported. Every other randomization (physics, IMU tilt / bias / noise / vibration, joint
    # noise and resolution, bus timing, feedback extrapolation) stays on and reaches the deployed pipeline as sensor values.
    knobs = {'imu_stale_prob': e.rb.get('imu_stale_prob'), 'noise_yaw': e.cfg.randomization.noise_yaw}
    e.rb['imu_stale_prob'] = 0.0
    e.cfg.randomization.noise_yaw = 0.0
    rec = {}
    orig = type(e)._gyro_seen

    def gyro_seen(noise, _e=e):                      # identical to env.py _gyro_seen; also records the PRE-low-pass gyro
        c, ep = _e.cfg.randomization, _e.episode
        g = _e.gyro_robot() + _e.domain.gyro_bias + noise(c.noise_gyro, 3)
        vib = _e.domain.vibration
        if vib is not None and c.enabled:
            rms, hz, phase = vib
            g = g + np.sqrt(2) * rms * np.sin(2 * np.pi * hz * ep.t + phase)
        rec['gyro_raw'] = np.array(g, float)
        if c.gyro_lowpass_hz > 0:
            if ep.gyro_filtered is None:
                ep.gyro_filtered = np.array(g, dtype=float)
            else:
                a = _e.dt / (1.0 / (2 * np.pi * c.gyro_lowpass_hz) + _e.dt)
                ep.gyro_filtered = ep.gyro_filtered + a * (g - ep.gyro_filtered)
            g = ep.gyro_filtered.copy()
        return g
    e._gyro_seen = gyro_seen
    env.reset(seed=seed)
    knobs['obs_delay_drawn'] = int(e.servo.obs_delay)
    e.servo.obs_delay = 0
    del orig

    def sens():                                      # what the simulated sensors produced this tick (the env's newest frame)
        f = np.asarray(e.episode.sensor_buf[-1], float)
        return f[0:3].copy(), rec['gyro_raw'].copy(), f[6:14] + e.home_joint, f[14:22] / 0.1, e.yaw()

    ctl = WalkController(cfg, actor)
    ref_rec = dict(ref_rec, deployed_lift_m=float(ctl.params.lift_m), sim_lift_m=float(e.reference.p.lift_m))
    accel = float(cfg['command_accel_mps2'])
    v_cmd, command = 0.0, 0.025
    ctl.start(*sens(), command_mps=v_cmd)
    W = {'obs': {k: 0.0 for k in BLOCKS}, 't': 0.0, 'w': 0.0, 'a_base': 0.0, 'd_s': 0.0, 'e': 0.0, 'a': 0.0, 'target': 0.0}
    servo_dev = np.zeros(8)
    clamp_ticks, events = np.zeros(8, int), {}
    first_obs_dev = {}
    k = 0
    while True:
        raw = np.asarray(env._raw[:106], float)
        for name, sl in BLOCKS.items():
            dv = float(np.abs(ctl.obs[sl] - raw[sl]).max())
            if dv > W['obs'][name]:
                W['obs'][name] = dv
            if dv > 1e-6 and name not in first_obs_dev:
                first_obs_dev[name] = {'tick': k, 't_s': round(k * 0.02, 2), 'dev': dv}
        target, info = ctl.act()
        dep = actor.last
        _, _, term, trunc, _ = env.step(dep['e'])
        lp = env.last_parts
        W['t'] = max(W['t'], abs(dep['t'] - lp['t']))
        W['w'] = max(W['w'], abs(dep['w'] - lp['w']))
        for key in ('a_base', 'd_s', 'e', 'a'):
            W[key] = max(W[key], float(np.abs(np.asarray(dep[key]) - np.asarray(lp[key])).max()))
        W['a'] = max(W['a'], float(np.abs(info['action'] - lp['a']).max()))
        # the training target THIS tick, as env_v2._actuate computes it (before its simulated servo delay; target_buf[-1] is
        # overwritten by the scripted return-to-crouch after the last walking tick)
        tgt_env = np.clip(e.v2.q_ref + e.cfg2.residual.residual_scale * e.v2.res_f, e.joint_lo, e.joint_hi)
        W['ref_cmd_lead_mps'] = max(W.get('ref_cmd_lead_mps', 0.0), abs(float(e.command.forward) - ctl.cmd))
        W['q_ref'] = max(W.get('q_ref', 0.0), float(np.abs(info['q_ref'] - e.v2.q_ref).max()))
        if dbg is not None and len(dbg) < 400:
            dbg.append({'k': k, 'cmd_dep': ctl.cmd, 'cmd_env': float(e.command.forward), 'phase_dep': info['phase'], 'phase_env': float(e.v2.phase_applied),
                        'qref': float(np.abs(info['q_ref'] - e.v2.q_ref).max()), 'resf': float(np.abs(ctl.res_f - e.v2.res_f).max()),
                        'tgt': float(np.abs(target - tgt_env).max()), 'amp_env': float(getattr(e.v2, 'amp_now', -1)), 't': ctl.t})
        W['target'] = max(W['target'], float(np.abs(target - tgt_env).max()))
        counts, _, ev = sm.safe_targets(target)
        wc = np.array([np.clip(c, *win.by_id[int(sid)]) for c, sid in zip(counts, sm.ids)], int)
        if np.any(wc != counts):
            ev = ev + ['motion_window']
        q_srv = sm.counts_to_rad(wc)
        dev = np.abs(q_srv - tgt_env)
        servo_dev = np.maximum(servo_dev, dev)
        clamp_ticks += dev > math.radians(0.24 * 0.5 + 1e-6)          # more than half a count away = a clamp, not rounding
        for x in ev:
            events[x] = events.get(x, 0) + 1
        k += 1
        if term or trunc:
            break
        v_cmd = min(command, v_cmd + accel * ctl.dt)
        ctl.set_command(v_cmd)
        ctl.advance(*sens())
    summ = env.episode_summary() if hasattr(env, 'episode_summary') else {}
    return {'reference': ref_rec, 'seed': seed, 'mu': mu, 'placement': placement, 'disabled_sim_effects': knobs, 'ticks': k, 'seconds': round(k * 0.02, 2), 'max_abs': W,
            'first_obs_deviation_gt_1e-6': first_obs_dev, 'servo_vs_training_target_max_deg': np.degrees(servo_dev).round(3).tolist(),
            'servo_clamp_ticks_per_joint': clamp_ticks.tolist(), 'limit_events': events,
            'sim_outcome': {x: summ.get(x) for x in ('stop', 'stop_t', 'travel_m', 'completed', 'steps') if x in summ}}


def make_lift18_env(seconds):
    sys.path.insert(0, str(PKG / 'experiments' / 'night_v17' / 'n17'))
    sys.path.insert(0, str(PKG / 'experiments' / 'v18_followups' / 'f18'))
    import train_lift18  # noqa: F401  (patches C17.cfg_d_lift and env_l17.LiftEnv -> LiftEnv18, as in training)
    import common17 as C17
    import env_l17
    cfg = C17.load_config(PKG / 'experiments' / 'v18_followups' / 'runs' / 'lift_pilot_20261205' / 'config_used.json')
    cfg_d = C17.cfg_d_lift(cfg, 'L_ref13', training=False, scorer=False)
    ticks = int(round(seconds / 0.02))
    cfg_d['robust']['v8'].setdefault('episodes', {}).setdefault('pi', {})['walk_ticks'] = ticks
    cfg_d['robust']['v10']['episode']['walk_ticks'] = ticks
    env = env_l17.LiftEnv(cfg_d)
    C17.push_state(env)
    return env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('walkers', nargs='+')
    ap.add_argument('--seconds', type=float, default=5.0)
    ap.add_argument('--seeds', type=int, default=4)
    ap.add_argument('--env', choices=('v10', 'lift18'), default='v10', help='lift18 = the V18 lift-pilot training env (LiftEnv18, '
                    'lift_pilot_20261205 config, arm L_ref13: V16 B stack with the 13 mm swing reference)')
    a = ap.parse_args()
    import v10_collect as V
    import common10 as C10
    env = V.make_env(a.seconds) if a.env == 'v10' else make_lift18_env(a.seconds)
    out = {'built': time.strftime('%Y-%m-%d %H:%M:%S'), 'seconds': a.seconds, 'walkers': {}}
    seeds = [16_900_000 + i for i in range(a.seeds)]                  # fresh block, disjoint from every V13 / V10 seed block
    for wk in a.walkers:
        eps = []
        for i, sd in enumerate(seeds):
            placement, kg = C10.EVAL_PLACEMENTS[i % len(C10.EVAL_PLACEMENTS)]
            eps.append(episode(env, wk, sd, (0.6, 0.9)[i % 2], placement, kg))
            r = eps[-1]
            print(f"{wk} seed {sd}: {r['ticks']} ticks; obs {max(r['max_abs']['obs'].values()):.2e} a {r['max_abs']['a']:.2e} "
                  f"target {r['max_abs']['target']:.2e} rad; t {r['max_abs']['t']:.1e} w {r['max_abs']['w']:.1e}; servo dev deg "
                  f"{r['servo_vs_training_target_max_deg']} events {r['limit_events']} sim {r['sim_outcome']}; reference lift deployed "
                  f"{1000 * r['reference']['deployed_lift_m']:.2f} mm / sim {1000 * r['reference']['sim_lift_m']:.2f} mm", flush=True)
        out['walkers'][wk] = eps
    p = HERE / 'tests' / f"composite_vs_sim_{time.strftime('%Y%m%d_%H%M%S')}.json"
    p.write_text(json.dumps(out, indent=1, default=float) + '\n')
    print(p)


if __name__ == '__main__':
    main()
