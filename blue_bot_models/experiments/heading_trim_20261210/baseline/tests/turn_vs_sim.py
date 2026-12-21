#!/usr/bin/env python3
"""MAC ONLY (simulation). The DEPLOYED Pi turn pipeline (bluebot_deploy/turn.py: TurnWalkController + TurnComposite) vs the V18 TurnFinish
simulator with the frozen K3 variant (closed-loop PI finish + S_hybrid_res stop, fixed 0.8 s handoff), matched episodes, closed loop.

    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python experiments/walk_v13/physical/pi_controller_ism330/tests/turn_vs_sim.py \
        [--turn-at 3.0] [--seeds 3] [--hold 5.0]

Harness as composite_vs_sim / stop_vs_sim (the env's own sensor feed reaches the deployed controller; the deployed residual e, before lambda,
drives the env; stale-IMU draws, yaw noise and observation delay disabled). Per tick: observation (incl. the heading-error input = the
watchdog reference), the 5 stop + 4 turn inputs, heading target, lambda / fade / beta, action, joint target; and command / profile-done /
brake / handoff / standing times. Left (+90) and right (-90) separately. Writes tests/turn_vs_sim_<time>.json; exit 1 on any failure.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
PKG = HERE.parents[3]
sys.path.insert(0, str(PKG / 'experiments' / 'physical_campaign'))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from bluebot_deploy.turn import TurnComposite, TurnWalkController  # noqa: E402

WALKER = 'v17_turn_k3_2500k'           # --walker selects another turn bundle (its controller.json profile_scale sets the simulator profile)
TOL = {'obs': 1e-5, 'feats': 1e-6, 'turn_feats': 1e-5, 'heading_target': 1e-7, 'lam': 1e-9, 'fade': 1e-9, 'beta': 1e-9, 'a': 1e-5, 'target_after_ramp': 1e-5}
BLOCKS = {'history': slice(0, 90), 'command': slice(90, 93), 'clock': slice(93, 95), 'heading': slice(95, 97), 'reference': slice(97, 105)}


def episode(env, seed, mu, placement, angle, turn_at, hold):
    wdir = HERE / 'artifacts' / 'walkers' / WALKER
    cfg = json.loads((wdir / 'deploy_config.json').read_text())
    actor = TurnComposite(wdir)
    env.set_eval(placement, 1.76, 'pi', mu)
    env.set_cmd(0.025)
    env.set_push(None)
    env.set_turn({'t_cmd': turn_at, 'angle_deg': angle, 'hold': hold})
    e = env.env
    knobs = {'imu_stale_prob': e.rb.get('imu_stale_prob'), 'noise_yaw': e.cfg.randomization.noise_yaw}
    e.rb['imu_stale_prob'] = 0.0
    e.cfg.randomization.noise_yaw = 0.0
    rec = {}

    def gyro_seen(noise, _e=e):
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
    obs_env, _ = env.reset(seed=seed)
    e = env.env
    knobs['obs_delay_drawn'] = int(e.servo.obs_delay)
    e.servo.obs_delay = 0

    def sens():
        f = np.asarray(e.episode.sensor_buf[-1], float)
        return f[0:3].copy(), rec['gyro_raw'].copy(), f[6:14] + e.home_joint, f[14:22] / 0.1, e.yaw()

    ctl = TurnWalkController(cfg, actor, angle, turn_at)
    accel = float(cfg['command_accel_mps2'])
    v_cmd = 0.0
    ctl.start(*sens(), command_mps=v_cmd)
    W = {k: 0.0 for k in TOL}
    W['obs_blocks'] = {k: 0.0 for k in BLOCKS}
    first, k = {}, 0
    max_wd = {'deg': 0.0}
    while True:
        raw = np.asarray(env._raw[:106], float)
        for nm, sl in BLOCKS.items():
            W['obs_blocks'][nm] = max(W['obs_blocks'][nm], float(np.abs(ctl.obs[sl] - raw[sl]).max()))
        dv = float(np.abs(ctl.obs - raw).max())
        W['obs'] = max(W['obs'], dv)
        if dv > TOL['obs'] and 'obs' not in first:
            first['obs'] = {'tick': k, 't': round(ctl.t, 3), 'dev': dv, 'phase': ctl.phase_name}
        W['heading_target'] = max(W['heading_target'], abs(math.remainder(ctl.heading_target - float(e.command.heading_target), 2 * math.pi)))
        max_wd['deg'] = max(max_wd['deg'], abs(math.degrees(math.remainder(ctl.yaw - ctl.heading_target, 2 * math.pi))))
        pe = abs(ctl.tracking_error_deg())
        if pe > max_wd.get('plan', 0.0):
            max_wd['plan'], max_wd['plan_t'], max_wd['plan_phase'] = pe, round(ctl.t, 2), ctl.phase_name
        if pe > 20.0 and 'plan_trip_t' not in max_wd:
            max_wd['plan_trip_t'], max_wd['plan_trip_phase'] = round(ctl.t, 2), ctl.phase_name
        target, info = ctl.act()
        dep = actor.last
        o = np.asarray(obs_env, float)
        df = float(np.abs(dep['feats'] - o[116:121]).max())
        W['feats'] = max(W['feats'], df)
        if df > TOL['feats'] and 'feats' not in first:
            first['feats'] = {'tick': k, 't': round(ctl.t, 3), 'dep': dep['feats'].tolist(), 'env': o[116:121].tolist(), 'phase': ctl.phase_name}
        if dep['mode'] == 'turn':
            dt_ = float(np.abs(dep['turn_feats'] - o[121:125]).max())
            W['turn_feats'] = max(W['turn_feats'], dt_)
            if dt_ > TOL['turn_feats'] and 'turn_feats' not in first:
                first['turn_feats'] = {'tick': k, 't': round(ctl.t, 3), 'dep': dep['turn_feats'].tolist(), 'env': o[121:125].tolist()}
        obs_env, _, term, trunc, info_env = env.step(dep['e'])
        lp = env.last_parts
        W['a'] = max(W['a'], float(np.abs(info['action'] - lp['a']).max()))
        if env.req_t is not None and 'beta' in lp:
            W['lam'] = max(W['lam'], abs(ctl.lam - float(env.lam)))
            W['fade'] = max(W['fade'], abs(ctl.fade - float(lp['fade'])))
            W['beta'] = max(W['beta'], abs(ctl.beta - float(lp['beta'])))
        tgt_env = np.clip(e.v2.q_ref + e.cfg2.residual.residual_scale * e.v2.res_f, e.joint_lo, e.joint_hi)
        if ctl.t >= 3.0 - 1e-9:
            W['target_after_ramp'] = max(W['target_after_ramp'], float(np.abs(target - tgt_env).max()))
        k += 1
        if term or trunc:
            break
        v_cmd = min(0.025, v_cmd + accel * ctl.dt)
        ctl.set_command(v_cmd)
        ctl.advance(*sens())
    m17, m15, m18 = env.m17, env.m15, env.m18
    L, S = ctl.turn_log, ctl.stop_log
    times = {'deployed': {'command_t': L['command_t'], 'brake_t': L['brake_t'], 'handoff_t': S['handoff_t'], 'standing_t': S['standing_t']},
             'sim': {'command_t': m17.get('cmd_t'), 'brake_t': m15.get('req_t'), 'handoff_t': env._ho_t, 'standing_t': m15.get('standing_t')}}
    tdiff = {}
    for kk in times['deployed']:
        a_, b_ = times['deployed'][kk], times['sim'][kk]
        tdiff[kk] = None if (a_ is None and b_ is None) else (abs(a_ - b_) if a_ is not None and b_ is not None else 'MISSING')
    t = (info_env.get('v9') or {}).get('t17') or {}
    res = t.get('result') or {}
    return {'angle_deg': angle, 'seed': seed, 'mu': mu, 'placement': placement, 'ticks': k, 'disabled_sim_effects': knobs, 'max_abs': W,
            'first_exceed': first, 'times': times, 'time_diff_s': tdiff, 'turn_log': L,
            'max_watchdog_err_deg_vs_trajectory': round(max_wd['deg'], 2),
            'new_rule_max_err_vs_plan_deg': round(max_wd.get('plan', 0.0), 2), 'new_rule_first_trip': {k: max_wd.get(k) for k in ('plan_trip_t', 'plan_trip_phase')},
            'sim': {'final_err_deg': t.get('final_err_deg'), 'v17_success': res.get('success'), 'strict_hold_success': res.get('strict_hold_success'),
                    'protective_stop': (info_env.get('v9') or {}).get('stop') or '', 'err_brake': m18.get('err_brake'), 'err_end': m18.get('err_end'),
                    'brake_waited_s': m18.get('brake_waited_s'), 'brake_timeout': m18.get('brake_timeout'), 'max_dev_ref_deg': m17.get('max_dev_ref_deg'),
                    'anchored_rule_trip_after_cmd_s': m17.get('anchored_rule_trip_t')}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--turn-at', type=float, default=3.0)
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--hold', type=float, default=5.0)
    ap.add_argument('--walker', default=WALKER)
    a = ap.parse_args()
    globals()['WALKER'] = a.walker
    import export_turn_walker as X
    sc = float(json.loads((HERE / 'artifacts' / 'walkers' / a.walker / 'controller.json').read_text()).get('profile_scale', 1.0))
    env, _ = X.build_env(sc)
    out = {'built': time.strftime('%Y-%m-%d %H:%M:%S'), 'walker': WALKER, 'profile_scale': sc, 'turn_at_s': a.turn_at, 'tolerances': TOL, 'episodes': []}
    ok_all = True
    for angle in (90.0, -90.0):
        for i in range(a.seeds):
            sd = 17_700_000 + i
            r = episode(env, sd, (0.6, 0.9)[i % 2], ('v7_cad', 'v7_shell')[i % 2], angle, a.turn_at, a.hold)
            W = r['max_abs']
            bad = [kk for kk, tol in TOL.items() if W[kk] > tol]
            bad += [f'{kk}_time' for kk, v in r['time_diff_s'].items() if v == 'MISSING' or (v is not None and v > 1e-6)]
            r['fails'] = bad
            ok_all &= not bad
            out['episodes'].append(r)
            s = r['sim']
            print(f"{'LEFT ' if angle > 0 else 'RIGHT'} seed {sd}: {r['ticks']} ticks; obs {W['obs']:.1e} (heading block {W['obs_blocks']['heading']:.1e}) feats "
                  f"{W['feats']:.1e} turn_feats {W['turn_feats']:.1e} heading_target {W['heading_target']:.1e} lam {W['lam']:.1e} a {W['a']:.1e} "
                  f"target {W['target_after_ramp']:.1e}; times {r['times']['deployed']}; sim: final err {s['final_err_deg']} success "
                  f"{s['strict_hold_success']} stop '{s['protective_stop']}'; steering-target err max {r['max_watchdog_err_deg_vs_trajectory']} deg, PLAN err max {r['new_rule_max_err_vs_plan_deg']} deg trip {r['new_rule_first_trip']} "
                  f"{'OK' if not bad else 'FAIL ' + str(bad) + ' ' + json.dumps(r['first_exceed'])}", flush=True)
    out['pass'] = bool(ok_all)
    p = HERE / 'tests' / f"turn_vs_sim_{time.strftime('%Y%m%d_%H%M%S')}.json"
    p.write_text(json.dumps(out, indent=1, default=float) + '\n')
    print(('TURN PARITY PASS ' if ok_all else 'TURN PARITY FAIL ') + str(p))
    sys.exit(0 if ok_all else 1)


if __name__ == '__main__':
    main()
