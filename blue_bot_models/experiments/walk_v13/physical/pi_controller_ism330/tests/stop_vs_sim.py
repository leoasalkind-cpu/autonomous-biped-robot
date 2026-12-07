#!/usr/bin/env python3
"""MAC ONLY (simulation). The DEPLOYED Pi stop pipeline (bluebot_deploy/stop.py: StopWalkController + StopComposite, the walker's
deploy_config) vs the TRAINING simulator's Stop_and_Stand() (V15Env learner / V17 HybridStop with the V18 fixed-delay trigger), matched
episodes, closed loop, through request, brake, reference fade, cross-fade, handoff and standing.

    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python experiments/walk_v13/physical/pi_controller_ism330/tests/stop_vs_sim.py v17_stop_hres_3500k \
        [--stop-at 6.0] [--hold 6.0] [--seeds 4]

Harness as tests/composite_vs_sim.py: the env's own sensor feed (gravity, PRE-low-pass gyro, joints, speeds, yaw) reaches the deployed
controller; the deployed residual e (before lambda) drives the env, which applies its own lambda / brake / fade / blend / stand
controller. Simulated-robot effects with no deployed counterpart (stale IMU draws, yaw noise, observation delay) are disabled and listed.
Per tick: observation blocks, the 5 stop inputs, lambda / fade / beta, residual e, final action a, command, reference, joint target; and
the request / handoff / standing times. Writes tests/stop_vs_sim_<walker>_<time>.json; exit 1 if any tolerance fails.
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
PKG = HERE.parents[3]
for p in (HERE, PKG / 'experiments' / 'walk_v10' / 'physical', PKG / 'experiments' / 'walk_v10' / 'v10', PKG / 'experiments' / 'night_v17' / 'n17',
          PKG / 'experiments' / 'v18_followups' / 'f18', PKG / 'experiments' / 'physical_campaign'):
    sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

from bluebot_deploy.stop import StopComposite, StopWalkController  # noqa: E402

TOL = {'obs': 1e-5, 'feats': 1e-6, 'lam': 1e-9, 'fade': 1e-9, 'beta': 1e-9, 'a': 1e-5, 'cmd': 1e-9, 'q_ref': 1e-5, 'target': 1e-5}
BLOCKS = {'history': slice(0, 90), 'command': slice(90, 93), 'clock': slice(93, 95), 'heading': slice(95, 97), 'reference': slice(97, 105),
          'ref_amp': slice(105, 106)}


def episode(env, walker, seed, mu, placement, stop_at, hold):
    wdir = HERE / 'artifacts' / 'walkers' / walker
    cfg = json.loads((wdir / 'deploy_config.json').read_text())
    actor = StopComposite(wdir)
    env.set_eval(placement, 1.76, 'pi', mu)
    env.set_cmd(0.025)
    env.set_push(None)
    env.set_stop({'t_stop': stop_at, 'hold': hold})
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

    ctl = StopWalkController(cfg, actor, stop_at)
    accel = float(cfg['command_accel_mps2'])
    v_cmd = 0.0
    ctl.start(*sens(), command_mps=v_cmd)
    W = {k: 0.0 for k in TOL}
    W['obs_blocks'] = {k: 0.0 for k in BLOCKS}
    W_walk = {'a': 0.0, 'target': 0.0}
    first = {}
    k = 0
    times = {'deployed': {}, 'sim': {}}
    while True:
        raw = np.asarray(env._raw[:106], float)
        for nm, sl in BLOCKS.items():
            W['obs_blocks'][nm] = max(W['obs_blocks'][nm], float(np.abs(ctl.obs[sl] - raw[sl]).max()))
        dv = float(np.abs(ctl.obs - raw).max())
        W['obs'] = max(W['obs'], dv)
        f_env = np.asarray(obs_env[116:121], float)
        target, info = ctl.act()
        dep = actor.last
        df = float(np.abs(dep['feats'] - f_env).max())
        W['feats'] = max(W['feats'], df)
        if df > TOL['feats'] and 'feats' not in first:
            first['feats'] = {'tick': k, 'dep': dep['feats'].tolist(), 'env': f_env.tolist()}
        obs_env, _, term, trunc, info_env = env.step(dep['e'])
        lp = env.last_parts
        stopping = env.req_t is not None and 'beta' in lp
        W['a'] = max(W['a'], float(np.abs(info['action'] - lp['a']).max()))
        if stopping:
            W['lam'] = max(W['lam'], abs(ctl.lam - float(getattr(env, 'lam', 1.0))))
            W['fade'] = max(W['fade'], abs(ctl.fade - float(lp['fade'])))
            W['beta'] = max(W['beta'], abs(ctl.beta - float(lp['beta'])))
        W['cmd'] = max(W['cmd'], abs(ctl.cmd - float(e.command.forward))) if env.req_t is not None else W['cmd']
        dq = float(np.abs(info['q_ref'] - e.v2.q_ref).max())
        tgt_env = np.clip(e.v2.q_ref + e.cfg2.residual.residual_scale * e.v2.res_f, e.joint_lo, e.joint_hi)
        dt_ = float(np.abs(target - tgt_env).max())
        if stopping or ctl.req_t is not None:                 # from the request on: the stop pipeline
            W['q_ref'] = max(W['q_ref'], dq)
            W['target'] = max(W['target'], dt_)
        else:                                                  # walking (incl. the known 1-tick command-ramp lead of the launcher)
            W_walk['a'] = max(W_walk['a'], float(np.abs(info['action'] - lp['a']).max()))
            W_walk['target'] = max(W_walk['target'], dt_)
            W_walk['q_ref'] = max(W_walk.get('q_ref', 0.0), dq)
            if ctl.t >= 3.0:
                W_walk['target_after_ramp'] = max(W_walk.get('target_after_ramp', 0.0), dt_)
        k += 1
        if term or trunc:
            break
        v_cmd = min(0.025, v_cmd + accel * ctl.dt)
        ctl.set_command(v_cmd)
        ctl.advance(*sens())
    m15, m17 = env.m15, getattr(env, 'm17', {})
    times['deployed'] = {k2: ctl.stop_log.get(k2) for k2 in ('request_t', 'handoff_t', 'standing_t', 'settle_s', 'fade_done_t', 'blend_done_t')}
    times['sim'] = {'request_t': m15.get('req_t'), 'handoff_t': m17.get('handoff_t'), 'standing_t': m15.get('standing_t'), 'settle_s': m15.get('settle_s')}
    tdiff = {}
    for k2 in ('request_t', 'handoff_t', 'standing_t'):
        a_, b_ = times['deployed'].get(k2), times['sim'].get(k2)
        tdiff[k2] = None if (a_ is None and b_ is None) else (abs(a_ - b_) if a_ is not None and b_ is not None else 'MISSING')
    res = (m15.get('result') or {})
    return {'seed': seed, 'mu': mu, 'placement': placement, 'ticks': k, 'disabled_sim_effects': knobs, 'max_abs': W, 'walking_part_max_abs': W_walk,
            'first_exceed': first, 'times': times, 'time_diff_s': tdiff, 'sim_success': res.get('success'), 'sim_checks': res.get('checks'),
            'sim_stop': res.get('stop'), 'swing_at_req': m15.get('swing_at_req')}


def make_env(walker):
    spec = json.loads((HERE / 'artifacts' / 'walkers' / walker / 'controller.json').read_text())
    import export_stop_walker as X
    c = X.CANDIDATES[walker]
    if json.dumps(c['handoff'] and {'kind': 'delay', 'delay_s': c['handoff']['delay_s']}) != json.dumps(
            spec['handoff'] and {'kind': spec['handoff']['kind'], 'delay_s': spec['handoff']['delay_s']}):
        raise SystemExit('bundle handoff differs from the candidate definition')
    env, _ = X.build_env(c)
    return env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('walker')
    ap.add_argument('--stop-at', type=float, default=6.0)
    ap.add_argument('--hold', type=float, default=6.0)
    ap.add_argument('--seeds', type=int, default=4)
    a = ap.parse_args()
    env = make_env(a.walker)
    placements = ('v7_cad', 'v7_cad')
    try:
        import common10 as C10
        placements = [p for p, _ in C10.EVAL_PLACEMENTS]
    except Exception:                                   # noqa: BLE001
        pass
    seeds = [17_600_000 + i for i in range(a.seeds)]
    out = {'built': time.strftime('%Y-%m-%d %H:%M:%S'), 'walker': a.walker, 'stop_at_s': a.stop_at, 'hold_s': a.hold, 'tolerances': TOL, 'episodes': []}
    ok_all = True
    for i, sd in enumerate(seeds):
        r = episode(env, a.walker, sd, (0.6, 0.9)[i % 2], placements[i % len(placements)], a.stop_at, a.hold)
        W = r['max_abs']
        bad = [k for k, tol in TOL.items() if W[k] > tol]
        bad += ['walking_target_after_ramp'] if r['walking_part_max_abs'].get('target_after_ramp', 0.0) > 1e-5 else []
        bad += [f'{k}_time' for k, v in r['time_diff_s'].items() if v == 'MISSING' or (v is not None and v > 1e-6)]
        r['fails'] = bad
        ok_all &= not bad
        out['episodes'].append(r)
        print(f"{a.walker} seed {sd}: {r['ticks']} ticks; obs {W['obs']:.1e} feats {W['feats']:.1e} lam {W['lam']:.1e} fade {W['fade']:.1e} "
              f"beta {W['beta']:.1e} a {W['a']:.1e} cmd {W['cmd']:.1e} q_ref {W['q_ref']:.1e} target {W['target']:.1e} (walking: target {r['walking_part_max_abs']['target']:.1e}, after ramp {r['walking_part_max_abs'].get('target_after_ramp', 0):.1e}); times dep "
              f"{r['times']['deployed']} sim {r['times']['sim']}; sim success {r['sim_success']} ({r['sim_stop']}) {'OK' if not bad else 'FAIL ' + str(bad)}",
              flush=True)
    out['pass'] = bool(ok_all)
    p = HERE / 'tests' / f"stop_vs_sim_{a.walker}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    p.write_text(json.dumps(out, indent=1, default=float) + '\n')
    print(('STOP PARITY PASS ' if ok_all else 'STOP PARITY FAIL ') + str(p))
    sys.exit(0 if ok_all else 1)


if __name__ == '__main__':
    main()
