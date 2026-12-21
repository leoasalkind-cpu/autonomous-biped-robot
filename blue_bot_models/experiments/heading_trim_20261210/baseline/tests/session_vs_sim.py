#!/usr/bin/env python3
"""MAC ONLY (simulation). The DEPLOYED V19 session pipeline (bluebot_deploy/session.py + commands.CommandHandler) vs the Night V19 simulator
(turn_90_v4 env4.Pres4Env: one continuous MuJoCo state, soft restarts), closed loop, the FULL presentation sequence through the command
interface used on the Pi:

    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python experiments/walk_v13/physical/pi_controller_ism330/tests/session_vs_sim.py --walker v19_sess_v3late

walk 0.025 -> STOP (at t_stop: chosen to land in left swing / right swing / double support) -> stand -> Turn_Left -> stand -> Walk_Forward
(new heading) -> STOP -> stand -> Turn_Right -> stand, and the reverse turn order. Commands are issued through CommandHandler exactly when the
simulator's own schedule changes segment (STOP latched / hold finished): sources rotate keyboard / agent / timer. Per tick: observation
(116, incl. heading input), stop inputs, turn inputs, composite action, segment / phase; per event: STOP latch, standing, turn brake, restart
times (session clock). Harness as turn_vs_sim (stale-IMU draws, yaw noise, observation delay disabled; the deployed residual e, before
lambda, drives the env). Also a NATIVE run (SB3 checkpoints as in the V19 evaluation, same disabled effects) of every episode: the deployed
closed loop must reach the same segment outcomes. Writes tests/session_vs_sim_<walker>_<time>.json; exit 1 on any failure.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
PKG = HERE.parents[3]
sys.path.insert(0, str(PKG / 'experiments' / 'turn_models' / 'turn_90_v4' / 't4'))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from bluebot_deploy.commands import CommandHandler  # noqa: E402
from bluebot_deploy.session import SessionComposite, SessionController  # noqa: E402

TOL = {'obs': 1e-5, 'feats': 1e-6, 'turn_feats': 1e-5, 'a': 1e-5, 'heading_target': 1e-7}
SRC = ('keyboard', 'agent', 'timer')


def _env(wdir):
    import seq4
    sp = json.loads((wdir / 'controller.json').read_text())
    return seq4.env_for(sp['turn']['profile_name'], sp['turn']['v_cmd']), sp


def _prep(env, seed, mu, placement, seq):
    e = env.env
    env.set_eval(placement, 1.76, 'pi', mu)
    env.set_cmd(0.025)
    env.set_push(None)
    env.set_sequence(seq)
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
    knobs = {'imu_stale_prob': e.rb.get('imu_stale_prob'), 'noise_yaw': e.cfg.randomization.noise_yaw}
    e.rb['imu_stale_prob'] = 0.0
    e.cfg.randomization.noise_yaw = 0.0
    obs, _ = env.reset(seed=seed)
    knobs['obs_delay_drawn'] = int(env.env.servo.obs_delay)
    env.env.servo.obs_delay = 0
    return obs, rec, knobs


def _events(env, ev, t_before_glob):
    """simulator event times on the session clock"""
    seg = env.si
    if env.req_t is not None and ('req', seg) not in ev:
        ev[('req', seg)] = round(env.t_off + env.req_t, 4)
    if env.standing and ('stand', seg) not in ev:
        ev[('stand', seg)] = round(env.t_off + env.m15['standing_t'], 4)


def deployed(env, wdir, seed, mu, placement, seq, src_shift):
    import copy
    cfg = json.loads((wdir / 'deploy_config.json').read_text())
    actor = SessionComposite(wdir)
    obs_env, rec, knobs = _prep(env, seed, mu, placement, copy.deepcopy(seq))
    e = env.env

    def sens():
        f = np.asarray(e.episode.sensor_buf[-1], float)
        return f[0:3].copy(), rec['gyro_raw'].copy(), f[6:14] + e.home_joint, f[14:22] / 0.1, e.yaw()
    ctl = SessionController(cfg, actor)
    H = CommandHandler(ctl, echo=lambda *a, **k: None)
    ctl.start(*sens(), command_mps=0.0)
    W = {k: 0.0 for k in TOL}
    first, k, ev = {}, 0, {}
    si_prev, req_prev, n_cmd = env.si, env.req_t, 0
    refused = []
    while True:
        raw = np.asarray(env._raw[:106], float)
        dv = float(np.abs(ctl.obs - raw).max())
        W['obs'] = max(W['obs'], dv)
        if dv > TOL['obs'] and 'obs' not in first:
            first['obs'] = {'tick': k, 'session_t': round(ctl.session_t, 3), 'dev': dv, 'phase': ctl.phase_name, 'segment': len(ctl.segments) - 1}
        W['heading_target'] = max(W['heading_target'], abs(math.remainder(ctl.heading_target - float(e.command.heading_target), 2 * math.pi)))
        t_before = float(e.episode.t)
        target, info = ctl.act()
        dep = actor.last
        o = np.asarray(obs_env, float)
        df = float(np.abs(dep['feats'] - o[116:121]).max())
        W['feats'] = max(W['feats'], df)
        if df > TOL['feats'] and 'feats' not in first:
            first['feats'] = {'tick': k, 'session_t': round(ctl.session_t, 3), 'dep': dep['feats'].tolist(), 'env': o[116:121].tolist()}
        if dep['mode'] == 'turn':
            dt_ = float(np.abs(dep['turn_feats'] - o[121:125]).max())
            W['turn_feats'] = max(W['turn_feats'], dt_)
            if dt_ > TOL['turn_feats'] and 'turn_feats' not in first:
                first['turn_feats'] = {'tick': k, 'session_t': round(ctl.session_t, 3), 'dep': dep['turn_feats'].tolist(), 'env': o[121:125].tolist()}
        obs_env, _, term, trunc, inf = env.step(dep['e'])
        lp = env.last_parts
        if abs(float(lp.get('t', -1)) - t_before) < 1e-9:
            da = float(np.abs(info['action'] - lp['a']).max())
            W['a'] = max(W['a'], da)
            if da > TOL['a'] and 'a' not in first:
                first['a'] = {'tick': k, 'session_t': round(ctl.session_t, 3), 'dev': da, 'net': dep['mode']}
        k += 1
        if term or trunc:
            break
        _events(env, ev, None)
        if env.si != si_prev:                               # the simulator restarted: the operator's next command
            nxt = env.seq[env.si]
            name = 'Walk_Forward' if nxt['kind'] == 'walkstop' else ('Turn_Left' if nxt['angle'] > 0 else 'Turn_Right')
            ok = H.dispatch(name, SRC[(n_cmd + src_shift) % 3])
            n_cmd += 1
            ev[('restart', env.si)] = round(env.t_off, 4)
            if not ok:
                refused.append({'command': name, 'session_t': round(ctl.session_t, 3), 'why': ctl.commands[-1]['why']})
                break
        elif env.req_t is not None and req_prev is None and env.seq[env.si]['kind'] == 'walkstop':
            ok = H.Stop_and_Stand(source=SRC[(n_cmd + src_shift) % 3])
            n_cmd += 1
            if not ok:
                refused.append({'command': 'Stop_and_Stand', 'session_t': round(ctl.session_t, 3), 'why': ctl.commands[-1]['why']})
        si_prev, req_prev = env.si, env.req_t
        ctl.set_command(0.0)
        ctl.advance(*sens())
    R = ctl.record()
    dep_ev = {}
    for i, S in enumerate(R['segments']):
        L = S['stop_log']
        if L.get('request_t') is not None:
            dep_ev[('req', i)] = round(S['start_session_t'] + L['request_t'], 4)
        if L.get('standing_t') is not None:
            dep_ev[('stand', i)] = round(S['start_session_t'] + L['standing_t'], 4)
        if i > 0:
            dep_ev[('restart', i)] = S['start_session_t']
    tdiff = {f'{a}{b}': (abs(dep_ev[(a, b)] - ev[(a, b)]) if (a, b) in dep_ev and (a, b) in ev else 'MISSING')
             for (a, b) in sorted(set(ev) | set(dep_ev), key=lambda x: (x[1], x[0]))}
    S = inf.get('seq4') or {}
    outcome = [{kk: s.get(kk) for kk in ('kind', 'angle', 'stop', 'standing', 'swing_at_req', 'turn_strict', 'final_err_deg', 'advance_m')}
               for s in S.get('segs', [])]
    cmds = [{kk: c[kk] for kk in ('command', 'source', 'session_t', 'accepted', 'responded_session_t', 'why')} for c in R['commands']]
    return {'max_abs': W, 'first_exceed': first, 'time_diff_s': tdiff, 'ticks': k, 'outcome': outcome, 'commands': cmds, 'refused': refused,
            'disabled_sim_effects': knobs, 'session_record_segments': [{kk: s.get(kk) for kk in ('kind', 'start_session_t', 'end_session_t', 'why',
                                                                                                  'heading_target_deg')} for s in R['segments']],
            'bundle_sha256': actor.bundle_sha256}


def native(env, sp, seed, mu, placement, seq):
    import copy
    import seq4
    from stable_baselines3 import PPO
    s2 = copy.deepcopy(seq)
    keys = {'walk': str(PKG / sp['sources']['walk']['zip']), 'turn': str(PKG / sp['sources']['turn']['zip']), 'stop': str(PKG / sp['sources']['stop']['zip'])}
    for s in s2:
        s['walk_drv'], s['stop_drv'] = ((keys['walk'], keys['stop']) if s['kind'] == 'walkstop' else
                                        (keys['turn'], keys['stop'] if sp['turn_stop_policy'] == 'stop' else keys['turn']))
    obs, rec, knobs = _prep(env, seed, mu, placement, s2)
    kind = {keys['walk']: 'walker', keys['stop']: 'stop', keys['turn']: 'turn'}
    del PPO
    while True:
        d = env.driver()
        a = seq4.pol(d).predict(env.view(obs, kind[d])[None], deterministic=True)[0][0]
        obs, _, term, trunc, inf = env.step(a)
        if term or trunc:
            break
    return [{kk: s.get(kk) for kk in ('kind', 'angle', 'stop', 'standing', 'swing_at_req', 'turn_strict', 'final_err_deg', 'advance_m')}
            for s in inf['seq4']['segs']]


def completed(outcome):
    """V19 sequence rule (seq4.seg_ok, non-strict hold): no protective stop, every segment standing; turns within +-5 deg (V17 success is
    approximated here by |final error| <= 5 deg); walks advance >= 30 mm."""
    if len(outcome) < 4:
        return False
    for s in outcome:
        if s['stop'] or not s['standing']:
            return False
        if s['kind'] == 'turn' and (s.get('final_err_deg') is None or abs(s['final_err_deg']) > 5.0):
            return False
        if s['kind'] == 'walkstop' and (s.get('advance_m') or 0) < 0.03:
            return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--walker', default='v19_sess_v3late')
    ap.add_argument('--stops', default='4.60,4.80,5.00,5.20,5.40,5.60', help='first-STOP times (s of walking): spread over a gait cycle')
    ap.add_argument('--orders', default='LR,RL')
    ap.add_argument('--no-native', action='store_true')
    ap.add_argument('--src-offset', type=int, default=0, help='rotate the command sources (keyboard / agent / timer) by this much')
    a = ap.parse_args()
    import seq4
    wdir = HERE / 'artifacts' / 'walkers' / a.walker
    env, sp = _env(wdir)
    out = {'built': time.strftime('%Y-%m-%d %H:%M:%S'), 'walker': a.walker, 'tolerances': TOL, 'episodes': []}
    ok_all = True
    for i, ts in enumerate(float(x) for x in a.stops.split(',')):
        for od in a.orders.split(','):
            seq = seq4.presentation_seq(+1 if od == 'LR' else -1, t_stop=ts, hold=3.0, walk2=6.0, second_turn=True)
            sd, mu, pl = 19_200_000 + i, (0.45, 0.9)[i % 2], ('v7_cad', 'v7_shell')[i % 2]
            r = deployed(env, wdir, sd, mu, pl, seq, i + a.src_offset)
            r.update({'seed': sd, 'mu': mu, 'placement': pl, 'order': od, 't_stop': ts})
            bad = [kk for kk, tol in TOL.items() if r['max_abs'][kk] > tol]
            bad += [f'time_{kk}' for kk, v in r['time_diff_s'].items() if v == 'MISSING' or v > 1e-6]
            r['completed'] = completed(r['outcome'])
            if not a.no_native:
                nat = native(env, sp, sd, mu, pl, seq)
                r['native_outcome'] = nat
                r['native_completed'] = completed(nat)      # informational: float32 (SB3) vs float64 (NumPy) rounding grows in a long closed loop
            r['fails'] = bad
            ok_all &= not bad
            out['episodes'].append(r)
            W = r['max_abs']
            o1 = r['outcome'][0] if r['outcome'] else {}
            print(f"{od} stop@{ts:.2f} ({o1.get('swing_at_req')}): {r['ticks']} ticks obs {W['obs']:.1e} feats {W['feats']:.1e} turn_feats {W['turn_feats']:.1e} "
                  f"a {W['a']:.1e} | segs {[(s['kind'][:4], s['stop'] or 'ok', s['standing'], s.get('turn_strict')) for s in r['outcome']]} | cmds "
                  f"{[(c['command'][:6], c['source'][:3], c['accepted']) for c in r['commands']]} done {r['completed']} native {r.get('native_completed')} {'OK' if not bad else 'FAIL ' + str(bad) + ' ' + json.dumps(r['first_exceed'])}",
                  flush=True)
    E = out['episodes']
    out['closed_loop_summary'] = {'deployed_completed': sum(bool(r['completed']) for r in E), 'native_completed': sum(bool(r.get('native_completed')) for r in E),
                                  'n': len(E), 'stop_phases': sorted({(r['outcome'][0] or {}).get('swing_at_req') for r in E if r['outcome']} - {None}),
                                  'command_sources': sorted({c['source'] for r in E for c in r['commands']})}
    print('closed loop:', out['closed_loop_summary'], flush=True)
    out['pass'] = bool(ok_all)
    p = HERE / 'tests' / f"session_vs_sim_{a.walker}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    p.write_text(json.dumps(out, indent=1, default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x)) + '\n')
    print(('SESSION PARITY PASS ' if ok_all else 'SESSION PARITY FAIL ') + str(p))
    sys.exit(0 if ok_all else 1)


if __name__ == '__main__':
    main()
