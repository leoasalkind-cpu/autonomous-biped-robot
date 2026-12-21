#!/usr/bin/env python3
"""Export a V19 presentation SESSION bundle (type v19_session, bluebot_deploy/session.py). MAC ONLY.

    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python experiments/physical_campaign/export_session_walker.py --all      # every V19 bundle below
    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python experiments/physical_campaign/export_session_walker.py v19_sess_v3late

One bundle = walk residual + S_hybrid_res stop residual + turn residual + the turn settings it was evaluated with in Night V19
(turn_90_v4 env4.Pres4Env: profile, arc command, K3 finish, turn_stop_policy). Base / startup / normalisation = the deployed V13 bundles' files
(identical in every V13-family bundle; checked). The stop block / handoff must equal the deployed v17_stop_hres_3500k bundle and the
simulator's (checked). Open-loop check of every exported residual against its SB3 checkpoint on a simulated presentation sequence
(walk -> STOP -> turn from rest -> walk-away -> STOP) and test vectors per residual. Refuses an existing destination.
"""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parents[2]
V13P = PKG / 'experiments' / 'walk_v13' / 'physical'
PI = V13P / 'pi_controller_ism330'
WALKERS = PI / 'artifacts' / 'walkers'
for p in (PKG / 'experiments' / 'walk_v10' / 'physical', PKG / 'experiments' / 'turn_models' / 'turn_90_v4' / 't4', PI):
    sys.path.insert(0, str(p))

R4 = PKG / 'experiments' / 'turn_models' / 'turn_90_v4' / 'runs'
W19 = PKG / 'experiments' / 'night_v19' / 'runs'
V192 = PKG / 'experiments' / 'walk_v19_2' / 'runs'
V3_ZIP = PKG / 'experiments' / 'turn_models' / 'turn_90_v3' / 'runs' / 'v3_20261205' / 'best' / 'ckpt_15418k.zip'
T17_ZIP = PKG / 'experiments' / 'night_v17' / 'runs' / 'v17_20261205' / 'T_signed' / 'checkpoints' / 'checkpoint_2500k.zip'
CLR_ZIP = PKG / 'experiments' / 'walk_v13' / 'runs' / 'v13_20261203' / 'CL_clearance' / 'checkpoints' / 'checkpoint_3500k.zip'
LATE = dict(profile='LATE', v_turn=0.015, tsp='turn')
# name: walk zip, turn zip, settings, what it is (the V19 final report's candidates; duplicates of the same weights are NOT exported twice)
BUNDLES = {
    'v19_sess_v3late': (CLR_ZIP, V3_ZIP, LATE, 'SELECTED: V13 CL clearance walk + V17 hybrid stop + V3 best 15418k turn, LATE 14 s profile, 0.015 m/s arc'),
    'v19_sess_t17p50': (CLR_ZIP, T17_ZIP, dict(profile='P50', v_turn=0.025, tsp='stop'),
                        'comparison: the existing-pieces turn (V17 T_signed 2500k half speed, minimum jerk 12 s, 0.025 m/s, K3 hybrid stop) from rest'),
    'v19_sess_v4m1049k': (CLR_ZIP, R4 / 'v4_20261206' / 'checkpoints' / 'ckpt_1049k.zip', LATE, 'comparison: V4 main lane ckpt_1049k (pooled-DEV best main checkpoint; also the pilot parent)'),
    'v19_sess_v4m4693k': (CLR_ZIP, R4 / 'v4_20261206' / 'checkpoints' / 'ckpt_4693k.zip', LATE, 'comparison: V4 main lane ckpt_4693k (DEV-32 best = runs/v4_20261206/best)'),
    'v19_sess_v4m7341k': (CLR_ZIP, R4 / 'v4_20261206' / 'checkpoints' / 'ckpt_7341k.zip', LATE, 'comparison: V4 main lane final ckpt_7341k'),
    'v19_sess_p1508k': (CLR_ZIP, R4 / 'v4p_slip_20261206' / 'checkpoints' / 'ckpt_1508k.zip', LATE, 'comparison: turn pilot (hold slide penalty x2) ckpt_1508k (pooled-DEV best)'),
    'v19_sess_p6338k': (CLR_ZIP, R4 / 'v4p_slip_20261206' / 'checkpoints' / 'ckpt_6338k.zip', LATE, 'comparison: turn pilot final / 64-gate best ckpt_6338k'),
    'v19_sess_w4000k': (W19 / 'w19_20261206' / 'C_L125' / 'checkpoints' / 'checkpoint_4000k.zip', V3_ZIP, LATE,
                        'comparison: walking child C_L125 checkpoint_4000k (lift +25 % lane, DEV best) with the selected turn'),
    'v19_sess_w6000k': (W19 / 'w19_20261206' / 'C_L125' / 'checkpoints' / 'checkpoint_6000k.zip', V3_ZIP, LATE, 'comparison: walking child final checkpoint_6000k with the selected turn'),
    'v19_sess_wp1000k': (W19 / 'w19p_lift_20261206' / 'C_L125' / 'checkpoints' / 'checkpoint_1000k.zip', V3_ZIP, LATE,
                         'comparison: walking pilot (lift credit x2) checkpoint_1000k with the selected turn'),
    # 2026-12-09 overnight V19.2 children (EXPERIMENTAL: missed the promotion rule) = the parent v19_sess_w6000k recipe (V3 turn, LATE, hybrid stop)
    # with ONLY the walking residual replaced by the DEV-selected checkpoint (copied, byte-identical, in runs/<arm>/best)
    'v19_2_straiter_4000k': (V192 / 'v192_straiter' / 'best' / 'v19_2_straiter_4000k.zip', V3_ZIP, LATE,
                             'EXPERIMENTAL V19.2 child (w_sym 0) 4000k of v19_sess_w6000k; stop / standing / restart / turn = the parent bundle'),
    'v19_2_straiter_sym_3000k': (V192 / 'v192_straiter_sym' / 'best' / 'v19_2_straiter_sym_3000k.zip', V3_ZIP, LATE,
                                 'EXPERIMENTAL V19.2 child (stance-share symmetry 0.05) 3000k of v19_sess_w6000k; stop / standing / restart / turn = the parent bundle'),
}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def build(name, force=False):
    import pickle
    import common4 as C4
    import seq4
    import v10_collect as V
    from env4 import CMD_FEATS, TURN_FEATS
    from stable_baselines3 import PPO
    wzip, tzip, S, doc = BUNDLES[name]
    dst = WALKERS / name
    if dst.exists():
        if not force:
            raise SystemExit(f'{dst} exists - not overwriting')
        shutil.rmtree(dst)
    for z in (wzip, tzip):
        vn = Path(str(z)[:-4] + '_vecnormalize.pkl')
        if vn.exists() and getattr(pickle.loads(vn.read_bytes()), 'norm_obs', False):
            raise SystemExit(f'refused: {z} normalises its observations')
    env = seq4.env_for(S['profile'], S['v_turn'])
    ref = WALKERS / 'v13_cl_clr_3500k'
    stopb = WALKERS / 'v17_stop_hres_3500k'
    out = V13P / 'work' / name
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for f in ('base_norm.npz', 'base_actor.npz', 'startup_actor.npz'):
        for other in (stopb, WALKERS / 'v17_turn_k3_2500k'):
            if sha(ref / f) != sha(other / f):
                raise SystemExit(f'{f} differs between {ref.name} and {other.name}')
        shutil.copy2(ref / f, out / f)
    pw, pt = PPO.load(str(wzip), device='cpu'), PPO.load(str(tzip), device='cpu')
    ps = PPO.load(str(C4.S_ZIP), device='cpu')
    if Path(wzip) == CLR_ZIP:
        shutil.copy2(ref / 'residual_actor.npz', out / 'walk_residual_actor.npz')          # the deployed, physically walked file
    else:
        V._mlp_npz(pw.policy, 116, out / 'walk_residual_actor.npz')
    shutil.copy2(stopb / 'residual_actor.npz', out / 'stop_residual_actor.npz')             # the deployed v17_stop_hres_3500k file
    V._mlp_npz(pt.policy, 125, out / 'turn_residual_actor.npz')
    sp = json.loads((stopb / 'controller.json').read_text())
    s15 = env.s15['stop']
    stop_sim = {k: float(s15['scripted_v1'][k]) for k in ('brake_decel', 'fade_s', 'blend_s', 'stand_kd_pitch', 'stand_limit', 'settle_gyro', 'settle_qd',
                                                          'settle_avg_s', 'settle_hold_s')}
    stop_sim['k_learn_stand'] = float(s15['k_learn_stand'])
    if stop_sim != sp['stop']:
        raise SystemExit(f'simulator stop block {stop_sim} != deployed v17_stop_hres_3500k {sp["stop"]}')
    St = C4.K1_STOP
    ho = {'kind': St['trigger']['kind'], 'delay_s': float(St['trigger']['delay_s']), 'handoff_s': float(St['handoff_s']), 'k_post': float(St['k_post'])}
    if ho != sp['handoff']:
        raise SystemExit(f'simulator handoff {ho} != deployed {sp["handoff"]}')
    T = env.t17
    prof = C4.PROFILES[S['profile']]
    spec = {'type': 'v19_session', 'name': name, 'doc': doc, 'k_startup': float(env.k_s), 'k8': float(env.k8), 'window_s': [1.5, 2.5],
            'inputs': 'walk residual 116; stop residual 121 = 116 + 5 stop inputs; turn residual 125 = 116 + 5 stop + 4 turn inputs',
            'walk_v_cmd': 0.025, 'stop': stop_sim, 'handoff': ho,
            'turn': {'turn_rate_dps': float(T['turn_rate_dps']), 'lead_deg': float(T['lead_deg']), 'min_rate_dps': float(T['min_rate_dps']),
                     'extra_s': float(T['extra_s']), 'v_cmd': float(S['v_turn']),
                     'profile': ({'kind': 'late', 'T1': prof['T1'], 'T2': prof['T2'], 'slow_deg': prof['slow_deg']} if prof['kind'] == 'late'
                                 else {'kind': 'minjerk'}), 'profile_name': S['profile'], 'profile_T_s': C4.profile_T(prof)},
            'finish': {k: float(C4.K3['fin'][k]) for k in ('win_s', 'tol_deg', 'rate_dps', 'bias_deg', 'hold_s', 'kp', 'ki', 'clamp_deg')},
            'turn_stop_policy': S['tsp'],
            'sources': {'walk': {'zip': str(Path(wzip).relative_to(PKG)), 'sha256': sha(wzip)}, 'turn': {'zip': str(Path(tzip).relative_to(PKG)), 'sha256': sha(tzip)},
                        'stop': {'zip': str(Path(C4.S_ZIP).relative_to(PKG)), 'sha256': sha(C4.S_ZIP)}}}
    (out / 'controller.json').write_text(json.dumps(spec, indent=1) + '\n')
    import importlib
    import bluebot_deploy.session as SS
    importlib.reload(SS)
    npc = SS.SessionComposite(out)
    # open-loop residual check on a simulated sequence (native SB3 drivers)
    seq = seq4.presentation_seq(+1, t_stop=5.0, hold=2.0, walk2=4.0, second_turn=True)
    cand = {'turn': 'X', 'walker': 'Wx', 'stop': 'S17'}
    for s in seq:
        s['walk_drv'], s['stop_drv'] = (('Wx', 'S17') if s['kind'] == 'walkstop' else ('X', 'S17' if S['tsp'] == 'stop' else 'X'))
    del cand
    c15 = C4.C17.cfg15()
    env.set_eval('v7_cad', c15['robot']['mass_kg'], 'pi', 0.9, trace=False)
    env.set_cmd(0.025)
    env.set_push(None)
    env.set_sequence(seq)
    obs, _ = env.reset(seed=19_190_001)
    pols = {'Wx': pw, 'S17': ps, 'X': pt}
    worst = {'walk': 0.0, 'stop': 0.0, 'turn': 0.0}
    vec = {'walk': ([], []), 'stop': ([], []), 'turn': ([], [])}
    nets = {'walk': npc.res_walk, 'stop': npc.res_stop, 'turn': npc.res_turn}
    while True:
        d = env.driver()
        if d == 'Wx':
            x, k = np.delete(obs, CMD_FEATS), 'walk'
        elif d == 'S17':
            x, k = np.delete(obs, TURN_FEATS), 'stop'
        else:
            x, k = obs, 'turn'
        a = pols[d].predict(x[None], deterministic=True)[0][0]
        n_in = {'walk': 116, 'stop': 121, 'turn': 125}[k]
        ev = np.clip(nets[k](np.asarray(x[:n_in], float)), -1, 1)
        worst[k] = max(worst[k], float(np.abs(ev - a).max()))
        if len(vec[k][0]) < 300:
            vec[k][0].append(np.asarray(x[:n_in], float))
            vec[k][1].append(ev)
        obs, _, term, trunc, info = env.step(a)
        if term or trunc:
            break
    if max(worst.values()) > 1e-5:
        raise SystemExit(f'open-loop residuals differ from the checkpoints: {worst}')
    np.savez(out / 'test_vectors.npz', **{f'x_{k}': np.array(v[0]) for k, v in vec.items()}, **{f'e_{k}': np.array(v[1]) for k, v in vec.items()})
    segs = info['seq4']['segs']
    ver = {'walker': name, 'bundle_sha256': npc.bundle_sha256, 'open_loop_max_action_diff': worst,
           'sim_sequence': [{k: s.get(k) for k in ('kind', 'angle', 'stop', 'standing', 'settle_s', 'turn_strict', 'final_err_deg', 'advance_m')} for s in segs],
           'npz': {f.name: sha(f) for f in sorted(out.glob('*.npz'))}, 'sources': spec['sources']}
    (V13P / 'work' / f'{name}.verify.json').write_text(json.dumps(ver, indent=1, default=float) + '\n')
    shutil.copytree(out, dst)
    cfg = json.loads((ref / 'deploy_config.json').read_text())
    cfg.update(source_run=spec['sources']['turn']['zip'], model_sha256=spec['sources']['turn']['sha256'], walker=name, session_walker=True,
               selection=doc, walk_model_sha256=spec['sources']['walk']['sha256'], stop_model_sha256=spec['sources']['stop']['sha256'])
    (dst / 'deploy_config.json').write_text(json.dumps(cfg, indent=1) + '\n')
    print(json.dumps({'walker': name, 'bundle_sha256': npc.bundle_sha256, 'open_loop_max_action_diff': worst, 'segments': ver['sim_sequence']}, default=float),
          flush=True)
    return ver


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('names', nargs='*')
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--force', action='store_true', help='replace an existing (not yet deployed) bundle')
    a = ap.parse_args()
    names = list(BUNDLES) if a.all else a.names
    for n in names:
        build(n, a.force)


if __name__ == '__main__':
    main()
