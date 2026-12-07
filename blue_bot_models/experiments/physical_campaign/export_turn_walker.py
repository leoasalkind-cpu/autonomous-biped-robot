#!/usr/bin/env python3
"""Export the V17 turn with the V18 K3 finish as Pi walker v17_turn_k3_2500k (bundle type v17_turn). MAC ONLY.

    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python experiments/physical_campaign/export_turn_walker.py

T_signed checkpoint_2500k (from v13_cl_str_4000k) -> residual_actor.npz (125 inputs); S_hybrid_res checkpoint_3500k -> stop_residual_actor.npz
(121 inputs, the residual of the deployed v17_stop_hres_3500k). Settings: V17 turn block (turn_rate, lead, min_rate, extra_s) and the V18 frozen
'K3_PI+hybrid_stop' variant (runs/turn/fresh_variants.json): closed-loop PI finish + hybrid stop with the fixed 0.8 s delay. Base / startup
from the training env's frozen modules. Open-loop check of both residuals vs the SB3 policies on a simulated left and right 90 deg turn.
deploy_config.json = v13_cl_str_4000k's (shared reference) with identity fields replaced. Refuses if the destination exists.
"""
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
NAME = 'v17_turn_k3_2500k'
SCALE = 1.0                                       # angular-speed scale of the V17 heading profile (turn_rate_dps and min_rate_dps)

RUN17 = PKG / 'experiments' / 'night_v17' / 'runs' / 'v17_20261205'
T_STEM = RUN17 / 'T_signed' / 'checkpoints' / 'checkpoint_2500k'
S_STEM = RUN17 / 'S_hybrid_res' / 'checkpoints' / 'checkpoint_3500k'
K3_FILE = PKG / 'experiments' / 'v18_followups' / 'runs' / 'turn' / 'fresh_variants.json'
for p in (PKG / 'experiments' / 'walk_v10' / 'physical', PKG / 'experiments' / 'walk_v10' / 'v10', PKG / 'experiments' / 'night_v17' / 'n17',
          PKG / 'experiments' / 'v18_followups' / 'f18', PKG / 'experiments' / 'stop_and_stand_v15' / 's15', PI):
    sys.path.insert(0, str(p))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def build_env(scale=None):
    import torch as th
    th.set_num_threads(1)
    import common17 as C17
    import turn18 as T18
    K3 = json.loads(K3_FILE.read_text())['K3_PI+hybrid_stop']
    cfg = C17.load_config(T18.CFG17)
    cfg_d = C17.cfg_d_turn(cfg)
    sc = SCALE if scale is None else float(scale)
    t17 = cfg_d['robust']['v10']['t17']
    t17['turn_rate_dps'] = float(t17['turn_rate_dps']) * sc            # the same profile scaling as turn_90_v3 env3.Turn3Env
    t17['min_rate_dps'] = float(t17['min_rate_dps']) * sc
    env = T18.TurnFinish(cfg_d, K3['fin'], K3['stop'])
    C17.push_state(env)
    return env, K3


def check_mask(pol, n):
    sd = pol.state_dict()
    for k in [k for k in sd if k.endswith('.mask')]:
        m = sd[k].numpy()
        if m.ndim == 1 and (not np.all(m[:n] == 1) or np.any(m[n:] != 0)):
            raise SystemExit(f'refused: actor mask {k} is not exactly inputs 0..{n - 1}')


def main():
    dst = WALKERS / NAME
    if dst.exists():
        raise SystemExit(f'{dst} exists - not overwriting')
    import pickle
    import v10_collect as V
    from stable_baselines3 import PPO
    env, K3 = build_env()
    T17 = env.t17
    if T17.get('feed_cwz'):
        raise SystemExit('refused: the turn feeds the yaw-rate command input (not ported)')
    for stem in (T_STEM, S_STEM):
        if getattr(pickle.loads(Path(str(stem) + '_vecnormalize.pkl').read_bytes()), 'norm_obs', False):
            raise SystemExit(f'refused: {stem.name} normalises its observations')
    pt, ps = PPO.load(str(T_STEM) + '.zip', device='cpu'), PPO.load(str(S_STEM) + '.zip', device='cpu')
    check_mask(pt.policy, 125)
    check_mask(ps.policy, 121)
    out = V13P / 'work' / NAME
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    bvn = env.base.vn
    np.savez(out / 'base_norm.npz', mean=bvn.obs_rms.mean, var=bvn.obs_rms.var, clip_obs=np.array(bvn.clip_obs), epsilon=np.array(bvn.epsilon))
    V._mlp_npz(env.base.model.policy, 106, out / 'base_actor.npz')
    V._mlp_npz(env.su.model.policy, 116, out / 'startup_actor.npz')
    V._mlp_npz(pt.policy, 125, out / 'residual_actor.npz')
    V._mlp_npz(ps.policy, 121, out / 'stop_residual_actor.npz')
    S = env.s15['stop']
    stop = {k: float(S['scripted_v1'][k]) for k in ('brake_decel', 'fade_s', 'blend_s', 'stand_kd_pitch', 'stand_limit', 'settle_gyro', 'settle_qd',
                                                    'settle_avg_s', 'settle_hold_s')}
    stop['k_learn_stand'] = float(S['k_learn_stand'])
    St = K3['stop']
    spec = {'type': 'v17_turn', 'k_startup': float(env.k_s), 'k8': float(env.k8), 'window_s': [1.5, 2.5],
            'inputs': 'turn residual 125 = walker 116 + 5 stop inputs + [turn active, A / 90 deg, sin(yaw - final heading), progress]; '
                      'stop residual 121 = walker 116 + 5 stop inputs',
            'stop': stop, 'handoff': {'kind': St['trigger']['kind'], 'delay_s': float(St['trigger']['delay_s']), 'handoff_s': float(St['handoff_s']),
                                      'k_post': float(St['k_post'])},
            'turn': {k: float(T17[k]) for k in ('turn_rate_dps', 'lead_deg', 'min_rate_dps', 'extra_s')},   # env already scaled
            'profile_scale': SCALE,
            'finish': {k: float(K3['fin'][k]) for k in ('win_s', 'tol_deg', 'rate_dps', 'bias_deg', 'hold_s', 'kp', 'ki', 'clamp_deg')},
            'variant': 'V18 K3_PI+hybrid_stop', 'walking_parent': 'v13_cl_str_4000k',
            'source_zip': str(Path(str(T_STEM) + '.zip').relative_to(PKG)), 'source_zip_sha256': sha(str(T_STEM) + '.zip'),
            'stop_source_zip': str(Path(str(S_STEM) + '.zip').relative_to(PKG)), 'stop_source_zip_sha256': sha(str(S_STEM) + '.zip')}
    if K3['stop']['kind'] != 'hybrid' or K3['fin']['kind'] != 'closed':
        raise SystemExit(f'unexpected K3 variant {K3}')
    (out / 'controller.json').write_text(json.dumps(spec, indent=1) + '\n')
    from bluebot_deploy.turn import TurnComposite
    npc = TurnComposite(out)
    TF = list(range(121, 125))
    worst, X, Y, res = {'turn': 0.0, 'stop': 0.0}, [], [], {}
    for ang in (90.0, -90.0):
        env.set_eval('v7_cad', 1.76, 'pi', 0.9)
        env.set_cmd(0.025)
        env.set_push(None)
        env.set_turn({'t_cmd': 3.0, 'angle_deg': ang, 'hold': 5.0})
        obs, _ = env.reset(seed=18_200_001)
        while True:
            if env.req_t is not None:
                x = np.delete(obs, TF)[:121]
                a = ps.predict(np.delete(obs, TF)[None], deterministic=True)[0][0]
                ev, k = np.clip(npc.res_stop(np.asarray(x, float)), -1, 1), 'stop'
            else:
                x = obs[:125]
                a = pt.predict(obs[None], deterministic=True)[0][0]
                ev, k = np.clip(npc.res_turn(np.asarray(x, float)), -1, 1), 'turn'
            worst[k] = max(worst[k], float(np.abs(ev - a).max()))
            if k == 'turn' and len(X) < 600:
                X.append(np.asarray(x, float))
                Y.append(ev)
            obs, _, term, trunc, info = env.step(a)
            if term or trunc:
                break
        t = info['v9'].get('t17') or {}
        res[ang] = {'final_err_deg': t.get('final_err_deg'), 'result': (t.get('result') or {}).get('success'),
                    'strict': (t.get('result') or {}).get('strict_hold_success'), 'stop_req_t': t.get('stop_req_t'), 'protective': info['v9'].get('stop')}
    np.savez(out / 'test_vectors.npz', x=np.array(X), e=np.array(Y))
    if max(worst.values()) > 1e-5:
        raise SystemExit(f'open-loop residuals differ from the checkpoints: {worst}')
    ver = {'walker': NAME, 'open_loop_max_action_diff': worst, 'sim_episodes': res, 'K3': K3,
           'zips': {'turn': spec['source_zip_sha256'], 'stop': spec['stop_source_zip_sha256']}, 'npz': {f.name: sha(f) for f in sorted(out.glob('*.npz'))}}
    (V13P / 'work' / f'{NAME}.verify.json').write_text(json.dumps(ver, indent=1, default=float) + '\n')
    shutil.copytree(out, dst)
    cfg = json.loads((WALKERS / 'v13_cl_str_4000k' / 'deploy_config.json').read_text())
    cfg.update(source_run=str(T_STEM.relative_to(PKG)), model_sha256=spec['source_zip_sha256'], vecnormalize_sha256=sha(str(T_STEM) + '_vecnormalize.pkl'),
               selection='V17 T_signed checkpoint_2500k + V18 K3 finish (PI heading correction, S_hybrid_res stop with 0.8 s handoff)', walker=NAME,
               turn_walker=True, stop_model_sha256=spec['stop_source_zip_sha256'])
    (dst / 'deploy_config.json').write_text(json.dumps(cfg, indent=1) + '\n')
    print(json.dumps({'walker': NAME, 'bundle_sha256': npc.bundle_sha256, 'open_loop_max_action_diff': worst, 'sim_episodes': res,
                      'zips': ver['zips']}, indent=1, default=float))


if __name__ == '__main__':
    if len(sys.argv) > 2:                         # e.g. export_turn_walker.py v17_turn_k3_2500k_p50 0.5 (same weights, slower profile)
        NAME, SCALE = sys.argv[1], float(sys.argv[2])
    main()
