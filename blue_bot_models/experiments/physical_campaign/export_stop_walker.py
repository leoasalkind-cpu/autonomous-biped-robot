#!/usr/bin/env python3
"""Export a Stop_and_Stand() checkpoint (V15 learner or V17 hybrid) into the Pi launcher's 'v15_stop' bundle layout. MAC ONLY.

    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python experiments/physical_campaign/export_stop_walker.py v17_stop_hres_3500k
    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python experiments/physical_campaign/export_stop_walker.py v15_stop_clr_4000k

Candidates (fixed here, not free arguments):
  v17_stop_hres_3500k  V17 S_hybrid_res checkpoint_3500k (from v15_v13_straight final 4000k <- v13_cl_str_4000k), V18 trigger:
                       fixed 0.8 s delay, handoff 0.3 s to k_post 0.15
  v15_stop_clr_4000k   V15 v15_v14_clearance final checkpoint_4000k (<- V14 Lane B checkpoint_2000k = v14_b_clr_2000k), no handoff

Writes walk_v13/physical/work/<name>/ (npz, controller.json, test_vectors.npz) + <name>.verify.json, then
pi_controller_ism330/artifacts/walkers/<name>/ = those files + deploy_config.json = the WALKING parent's deployed deploy_config with only
the identity fields replaced. Base / startup networks come from the training env's own frozen modules (exactly as the walkers);
the residual from the zip with its 121 actor inputs. Refuses if the destination exists.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parents[2]
V13P = PKG / 'experiments' / 'walk_v13' / 'physical'
WORK = V13P / 'work'
PI = V13P / 'pi_controller_ism330'
WALKERS = PI / 'artifacts' / 'walkers'
for p in (PKG / 'experiments' / 'walk_v10' / 'physical', PKG / 'experiments' / 'walk_v10' / 'v10', PKG / 'experiments' / 'night_v17' / 'n17',
          PKG / 'experiments' / 'v18_followups' / 'f18', PKG / 'experiments' / 'stop_and_stand_v15' / 's15', PI):
    sys.path.insert(0, str(p))

S15 = 'experiments/stop_and_stand_v15/runs/s15_20261204'
CANDIDATES = {
    'v17_stop_hres_3500k': {
        'stem': 'experiments/night_v17/runs/v17_20261205/S_hybrid_res/checkpoints/checkpoint_3500k',
        'walking_parent': 'v13_cl_str_4000k', 'arm': 'S_hybrid_res', 'kind': 'v17',
        'handoff': {'kind': 'delay', 'delay_s': 0.8},                      # V18 frozen trigger 'delay0.8' (recommended)
        'selection': 'V17 S_hybrid_res checkpoint_3500k (hybrid stop, k_post 0.15) with the V18 fixed 0.8 s handoff delay'},
    'v15_stop_clr_4000k': {
        'stem': f'{S15}/v15_v14_clearance/checkpoints/checkpoint_4000k',
        'walking_parent': 'v14_b_clr_2000k', 'kind': 'v15', 'handoff': None,
        'selection': 'V15 v15_v14_clearance final checkpoint_4000k (V14 Lane B checkpoint_2000k parent), V15 stop, no handoff'},
}
PARENT_STEMS = {'v13_cl_str_4000k': 'experiments/walk_v13/runs/v13_20261203/CL_straight/checkpoints/checkpoint_4000k',
                'v14_b_clr_2000k': 'experiments/walk_v14/runs/v14_20261204/B_clearance/checkpoints/checkpoint_2000k'}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def build_env(c):
    """the training / evaluation environment of this checkpoint (learner mode, 121-input actor)."""
    import torch as th
    th.set_num_threads(1)
    if c['kind'] == 'v17':
        import common17 as C17
        from stop18 import TriggerStop, CFG17
        cfg = C17.load_config(CFG17)
        env = TriggerStop(C17.cfg_d_stop(cfg, c['arm']), {'kind': 'delay', 'delay_s': c['handoff']['delay_s']})
        C17.push_state(env)
        return env, env.h17
    import common15 as C15
    from env_s15 import V15Env
    cfg = C15.load_config(PKG / S15 / 'config_used.json')
    env = V15Env(C15.cfg_d_for(cfg, PARENT_STEMS[c['walking_parent']]), mode='learner')
    C15.push_state(env)
    return env, None


def main():
    name = sys.argv[1]
    c = CANDIDATES[name]
    stem = PKG / c['stem']
    dst = WALKERS / name
    if dst.exists():
        raise SystemExit(f'{dst} exists - not overwriting')
    import pickle
    import v10_collect as V
    from stable_baselines3 import PPO
    env, h17 = build_env(c)
    vn = pickle.loads(Path(str(stem) + '_vecnormalize.pkl').read_bytes())
    if getattr(vn, 'norm_obs', False):
        raise SystemExit('refused: the checkpoint normalises its observations (the composite residual reads raw inputs)')
    model = PPO.load(str(stem) + '.zip', device='cpu')
    pol = model.policy
    n_act = int(pol.actor_obs_dim) if hasattr(pol, 'actor_obs_dim') else int(pol.policy_kwargs.get('actor_obs_dim', 0)) if hasattr(pol, 'policy_kwargs') else None
    sd = pol.state_dict()
    masks = [k for k in sd if k.endswith('.mask')]
    for k in masks:                                             # the actor sees only inputs 0..120
        m = sd[k].numpy()
        if m.ndim == 1 and (not np.all(m[:121] == 1) or np.any(m[121:] != 0)):
            raise SystemExit(f'refused: actor mask {k} is not exactly inputs 0..120')
    out = WORK / name
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    bvn = env.base.vn
    np.savez(out / 'base_norm.npz', mean=bvn.obs_rms.mean, var=bvn.obs_rms.var, clip_obs=np.array(bvn.clip_obs), epsilon=np.array(bvn.epsilon))
    V._mlp_npz(env.base.model.policy, 106, out / 'base_actor.npz')
    V._mlp_npz(env.su.model.policy, 116, out / 'startup_actor.npz')
    V._mlp_npz(pol, 121, out / 'residual_actor.npz')
    S = env.s15['stop']
    stop = {k: float(S['scripted_v1'][k]) for k in ('brake_decel', 'fade_s', 'blend_s', 'stand_kd_pitch', 'stand_limit', 'settle_gyro',
                                                    'settle_qd', 'settle_avg_s', 'settle_hold_s')}
    stop['k_learn_stand'] = float(S['k_learn_stand'])
    ho = None
    if c['handoff'] is not None:
        ho = {'kind': 'delay', 'delay_s': float(c['handoff']['delay_s']), 'handoff_s': float(h17['handoff_s']), 'k_post': float(h17['k_post'])}
    spec = {'type': 'v15_stop', 'formula': 'a_walk = clip(a_V05A + k_startup * w(t) * d_A2 + k8 * clip(lambda * e), -1, 1); after the request '
                                          'a = clip((1 - beta) a_walk + beta (stand_pd + k_learn_stand * clip(lambda * e)), -1, 1)',
            'k_startup': float(env.k_s), 'k8': float(env.k8), 'window_s': [1.5, 2.5],
            'inputs': '121 = V05-A-normalised obs[:106], w(t), min(t, 2.5) / 2.5, a_V05A[8], [request, min(t since request, 3) / 3, '
                      'reference amplitude, stand blend, standing]',
            'stop': stop, 'handoff': ho, 'walking_parent': c['walking_parent'],
            'source_zip': str(Path(str(stem) + '.zip').relative_to(PKG)), 'source_zip_sha256': sha(str(stem) + '.zip')}
    (out / 'controller.json').write_text(json.dumps(spec, indent=1) + '\n')
    # ---- open-loop check: NumPy residual vs the SB3 policy on observations from a simulated stop episode -----------------------------
    from bluebot_deploy.stop import StopComposite
    npc = StopComposite(out)
    env.set_eval('v7_cad', 1.76, 'pi', 0.9)
    env.set_cmd(0.025)
    env.set_push(None)
    env.set_stop({'t_stop': 4.0, 'hold': 3.0})
    obs, _ = env.reset(seed=17_500_001)
    X, Y, worst = [], [], 0.0
    while True:
        a = model.predict(obs[None], deterministic=True)[0][0]
        x = np.asarray(obs[:121], float)
        e = np.clip(npc.res(x), -1, 1)
        worst = max(worst, float(np.abs(e - a).max()))
        if len(X) < 400 or len(X) % 5 == 0:
            X.append(x)
            Y.append(e)
        obs, _, term, trunc, info = env.step(a)
        if term or trunc:
            break
    np.savez(out / 'test_vectors.npz', x=np.array(X), e=np.array(Y))
    ver = {'walker': name, 'open_loop_max_action_diff': worst, 'open_loop_ticks': int(len(X)), 'actor_masks': masks,
           'vecnormalize_norm_obs': bool(getattr(vn, 'norm_obs', False)), 'n_act': n_act,
           'episode_result': (info.get('v9', {}).get('s15') or {}).get('result'), 'npz': {f.name: sha(f) for f in sorted(out.glob('*.npz'))}}
    (WORK / f'{name}.verify.json').write_text(json.dumps(ver, indent=1, default=float) + '\n')
    if worst > 1e-5:
        raise SystemExit(f'refused: open-loop residual differs from the checkpoint by {worst:.2e}')
    # ---- Pi bundle: the files + the WALKING parent's deployed deploy_config with identity fields replaced --------------------------------
    shutil.copytree(out, dst)
    cfg = json.loads((WALKERS / c['walking_parent'] / 'deploy_config.json').read_text())
    cfg.update(source_run=c['stem'], model_sha256=sha(str(stem) + '.zip'), vecnormalize_sha256=sha(str(stem) + '_vecnormalize.pkl'),
               selection=c['selection'], walker=name, stop_walker=True)
    (dst / 'deploy_config.json').write_text(json.dumps(cfg, indent=1) + '\n')
    print(json.dumps({'walker': name, 'zip_sha256': cfg['model_sha256'], 'open_loop_max_action_diff': worst, 'bundle_sha256': npc.bundle_sha256,
                      'episode_result': ver['episode_result'], 'handoff': ho, 'stop': stop}, indent=1, default=float))


if __name__ == '__main__':
    main()
