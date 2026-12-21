#!/usr/bin/env python3
"""MAC ONLY. Build and verify the walker bundles of walk_floor_compare_stage (Goal V2, V05-A 450K). No hardware.

    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python repo/deploy/walk_floor_compare_stage/tests/mac_walkers.py build
    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python repo/deploy/walk_floor_compare_stage/tests/mac_walkers.py verify

build : artifacts/walkers/v05a_450k/{actor.npz, deploy_config.json} exported from the V05-A SB3 checkpoint with the same
        arithmetic as export_from_mac.py (goal_v2 = byte copy of the deployed artifacts/, which walked on 2026-11-27).
verify: 1 every deploy_config field except the policy identity is identical between the two walkers (home, limits,
          reference, ref_amp, residual, history, obs layout, command range and ramp, servo calibration, safety);
        2 each actor.npz reproduces its SB3 checkpoint (VecNormalize + deterministic predict) on recorded observations;
          V05-A's equals portable/v05a_450k/actor.npz;
        3 closed loop "simulator as the robot" (as tests/test_against_sim.py): the Pi WalkController + NumpyActor drive the
          robust training env at 0.025 m/s; every tick the controller observation, action and joint target must equal the
          env's (the env is fed only the controller's actions).
Writes artifacts/walkers/verification.json.
"""
import hashlib
import json
import pickle
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[1]
PKG = REPO.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

W = HERE / 'artifacts' / 'walkers'
V05 = REPO / 'runs_v2' / 'v05_A_cons' / 'checkpoints'
SRC = {
    'goal_v2': dict(zip=REPO / 'runs_v2/walk_v2_goal2_5m/best_goal_policy/final_model.zip',
                    vn=REPO / 'runs_v2/walk_v2_goal2_5m/best_goal_policy/vecnormalize.pkl',
                    cfg=REPO / 'runs_v2/walk_v2_goal2_5m/best_goal_policy/config_v2.json'),
    'v05a_450k': dict(zip=V05 / 'checkpoint_450k.zip', vn=V05 / 'checkpoint_450k_vecnormalize.pkl',
                      cfg=V05 / 'checkpoint_450k_config.json', cur=V05 / 'checkpoint_450k_curriculum.json'),
}
IDENTITY = {'source_run', 'model_file', 'model_sha256', 'vecnormalize_sha256', 'selection', 'walker', 'operating_mps',
            'trained_speeds', 'goal_version'}
OUT = {}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check(name, ok, detail):
    OUT[name] = {'pass': bool(ok), **detail}
    print(f'[{"PASS" if ok else "FAIL"}] {name}: {json.dumps(detail, default=float)[:600]}', flush=True)


def v2cfg(path):
    from blue_bot_rl.v2.config_v2 import V2Config
    return V2Config.from_dict(json.loads(Path(path).read_text()))


def build():
    from stable_baselines3 import PPO
    from blue_bot_rl.v2.env_v2 import BlueBotV2Env, mirror_maps_v2
    s = SRC['v05a_450k']
    cfg = v2cfg(s['cfg'])
    env = BlueBotV2Env(cfg.to_dict())
    pol = PPO.load(str(s['zip']), device='cpu').policy
    vn = pickle.load(open(s['vn'], 'rb'))
    A = env.actor_obs_dim
    lin = [m for m in pol.mlp_extractor.policy_net if hasattr(m, 'weight')] + [pol.action_net]
    w = {}
    for i, layer in enumerate(lin):
        Wt = layer.weight.detach().numpy().astype(np.float64)
        w[f'W{i}'] = Wt[:, :A] if i == 0 else Wt
        w[f'b{i}'] = layer.bias.detach().numpy().astype(np.float64)
    perm, sign, aperm, asign = mirror_maps_v2(env)
    d = W / 'v05a_450k'
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / 'actor.npz', **w, obs_mean=vn.obs_rms.mean[:A], obs_var=vn.obs_rms.var[:A],
             clip_obs=np.array(vn.clip_obs), epsilon=np.array(vn.epsilon),
             obs_perm=np.array(perm[:A]), obs_sign=np.array(sign[:A]), act_perm=np.array(aperm), act_sign=np.array(asign),
             mirror=np.array(bool(pol.mirror)), n_layers=np.array(len(lin)))
    # deploy_config: Goal V2's (the one that walked), with every training-derived field recomputed from V05-A's config
    base = json.loads((W / 'goal_v2' / 'deploy_config.json').read_text())
    cur = json.loads(s['cur'].read_text())
    sp = env.spec_robot
    lim = np.array(sp.training_rad, float).copy()
    if cfg.robust:
        lo = np.radians(cfg.robust.get('ankle_min_deg', -19.8))
        lim[[3, 7], 0] = np.maximum(lim[[3, 7], 0], lo)
    new = dict(base)
    new.update({
        'walker': 'v05a_450k',
        'source_run': str(s['zip'].relative_to(REPO).parent), 'model_file': s['zip'].name, 'model_sha256': sha(s['zip']),
        'vecnormalize_sha256': sha(s['vn']), 'selection': 'checkpoint_450k (V05-A conservative, promoted)',
        'operating_mps': 0.065,
        'trained_speeds': 'goal episodes: cruise 0.05 m/s (30 %) or U(0.05, 0.065); ramp accel = decel = 0.01 x v / 0.05 '
                          '(0.010-0.013 m/s^2); v05_env.py',
        'goal_version': cfg.robust.get('goal', {}).get('version'),
        'control_hz': cfg.base.control_hz, 'dt': env.dt, 'history': cfg.base.history, 'actor_obs_dim': A,
        'gyro_lowpass_hz': cfg.base.randomization.gyro_lowpass_hz,
        'trained_with_robust_hardware_model': bool(cfg.robust),
        'command_accel_mps2': float(cfg.robust['v05']['base_accel']),
        'home_rad': env.home_joint.tolist(), 'training_limits_rad': sp.training_rad.tolist(),
        'roll_out_sign': env.roll_out_sign.tolist(), 'controller_limits_rad': lim.tolist(),
        'residual_scale': cfg.residual.residual_scale, 'residual_filter': cfg.residual.residual_filter,
        'ref_amp': float(cur['ref_amp']), 'reference_params': cfg.reference.to_dict(),
        'command_range_mps': [0.0, cfg.residual.speed_target],
    })
    (d / 'deploy_config.json').write_text(json.dumps(new, indent=2) + '\n')
    g = json.loads((W / 'goal_v2' / 'deploy_config.json').read_text())
    if 'walker' not in g:          # label only (identity field); the policy-relevant content stays byte-for-byte
        g.update({'walker': 'goal_v2', 'operating_mps': 0.05,
                  'trained_speeds': 'goal episodes: cruise 0.05 m/s, ramp accel = decel = 0.01 m/s^2 (env_goal GOAL v2)'})
        (W / 'goal_v2' / 'deploy_config.json').write_text(json.dumps(g, indent=2) + '\n')
    print('built', d)


def verify():
    from stable_baselines3 import PPO
    from bluebot_deploy.actor import NumpyActor
    cfgs = {w: json.loads((W / w / 'deploy_config.json').read_text()) for w in SRC}
    # 1 identical non-identity fields
    a, b = cfgs['goal_v2'], cfgs['v05a_450k']
    keys = sorted((set(a) | set(b)) - IDENTITY)
    diff = [k for k in keys if json.dumps(a.get(k), sort_keys=True) != json.dumps(b.get(k), sort_keys=True)]
    check('1_deploy_config_same_except_identity', not diff, {'compared_fields': len(keys), 'differing': diff,
          'identity': {w: {k: c.get(k) for k in ('walker', 'source_run', 'model_sha256', 'operating_mps')} for w, c in cfgs.items()}})
    dep = np.load(HERE / 'artifacts' / 'actor.npz')
    g2 = np.load(W / 'goal_v2' / 'actor.npz')
    check('1b_goal_v2_bundle_is_the_deployed_actor', all(np.array_equal(dep[k], g2[k]) for k in dep.files) and
          set(dep.files) == set(g2.files), {'sha256': sha(W / 'goal_v2' / 'actor.npz'), 'deployed_sha256': sha(HERE / 'artifacts' / 'actor.npz')})
    p5 = np.load(PKG / 'portable' / 'v05a_450k' / 'actor.npz')
    v5 = np.load(W / 'v05a_450k' / 'actor.npz')
    check('1c_v05a_bundle_equals_portable_v05a_450k', all(np.allclose(p5[k], v5[k], atol=0, rtol=0) for k in v5.files),
          {'sha256': sha(W / 'v05a_450k' / 'actor.npz'), 'portable_sha256': sha(PKG / 'portable' / 'v05a_450k' / 'actor.npz')})
    # 2 SB3 parity on the package test vectors (recorded observations of simulated walking)
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from blue_bot_rl.v2.env_v2 import BlueBotV2Env
    for w, s in SRC.items():
        actor = NumpyActor(W / w / 'actor.npz')
        model = PPO.load(str(s['zip']), device='cpu')
        cd = v2cfg(s['cfg']).to_dict()
        vn = VecNormalize.load(str(s['vn']), DummyVecEnv([lambda: BlueBotV2Env(cd)]))
        vn.training = False
        z = np.load(PKG / 'portable' / w / 'test_vectors.npz')
        dmax = 0.0
        for o in z['obs']:
            act_np, _ = actor(np.asarray(o[:actor.obs_dim], float))
            act_sb3 = model.predict(vn.normalize_obs(o[None]), deterministic=True)[0][0]
            dmax = max(dmax, float(np.abs(act_np - act_sb3).max()))
        check(f'2_actor_matches_sb3_{w}', dmax < 1e-5, {'steps': len(z['obs']), 'max_abs_action_diff': dmax})
    # 3 closed loop
    for w, s in SRC.items():
        closed_loop(w, cfgs[w], s)
    (W / 'verification.json').write_text(json.dumps(OUT, indent=1, default=float) + '\n')
    ok = all(r['pass'] for r in OUT.values())
    print('WALKERS VERIFIED' if ok else 'WALKER VERIFICATION FAILED')
    return ok


def closed_loop(w, cfg, s, speed=0.025, seconds=6.0, seeds=(910000, 910001)):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from blue_bot_rl.v2.env_robust import BlueBotRobustEnv
    from bluebot_deploy.actor import NumpyActor
    from bluebot_deploy.controller import WalkController
    c2 = v2cfg(s['cfg'])
    c2.base.randomization.enabled = False
    c2.base.episode_seconds = seconds
    c2.residual.reliance_curriculum = False
    cd = c2.to_dict()
    model = PPO.load(str(s['zip']), device='cpu')
    vn = VecNormalize.load(str(s['vn']), DummyVecEnv([lambda: BlueBotRobustEnv(cd)]))
    vn.training = False
    actor = NumpyActor(W / w / 'actor.npz')
    worst = {'obs': 0.0, 'action_vs_sb3': 0.0, 'target': 0.0}
    walk = []
    for seed in seeds:
        env = BlueBotRobustEnv(cd)
        env.ref_amp = cfg['ref_amp']
        env.reset(seed=seed, options={'speed': speed})
        A = env.actor_obs_dim

        def sens():
            age = env.data.time - env.fb_t
            q = env.fb_q + env.fb_qd * np.minimum(age, env.rb['extrap_cap_s'])
            return env.gravity_robot(), env.gyro_robot(), q.copy(), env.fb_qd.copy(), env.yaw()
        ctl = WalkController(cfg, actor)
        g, wg, q, qd, _ = sens()
        ctl.start(g, wg, q, qd, env.command.heading_target, command_mps=speed, phase0=env.phase())
        n = 0
        while True:
            full = env.observe()
            worst['obs'] = max(worst['obs'], float(np.abs(ctl.obs - full[:A]).max()))
            target, info = ctl.act()
            a_sb3, _ = model.predict(vn.normalize_obs(full[None]), deterministic=True)
            worst['action_vs_sb3'] = max(worst['action_vs_sb3'], float(np.abs(info['action'] - a_sb3[0]).max()))
            _, _, term, trunc, inf = env.step(info['action'])
            worst['target'] = max(worst['target'], float(np.abs(env.episode.target_buf[-1] - target).max()))
            n += 1
            if term or trunc:
                m = inf['episode_metrics']
                walk.append({'seed': seed, 'ticks': n, 'survived': m.get('survived'), 'fwd_mps': m.get('forward_speed_mps'),
                             'alt_steps_per_s': m.get('alt_steps_per_s')})
                break
            ctl.advance(*sens())
    ok = worst['obs'] < 1e-9 and worst['action_vs_sb3'] < 1e-5 and worst['target'] < 1e-9
    check(f'3_closed_loop_pi_controller_equals_training_env_{w}', ok,
          {'speed_mps': speed, 'seconds': seconds, 'max_abs_error': worst, 'episodes': walk,
           'note': 'parity check only (randomization off); not a performance evaluation'})


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'verify'
    if cmd == 'build':
        build()
    else:
        sys.exit(0 if verify() else 1)
