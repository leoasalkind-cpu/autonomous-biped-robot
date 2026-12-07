#!/usr/bin/env python3
"""MAC ONLY, OFFLINE. Build the V06-B3-A 300K walker deploy_config and verify the composite port. No hardware, no launcher.

    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python repo/deploy/v06b3a_port_offline/verify_port_mac.py

1 weights: walker/*.npz byte-identical to portable/v06b3a_300k (verified there against the original SB3 composite) and the
  base actor byte-identical to portable/v05a_450k/actor.npz (V05-A 450K);
2 CompositeActor reproduces the recorded ORIGINAL SB3 composite actions (portable/v06b3a_300k/test_vectors.npz: 500 ticks of
  simulated walking at 0.070 m/s, with the composite clock t);
3 closed loop "simulator as the robot" at 0.070 m/s: CompositeWalkController drives the robust training env (V06-B3-A's
  saved config, randomization off); every tick its observation and joint target equal the env's, its clock equals the
  env's episode time, and its action equals bluebot_portable.Controller on the env's own observation;
4 deploy_config differences from the V05-A bundle are listed (expected: identity, command range, ramp only).
Writes verification.json and walker/deploy_config.json.
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PKG = REPO.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(PKG / 'portable'))

import numpy as np  # noqa: E402

from composite import CompositeActor, CompositeWalkController  # noqa: E402

CK = REPO / 'runs_v2' / 'v06_B3_A' / 'checkpoints'
V05W = HERE.parent / 'walk_floor_compare_stage' / 'artifacts' / 'walkers' / 'v05a_450k'
OUT = {}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check(name, ok, detail):
    OUT[name] = {'pass': bool(ok), **detail}
    print(f'[{"PASS" if ok else "FAIL"}] {name}: {json.dumps(detail, default=float)[:700]}', flush=True)


def build_config():
    from blue_bot_rl.v2.config_v2 import V2Config
    from blue_bot_rl.v2.env_v2 import BlueBotV2Env
    cfg = V2Config.from_dict(json.loads((CK / 'checkpoint_300k_config.json').read_text()))
    env = BlueBotV2Env(cfg.to_dict())
    sp = env.spec_robot
    lim = np.array(sp.training_rad, float).copy()
    lim[[3, 7], 0] = np.maximum(lim[[3, 7], 0], np.radians(cfg.robust.get('ankle_min_deg', -19.8)))
    base = json.loads((V05W / 'deploy_config.json').read_text())
    v = float(cfg.robust['v06b3']['target'])
    acc = float(cfg.robust['v05']['base_accel']) * v / float(cfg.robust['v05']['base_v'])
    new = dict(base)
    new.update({
        'walker': 'v06b3a_300k', 'controller_type': 'composite',
        'source_run': 'runs_v2/v06_B3_A/checkpoints', 'model_file': 'checkpoint_300k.zip (+ V05-A 450K base, V06-A2 400K startup)',
        'model_sha256': sha(CK / 'checkpoint_300k.zip'), 'vecnormalize_sha256': sha(CK / 'checkpoint_300k_vecnormalize.pkl'),
        'selection': 'V06-B3-A 300K (best promoted simulation model; 0.070 mastered)', 'operating_mps': v,
        'trained_speeds': 'target-focused: 60 % exactly 0.070, 25 % 0.065-0.070, 15 % 0.05-0.065; ramp 0.01 x v / 0.05',
        'home_rad': env.home_joint.tolist(), 'training_limits_rad': sp.training_rad.tolist(),
        'roll_out_sign': env.roll_out_sign.tolist(), 'controller_limits_rad': lim.tolist(),
        'residual_scale': cfg.residual.residual_scale, 'residual_filter': cfg.residual.residual_filter,
        'reference_params': cfg.reference.to_dict(), 'history': cfg.base.history, 'dt': env.dt,
        'gyro_lowpass_hz': cfg.base.randomization.gyro_lowpass_hz,
        # the saved residual.speed_target (0.05) is NOT the trained range of this walker: its goal controller drove the
        # command to 0.070. A Pi run at 0.070 needs this range AND a launcher speed option that does not exist (cap 0.05).
        'command_range_mps': [0.0, v], 'command_accel_mps2': round(acc, 6),
    })
    (HERE / 'walker' / 'deploy_config.json').write_text(json.dumps(new, indent=2) + '\n')
    diff = sorted(k for k in set(base) | set(new) if json.dumps(base.get(k), sort_keys=True) != json.dumps(new.get(k), sort_keys=True))
    return new, diff


def main():
    W = HERE / 'walker'
    P = PKG / 'portable' / 'v06b3a_300k'
    same = {f: sha(W / f) == sha(P / f) for f in ('base_actor.npz', 'startup_actor.npz', 'cruise_actor.npz', 'controller.json')}
    base_is_v05 = sha(W / 'base_actor.npz') == sha(PKG / 'portable' / 'v05a_450k' / 'actor.npz')
    check('1_weights_identical_to_package', all(same.values()) and base_is_v05, {'files': same, 'base_is_v05a_450k': base_is_v05})
    ca = CompositeActor(W)
    z = np.load(P / 'test_vectors.npz')
    dmax = max(float(np.abs(ca(o[:106], float(t))[0] - a).max()) for o, t, a in zip(z['obs'], z['t'], z['action_sb3']))
    check('2_composite_matches_recorded_sb3', dmax < 1e-4, {'ticks': len(z['t']), 'command_mps': float(z['command_mps']),
          't_range_s': [float(z['t'].min()), float(z['t'].max())], 'max_abs_action_diff': dmax})
    cfg, diff = build_config()
    expected = {'walker', 'controller_type', 'source_run', 'model_file', 'model_sha256', 'vecnormalize_sha256', 'selection',
                'operating_mps', 'trained_speeds', 'command_range_mps', 'command_accel_mps2'}
    check('4_deploy_config_vs_v05a_bundle', set(diff) <= expected,
          {'differing': diff, 'unexpected': sorted(set(diff) - expected), 'command_range_mps': cfg['command_range_mps'],
           'command_accel_mps2': cfg['command_accel_mps2']})
    closed_loop(cfg)
    (HERE / 'verification.json').write_text(json.dumps(OUT, indent=1, default=float) + '\n')
    ok = all(r['pass'] for r in OUT.values())
    print('V06-B3-A PORT VERIFIED (offline)' if ok else 'V06-B3-A PORT VERIFICATION FAILED')
    sys.exit(0 if ok else 1)


def closed_loop(cfg, speed=0.07, seconds=8.0, seeds=(920000, 920001)):
    from blue_bot_rl.v2.config_v2 import V2Config
    from blue_bot_rl.v2.env_robust import BlueBotRobustEnv
    from bluebot_portable import Controller
    c2 = V2Config.from_dict(json.loads((CK / 'checkpoint_300k_config.json').read_text()))
    c2.base.randomization.enabled = False
    c2.base.episode_seconds = seconds
    c2.residual.reliance_curriculum = False
    cd = c2.to_dict()
    ref = Controller(PKG / 'portable' / 'v06b3a_300k')
    worst = {'obs': 0.0, 'action_vs_portable': 0.0, 'target': 0.0, 'clock_s': 0.0}
    eps = []
    for seed in seeds:
        env = BlueBotRobustEnv(cd)
        env.ref_amp = cfg['ref_amp']
        env.reset(seed=seed, options={'speed': speed})
        A = env.actor_obs_dim

        def sens():
            age = env.data.time - env.fb_t
            q = env.fb_q + env.fb_qd * np.minimum(age, env.rb['extrap_cap_s'])
            return env.gravity_robot(), env.gyro_robot(), q.copy(), env.fb_qd.copy(), env.yaw()
        ctl = CompositeWalkController(cfg, CompositeActor(HERE / 'walker'))
        g, w, q, qd, _ = sens()
        ctl.start(g, w, q, qd, env.command.heading_target, command_mps=speed, phase0=env.phase())
        n = 0
        while True:
            full = env.observe()
            worst['obs'] = max(worst['obs'], float(np.abs(ctl.obs - full[:A]).max()))
            worst['clock_s'] = max(worst['clock_s'], abs(ctl.t - env.episode.t))
            target, info = ctl.act()
            a_ref = ref.act(full, env.episode.t)
            worst['action_vs_portable'] = max(worst['action_vs_portable'], float(np.abs(info['action'] - a_ref).max()))
            _, _, term, trunc, inf = env.step(info['action'])
            worst['target'] = max(worst['target'], float(np.abs(env.episode.target_buf[-1] - target).max()))
            n += 1
            if term or trunc:
                m = inf['episode_metrics']
                eps.append({'seed': seed, 'ticks': n, 'survived': m.get('survived'), 'fwd_mps': m.get('forward_speed_mps')})
                break
            ctl.advance(*sens())
    ok = worst['obs'] < 1e-9 and worst['target'] < 1e-9 and worst['action_vs_portable'] < 1e-9 and worst['clock_s'] < 1e-9
    check('3_closed_loop_composite_controller_equals_training_env', ok,
          {'speed_mps': speed, 'seconds': seconds, 'max_abs_error': worst, 'episodes': eps,
           'note': 'parity only (randomization off, velocity-command episode, no robot-start hold); not a performance evaluation'})


if __name__ == '__main__':
    main()
