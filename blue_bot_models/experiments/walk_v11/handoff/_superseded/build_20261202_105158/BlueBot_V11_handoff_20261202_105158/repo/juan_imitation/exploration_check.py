#!/usr/bin/env python3
"""How much exploration noise can PPO use without its rollouts falling apart? Goal V2 policy + Juan reference (9 mm
crouch) on the MEASURED 1.711 kg model (cad_scaled / cover_shell), actions SAMPLED as PPO samples them during training
(mean + std * N(0, 1)) at several stds, vs deterministic; Goal V2 + its own reference deterministic as reference.
Same 6 randomized seeds, 0.05 m/s, 6 s. No training.     .venv/bin/python juan_imitation/exploration_check.py
"""
import json
import multiprocessing as mp
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402

import stage25 as S  # noqa: E402

SEEDS = list(range(7201, 7207))
RUNS = [('v2ref', None), ('juan_c9', None), ('juan_c9', 0.043), ('juan_c9', 0.07), ('juan_c9', 0.10), ('juan_c9', 0.15)]


def make_noisy(cfgname, placement, std, case, seed):
    from blue_bot_rl.v2 import gait_lab as G
    from blue_bot_rl.v2.env_goal3 import BlueBotGoal3Env
    import juan_reference as JR
    import mass_variants as MV
    cfg_d = G.variant_config({})
    cfg_d['base']['episode_seconds'] = S.SECONDS
    env = BlueBotGoal3Env(cfg_d)
    MV.apply(env, placement, MV.MEASURED_KG)
    if S.CONFIGS[cfgname] is not None:
        JR.install(env)
        env.reference.p.crouch_m = S.CONFIGS[cfgname]
    obs = G.reset_episode(env, case, 'speed', speed=S.SPEED, seed=seed)
    env._max_steps = int(S.SECONDS / env.dt)
    model, vn = G.load_policy(str(S.V2), cfg_d)
    rng = np.random.default_rng(seed)
    lo, hi = model.action_space.low, model.action_space.high

    def act(o):
        a = model.predict(vn.normalize_obs(o[None]), deterministic=True)[0][0]
        if std is not None:
            a = np.clip(a + std * rng.standard_normal(a.shape), lo, hi)
        return a
    return env, obs, act, model


def run(task):
    cfgname, std, placement, case, seed = task
    S.make = lambda c, ca, s: make_noisy(c, placement, std, ca, s)
    r = S.episode((cfgname, case, seed))
    r.update({'std': std, 'placement': placement})
    return r


def main():
    from blue_bot_rl.v2 import gait_lab as G
    from blue_bot_rl.v2.env_goal3 import BlueBotGoal3Env
    model, _ = G.load_policy(str(S.V2), G.variant_config({}))
    print('Goal V2 policy std now:', np.exp(model.policy.log_std.detach().numpy()).round(4).tolist())
    tasks = [(c, std, pl, 'randomized', s) for c, std in RUNS for pl in ('cad_scaled', 'cover_shell') for s in SEEDS]
    with mp.get_context('spawn').Pool(10) as pool:
        rows = pool.map(run, tasks, chunksize=1)
    print(f"{'config':8s} {'std':>6s} {'falls/12':>8s} {'fwd mm':>7s} {'alt':>5s} {'clear':>6s} {'slip/f':>6s} {'roll':>5s} {'roll2s':>6s}")
    out = []
    for c, std in RUNS:
        R = [r for r in rows if r['config'] == c and r['std'] == std]
        s = {'config': c, 'std': std, 'falls': int(sum(r['fell'] for r in R)), 'forward_mm': float(np.mean([r['forward_mm'] for r in R])),
             'alt_steps': float(np.mean([r['alt_steps'] for r in R])), 'clear_mm': float(np.mean([r['clear_mm'] for r in R])),
             'slip_per_forward': float(np.median([r['slip_per_forward'] for r in R])), 'roll_rms_deg': float(np.mean([r['roll_rms_deg'] for r in R])),
             'first2s_roll_max_deg': float(np.mean([r['first2s_roll_max_deg'] for r in R]))}
        out.append(s)
        print(f"{c:8s} {str(std):>6s} {s['falls']:8d} {s['forward_mm']:7.0f} {s['alt_steps']:5.1f} {s['clear_mm']:6.1f} {s['slip_per_forward']:6.2f} "
              f"{s['roll_rms_deg']:5.2f} {s['first2s_roll_max_deg']:6.2f}")
    (HERE / 'out' / 'exploration_check.json').write_text(json.dumps({'summary': out, 'rows': rows}, indent=1, default=float))


if __name__ == '__main__':
    main()
