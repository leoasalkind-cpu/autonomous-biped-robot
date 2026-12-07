#!/usr/bin/env python3
"""Stage 3 (no training): Goal V2 policy zero-shot with its own reference vs the Juan reference (9 mm crouch) on the
heavier 2.05 kg variants (mass_variants.py) and the model as built. Same 6 randomized seeds, 0.05 m/s, 6 s, fitted servos.

    .venv/bin/python juan_imitation/stage3_mass.py       # ~20 s -> out/stage3_mass.json
"""
import json
import multiprocessing as mp
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'juan_imitation'))
import numpy as np  # noqa: E402

import stage25 as S  # noqa: E402

VARIANTS = ['model', 'torso_mid', 'torso_high', 'high_back', 'proportional']
CONFIGS = ['v2ref', 'juan_c9']
SEEDS = list(range(7101, 7107))


def make3(cfgname, variant, case, seed):
    from blue_bot_rl.v2 import gait_lab as G
    from blue_bot_rl.v2.env_goal3 import BlueBotGoal3Env
    import juan_reference as JR
    import mass_variants as MV
    cfg_d = G.variant_config({})
    cfg_d['base']['episode_seconds'] = S.SECONDS
    env = BlueBotGoal3Env(cfg_d)
    env._mass_info = MV.apply(env, variant)
    if S.CONFIGS[cfgname] is not None:
        JR.install(env)
        env.reference.p.crouch_m = S.CONFIGS[cfgname]
    obs = G.reset_episode(env, case, 'speed', speed=S.SPEED, seed=seed)
    env._max_steps = int(S.SECONDS / env.dt)
    model, vn = G.load_policy(str(S.V2), cfg_d)
    return env, obs, (lambda o: model.predict(vn.normalize_obs(o[None]), deterministic=True)[0][0]), model


def episode3(task):
    cfgname, variant, case, seed = task
    S.make = lambda c, ca, s: make3(c, variant, ca, s)
    r = S.episode((cfgname, case, seed))
    r['mass_variant'] = variant
    return r


def describe():
    from blue_bot_rl.v2 import gait_lab as G
    from blue_bot_rl.v2.env_goal3 import BlueBotGoal3Env
    import mass_variants as MV
    out = {}
    for v in VARIANTS:
        env = BlueBotGoal3Env(G.variant_config({}))
        out[v] = MV.apply(env, v) if v != 'model' else {'variant': 'model', 'mass_kg': float(env.model.body_subtreemass[env.root])}
        if v == 'model':
            import mujoco
            from blue_bot_rl import robot as R
            mujoco.mj_forward(env.model, env.data)
            out[v]['whole_com_robot_mm'] = (1000 * R.BODY_FROM_ROBOT.T @ (env.data.subtree_com[env.root] - env.data.xpos[env.root])).round(1).tolist()
    return out


def main():
    desc = describe()
    for v, dsc in desc.items():
        print(f"{v:12s} mass {dsc['mass_kg']:.3f} kg  whole-body CoM (robot frame x fwd, y left, z up; mm from torso origin) "
              f"{dsc.get('whole_com_robot_mm')}  torso {dsc.get('torso_kg', 0):.3f} kg  inertia valid {dsc.get('inertia_valid', True)}")
    tasks = [(c, v, 'randomized', s) for v in VARIANTS for c in CONFIGS for s in SEEDS]
    with mp.get_context('spawn').Pool(10) as pool:
        rows = pool.map(episode3, tasks, chunksize=1)
    keys = ['forward_mm', 'alt_steps', 'clear_mm', 'slip_per_forward', 'roll_rms_deg', 'pitch_mean_deg', 'first2s_roll_max_deg',
            'ref_ankle_at_floor', 'lim_viol_ticks', 'self_contact_ticks']
    print(f"\n{'mass variant':12s} {'config':8s} {'falls':>5s} " + ' '.join(f'{k[:10]:>10s}' for k in keys) + '   forward per seed (mm)')
    summ = {}
    for v in VARIANTS:
        for c in CONFIGS:
            R = [r for r in rows if r['mass_variant'] == v and r['config'] == c]
            s = {k: float(np.mean([r[k] for r in R])) for k in keys}
            s['slip_per_forward'] = float(np.median([r['slip_per_forward'] for r in R]))
            s['falls'] = int(sum(r['fell'] for r in R))
            s['per_seed_forward'] = [round(r['forward_mm']) for r in R]
            s['stops'] = [r['stop'] for r in R if r['stop']]
            summ[f'{v}/{c}'] = s
            print(f"{v:12s} {c:8s} {s['falls']:5d} " + ' '.join(f'{s[k]:10.2f}' for k in keys) + f"   {s['per_seed_forward']} {s['stops']}")
        a, b = summ[f'{v}/v2ref'], summ[f'{v}/juan_c9']
        wins = sum(x > y for x, y in zip(b['per_seed_forward'], a['per_seed_forward']))
        print(f"{'':12s} Juan c9 vs Goal V2 ref: forward {b['forward_mm'] - a['forward_mm']:+.0f} mm, more forward on {wins}/6 seeds, falls {b['falls']} vs {a['falls']}")
        summ[f'{v}/juan_wins'] = wins
    (ROOT / 'juan_imitation' / 'out' / 'stage3_mass.json').write_text(json.dumps({'variants': desc, 'summary': summ, 'rows': rows}, indent=1, default=float))


if __name__ == '__main__':
    main()
