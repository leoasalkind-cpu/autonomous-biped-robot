#!/usr/bin/env python3
"""12-11 user: "after the second controller test, also test which model is able to best walk on high friction, test all the models we
have and show me a video of the top 3, make the friction increase from parquet discretely in steps up until extreme friction after 10
steps (0-10)". SIMULATION ONLY; current hardware bus model (dual-controller study config A, calibrated to the Pi logs), 1.839 kg,
normal robot, 30 s walks, Pi protections.

Friction levels i = 0..10 (ESTIMATES; parquet measured-ish at level 0):
  sliding mu = 0.45 + 0.205 i (0.45 parquet -> 2.50 extreme), torsional (pivot) friction 0.005 + 0.0055 i (0.005 -> 0.060),
  contact softness = parquet's at every level (only the friction changes); condim 3 at level 0 (= parquet), 4 above.
Tests: (1) every model x every level x 32 seeds (the fair-check starts); (2) RAMP: one 30 s walk whose floor friction steps up a level
every 30/11 s from 0 to 10 (32 seeds). Ranking on high friction = levels 6-10 + the ramp (see analyze_friction).
    friction_study.py run | analyze | video"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_dual as ED  # noqa: E402

FM = {   # every walking model with a checkpoint (family, zip relative to experiments/)
    'v13_cl_str_4000k': ('v13', 'walk_v13_2/parent/checkpoint_4000k.zip'),
    'v13.2_strait_improved_7000k': ('v13', 'walk_v13_2/runs/v132_strait_improved/best/v13_2_strait_improved_7000k.zip'),
    'v13_3_robust_c3_4000k': ('v13', 'campaign_20261209/runs/v13_3_robust/checkpoints/c3_4000k.zip'),
    'v13_CL_clearance_3500k (v19_sess_v3late walk)': ('v13', 'walk_v13/runs/v13_20261203/CL_clearance/checkpoints/checkpoint_3500k.zip'),
    'v13_line_tilt_6258k': ('v13', 'v13_line_20261209/runs/v13_line30p_slope/final/ln_final_6258k.zip'),
    'v31_strait_feet_13514k': ('v13', 'v13_line_20261209/runs/v31_strait_feet/best/v31_strait_feet_13514k.zip'),
    'v32_11600k': ('v13', 'v13_line_20261209/runs/v32/checkpoints/ln_11600k.zip'),
    'v34_11600k': ('v13', 'v13_line_20261209/runs/v34/checkpoints/ln_11600k.zip'),
    'v36_20400k': ('v13', 'v13_line_20261209/runs/v36/checkpoints/ln_20400k.zip'),
    'v38_20400k': ('v13', 'v13_line_20261209/runs/v38/checkpoints/ln_20400k.zip'),
    'v40_38800k': ('v13', 'v13_line_20261209/runs/v40/checkpoints/ln_38800k.zip'),
    'v41.1_44800k': ('v13', 'v13_line_20261209/runs/v41.1/checkpoints/ln_44800k.zip'),
    'v41.2_40800k': ('v13', 'v13_line_20261209/runs/v41.2/checkpoints/ln_40800k.zip'),
    'v41.3_42800k': ('v13', 'v13_line_20261209/runs/v41.3/checkpoints/ln_42800k.zip'),
    'v41.4_60800k': ('v13', 'v13_line_20261209/runs/v41.4/checkpoints/ln_60800k.zip'),
    'v19_sess_w6000k (C_L125 6000k)': ('v19', 'night_v19/runs/w19_20261206/C_L125/checkpoints/checkpoint_6000k.zip'),
    'v19_2_straiter_4000k': ('v19', 'walk_v19_2/runs/v192_straiter/best/v19_2_straiter_4000k.zip'),
    'v19_2_straiter_sym_3000k': ('v19', 'walk_v19_2/runs/v192_straiter_sym/best/v19_2_straiter_sym_3000k.zip'),
    'v19_grip_high_c3_2000k': ('v19', 'surface_20261209/runs/v19_grip_high/checkpoints/c3_2000k.zip'),
    'v19_grip_rug_c3_2000k': ('v19', 'surface_20261209/runs/v19_grip_rug/checkpoints/c3_2000k.zip'),
    'v19_grip_medium_4186k': ('v19', 'surface_20261209/runs/v19_grip_medium/final/c3_final_4186k.zip'),
}
ED.MODELS.update(FM)
N_LEVELS, WALK_S, SEEDS = 11, 30.0, 32


def level(i):
    mu = 0.45 + 0.205 * i
    return {'name': f'fric{i}', 'mu': (mu - 0.01, mu + 0.01), 'condim': 3 if i == 0 else 4, 'torsion': 0.005 + 0.0055 * i,
            'solref_t': 0.02, 'solimp_w': 0.001, 'margin': 0.0}


RAMP = [(i * WALK_S / N_LEVELS, 0.45 + 0.205 * i, 0.005 + 0.0055 * i) for i in range(N_LEVELS)]
_orig_surf, _orig_push = ED.surf_spec, ED._push


def surf_spec(name):
    if name.startswith('fric'):
        return level(int(name[4:]))
    if name == 'ramp':
        return dict(level(0), name='ramp', condim=4)
    return _orig_surf(name)


def _push(env, M, task, t, done):
    if task['surface'] == 'ramp':
        lv = min(N_LEVELS - 1, int(t / (WALK_S / N_LEVELS)))
        if getattr(env, '_ramp_lvl', None) != lv or getattr(env, '_ramp_seed', None) != task['seed']:
            env._ramp_lvl, env._ramp_seed = lv, task['seed']
            import surf as S
            for g in S.geoms(env):
                env.model.geom_friction[g, 0] = RAMP[lv][1]
                env.model.geom_friction[g, 1] = RAMP[lv][2]
    return _orig_push(env, M, task, t, done)


ED.surf_spec, ED._push = surf_spec, _push


def tasks():
    sys.path.insert(0, str(HERE.parent / 'v13_line_20261209'))
    import line as L
    s0 = L.SEEDS['DEV']
    T = []
    for m in FM:
        for surf in [f'fric{i}' for i in range(N_LEVELS)] + ['ramp']:
            for i in range(SEEDS):
                T.append({'model': m, 'family': FM[m][0], 'bus': 'A', 'surface': surf, 'robot': 'nominal', 'cmd': 0.025, 'walk_s': WALK_S,
                          'push': None, 'mass': 'base', 'seed': s0 + i})
    return T


def run():
    import multiprocessing as mp
    import time
    ED.OUT.mkdir(exist_ok=True)
    f = ED.OUT / 'friction.jsonl'
    done = set()
    if f.exists():
        done = {ED.key(json.loads(l)) for l in f.read_text().splitlines() if l.strip()}
    T = [t for t in tasks() if ED.key(t) not in done]
    print(f'friction: {len(T)} to run', flush=True)
    t0 = time.time()
    with mp.get_context('spawn').Pool(10, maxtasksperchild=40) as p, open(f, 'a') as fh:
        for i, r in enumerate(p.imap_unordered(ED.walk, T, chunksize=1)):
            fh.write(json.dumps(r, default=float) + '\n')
            fh.flush()
            if (i + 1) % 500 == 0:
                print(f'friction: {i + 1}/{len(T)} in {(time.time() - t0) / 60:.1f} min', flush=True)
    print(f'friction: done in {(time.time() - t0) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'run':
        run()
