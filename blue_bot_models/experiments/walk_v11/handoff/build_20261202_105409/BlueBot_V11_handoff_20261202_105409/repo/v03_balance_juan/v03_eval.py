"""V03 evaluation (SIMULATION ONLY). ss10m_exp/ss_eval.run_episode's per-episode metrics on identical seeds, plus:
  * policies with the 140-input attitude observation (arch 'att') or the original 137 inputs (arch 'base');
  * cells stiff_only (kp x1.15) and slow_only (80 ms dead time) next to stiff_slow, to separate the two;
  * failures split EARLY (stop <= 2 s: startup) / LATE (> 2 s: walking) and by reason ('broke' = foot impact > 3 BW);
  * NEW seed sets: V03_QUICK 2.10M (guard), V03_GATE 2.50M, V03_FINAL 2.60M (LOCKED: only after training). The ranges
    2.20M / 2.30M are RETIRED (their first seeds were used to test v03_post.py on untrained mock runs).
A policy spec is (policy dir | (zip, pkl), reference 'v2' | 'juan', arch 'base' | 'att').
"""
import math
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(ROOT), str(ROOT / 'juan_imitation'), str(ROOT / 'ss10m_exp'), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import ss_eval as E  # noqa: E402

CELLS = dict(E.CELLS)
CELLS['stiff_only'] = ('randomized', E.SHELL, {'kp': 1.15}, 'goal')
CELLS['slow_only'] = ('randomized', E.SHELL, {'dead_ms': 80.0}, 'goal')
E.CELLS.update({k: CELLS[k] for k in ('stiff_only', 'slow_only')})   # this process only: ss_eval.summarize looks cells up
STRESS = tuple(E.STRESS_CELLS) + ('stiff_only', 'slow_only')
BASELINES = {n: (p, r, 'base') for n, (p, r) in E.BASELINES.items()}


def seed_set(name, n):
    base = {'V03_QUICK': 2_100_000, 'V03_GATE': 2_500_000, 'V03_FINAL': 2_600_000}[name]
    return {c: list(range(base + 1000 * i, base + 1000 * i + n)) for i, c in enumerate(CELLS)}


def _install(arch):
    """Patch ss_eval in THIS worker so its episode loop builds the right env and loads the right normalizer."""
    from blue_bot_rl.v2 import gait_lab as G
    from v03_env import eval_env_class
    Cls = eval_env_class(arch == 'att')

    def make(task):
        import juan_reference as JR
        import mass_variants as MV
        from blue_bot_rl.v2.command_seq import CommandSequence
        from blue_bot_rl.v2.env_goal3 import EVAL_SEQUENCE, EVAL_SEQUENCE_ACCEL, _SeqCtrl
        cfg_d = G.variant_config({})
        cfg_d['base']['episode_seconds'] = task['seconds']
        env = Cls(cfg_d)
        MV.apply(env, task['mass'][0], task['mass'][1])
        if task['ref'] == 'juan':
            JR.install(env)
            env.reference.p.crouch_m = 0.009
        obs = G.reset_episode(env, task['case'], 'goal', task.get('target', 1.0), 0.05, task['seed'])
        E._apply_stress(env, task.get('stress'))
        if task['task'] == 'sequence':
            seq = CommandSequence(env.np_random, task['seconds'], accel=(EVAL_SEQUENCE_ACCEL, EVAL_SEQUENCE_ACCEL))
            seq.segments, seq.pattern = [(v, d) for v, d in EVAL_SEQUENCE], 'eval'
            env.ctrl, env.mode = _SeqCtrl(seq), 'velocity'
            env.target = env.start_xy + 1e3 * env.ahead
        env._max_steps = int(round(task['seconds'] / env.dt))     # (attitude reference latched by the reset's first observation)
        return env, obs, cfg_d

    def load(policy, cfg_d):
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
        mz, vz = ((str(Path(policy) / 'final_model.zip'), str(Path(policy) / 'vecnormalize.pkl'))
                  if not isinstance(policy, (tuple, list)) else (str(policy[0]), str(policy[1])))
        vn = VecNormalize.load(vz, DummyVecEnv([lambda: Cls(cfg_d)]))
        vn.training = False
        return PPO.load(mz, device='cpu'), vn
    E._make = make
    G.load_policy = load


def run_episode(task):
    _install(task.get('arch', 'base'))
    return E.run_episode(task)


def evaluate(policies, seeds, pool, cells=None, seconds_goal=32.0, seconds_seq=27.0):
    cells = cells or list(seeds)
    tasks = []
    for n, (pol, ref, arch) in policies.items():
        for c in cells:
            case, mass, stress, kind = CELLS[c]
            for s in seeds[c]:
                tasks.append(dict(tag=n, policy=pol, ref=ref, arch=arch, case=case, mass=mass, stress=stress, task=kind, seed=s, cell=c,
                                  target=1.0, seconds=seconds_seq if kind == 'sequence' else seconds_goal))
    rows = pool.map(run_episode, tasks, chunksize=1)
    return {n: {c: sorted([r for r in rows if r['tag'] == n and r['cell'] == c], key=lambda r: r['seed']) for c in cells} for n in policies}


def summarize(res):
    S = E.summarize(res)
    for n, by in res.items():
        allr = [r for rows in by.values() for r in rows]
        stress = [r for c, rows in by.items() if c in STRESS for r in rows]
        mean = lambda rs, f: float(np.mean([f(r) for r in rs])) if rs else float('nan')
        S[n].update({'unsafe_stress': mean(stress, lambda r: r['unsafe']),
                     'unsafe_early': mean(allr, lambda r: float(r['unsafe'] and r['seconds'] <= 2.0)),
                     'unsafe_late': mean(allr, lambda r: float(r['unsafe'] and r['seconds'] > 2.0)),
                     'broke_rate': mean(allr, lambda r: float(r['stop'] == 'broke')),
                     **{f'unsafe_{c}': S[n]['cells'][c]['unsafe'] for c in ('stiff_slow', 'stiff_only', 'slow_only') if c in S[n]['cells']},
                     **{f'early_{c}': mean(by[c], lambda r: float(r['unsafe'] and r['seconds'] <= 2.0)) for c in ('stiff_slow',) if c in by},
                     **{f'late_{c}': mean(by[c], lambda r: float(r['unsafe'] and r['seconds'] > 2.0)) for c in ('stiff_slow',) if c in by}})
    return S


def advance_decision(cand, j500, v2):
    """Gate to SPEED OPTIMISATION (explicit; physical thresholds and evaluation rules are never relaxed to pass):
    all-cell unsafe <= Juan 500K - 0.05 AND <= Goal V2 + 0.03; stiff/slow unsafe <= Juan 500K - 0.15 AND <= Goal V2 + 0.10;
    startup (early) failures <= min(baselines) + 0.01; time to 1 m <= Juan 500K + 1.0 s; forward >= 0.9 x Juan 500K."""
    c = {'all-cell unsafe <= Juan 500K - 0.05': cand['unsafe_all'] <= j500['unsafe_all'] - 0.05,
         'all-cell unsafe <= Goal V2 + 0.03': cand['unsafe_all'] <= v2['unsafe_all'] + 0.03,
         'stiff/slow unsafe <= Juan 500K - 0.15': cand['unsafe_stiff_slow'] <= j500['unsafe_stiff_slow'] - 0.15,
         'stiff/slow unsafe <= Goal V2 + 0.10': cand['unsafe_stiff_slow'] <= v2['unsafe_stiff_slow'] + 0.10,
         'startup failures <= best baseline + 0.01': cand['unsafe_early'] <= min(j500['unsafe_early'], v2['unsafe_early']) + 0.01,
         'time to 1 m <= Juan 500K + 1.0 s': (not np.isfinite(cand['time_to_1m_s'])) is False and cand['time_to_1m_s'] <= j500['time_to_1m_s'] + 1.0,
         'forward >= 0.9 x Juan 500K': cand['forward_m'] >= 0.9 * j500['forward_m']}
    return all(c.values()), c
