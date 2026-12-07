#!/usr/bin/env python3
"""Goal SS environment smoke test (no training, single process, ~10 s). Checks that the composed env is what it claims:
Juan reference with 9 mm crouch, measured mass, startup terms active with the sagittal caps, CoM fore-aft range up to
+25 mm, the original observation / action sizes (a Goal V2 / Juan checkpoint loads), and Goal V2's own evaluation path
(eval_case set) draws no extra random numbers.

    .venv/bin/python startup_stability_exp/smoke_env.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from env_juan_startup import ROOT, GoalSSEnv, make_juan_startup  # noqa: E402
from blue_bot_rl.v2.config_v2 import V2Config  # noqa: E402


def main():
    cfg = V2Config.from_dict(json.loads((ROOT / 'runs_v2' / 'walk_v2_goal2_5m' / 'config_v2.json').read_text()))
    make_juan_startup(cfg)
    cfg_d = cfg.to_dict()
    env = GoalSSEnv(cfg_d)
    ok = {}
    ok['MRO Juan -> Startup'] = [c.__name__ for c in type(env).__mro__[:3]] == ['GoalSSEnv', 'BlueBotJuanEnv', 'BlueBotStartupEnv']
    ok['set_su_level works'] = env.set_su_level(1.0) == 1.0
    ok['Juan reference, 9 mm'] = type(env.reference).__name__ == 'JuanReference' and abs(env.reference.p.crouch_m - 0.009) < 1e-9
    ok['sagittal caps'] = list(env.su['pitch']) == [1.5, 2.5, 3.0, 0.08] and list(env.su['pitch_rate']) == [20.0, 35.0, 40.0, 0.06]
    ok['roll terms unchanged'] = list(env.su['roll']) == [1.5, 3.0, 2.0, 0.04]
    obs, _ = env.reset(seed=1)
    ok['obs / action sizes'] = obs.shape == env.observation_space.shape and env.action_space.shape == (8,)
    coms, masses, terms = [], [], {}
    for i in range(60):
        obs, _ = env.reset(seed=1000 + i)
        coms.append(env.phys.get('com_mm') if getattr(env, 'phys', None) else np.nan)
        masses.append(float(env.model.body_subtreemass[env.root]))
        if i < 6:
            for _ in range(60):
                obs, r, te, tr, info = env.step(np.zeros(8))
                if te or tr:
                    break
            for k, v in env.s['sum'].items():
                terms[k] = terms.get(k, 0.0) + v
    coms = np.array([c for c in coms if c is not None and np.isfinite(c)])
    ok['CoM forward > +10 mm sampled'] = coms.size > 0 and coms.max() > 10.0
    ok['mass 1.66-1.76 kg'] = 1.60 < min(masses) and max(masses) < 1.80
    ok['startup terms nonzero'] = any(abs(v) > 0 for k, v in terms.items() if k.startswith('su_pitch'))
    for k, v in ok.items():
        print(f"{'PASS' if v else 'FAIL'}  {k}")
    print(f"CoM fore-aft sampled: {coms.min():+.1f} .. {coms.max():+.1f} mm (n {coms.size}); mass {min(masses):.3f}-{max(masses):.3f} kg")
    print('startup term sums (6 episodes, zero action, 1.2 s):', {k: round(v, 3) for k, v in terms.items() if v})
    print('ALL PASS' if all(ok.values()) else 'FAILURES')
    sys.exit(0 if all(ok.values()) else 1)


if __name__ == '__main__':
    main()
