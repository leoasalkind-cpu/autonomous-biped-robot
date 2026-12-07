#!/usr/bin/env python3
"""Actual total mass seen by Goal JI training episodes: mass-variant sampling (env_juan) x Goal V2's own randomization
(per-body x0.95-1.05, total x0.95-1.10, torso x0.95-1.15 at difficulty 1). Sums body_mass AFTER reset. Read-only."""
import sys, json, numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
from blue_bot_rl.v2.config_v2 import V2Config
from env_juan import BlueBotJuanEnv, make_juan
V2 = HERE.parent / 'runs_v2/walk_v2_goal2_5m/best_goal_policy'
if __name__ == '__main__':
    over = json.loads(sys.argv[1]) if len(sys.argv) > 1 else None
    cfg = V2Config.load(str(V2)); make_juan(cfg, over); env = BlueBotJuanEnv(cfg.to_dict())
    env.set_curriculum_state(json.loads((V2 / 'curriculum.json').read_text()))
    print('difficulty', env.curriculum.difficulty, '| randomization enabled', env.cfg.randomization.enabled, '| juan cfg', {k: env.ji[k] for k in ('p_heavy', 'heavy_kg')})
    tot, var = [], []
    for i in range(400):
        env.reset(seed=10_000 + i)
        tot.append(float(env.model.body_mass[1:].sum())); var.append(env.mass_info.get('variant', 'model'))
    tot = np.array(tot); var = np.array(var)
    print(f'total mass over 400 training resets: min {tot.min():.3f}  p5 {np.percentile(tot, 5):.3f}  median {np.median(tot):.3f}  p95 {np.percentile(tot, 95):.3f}  max {tot.max():.3f} kg')
    for v in sorted(set(var)):
        t = tot[var == v]; print(f'  {v:12s} n={len(t):3d}  {t.min():.3f} .. {t.max():.3f} kg (median {np.median(t):.3f})')
    print(f'share above 2.25 kg: {100 * np.mean(tot > 2.25):.1f} %   above 2.4 kg: {100 * np.mean(tot > 2.4):.1f} %')
