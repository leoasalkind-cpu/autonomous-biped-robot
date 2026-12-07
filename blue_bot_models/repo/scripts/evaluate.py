#!/usr/bin/env python3
"""Evaluate a trained Blue Bot run at a fixed forward speed (deterministic policy). SIMULATION ONLY.

    python scripts/evaluate.py runs/walk_250k --episodes 20 --speed 0.05 --seconds 10
Reports episode survival, real alternating steps, forward distance, stance-foot slip and leg-leg
collisions (same metrics as training_summary.json) -> <run>/evaluation_<speed>mps.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize  # noqa: E402

from blue_bot_rl.callbacks import summarize  # noqa: E402
from blue_bot_rl.config import EnvConfig  # noqa: E402
from blue_bot_rl.env import BlueBotEnv  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run', type=Path)
    ap.add_argument('--model', default='final_model', help='final_model, best_model or checkpoints/<name>')
    ap.add_argument('--episodes', type=int, default=20)
    ap.add_argument('--speed', type=float, default=0.05)
    ap.add_argument('--seconds', type=float, default=10.0)
    ap.add_argument('--seed', type=int, default=1000)
    a = ap.parse_args()
    cfg = EnvConfig.load(a.run)
    cfg.episode_seconds = a.seconds
    env = BlueBotEnv(cfg.to_dict())
    vn_path = a.run / 'vecnormalize.pkl'
    if a.model.startswith('checkpoints/'):
        cand = a.run / (a.model.replace('blue_bot_', 'blue_bot_vecnormalize_') + '.pkl')
        vn_path = cand if cand.exists() else vn_path
    vn = VecNormalize.load(str(vn_path), DummyVecEnv([lambda: BlueBotEnv(cfg.to_dict())]))
    vn.training = False
    model = PPO.load(a.run / a.model, device='cpu')
    episodes = []
    for ep in range(a.episodes):
        obs, _ = env.reset(seed=a.seed + ep, options={'speed': a.speed})
        while True:
            act, _ = model.predict(vn.normalize_obs(obs[None]), deterministic=True)
            obs, _, term, trunc, info = env.step(act[0])
            if term or trunc:
                episodes.append({k: float(v) for k, v in info['episode_metrics'].items()})
                break
    summary = {'run': str(a.run), 'model': a.model, 'speed_mps': a.speed, 'seconds': a.seconds, **summarize(episodes)}
    out = a.run / f'evaluation_{a.speed:.2f}mps.json'
    out.write_text(json.dumps({'summary': summary, 'episodes': episodes}, indent=2) + '\n')
    for k, v in summary.items():
        print(f'{k:28} {v:.4g}' if isinstance(v, float) else f'{k:28} {v}')
    print('wrote', out)


if __name__ == '__main__':
    main()
