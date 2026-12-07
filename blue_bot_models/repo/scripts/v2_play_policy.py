#!/usr/bin/env python3
"""Watch a trained v2 policy (residual on the stepping reference) in the interactive MuJoCo viewer.
SIMULATION ONLY - nothing is sent to the Raspberry Pi or servos.

    .venv/bin/mjpython scripts/v2_play_policy.py runs_v2/smoke_v2_50k
    .venv/bin/mjpython scripts/v2_play_policy.py runs_v2/walk_v2 --model checkpoints/blue_bot_v2_1000000_steps.zip --speed 0.05
    .venv/bin/mjpython scripts/v2_play_policy.py runs_v2/walk_v2 --ref-amp 0.6

Keys: SPACE pause, R restart, S slow-motion toggle, F follow camera.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize  # noqa: E402

from blue_bot_rl.v2.config_v2 import V2Config  # noqa: E402
from blue_bot_rl.v2.env_v2 import BlueBotV2Env  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--model', default='final_model.zip')
    ap.add_argument('--speed', type=float, default=0.0)
    ap.add_argument('--seconds', type=float, default=20.0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--slow', type=float, default=1.0)
    ap.add_argument('--ref-amp', type=float)
    ap.add_argument('--once', action='store_true')
    args = ap.parse_args()
    run = Path(args.run)
    cfg = V2Config.load(run)
    cfg.base.episode_seconds = args.seconds
    cfg.residual.reliance_curriculum = False
    mf = run / args.model
    vn_path = mf.parent / mf.name.replace('blue_bot_v2_', 'blue_bot_v2_vecnormalize_').replace('.zip', '.pkl') \
        if 'checkpoints' in str(mf) else run / 'vecnormalize.pkl'
    vn = VecNormalize.load(str(vn_path), DummyVecEnv([lambda: BlueBotV2Env(cfg.to_dict())]))
    vn.training = False
    model = PPO.load(str(mf), device='cpu')
    env = BlueBotV2Env(cfg.to_dict())
    cur = json.loads((run / 'curriculum.json').read_text()) if (run / 'curriculum.json').exists() else {}
    env.ref_amp = args.ref_amp if args.ref_amp is not None else float(cur.get('ref_amp', 1.0))
    print(f'policy {mf}, reference amplitude {env.ref_amp:.2f}, command {args.speed} m/s')
    from blue_bot_rl.v2.viewer import play
    play(env, lambda obs: model.predict(vn.normalize_obs(obs[None]), deterministic=True)[0][0],
         f'TRAINED POLICY ({run.name})', args.seconds, speed=args.speed, seed=args.seed, loop=not args.once,
         slow=args.slow)


if __name__ == '__main__':
    main()
