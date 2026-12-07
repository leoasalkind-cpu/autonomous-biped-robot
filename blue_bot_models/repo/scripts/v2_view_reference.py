#!/usr/bin/env python3
"""Watch the scripted stepping reference in an interactive MuJoCo viewer (full dynamics: gravity, contact,
v1 servo model). SIMULATION ONLY - nothing is sent to the Raspberry Pi or servos.

    .venv/bin/mjpython scripts/v2_view_reference.py                  # step in place, loops forever
    .venv/bin/mjpython scripts/v2_view_reference.py --speed 0.05     # reference with a 0.05 m/s stride
    .venv/bin/mjpython scripts/v2_view_reference.py --slow 0.25      # quarter speed
    .venv/bin/mjpython scripts/v2_view_reference.py --headless       # no window: print the metrics only

Keys: SPACE pause, R restart, S slow-motion toggle, F follow camera.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from blue_bot_rl.v2.config_v2 import DEFAULT_REFERENCE  # noqa: E402
from blue_bot_rl.v2.env_v2 import BlueBotV2Env  # noqa: E402
from blue_bot_rl.v2.ref_eval import make_config, rollout  # noqa: E402
from blue_bot_rl.v2.reference import ReferenceParams  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reference', default=str(DEFAULT_REFERENCE))
    ap.add_argument('--speed', type=float, default=0.0, help='forward command for the stride (m/s)')
    ap.add_argument('--seconds', type=float, default=20.0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--slow', type=float, default=1.0, help='playback rate (1 = real time)')
    ap.add_argument('--once', action='store_true', help='play one episode and exit')
    ap.add_argument('--headless', action='store_true')
    args = ap.parse_args()
    params = ReferenceParams.load(args.reference)
    print('reference:', json.dumps(params.to_dict()))
    if args.headless:
        m, _ = rollout(params, seconds=args.seconds, seed=args.seed, speed=args.speed)
        print(json.dumps({k: round(v, 4) for k, v in m.items()}, indent=2))
        return
    env = BlueBotV2Env(make_config(params, args.seconds))
    from blue_bot_rl.v2.viewer import play
    zero = np.zeros(env.nu)
    play(env, lambda obs: zero, 'SCRIPTED REFERENCE', args.seconds, speed=args.speed, seed=args.seed,
         loop=not args.once, slow=args.slow)


if __name__ == '__main__':
    main()
