#!/usr/bin/env python3
"""12-12 ~21:35 (SIMULATION + EXPORT ONLY; never touches the Pi): V52 and V53 orchestrators have no prep step, and the user now wants EVERY
finished model tested on the robot. Waits for each controller to reach phase 'done', then runs prep_all_arms.py for it (bundles for every
arm, Stop_and_Stand launch check vs its parent, Pi install folders, COMMANDS_<TAG>.md, Desktop zip)."""
import json
import os
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
PY = str(EXP.parent / '.venv/bin/python')
LOG = HERE / 'queue_new_runs.log'
JOBS = [
    ('lock_v52_20261212', ['--tag', 'V52', '--parent-key', 'v50_6 g1_19200k (V51 start)', '--zip', 'BlueBot_v52_straight_lock_20261212.zip',
                           '--desc', 'v50_6 friction walker continued from V51 with a weaker hold on the original walk + the v41.2 straightness penalty']),
    ('bus_v53_20261212', ['--tag', 'V53', '--parent-fork', '--zip', 'BlueBot_v53_controllers_20261212.zip',
                          '--desc', 'best V52 model trained on one servo controller (bus A) or two controllers (bus C)',
                          '--note', 'v53_two_controllers was trained for the planned second servo controller (4 + 4 servos, ~31 Hz per servo). On '
                                    'today\'s single controller it gets ~16 Hz like every other walker; test it anyway, and again once the '
                                    'second controller is installed.']),
]


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOG, 'a') as f:
        f.write(line + '\n')


def main():
    log(f'prep waiter pid {os.getpid()}: bundles for every arm of V52, then V53, as each finishes')
    for d, args in JOBS:
        sf = EXP / d / 'orchestrator_state.json'
        while True:
            try:
                if json.loads(sf.read_text()).get('phase') == 'done' and (EXP / d / 'results' / 'final.json').exists():
                    break
            except Exception:                                              # noqa: BLE001
                pass
            time.sleep(60)
        log(f'{d} done -> prep_all_arms.py')
        with open(EXP / d / 'logs' / 'prep.out', 'a') as fh:
            rc = subprocess.run([PY, str(HERE / 'prep_all_arms.py'), '--exp', d] + args, cwd=str(EXP / d), stdout=fh, stderr=subprocess.STDOUT,
                                env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1')).returncode
        log(f'{d} prep exit {rc}')


if __name__ == '__main__':
    main()
