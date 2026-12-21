"""V51 lock-strength campaign, 12-12 midday, 2 h (SIMULATION ONLY, Mac). Shared definitions.

User 12-12 ~11:55 (after V50): "train from now for the next 2 hours a v51 which takes either the v13 clearance or the v50_6 and changes
the strength of don't change your walk so we can see if the models walk better with the new friction."

Finding that motivates it: in V50 the gait lock (KL anchor weight 1, never lower, + gait bands k 3) held every arm within 0.05-0.07 deg RMS
of the parent's joint commands, so the 4 friction models stayed practically the parent.

START (read-only): v50_6_friction_steangth g1_19200k (the V50 winner, 0.06 deg from the parent; its critic already knows the friction).
GAIT-LOCK REFERENCE: still the original walk v13_CL_clearance_3500k (deviation = distance from the walk on the robot today) and the V50
parquet gait reference (friction_v50_20261212/results/gait_ref.json).
ENV = the V50 env (V13 clearance objective, 1.839 kg, realistic start <= 6 deg, HARD tilt stop at 13 deg + barrier from 11.5, stop
charge) except: the friction level is drawn per EPISODE from 4 / 6 / 8 / 10 (the "new friction"), and the lock strength is per arm:
  arm               anchor weight beta (fixed)   gait-band k     = share of last night's lock
  v51_lock_1in10    0.1                          0.3             1/10
  v51_lock_1in30    0.0333                       0.1             1/30
  v51_lock_1in100   0.01                         0.03            1/100
  v51_lock_off      0 (deviation still logged)   0 (bands off)   none (only the tilt rule + friction)
Rough expectation from V50 (deviation ~ 1/beta for a quadratic anchor): ~0.7 deg, ~2 deg, as far as 2 h of PPO goes, free."""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
V50D = EXP / 'friction_v50_20261212'
if str(V50D) not in sys.path:
    sys.path.insert(0, str(V50D))
import v50 as V5  # noqa: E402

RUNS = Path(os.environ.get('V51_RUNS', str(HERE / 'runs')))
RES = HERE / 'results'
PARENT = V5.PARENT                                                        # gait-lock reference (v13_CL_clearance_3500k)
PARENT_LABEL = V5.PARENT_LABEL
START = V50D / 'runs/v50_6_friction_steangth/checkpoints/g1_19200k'     # training start (stem)
START_LABEL = 'v50_6_friction_steangth g1_19200k'
LEVELS = (4, 6, 8, 10)
WALK_S = V5.WALK_S
TILT = V5.TILT
ARMS = {
    'v51_lock_1in10': {'beta': 0.1, 'gait_k': 0.3, 'share': '1/10', 'seed': 51010000},
    'v51_lock_1in30': {'beta': 1 / 30, 'gait_k': 0.1, 'share': '1/30', 'seed': 51030000},
    'v51_lock_1in100': {'beta': 0.01, 'gait_k': 0.03, 'share': '1/100', 'seed': 51100000},
    'v51_lock_off': {'beta': 0.0, 'gait_k': 0.0, 'share': 'off', 'seed': 51990000},
}
ANCHOR = {'fixed': True, 'rad_per_unit': V5.ANCHOR['rad_per_unit']}


def gait_ref():
    return V5.gait_ref()


def cfg_d():
    return V5.cfg_d()


def make_env(cd, arm, rank, seed, ref):
    B = ARMS[arm]

    def _init():
        from stable_baselines3.common.monitor import Monitor
        import common13 as C13
        V5.L.C3.install_1839()
        V5.GAIT['k'] = float(B['gait_k'])                                # per-arm gait-band strength (this subprocess only)
        Base = V5._cls()

        class V51(Base):
            def __init__(self):
                Base.__init__(self, cd, LEVELS[rank % len(LEVELS)], ref, gait_on=B['gait_k'] > 0)
                self.lrng = np.random.default_rng(seed + 7919 * (rank + 1))

            def reset(self, *a, **k):                                    # friction level drawn per episode
                self.lvl = int(LEVELS[int(self.lrng.integers(len(LEVELS)))])
                return Base.reset(self, *a, **k)
        inner = V51()
        inner.rank = rank
        C13.push_state(inner)
        env = Monitor(inner)
        env.reset(seed=seed + rank)
        return env
    return _init


def describe():
    return {'start': str(START), 'start_label': START_LABEL, 'parent': str(PARENT), 'levels': LEVELS, 'arms': ARMS, 'tilt': TILT,
            'gait_bands': {k: v for k, v in V5.GAIT.items() if k != 'k'}}


if __name__ == '__main__':
    print(json.dumps(describe(), indent=1, default=str))
