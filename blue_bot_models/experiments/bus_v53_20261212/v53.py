"""V53 one controller vs two controllers, 12-12 afternoon (SIMULATION ONLY, Mac). Shared definitions.

User 12-12 ~12:45: "can we train these models to take advantage of the two controllers? one model using one controller and one model
using two controllers so we can compare".
Bus model = dual_controller_20261211/dual_env.py + bus_model.py (the 12-11 study, patched into the servo-bus layer BlueBotRobustEnv that the
training env also runs on; checked 12-12 in the v52 training env):
  'A' one controller   8 servos on one bus, 15.8-17.0 Hz per servo (feedback gap ~60 ms, age ~32 ms) = the robot today
  'C' two controllers  4 + 4 servos, 30-33 Hz per servo (gap ~31 ms, age ~18 ms)                        = the planned dual controller
Same servo dead time, motor model, Pi observation estimator, IMU and 50 Hz policy in both.
START (both arms): the best V52 final model (picked by queue_v53.py from lock_v52_20261212/results/final.json), with its lock strength
(anchor beta + gait-band k vs the original v13_CL_clearance_3500k), its straightness-penalty weight wd (tuner continues), its reward
normaliser; 51,200-step critic warm-up. Everything else = V52 (v41.2 straightness stack, weak hip-roll robots, friction 4-10 per walk,
HARD 13 deg tilt stop). Only the bus differs between the arms."""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
for p in (str(EXP / 'lock_v52_20261212'), str(EXP / 'dual_controller_20261211')):
    if p not in sys.path:
        sys.path.insert(0, p)
import v52 as V52  # noqa: E402

V5 = V52.V5
RUNS = Path(os.environ.get('V53_RUNS', str(HERE / 'runs')))
RES = HERE / 'results'
PARENT, PARENT_LABEL = V52.PARENT, V52.PARENT_LABEL
LEVELS, WALK_S, TILT, HW, TUNER, STRAIT_REF = V52.LEVELS, V52.WALK_S, V52.TILT, V52.HW, V52.TUNER, V52.STRAIT_REF
ANCHOR = V52.ANCHOR
FORK = json.loads((HERE / 'fork.json').read_text()) if (HERE / 'fork.json').exists() else {}   # {'parent_arm', 'start', 'wd', ...}
_PB = V52.ARMS.get(FORK.get('parent_arm'), V52.ARMS['v52_lock_1in100'])
ARMS = {'v53_one_controller': dict(beta=_PB['beta'], gait_k=_PB['gait_k'], share=_PB['share'], bus='A', seed=53100000, start=FORK.get('start'),
                                   wd0=FORK.get('wd'), parent_arm=FORK.get('parent_arm')),
        'v53_two_controllers': dict(beta=_PB['beta'], gait_k=_PB['gait_k'], share=_PB['share'], bus='C', seed=53200000, start=FORK.get('start'),
                                    wd0=FORK.get('wd'), parent_arm=FORK.get('parent_arm'))}
BUS_LABEL = {'A': 'one controller (8 servos, ~16 Hz each)', 'C': 'two controllers (4 + 4 servos, ~31 Hz each)'}


def gait_ref():
    return V52.gait_ref()


def cfg_d():
    return V52.cfg_d()


def line_W(run):
    return V52.line_W(run)


def make_env(cd, arm, rank, seed, ref, run):
    B = ARMS[arm]
    W = line_W(run)

    def _init():
        from stable_baselines3.common.monitor import Monitor
        import common13 as C13
        import dual_env as DE
        V5.L.C3.install_1839()
        V5.GAIT['k'] = float(B['gait_k'])
        Base = V5._cls()

        class V53(Base):
            def __init__(self):
                Base.__init__(self, cd, LEVELS[rank % len(LEVELS)], ref, gait_on=B['gait_k'] > 0)
                self.mode, self.W, self.hw = 'foot', dict(W), HW
                self.lrng = np.random.default_rng(seed + 7919 * (rank + 1))

            def reset(self, *a, **k):
                self.lvl = int(LEVELS[int(self.lrng.integers(len(LEVELS)))])
                return Base.reset(self, *a, **k)

            def step(self, action):                                      # = V52.step (13 deg stop also charges the line-cost rate)
                obs, r, term, trunc, info = Base.step(self, action)
                K = self.K
                if term and (info.get('line') or {}).get('stop') == 'tilt13' and self.W.get('stop_charge'):
                    wt = int(round(WALK_S / 0.02))
                    rate_ep = K.get('extra_sum', 0.0) / max(K['n'], 1)
                    if K['n'] < wt - 5:
                        rate = min(rate_ep, getattr(self, '_ema_rate', rate_ep))
                        cs = max(float(self.W['stop_charge']) * rate * (wt - K['n']), -float(self.W.get('stop_cap', 5000.0)))
                        K['cost']['stopc'] += cs
                        r = float(r) + cs
                        info['line']['cost'] = dict(K['cost'])
                if term or trunc:
                    info.setdefault('line', {})['bus'] = B['bus']
                return obs, r, term, trunc, info
        inner = V53()
        inner.rank = rank
        DE.install(inner.env)                                            # servo-bus model of this arm (this worker process only)
        DE.STATE['cfg'] = B['bus']
        C13.push_state(inner)
        env = Monitor(inner)
        env.reset(seed=seed + rank)
        return env
    return _init


if __name__ == '__main__':
    print(json.dumps({'fork': FORK, 'arms': ARMS}, indent=1, default=str))
