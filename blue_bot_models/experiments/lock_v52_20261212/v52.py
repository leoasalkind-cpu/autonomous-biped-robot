"""V52 = V51 lock-strength arms + the V41.2 STRAIGHTNESS PENALTY, 12-12 afternoon (SIMULATION ONLY, Mac). Shared definitions.

User 12-12 ~12:20: "for the new models we are training lets add the penalty we had which resulted in the best straightest walk in the
v40's ... we had a few penalties so i dont remember which was the best of them".
Which one: v41.2 = #1 of the 12-11 night ranking (f1_speed_20261210/final_ranking_1211.json, 64 walks per robot): drift 3.1 cm/m normal
robot / 5.6 weak-right robot (v40 2.5 / 7.6, v41.1 and v41.3 worse), the most completed walks. Its penalty = the v40 stack with both
distance costs felt from the first cm (v13_line_20261209/line.py ARMS['v41.2'], VLine mode 'foot'), all scaled by the auto-tuned weight wd:
  * footprint line: angle of each foot's last 4 prints vs the green line, wd x (theta / 2 deg)^3 (linear beyond 10 deg) per touchdown,
    + 0.5 bonus below 1 deg
  * each foot vs its own start line, per touchdown: wd x (1.5 d + 0.2 d^2), d in cm
  * torso cycle-mean vs the green line, per gait cycle: wd x (1.5 d + 0.1 d^2)
  * hip roll vs home at touchdown: wd x (1.0 d^2 + 2.0 x (left - right asymmetry)^2)
  * foot forward vector: wd x 0.45 psi^2 per touchdown; torso heading: wd x 0.9 h^2 per cycle; away-from-line shaping 11 (foot / torso)
  * stop charge (rest of the walk at the walk's cost rate, cap 5000), launch (< 10 cm) tilt / gyro / heading limits, twist 20(|w|-1)^2
  * weak hip-roll robots: left hip-roll servo stiffness x U(0.7, 1.0), right x U(0.35, 1.0) per walk (the real robot: weak right)
  * wd tuner (train_v52.py, = train_line.py): every 200k steps toward a 0.5 deg footprint line, x0.7..1.5 per update, 0.05..5.0,
    backs off x0.8 if completed walks drop 0.12 below the run's own first window or speed < 90 %. Starts at 0.5 (v41.2 ended at 5.0).
Everything of V51 stays: start = each V51 arm's newest checkpoint (fork), lock strength per arm (anchor beta + gait-band k vs the
original v13_CL_clearance_3500k), friction level per walk from 4 / 6 / 8 / 10, HARD 13 deg tilt stop + barrier from 11.5, realistic start.
NEW for the stack: the V50 13 deg stop also charges the rest of the walk at the line-cost rate (as the v39 stop charge does for the
built-in stops), so falling forward never escapes the straightness costs. Fresh reward normaliser + 102,400-step critic warm-up
(the reward scale changes ~100x)."""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
for p in (str(EXP / 'lock_v51_20261212'), str(EXP / 'friction_v50_20261212')):
    if p not in sys.path:
        sys.path.insert(0, p)
import v50 as V5  # noqa: E402
import v51 as V51  # noqa: E402

L = V5.L                                                                   # v13_line_20261209/line.py
RUNS = Path(os.environ.get('V52_RUNS', str(HERE / 'runs')))
RES = HERE / 'results'
PARENT = V5.PARENT
PARENT_LABEL = V5.PARENT_LABEL
LEVELS = V51.LEVELS
WALK_S = V5.WALK_S
TILT = V5.TILT
STRAIT_ARM = 'v41.2'
STRAIT_REF = EXP / 'v13_line_20261209/runs/v41.2/checkpoints/ln_40800k'   # the straight walker itself (reference in the final eval)
B41 = dict(L.ARMS[STRAIT_ARM])
TUNER = dict(L.FOOT, w0=float(B41['w0']), w_max=float(B41['w_max']), compl_drop=float(B41['compl_drop']), target_deg=float(B41['target_deg']))
HW = B41['hw']
FORK = json.loads((HERE / 'fork.json').read_text()) if (HERE / 'fork.json').exists() else {}   # arm -> V51 checkpoint stem (written at the fork)
ARMS = {}
for a51, B in V51.ARMS.items():
    a = a51.replace('v51_', 'v52_')
    ARMS[a] = dict(B, v51=a51, seed=B['seed'] + 2000000, start=FORK.get(a))
ANCHOR = V51.ANCHOR


def line_W(run):
    """the V41.2 weights exactly as train_line.py builds them for VLine mode 'foot'"""
    W = dict(TUNER, wd_file=str(Path(run) / 'dir_weight.json'))
    W['pos_w'] = float(B41['pos_w'])
    W['footline_k'] = float(B41['footline_k'])
    for kk in ('fl_lin', 'fl_sq', 'to_lin', 'to_sq'):
        if kk in B41:
            W[kk] = float(B41[kk])
    for kk in ('leg_k', 'leg_asym_k', 'fyaw_k', 'fsh_k', 'tyaw_k', 'tsh_k', 'new_wd', 'dist_lin', 'dist_sq', 'fl_min_dx', 'tyaw_lin', 'stop_charge',
               'launch_m', 'launch_tilt_k', 'launch_tilt_deg', 'launch_gyro_k', 'launch_gyro_rad', 'launch_head_k', 'launch_head_deg', 'twist_k',
               'twist_rad', 'stop_cap'):
        if B41.get(kk):
            W[kk] = float(B41[kk])
    return W


def gait_ref():
    return V5.gait_ref()


def cfg_d():
    return V5.cfg_d()


def make_env(cd, arm, rank, seed, ref, run):
    B = ARMS[arm]
    W = line_W(run)

    def _init():
        from stable_baselines3.common.monitor import Monitor
        import common13 as C13
        V5.L.C3.install_1839()
        V5.GAIT['k'] = float(B['gait_k'])
        Base = V5._cls()

        class V52(Base):
            def __init__(self):
                Base.__init__(self, cd, LEVELS[rank % len(LEVELS)], ref, gait_on=B['gait_k'] > 0)
                self.mode, self.W, self.hw = 'foot', dict(W), HW            # VLine: the V41.2 straightness stack
                self.lrng = np.random.default_rng(seed + 7919 * (rank + 1))

            def reset(self, *a, **k):
                self.lvl = int(LEVELS[int(self.lrng.integers(len(LEVELS)))])
                return Base.reset(self, *a, **k)

            def step(self, action):
                obs, r, term, trunc, info = Base.step(self, action)
                K = self.K
                if term and (info.get('line') or {}).get('stop') == 'tilt13' and self.W.get('stop_charge'):
                    wt = int(round(WALK_S / 0.02))                       # the V50 13 deg stop: also the rest of the walk at the line-cost rate
                    rate_ep = K.get('extra_sum', 0.0) / max(K['n'], 1)
                    if K['n'] < wt - 5:
                        rate = min(rate_ep, getattr(self, '_ema_rate', rate_ep))
                        cs = max(float(self.W['stop_charge']) * rate * (wt - K['n']), -float(self.W.get('stop_cap', 5000.0)))
                        K['cost']['stopc'] += cs
                        r = float(r) + cs
                        info['line']['cost'] = dict(K['cost'])
                return obs, r, term, trunc, info
        inner = V52()
        inner.rank = rank
        C13.push_state(inner)
        env = Monitor(inner)
        env.reset(seed=seed + rank)
        return env
    return _init


if __name__ == '__main__':
    print(json.dumps({'arms': ARMS, 'W': line_W('RUN'), 'hw': HW, 'strait_ref': str(STRAIT_REF)}, indent=1, default=str))
