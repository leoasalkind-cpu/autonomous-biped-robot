"""V62 precise forward-pitch regulation, 12-12 evening (SIMULATION ONLY, Mac). Shared definitions.

User 12-12 ~18:50: two new PPO experiments from EXACTLY the V60.2 walking residual (bundle v19_sess_v60_2_pitch_8_13_2162k = checkpoint
pitch_v60_20261212/runs/v60_2_pitch_8_13/checkpoints/g1_2162k, sha256 c813b117d5f9...):
  v62_1_pitch_13  target forward pitch 13.0 deg        v62_2_pitch_14  target forward pitch 14.0 deg
Physical motivation (user, one assisted rug walk of V60.2): 10.3 deg mean pitch ~2.7 cm/s, 12.0 ~3.5, 15.2 ~5.0, 15.8 ~6.3; 20 deg safety stop.

PITCH REWARD (replaces V60's 8-13 deg cycle-mean band cost):
  x = signed forward pitch (deg) of the ACTUAL simulated torso = sim pitch + 3.2 deg (the measured robot-vs-sim standing offset, so x is
      what the robot's IMU reads and the targets match the physical measurements); not total tilt, not a commanded value
  e = (x - T) / 2.0;  pitch_penalty = lambda_pitch x 0.5 x (e^2 + e^4) x ramp;  reward -= pitch_penalty   at EVERY walking control tick
      (2 deg off = lambda, 4 deg off = 10 lambda, symmetric, zero only at T, no dead zone)
  ramp = the existing startup command ramp: min(1, current walking command / 0.025 m/s) (0 -> 1 over the first 2.5 s)
  lambda_pitch = the typical POSITIVE steady-state walking reward per tick measured on V60.2's own walks (measure_v62.py ->
      results/lambda_v62.json); 2 deg deviation costs ~ one tick's walking reward, 4 deg ~ ten.
CONFLICTS RESOLVED (isolated in this experiment only; V60 code untouched):
  * V50 hard 13 deg total-tilt stop  -> REPLACED by the Pi floor tilt rule as the training termination (the robot's own safety stop):
    boundary = 15 + 5 x forward share (max(p,0)^2 / (p^2 + r^2)), capped 20 deg; stop if total tilt > boundary (20 deg pure forward,
    15 deg roll or backward lean) - preserves the physical limit, allows 13 / 14 deg + normal sway
  * V50 barrier from 11.5 deg -> moved to 2 deg below that boundary (keeps fall protection, no conflict with 13 / 14)
  * V13 env's own tilt stop (robust.goal.stop_tilt_deg 15 on its IMU estimate) -> 20 (= the cap of the Pi rule above, which governs)
  * line VLine forward-pitch cost above 12 deg (k 0.134) -> OFF (would pull below 13)
  * V60 band cost [8, 13] -> OFF (replaced by the target penalty)
  * selection score: no 13 deg rule; sustained forward walking first, then pitch accuracy; candidates slower than 0.9 x the best
    so far are never promoted
UNCHANGED (as V60.2 was trained): V13 clearance reward (progress / velocity tracking, clearance, slip, straightness, heading), the V50
gait bands vs the v50_8 gait (k 3; foot lift preserved), the V60 longitudinal-stability terms, the stop charge, the realistic start,
KL anchor to v13_CL_clearance_3500k at 0.01, 1.839 kg, command 0.025 m/s, 50 % simulated rug / 50 % friction 4-10, every other
protective stop (fell, broke, gyro, heading), domain randomisation, PPO settings. Stopping / turning policies are separate networks in
the session bundle (not retrained)."""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
V60D = EXP / 'pitch_v60_20261212'
for p in (str(V60D), str(EXP / 'friction_v50_20261212')):
    if p not in sys.path:
        sys.path.insert(0, p)
import v60 as V60  # noqa: E402

V5, L = V60.V5, V60.L
RUNS = Path(os.environ.get('V62_RUNS', str(HERE / 'runs')))
RES = HERE / 'results'
START = V60D / 'runs/v60_2_pitch_8_13/checkpoints/g1_2162k'
START_SHA = 'c813b117d5f9502f294897157c5b6fd80f13bc0cc4f68a86434a7b250e8af309'
START_LABEL = 'V60.2 g1_2162k (= v19_sess_v60_2_pitch_8_13_2162k walk)'
OFFSET = 3.2
CMD = 0.025
_LAM = json.loads((RES / 'lambda_v62.json').read_text()) if (RES / 'lambda_v62.json').exists() else {}
LAMBDA = float(_LAM.get('lambda_pitch', 0.0))
TILT_RULE = {'base': 15.0, 'forward': 20.0, 'cap': 20.0, 'barrier_margin': 2.0, 'barrier_k': 0.3, 'env_stop_tilt_deg': 20.0}
STOP_CAP = 2.0e6       # V50 stop charge cap (50,000 in V60): a full walk of pitch penalty can exceed 79,000 at the start, so a lower cap
                       # would make falling early cheaper than walking on; with this cap a stop always costs >= the rest of the walk
ARMS = {
    'v62_1_pitch_13': {'target': 13.0, 'seed': 62100000},
    'v62_2_pitch_14': {'target': 14.0, 'seed': 62200000},
}
_B = V60.ARMS['v60_2_pitch_8_13']
for _a in ARMS.values():
    _a.update(family='v60_2', beta=_B['beta'], gait_k=_B['gait_k'], scale=1.0, start=str(START), anchor_ref=_B['anchor_ref'], share=_B['share'],
              band=(_a['target'], _a['target']))
FAM = {'v60_2': {'start': START, 'label': 'parent V60.2 g1_2162k', 'bundle': 'v19_sess_v60_2_pitch_8_13_2162k'}}
ANCHOR = V60.ANCHOR
LEVELS, WALK_S, TILT, PITCH = V60.LEVELS, V60.WALK_S, V60.TILT, {'start_s': 0.0}


def pi_boundary(p, r):
    """the Pi floor tilt rule: 15 deg + 5 x forward share, capped 20 (forward share = max(p, 0)^2 / (p^2 + r^2))"""
    d = p * p + r * r
    share = (max(p, 0.0) ** 2 / d) if d > 1e-9 else 0.0
    return min(TILT_RULE['cap'], TILT_RULE['base'] + (TILT_RULE['forward'] - TILT_RULE['base']) * share)


def pitch_penalty(x, T, lam):
    e = (x - T) / 2.0
    return lam * 0.5 * (e * e + e ** 4)


def gait_ref(arm=None):
    return V60.gait_ref('v60_2_pitch_8_13')


def cfg_d(arm=None):
    cd = V60.cfg_d('v60_2_pitch_8_13')
    cd['robust']['goal']['stop_tilt_deg'] = TILT_RULE['env_stop_tilt_deg']
    return cd


def make_env(cd, arm, rank, seed, ref, lam=None):
    B = ARMS[arm]
    T = float(B['target'])
    lam = LAMBDA if lam is None else float(lam)
    base_init = V60.make_env(cd, 'v60_2_pitch_8_13', rank, seed, ref)

    def _init():
        mon = base_init()                                                 # the V60.2 training env (v50_8 family), built in this worker
        inner = mon.env
        cls = type(inner)
        V5.TILT['limit_deg'] = 99.0                                       # V50 hard 13 deg stop OFF (the Pi rule below replaces it)
        V5.TILT['barrier_from_deg'] = 99.0                                # V50 barrier from 11.5 OFF (Pi-rule barrier below)
        V5.STOPC['cap'] = STOP_CAP
        inner.pitch_on = False                                            # line VLine cost above 12 deg OFF
        inner.band = (-1e9, 1e9)                                          # V60 band cost OFF (band_err = 0 always)

        class V62(cls):
            def step(self, action):
                obs, r, term, trunc, info = cls.step(self, action)
                e = self.env
                ti, pe, ro = V5.tilt_est(e)                               # pe = sim pitch + 3.2 (signed), ro = roll
                cmd = float(getattr(e.command, 'forward', CMD) or 0.0)
                ramp = min(1.0, max(0.0, cmd / CMD))
                pp = pitch_penalty(pe, T, lam) * ramp
                bnd = pi_boundary(pe, ro)
                cb = -TILT_RULE['barrier_k'] * max(0.0, ti - (bnd - TILT_RULE['barrier_margin'])) ** 2
                Q = self.Q62
                Q['n'] += 1
                Q['pen'] += pp
                Q['barrier'] += cb
                Q['x'].append(pe)
                Q['ramp'].append(ramp)
                cst = -pp + cb
                stop = None
                self.G['extra'] += cst                                    # the V50 stop charge covers the pitch penalty too
                if not (term or trunc) and ti > bnd:                      # the Pi floor tilt rule = training termination
                    stop = 'pi_tilt'
                    term = True
                    G = self.G
                    ch = float(self.r9.stop_charge()) if hasattr(self.r9, 'stop_charge') else 0.0
                    wt = int(round(WALK_S / 0.02))                        # + the V50 stop charge (rest of the walk at this walk's cost rate)
                    rate = min(0.0, G['extra'] / max(G['n'], 1), getattr(self, '_ema50', 0.0))
                    cs = max(rate * max(0, wt - G['n']), -STOP_CAP) if G['n'] < wt - 5 else 0.0
                    G['cost_stop'] += -50.0 + ch + cs
                    cst += -50.0 + ch + cs
                r = float(r) + cst
                if term or trunc:
                    info = dict(info)
                    ln = dict(info.get('line') or {})
                    if stop:
                        ln['stop'] = stop
                    X = np.asarray(Q['x'])
                    W = np.asarray(Q['ramp']) >= 0.999
                    xs = X[W] if W.any() else X
                    err = xs - T
                    ln['v62'] = {'target': T, 'lambda': lam, 'pitch_mean': float(np.mean(xs)) if len(xs) else None, 'pitch_std': float(np.std(xs)) if len(xs) else None,
                                 'abs_err': float(np.mean(np.abs(err))) if len(xs) else None, 'rms_err': float(np.sqrt(np.mean(err ** 2))) if len(xs) else None,
                                 'in05': float(np.mean(np.abs(err) <= 0.5)) if len(xs) else None, 'in1': float(np.mean(np.abs(err) <= 1.0)) if len(xs) else None,
                                 'in2': float(np.mean(np.abs(err) <= 2.0)) if len(xs) else None, 'pitch_min': float(np.min(X)) if len(X) else None,
                                 'pitch_max': float(np.max(X)) if len(X) else None, 'pen_sum': Q['pen'], 'barrier_sum': Q['barrier'], 'stop_pitch': float(pe),
                                 'ticks': Q['n']}
                    info['line'] = ln
                return obs, r, term, trunc, info

            def reset(self, *a, **k):
                self.Q62 = {'n': 0, 'pen': 0.0, 'barrier': 0.0, 'x': [], 'ramp': []}
                return cls.reset(self, *a, **k)
        inner.__class__ = V62
        inner.Q62 = {'n': 0, 'pen': 0.0, 'barrier': 0.0, 'x': [], 'ramp': []}
        mon.reset(seed=seed + rank)
        return mon
    return _init


if __name__ == '__main__':
    print(json.dumps({'arms': ARMS, 'lambda': LAMBDA, 'tilt_rule': TILT_RULE, 'start': str(START)}, indent=1, default=str))
