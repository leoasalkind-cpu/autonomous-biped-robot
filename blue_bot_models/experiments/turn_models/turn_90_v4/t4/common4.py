"""turn_90_v4 shared definitions (SIMULATION ONLY; writes only inside experiments/turn_models/turn_90_v4 and experiments/night_v19).

Experiment V4 = turns FROM REST after a real stop (the presentation sequence), an improved finish, and walk-away on the new heading.
Training parent: turn_90_v3 best = runs/v3_20261205/best/ckpt_15418k.zip (sha256 7b804a1121f4..., vecnormalize 99d361c4dc63...).
Frozen baseline: V17 T_signed checkpoint_2500k at the half-speed profile with the K3 finish + hybrid stop (= Pi walker v17_turn_k3_2500k_p50).
Presentation walker: V13 CL clearance checkpoint_3500k (Pi v13_cl_clr_3500k, sha256 c218db63c7f0...). Stop: V17 S_hybrid_res checkpoint_3500k with
the fixed 0.8 s handoff (Pi v17_stop_hres_3500k).
"""
import hashlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
PKG = EXP.parents[2]
V3T = PKG / 'experiments' / 'turn_models' / 'turn_90_v3' / 't3'
for p in (PKG / 'experiments' / 'night_v17' / 'n17', PKG / 'experiments' / 'v18_followups' / 'f18', PKG / 'experiments' / 'stop_and_stand_v15' / 's15', V3T, HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import common3 as C3  # noqa: E402

C17 = C3.C17
RUNS = EXP / 'runs'
RESULTS = EXP / 'results'
CFG17 = C3.CFG17
T_ZIP = C3.T_ZIP                       # V17 T_signed 2500k (frozen baseline)
S_ZIP = C3.S_ZIP                       # V17 S_hybrid_res 3500k (stop)
V3_ZIP = str(PKG / 'experiments' / 'turn_models' / 'turn_90_v3' / 'runs' / 'v3_20261205' / 'best' / 'ckpt_15418k.zip')
W_CLR_ZIP = str(PKG / 'experiments' / 'walk_v13' / 'runs' / 'v13_20261203' / 'CL_clearance' / 'checkpoints' / 'checkpoint_3500k.zip')
W_STR_ZIP = str(PKG / 'experiments' / 'walk_v13' / 'runs' / 'v13_20261203' / 'CL_straight' / 'checkpoints' / 'checkpoint_4000k.zip')
SHA = {'T17': C3.T_SHA, 'S17': C3.S_SHA,
       'V3': '7b804a1121f4e8880c6cf28bc03f90871af325685425101a517bf58d2ae3ff60',
       'V3_vecnorm': '99d361c4dc63c45f2e07756ffd5bfff961a7e407c047ef57378fec98974ec050',
       'W_CLR': 'c218db63c7f07fe94315362b876dc9f16997e0c9dfa05dfffe54affacbec2644',
       'W_STR': 'e5bf6d770b7505978b36c56533d5872923efe883871a948ff58bdc1e0406b3ed'}
K3 = C3.K3
K1_STOP = C3.K1_STOP
PLAN_LIMIT_DEG = 20.0
# seed blocks: disjoint from every earlier block (14-24.9 M used before)
SEEDS = {'DEV': 25100000, 'FINAL': 25700000, 'TRAIN': 25300000}
# surfaces: the V15 evaluation grips (friction scale ranges); simulated floors are rigid, so "mat" differs from "parquet" by friction only
SURFACES = {'parquet': 'low', 'mat': 'normal'}
V_PRIMARY = 0.025

# turn heading profiles (angle fraction g(x), x = time / T). P50 = V3's selected profile (minimum jerk, 90 deg over 12 s).
PROFILES = {
    'P50': {'kind': 'minjerk', 'T': 12.0},
    'P40': {'kind': 'minjerk', 'T': 15.0},
    'LATE': {'kind': 'late', 'T1': 7.0, 'T2': 7.0, 'slow_deg': 25.0},     # 65 deg in 7 s, then the last 25 deg over 7 s (decelerating to 0)
}
RADII = {'R0': 0.025, 'Rtight': 0.015, 'Rwide': 0.035}                    # forward-speed command during the turn (m/s): arc radius ~ v / turn rate


def minjerk(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * x * (10.0 - 15.0 * x + 6.0 * x * x)


def profile_T(p):
    return p['T'] if p['kind'] == 'minjerk' else p['T1'] + p['T2']


def profile_g(p, x, angle_deg=90.0):
    """fraction of the turn planned at normalized time x."""
    x = min(max(x, 0.0), 1.0)
    if p['kind'] == 'minjerk':
        return minjerk(x)
    T1, T2, sd = p['T1'], p['T2'], p['slow_deg']
    A = abs(angle_deg)
    a1 = A - sd
    t = x * (T1 + T2)
    s1 = (2.0 * sd / T2) * T1 / a1                                        # slope matching at the junction
    if t <= T1:
        u = t / T1
        h = (s1 - 2.0) * u ** 3 + (3.0 - s1) * u ** 2
        return a1 * h / A
    u = (t - T1) / T2
    return (a1 + sd * (1.0 - (1.0 - u) ** 2)) / A


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def verify_parents():
    got = {'T17': sha(T_ZIP), 'S17': sha(S_ZIP), 'V3': sha(V3_ZIP), 'V3_vecnorm': sha(V3_ZIP[:-4] + '_vecnormalize.pkl'),
           'W_CLR': sha(W_CLR_ZIP), 'W_STR': sha(W_STR_ZIP)}
    bad = {k: v for k, v in got.items() if v != SHA[k]}
    if bad:
        raise SystemExit(f'parent checkpoint identity mismatch: {bad}')
    return got


wilson = C3.wilson


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def dumps(o):
    return json.dumps(o, indent=1, default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x))
