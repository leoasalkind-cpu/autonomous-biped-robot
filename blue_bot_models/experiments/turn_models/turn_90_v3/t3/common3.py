"""turn_90_v3 shared definitions (SIMULATION ONLY; writes only inside experiments/turn_models/turn_90_v3; V15-V18 code imported, never edited).

Experiment V3 = slower-turn profiles + a trained child of the V17 turn.
Parent: V17 T_signed checkpoint_2500k (night_v17/runs/v17_20261205/T_signed/checkpoints/checkpoint_2500k.zip, sha256 5c6ffcfe5701...) with the V18
K3 finish (closed-loop PI heading correction before the brake) and the hybrid stop (S_hybrid_res checkpoint_3500k, sha256 37310a42d998..., fixed
0.8 s handoff to k_post 0.15) = the Pi walker v17_turn_k3_2500k.
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
PKG = EXP.parents[2]
for p in (PKG / 'experiments' / 'night_v17' / 'n17', PKG / 'experiments' / 'v18_followups' / 'f18', PKG / 'experiments' / 'stop_and_stand_v15' / 's15', HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import common17 as C17  # noqa: E402

RUNS = EXP / 'runs'
RESULTS = EXP / 'results'
RUN17 = PKG / 'experiments' / 'night_v17' / 'runs' / 'v17_20261205'
CFG17 = str(RUN17 / 'config_used.json')
T_ZIP = str(RUN17 / 'T_signed' / 'checkpoints' / 'checkpoint_2500k.zip')
S_ZIP = str(RUN17 / 'S_hybrid_res' / 'checkpoints' / 'checkpoint_3500k.zip')
T_SHA = '5c6ffcfe5701d5abeb7bf0dee8a51afa6653766e2ebbc31e8d3c43b7d5b2fdbf'
S_SHA = '37310a42d998937dd0459dd57142242e3d2d1ccce16895df0bd6504cfb9dcd80'
K3 = json.loads((PKG / 'experiments' / 'v18_followups' / 'runs' / 'turn' / 'fresh_variants.json').read_text())['K3_PI+hybrid_stop']
# K3 finish with the turn policy itself acting through the stop (same 0.8 s handoff) = V18 'K1' structure: one signed policy throughout (training)
K1_STOP = {'kind': 'turn_handoff', 'k_post': K3['stop']['k_post'], 'handoff_s': K3['stop']['handoff_s'], 'trigger': dict(K3['stop']['trigger'])}
PROFILES = {'P100': 1.0, 'P75': 0.75, 'P50': 0.5}       # angular-speed scale of the V17 heading profile (turn_rate 15 deg/s nominal); forward speed unchanged
# seed blocks: disjoint from V17 (17xxxxxx eval), V18 (23100000 / 23200000 / 23600000 / 23700000) and every other block used before
SEEDS = {'DEV': 24100000, 'FINAL': 24700000, 'RESTART': 24900000}
PLAN_LIMIT_DEG = 20.0


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def verify_parents():
    got = {'T': sha(T_ZIP), 'S': sha(S_ZIP)}
    if got != {'T': T_SHA, 'S': S_SHA}:
        raise SystemExit(f'parent checkpoint identity mismatch: {got}')
    return got


def wilson(k, n, z=1.96):
    if n == 0:
        return (float('nan'), float('nan'))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return (c - h, c + h)
