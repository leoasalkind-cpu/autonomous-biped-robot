"""BlueBot Walk V22 shared definitions (SIMULATION ONLY; writes only inside experiments/walk_v22).

Goal: straighter, balanced walking that KEEPS V21's higher foot clearance and longer step, on a stepping pattern the Pi can execute.
Parent: V21 best checkpoint 48750k. Physical baseline unchanged: Pi walker v19_sess_t17p50.
"""
import hashlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
PKG = EXP.parents[1]
for p in (str(HERE), str(PKG / 'experiments' / 'walk_v21' / 'v21'), str(PKG / 'experiments' / 'walk_v13' / 'v13')):
    if p not in sys.path:
        sys.path.insert(0, p)
import common13  # noqa: E402,F401  (V8-V13 module paths)

RUNS, RESULTS = EXP / 'runs', EXP / 'results'
PARENT = PKG / 'experiments/walk_v21/runs/v21_20261206/best/v21_48750k.zip'
PARENT_SHA256 = '7d63e5f3d609b014ed4a58ae8676a875d4c46e743664ddd33bafba786d98264a'
V13_ZIP = PKG / 'experiments/walk_v13/runs/v13_20261203/CL_clearance/checkpoints/checkpoint_3500k.zip'
ANKLE_DIR = PKG / 'calibration/ankle_clearance_20261207'
POWERED_ANKLE_WINDOW_DEG = (-19.68, 18.96)          # deployed motion window (every powered move incl. homing), tighter than the controller interval

# seed blocks, fresh (V21 pieval 22.2 M, V21 train 21 000+, V21 eval 21.9 M)
SEEDS = {'DEV': 23100000, 'TRAIN': 23300000, 'FINAL': 23500000}
SURFACES = {'parquet': [0.4, 0.5], 'mat': [0.725, 1.2]}   # V13 evaluation grip bands (low / normal friction)
PLACEMENTS = ('v7_shell', 'v7_cad')
KG = 1.76
SECONDS = 15.0
PI = {'tilt_deg': 15.0, 'gyro': 3.0, 'heading_deg': 20.0, 'lag_deg': 6.0, 'lag_s': 0.6, 'jump_rad': 0.12}

# stepping patterns: V21 level-0.95 geometry (lift, crouch, amplitude; stride geometry held equal by speed_gain) at different timings
P0, S0 = 0.5135092091068567, 0.39670189006182005
GEO = {'lift_m': 0.038428435374588676, 'crouch_m': 0.009190276760331658, 'ref_amp': 0.891625, 'speed_gain_at_P0': 2.425}


def pattern(name, period, swing_frac):
    sg = GEO['speed_gain_at_P0'] * P0 * (1 - S0) / (period * (1 - swing_frac))
    return {'name': name, 'period': period, 'swing_frac': swing_frac, 'lift_m': GEO['lift_m'], 'crouch_m': GEO['crouch_m'], 'ref_amp': GEO['ref_amp'],
            'speed_gain': sg, 'cadence_steps_per_s': 2.0 / period, 'swing_s': period * swing_frac}


PATTERNS = {
    'V13': {'name': 'V13', 'period': P0, 'swing_frac': S0, 'lift_m': 0.008568707491773601, 'crouch_m': 0.012805535206633172, 'ref_amp': 0.7324999999999997,
            'speed_gain': 1.0, 'cadence_steps_per_s': 2.0 / P0, 'swing_s': P0 * S0},
    'R0': pattern('R0', P0, S0),             # V21 original (reference step 14.1 deg / tick)
    'R1': pattern('R1', 1.15, 0.45),         # 5.6 deg / tick
    'R2': pattern('R2', 1.30, S0),           # 5.7 deg / tick
    'R3': pattern('R3', 1.30, 0.45),         # 5.1 deg / tick
}

# V21 / V13 gait metrics (Pi-matched diagnostic, experiments/walk_v21/results/pieval21, 2026-12-07): 0.025 m/s command, Pi protections WITHOUT the
# target-step stop (V21 L0.95 / V13 own pattern), median over ALL attempts (160 starts; most V21 attempts ended early). Toe apex = per
# scheduled swing, the peak of the lowest toe-corner point above its resting height; ankle lift = mean foot-body height above rest during the
# scheduled swing; step length = landed foot ahead of the other foot along the start heading, at each scheduled touchdown.
# NOTE the pieval21 'right/left' columns were the MJCF body names; MJCF right_foot = PHYSICAL LEFT. Physical labels below.
REFERENCE_GAIT = {'V21': {'toe_apex_mm': {'phys_left': 36.0, 'phys_right': 33.0}, 'ankle_lift_mm': 17.6, 'step_mm': 31.0},
                  'V13': {'toe_apex_mm': {'phys_left': 25.0, 'phys_right': 24.0}, 'ankle_lift_mm': 13.9, 'step_mm': 23.0}}
# MINIMUM RETAINED IMPROVEMENT (fixed before any V22 checkpoint is evaluated): at least 60 % of V21's gain over V13, per foot, on the same metric
# definitions, median over all attempts that took >= 4 scheduled steps, at the 0.025 m/s primary command.
RETAIN_FRAC = 0.6
MIN_RETAINED = {'toe_apex_mm': {s: REFERENCE_GAIT['V13']['toe_apex_mm'][s] + RETAIN_FRAC * (REFERENCE_GAIT['V21']['toe_apex_mm'][s] - REFERENCE_GAIT['V13']['toe_apex_mm'][s])
                                for s in ('phys_left', 'phys_right')},
                'step_mm': REFERENCE_GAIT['V13']['step_mm'] + RETAIN_FRAC * (REFERENCE_GAIT['V21']['step_mm'] - REFERENCE_GAIT['V13']['step_mm']),
                'ankle_lift_mm': REFERENCE_GAIT['V13']['ankle_lift_mm'] + RETAIN_FRAC * (REFERENCE_GAIT['V21']['ankle_lift_mm'] - REFERENCE_GAIT['V13']['ankle_lift_mm'])}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def wilson(k, n, z=1.96):
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0.0, c - h), min(1.0, c + h)]


def dumps(o):
    return json.dumps(o, indent=1, default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x))


def ankle_intervals():
    """measured calibration interval (rad) intersected with the powered motion window, per physical-order ankle index."""
    import ankle21
    lf, rf = ankle21.latest_files(ANKLE_DIR)
    iv = ankle21.load_intervals(lf, rf)
    w = [math.radians(x) for x in POWERED_ANKLE_WINDOW_DEG]
    return {i: (max(a, w[0]), min(b, w[1])) for i, (a, b) in iv.items()}, (str(lf), str(rf))
