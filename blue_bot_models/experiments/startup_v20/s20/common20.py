"""startup_v20 shared definitions (SIMULATION ONLY; writes only inside experiments/startup_v20).

Goal: balance when Blue Bot STARTS moving (initial walk from the homing crouch, walk after a STOP, turns from standing, walk after a turn,
a turn right after the opposite turn's hold). Primary parent = the robot actually floor-tested: Pi walker v19_sess_t17p50
(V13 CL clearance 3500k walk + V17 S_hybrid_res 3500k stop with the 0.8 s handoff + frozen V17 T_signed 2500k turn, P50 12 s profile, K3 finish,
turn forward speed 0.025). Secondary comparison: v19_sess_v3late (same walk / stop, V3 ckpt_15418k turn, LATE 14 s profile, 0.015 m/s arc, K1).
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
PKG = EXP.parents[1]
T4 = PKG / 'experiments' / 'turn_models' / 'turn_90_v4' / 't4'
if str(T4) not in sys.path:
    sys.path.insert(0, str(T4))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import common4 as C4  # noqa: E402

RUNS = EXP / 'runs'
RESULTS = EXP / 'results'
PI_WALKERS = PKG / 'experiments' / 'walk_v13' / 'physical' / 'pi_controller_ism330' / 'artifacts' / 'walkers'

# parents: (turn key for seq4 drivers, profile, turn forward speed)
PARENTS = {'t17p50': {'turn': 'T17', 'profile': 'P50', 'v_turn': 0.025, 'pi_bundle': 'v19_sess_t17p50'},
           'v3late': {'turn': 'V3', 'profile': 'LATE', 'v_turn': 0.015, 'pi_bundle': 'v19_sess_v3late'}}

# seed blocks, disjoint from every earlier block (<= 25.9 M used before). DEV = selection only, FINAL = reported only, TRAIN = learner.
SEEDS = {'DEV': 26100000, 'FINAL': 26700000, 'TRAIN': 26300000}
SURFACES = (('parquet', 'low'), ('mat', 'normal'))
PLACEMENTS = ('v7_shell', 'v7_cad')
V = 0.025
MASS_KG = 1.76

# start conditions. 'nominal' = the evaluation randomization (CoM / ankle / IMU pitch draws of the training range). Stress = nominal draw PLUS a
# fixed offset grounded in the floor observations (torso pitches forward when movement begins; homing tolerance 2.4 deg; Pi servo delay
# estimate ~25 ms = about one 20 ms tick): forward lean (CoM ahead, ankle dorsiflexed), stronger forward lean + one extra tick of servo delay,
# and a BACKWARD-tip case so a correction cannot win by leaning back.
STRESS = {'nominal': {'com_mm': 0.0, 'ankle_deg': 0.0, 'delay': 0},
          'fwd': {'com_mm': 8.0, 'ankle_deg': -2.0, 'delay': 0},
          'fwd_lag': {'com_mm': 12.0, 'ankle_deg': -3.0, 'delay': 1},
          'back': {'com_mm': -8.0, 'ankle_deg': 2.0, 'delay': 0}}

# frozen-weight startup changes (applied by env20.StartProxy on every walk / turn start; Pi-implementable: the Pi knows its last commanded
# targets and its own clock). blend_s = smoothstep blend from the HELD joint targets into the walking targets; ramp_k = reference amplitude
# ramp stretched by this factor (1.0 s -> ramp_k s, observation and actuation alike).
BLENDS = {'B0': {'blend_s': 0.0, 'ramp_k': 1.0, 'doc': 'current transition (parent)'},
          'B1': {'blend_s': 0.4, 'ramp_k': 1.0, 'doc': 'held targets -> walking targets over 0.4 s'},
          'B2': {'blend_s': 0.8, 'ramp_k': 1.6, 'doc': 'held targets -> walking targets over 0.8 s, reference ramp 1.0 -> 1.6 s'}}

# learned startup correction: bounded joint-target offset, full until 1.5 s after the start command, cosine fade to 0 at 2.5 s
CORR = {'k_rad': 0.05, 'full_s': 1.5, 'end_s': 2.5, 'filter': 0.25, 'n_act': 3,
        'groups': [[1, 5], [2, 6], [3, 7]], 'group_names': ['hip_pitch (both)', 'knee (both)', 'ankle_pitch (both)']}
# sagittal, left/right-symmetric: hip roll untouched (side-to-side weight transfer stays the parent's); per-joint / asymmetric offsets
# offsets would also move the parent's lateral weight transfer, which the floor problem (forward pitch) does not call for


def expand_corr(a3):
    import numpy as np
    out = np.zeros(8)
    for v, idx in zip(np.asarray(a3, float).ravel()[:3], CORR['groups']):
        out[idx] = v
    return out

BALANCE_STOPS = ('tilt', 'gyro', 'fell', 'broke', 'joint', 'fall')
EARLY_S = 6.0


def is_balance(stop):
    s = (stop or '').lower()
    return bool(s) and any(k in s for k in BALANCE_STOPS) and 'heading' not in s


def sha(p):
    return C4.sha(p)


def dumps(o):
    return C4.dumps(o)


wilson = C4.wilson


def load_json(p, default=None):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else default
