"""BlueBot Walk V23 (SIMULATION ONLY): three arms that keep a relatively high step while raising reliability / stability / straightness under
every Pi protection. Built on V22's environment (stop-charge fix + gentle curriculum). See ../PLAN_V23.md."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
V22 = HERE.parents[1] / 'walk_v22' / 'v22'
sys.path.insert(0, str(V22))
import common22 as C22  # noqa: E402

PKG = C22.PKG
sys.path.insert(0, str(PKG / 'experiments' / 'walk_v21' / 'v21'))
ROOT = HERE.parent
RESULTS = ROOT / 'results'
V22_RERUN = PKG / 'experiments' / 'walk_v22' / 'runs' / 'v22_20261208'
SEEDS = {'DEV': 24100000, 'TRAIN': 24300000, 'FINAL': 24500000}
CMDS = (0.025, 0.02)

# pre-registered acceptance (FINAL, every Pi protection; "slightly lower than V21, never V13 levels")
ACCEPT = {'toe_apex_worse_foot_mm': 28.0, 'ankle_lift_mean_mm': 15.0, 'step_mean_mm': 22.0}
MIN_RETAINED_V23 = {'toe_apex_mm': {'phys_left': 28.0, 'phys_right': 28.0}, 'step_mm': 22.0, 'ankle_lift_mm': 15.0}


def target_pattern(name, lift_m, period, swing_frac, stride_scale=1.0):
    P = C22.pattern(name, period, swing_frac)
    P['lift_m'] = lift_m
    P['speed_gain'] *= stride_scale
    P['stride_scale'] = stride_scale
    return P


ARMS = {
    'A': {'desc': 'finish the V22 road: V21 height (38 mm), fastest Pi-feasible timing at that height',
          'target': target_pattern('V23A', 0.038428435374588676, 1.08, 0.45), 'parent': 'v22_rerun_final', 'cur0': 'v22_rerun_final',
          'train_cmds': ((0.025, 0.7), (0.02, 0.3)), 'primary_cmd': 0.025, 'up_complete': 0.5, 'floor_mm': 28.0, 'rw_mult': {}, 'rw_mult_from_c': 1.0},
    'B': {'desc': 'meet in the middle: 31 mm reference lift, 0.92 s period (2.17 steps / s)',
          'target': target_pattern('V23B', 0.031, 0.92, 0.45), 'parent': 'v21_best', 'cur0': 0.0,
          'train_cmds': ((0.025, 1.0),), 'primary_cmd': 0.025, 'up_complete': 0.6, 'floor_mm': 28.0,
          'rw_mult': {'w_lat': 1.5, 'w_head': 1.5}, 'rw_mult_from_c': 0.5},
    'C': {'desc': 'slow and steady: 28 mm reference lift, 0.84 s period, 0.02 m/s, stride x0.8, balance / straightness x2',
          'target': target_pattern('V23C', 0.028, 0.84, 0.45, stride_scale=0.8), 'parent': 'v21_best', 'cur0': 0.0,
          'train_cmds': ((0.02, 1.0),), 'primary_cmd': 0.02, 'up_complete': 0.6, 'floor_mm': 28.0,
          'rw_mult': {'w_lat': 2.0, 'w_head': 2.0, 'w_tilt': 2.0}, 'rw_mult_from_c': 0.0},
}


def v22_rerun_final():
    import os
    if os.environ.get('V23_TEST_A_PARENT'):                       # dry runs only
        return os.environ['V23_TEST_A_PARENT'], 0.0
    t = json.loads((V22_RERUN / 'train' / 'train_state.json').read_text())
    if not t.get('final'):
        raise SystemExit('V22 rerun has no final checkpoint yet')
    return t['final']['stem'] + '.zip', float(t.get('cur', 0.0))


def resolve(arm):
    a = ARMS[arm]
    if a['parent'] == 'v21_best':
        return str(C22.PARENT), float(a['cur0'])
    return v22_rerun_final()


def dumps(x):
    return C22.dumps(x)
