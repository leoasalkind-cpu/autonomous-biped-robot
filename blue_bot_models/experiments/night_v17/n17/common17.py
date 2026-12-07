"""Night V17 shared definitions (SIMULATION ONLY; writes only inside experiments/night_v17; V8-V16 code is imported, never edited).

Three experiments share this Mac (target compute split 60 / 30 / 10):
  T  Turn_Left() / Turn_Right()  - one policy conditioned on the signed target angle, from V13 v13_cl_str_4000k
  S  Stop_and_Stand() hold       - V15 braking + smooth handoff to the v1 stand controller, from v15_v13_straight final checkpoint_4000k
  L  exploratory high-step walker - V16 mean ankle lift, wider residual / relaxed shaping, from V14 Lane B checkpoint_13000k
Foot 0 = physical LEFT (MJCF names mirrored)."""
import copy
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
PKG = EXP.parents[1]
S15DIR = PKG / 'experiments' / 'stop_and_stand_v15' / 's15'
V16DIR = PKG / 'experiments' / 'walk_v16' / 'v16'
for p in (str(S15DIR), str(V16DIR), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import common15 as C15  # noqa: E402  (V8-V14 on sys.path)
import common16 as C16  # noqa: E402

C14 = C15.C14
RUNS = EXP / 'runs'
RESULTS = EXP / 'results'
CONFIG = EXP / 'config17.json'
sha = C14.sha
push_state = C14.push_state
wilson = C14.wilson
FOOT = C14.FOOT

S15_ROOT = PKG / 'experiments' / 'stop_and_stand_v15' / 'runs' / 's15_20261204'
V13_STR = 'experiments/walk_v13/runs/v13_20261203/CL_straight/checkpoints/checkpoint_4000k'
V15_STR_FINAL = 'experiments/stop_and_stand_v15/runs/s15_20261204/v15_v13_straight/checkpoints/checkpoint_4000k'
V14_B13 = 'experiments/walk_v14/runs/v14_20261204/B_clearance/checkpoints/checkpoint_13000k'


def load_config(path=None):
    return json.loads(Path(path or CONFIG).read_text())


def cfg15():
    """the frozen V15 run config (walk profile, stop pieces, success rules, seeds)."""
    return C15.load_config(S15_ROOT / 'config_used.json')


def cfg_d_turn(cfg, training=True):
    """V13 straight parent's own config + the V15 walking scorer / stop block (as V15 built it) + the V17 turn block."""
    c15 = cfg15()
    c15 = copy.deepcopy(c15)
    c15['stop'].update(cfg['turn']['stop_overrides'])
    cfg_d = C15.cfg_d_for(c15, V13_STR)
    cfg_d['robust']['v10']['s15']['success'] = copy.deepcopy(c15['success'])
    cfg_d['robust']['v10']['t17'] = copy.deepcopy(cfg['turn'])
    return cfg_d


def cfg_d_stop(cfg, arm=None):
    """V15's own config for v15_v13_straight (walking parent V13 straight) + the V17 hybrid stop block (arm overrides)."""
    c15 = copy.deepcopy(cfg15())
    if arm is not None:
        A = cfg['stop']['arms'][arm]
        c15['reward'].update(A.get('reward') or {})
    cfg_d = C15.cfg_d_for(c15, V13_STR)
    blk = copy.deepcopy(cfg['stop']['hybrid'])
    if arm is not None:
        blk.update(cfg['stop']['arms'][arm].get('hybrid') or {})
    cfg_d['robust']['v10']['s17'] = blk
    return cfg_d


def cfg16():
    return C16.load_config(PKG / 'experiments' / 'walk_v16' / 'runs' / 'v16_20261204' / 'config_used.json')


def cal16():
    return C16.calib(PKG / 'experiments' / 'walk_v16' / 'runs' / 'v16_20261204' / 'calibration.json')


def cfg_d_lift(cfg, arm, training=True, scorer=True):
    """V16 B-family config (B 13000k parent, V16 lift block, 1.76 kg) with the V17 lift arm: target H, shaping scales, residual widening."""
    c16 = copy.deepcopy(cfg16())
    L = cfg['lift']
    A = L['arms'][arm]
    lane = 'B_4cm'                                         # the V16 B-family lane template (target replaced below)
    c16['lanes'][lane]['target_m'] = float(L['target_m'])
    cfg_d = C16.cfg_d_for(c16, lane, cal16(), training=training, scorer_lane=lane if scorer else None)
    blk = cfg_d['robust']['v10']
    cfg_d['robust'].setdefault('v8', {}).setdefault('reward', {})
    for path, f in (A.get('scales') or {}).items():               # dotted path under cfg_d['robust'] -> multiply
        node = cfg_d['robust']
        parts = path.split('.')
        ok = True
        for q in parts[:-1]:
            if q not in node:
                ok = False                                     # block absent (e.g. the evaluation scorer has no reward blocks): nothing to scale
                break
            node = node[q]
        if not ok:
            continue
        if parts[-1] not in node and parts[0] == 'v8':
            import env_v8 as _V8
            node[parts[-1]] = _V8.R8[parts[-1]]
        if parts[-1] in node:
            node[parts[-1]] = float(node[parts[-1]]) * float(f)
    for k, v in (A.get('balance') or {}).items():
        blk['v14']['balance'][k] = v
    blk['l17'] = {'arm': arm, 'extra_rad': float(A.get('extra_rad', 0.0)), 'scales': dict(A.get('scales') or {}), 'target_m': float(L['target_m']),
                  'parent_zip': str(PKG / cfg['parents']['L']) + '.zip'}
    return cfg_d
