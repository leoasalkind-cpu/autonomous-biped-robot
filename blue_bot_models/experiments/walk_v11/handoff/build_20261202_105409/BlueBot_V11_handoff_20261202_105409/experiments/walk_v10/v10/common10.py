"""BlueBot Walk V10: shared definitions (SIMULATION ONLY; nothing outside experiments/walk_v10 is written).

Warm start for every arm: the exact V9-D 2000k composite (experiments/walk_v9/runs/v9_D/checkpoints/checkpoint_2000k), i.e. V8's full
controller and observation handling (frozen V05-A 450K base with its observation normaliser, V06-A2 400K startup correction with its
time window w(t), learned correction e with K8 = 0.5) carrying V9-D's trained e. Frozen comparisons: V9-D 2000k and V8-C 8500k.
"""
import copy
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
PKG = EXP.parents[1]
V9DIR = PKG / 'experiments' / 'walk_v9' / 'v9'
for p in (str(PKG / 'experiments' / 'walk_v8' / 'v8'), str(V9DIR), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import common9 as C9  # noqa: E402  (walk_v8 common: paths, 1.806 kg mass model, local V06A_PASSED, Juan stub)

CONFIG = EXP / 'config10.json'
RESULTS = EXP / 'results'
RUNS = EXP / 'runs'
V9D = PKG / 'experiments' / 'walk_v9' / 'runs' / 'v9_D' / 'checkpoints' / 'checkpoint_2000k'
V9D_SHA256 = '8de54519325c29d707e890fd8720bbbbccb0a01fcce3540b63226c5a13f33766'     # V9-D 2000k zip (chosen V9-D checkpoint)
V8C = C9.V8C
ARMS = ('A', 'B', 'C', 'D', 'E')
SEEDS = {'V10_DEV': 13_100_000, 'V10_FINAL': 13_600_000, 'V10_CHECK': 13_050_000, 'V10_FRICTION': 13_020_000}
REF_PERIOD = C9.REF_PERIOD
FOOT_NAMES = ('L', 'R')            # foot index 0 = MJCF right_foot = PHYSICAL LEFT (MJCF names are mirrored); 1 = physical right


def load_config(path=None):
    return json.loads(Path(path or CONFIG).read_text())


def arm_config(arm, cfg=None):
    cfg = copy.deepcopy(cfg or load_config())
    a = cfg['arms'][arm]
    for k, v in (a.get('set') or {}).items():
        C9._set(cfg, k, v)
    cfg['arm'], cfg['friction_kind'] = arm, a['friction']
    if abs(sum(cfg['shares'].values()) - 1.0) > 1e-9:
        raise SystemExit(f'arm {arm}: shares do not sum to 1')
    return cfg


def arm_diff(x, y, cfg=None):
    a, b = C9.flat(arm_config(x, cfg)), C9.flat(arm_config(y, cfg))
    return sorted((k, a.get(k), b.get(k)) for k in set(a) | set(b) if a.get(k) != b.get(k) and not k.startswith('arms.') and k != 'arm')


def v10_cfg_d(arm, cfg=None):
    """V9-D 2000k's own saved config (V8-C's config + the 10 s Pi profile + V9-D's reward block), with the V10 block added."""
    c10 = arm_config(arm, cfg)
    cfg_d = json.loads(Path(str(V9D) + '_config.json').read_text())
    cfg_d['robust']['v10'] = c10
    return cfg_d


sha = C9.sha
push_state = C9.push_state
EVAL_KG, EVAL_PLACEMENTS = C9.EVAL_KG, C9.EVAL_PLACEMENTS
planned_distance = C9.planned_distance
