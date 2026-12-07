"""BlueBot Walk V12: shared definitions (SIMULATION ONLY; writes only inside experiments/walk_v12; V11 code is imported, never edited).

Parent = V11 V9B-C1 checkpoint_1500k (config12.json 'parent'); its V8 controller stack, gait, limits and Pi profile come from its own saved
config. Arms AL / CL / AC (config12.json 'arms'). Foot 0 = physical LEFT everywhere.
"""
import copy
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
PKG = EXP.parents[1]
V11DIR = PKG / 'experiments' / 'walk_v11' / 'v11'
for p in (str(PKG / 'experiments' / 'walk_v8' / 'v8'), str(PKG / 'experiments' / 'walk_v9' / 'v9'), str(PKG / 'experiments' / 'walk_v10' / 'v10'), str(V11DIR), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import common11 as C11  # noqa: E402

CONFIG = EXP / 'config12.json'
RESULTS = EXP / 'results'
RUNS = EXP / 'runs'
ARMS = ('AL', 'CL', 'AC')
FOOT = C11.FOOT
EVAL_KG, EVAL_PLACEMENTS = C11.EVAL_KG, C11.EVAL_PLACEMENTS
push_state = C11.push_state
sha = C11.sha


def load_config(path=None):
    return json.loads(Path(path or CONFIG).read_text())


def parent_stem(cfg):
    return PKG / cfg['parent']['stem']


def control_stems(cfg):
    return {k: PKG / v['stem'] for k, v in cfg['controls'].items()}


def v12_block(cfg, arm, H, ff_m=0.0):
    """reward / episode block (as R10's 'v10' entry) for one arm at clearance target H with swing lift ff_m. arm None = evaluation-only scorer
    (V12 alignment bands, every term measured; the training weights are irrelevant for evaluation)."""
    c10 = C11.C10.arm_config('A')
    c10['steps']['gap_target_m'] = cfg['shared']['steps.gap_target_m']
    c10['friction_kind'] = cfg['shared']['friction_kind']
    c10['episode'] = copy.deepcopy(cfg['episode'])
    A = cfg['arms'][arm] if arm else {'terms': ['clearance', 'straight', 'width'], 'align': 'v12'}
    width = copy.deepcopy(cfg['width_v12'] if A['align'] == 'v12' else cfg['width_v11'])
    width.setdefault('cm', {'w': 0.0, 'free_deg': 3.0, 'full_deg': 10.0, 'ds_min_load_bw': 0.2, 'ds_max_z_mm': 3.0})
    if A['align'] != 'v12':
        width['cm'] = dict(cfg['width_v12']['cm'], w=0.0)               # measured (logged) but not charged under V11 alignment
    c10['v11'] = {'branch': arm or 'EVAL', 'stage': 'V12', 'terms': list(A['terms']), 'clear_target_m': float(H), 'clearance': cfg['clearance'],
                  'straight_b': cfg['straight_b'], 'width': width, 'terminal': cfg['terminal']}
    c10['v12'] = {'arm': arm, 'ff_m': float(ff_m), 'ff_gain': 1.0}
    c10['terminal'] = {k: cfg['terminal'][k] for k in ('stop_penalty', 'ret_ok', 'ret_fail')}
    return c10


def cfg_d_for(cfg, arm, H, ff_m=0.0, seconds=None):
    pstem = parent_stem(cfg)
    cfg_d = json.loads(Path(str(pstem) + '_config.json').read_text())
    blk = v12_block(cfg, arm, H, ff_m)
    if seconds:
        blk['episode']['walk_ticks'] = int(round(seconds / 0.02))
    cfg_d['robust']['v10'] = blk
    cfg_d['robust'].setdefault('v8', {}).setdefault('episodes', {}).setdefault('pi', {})
    cfg_d['robust']['v8']['episodes']['pi'].update({'v': blk['episode']['v'], 'accel': blk['episode']['accel'], 'walk_ticks': blk['episode']['walk_ticks']})
    return cfg_d


def feasibility(results=RESULTS):
    f = Path(results) / 'feasibility.json'
    return json.loads(f.read_text()) if f.exists() else None


def ff_for(feas, H):
    """swing lift (m) used at milestone H (0 for milestones reachable without it); None if H is beyond the demonstrated ceiling."""
    if feas is None:
        return 0.0
    m = feas['milestones'].get(f'{1000 * H:.0f}')
    if not m or not m['feasible']:
        return None
    return m['ff_mm'] / 1000.0


def milestones(cfg, feas):
    """the trained milestone ladder: config milestones up to the demonstrated ceiling."""
    out = []
    for H in cfg['curriculum']['milestones_m']:
        if ff_for(feas, H) is None:
            break
        out.append(H)
    return out
