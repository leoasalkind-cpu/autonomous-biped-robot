"""BlueBot Walk V16 shared definitions (SIMULATION ONLY; writes only inside experiments/walk_v16; V8-V15 code is imported, never edited).
Lanes: B_3cm (conditional), B_4cm, B_5cm from V14 Lane B checkpoint_13000k; A_4cm, A_5cm from V14 Lane A checkpoint_5000k. Foot 0 = physical LEFT."""
import copy
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
PKG = EXP.parents[1]
V14DIR = PKG / 'experiments' / 'walk_v14' / 'v14'
for p in (str(V14DIR), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import common14 as C14  # noqa: E402  (puts V8-V13 on sys.path)

CONFIG = EXP / 'config16.json'
RESULTS = EXP / 'results'
RUNS = EXP / 'runs'
FOOT = C14.FOOT
sha = C14.sha
push_state = C14.push_state
wilson = C14.wilson
BALANCE_STOPS = C14.BALANCE_STOPS
FALL_STOPS = C14.FALL_STOPS
PARENTS = ('B', 'A')


def load_config(path=None):
    return json.loads(Path(path or CONFIG).read_text())


def calib(path=None):
    f = Path(path) if path else RESULTS / 'calibration.json'
    return json.loads(f.read_text()) if f.exists() else None


def eval_kg(cfg):
    return float(cfg['robot']['mass_kg'])


def placements(cfg):
    return [(p, eval_kg(cfg)) for p in cfg['robot']['placements']]


def planned_m(cfg, seconds=None):
    return C14.planned_m(cfg, seconds)


def parent_of(cfg, who):
    """who = a lane name or a parent key ('A' / 'B') -> parent key"""
    return who if who in cfg['parents'] else cfg['lanes'][who]['parent']


def parent_stem(cfg, who):
    return PKG / cfg['parents'][parent_of(cfg, who)]['parent_stem']


def active_lanes(cfg, cal):
    """lanes trained in this run: every non-conditional lane + B_3cm only if preflight found no parent averaging about 3 cm."""
    out = []
    for n in cfg['order']:
        L = cfg['lanes'][n]
        if L.get('conditional') and not ((cal or {}).get('reference_3cm', {}).get('train_B_3cm')):
            continue
        out.append(n)
    return out


def cal_lane(cal, who, cfg):
    """the calibration entry of a lane's parent (C14.block reads cal['lanes'][lane])."""
    return cal['parents'][parent_of(cfg, who)]


def v16_block(cfg, cal, lane, parent):
    P = cfg['parents'][parent]
    c = (cal or {}).get('parents', {}).get(parent, {})
    return {'lane': lane, 'parent': parent, 'objective': P['objective'], 'target_m': cfg['lanes'][lane]['target_m'] if lane else None,
            'lift': copy.deepcopy(cfg['lift']), 'swing_dur_med_s': c.get('swing_dur_med_s', 0.2), 'v_ss': c.get('v_ss', 0.08),
            'pitch_free_deg': c.get('pitch_free_deg', 6.0), 'clear_H_m': 0.030 if P['objective'] == 'clearance' else None}


def cfg_d_for(cfg, who, cal, training=True, seconds=None, scorer_lane=None):
    """the parent's own saved config (controller, gait, limits, Pi profile) + the V14 block (balance, pushes, the parent's V13 objective) as robust.v10
    + the V16 lift block + the 1.76 kg mass model. who: lane or parent key (whose parent config); scorer_lane: whose reward (None = evaluation, nothing paid)."""
    parent = parent_of(cfg, who)
    cfg_d = json.loads(Path(str(parent_stem(cfg, parent)) + '_config.json').read_text())
    cal14 = dict(cal or {})
    cal14['lanes'] = {n: cal_lane(cal, n, cfg) for n in cfg['lanes']} if cal else {}
    blk = C14.block(cfg, scorer_lane, cal14 if cal else None, training, seconds)
    if scorer_lane is None:                                                   # evaluation scorer: nothing charged, but the parent's natural lean is logged
        blk['v14']['balance']['pitch_free_deg'] = (cal or {}).get('parents', {}).get(parent, {}).get('pitch_free_deg', blk['v14']['balance']['pitch_free_deg'])
        blk['v14']['balance']['pitch_full_deg'] = blk['v14']['balance']['pitch_free_deg'] + blk['v14']['balance']['pitch_full_extra_deg']
    blk['v16'] = v16_block(cfg, cal, scorer_lane, parent)
    cfg_d['robust']['v10'] = blk
    cfg_d['robust'].setdefault('v8', {}).setdefault('episodes', {}).setdefault('pi', {})
    cfg_d['robust']['v8']['episodes']['pi'].update({'v': blk['episode']['v'], 'accel': blk['episode']['accel'], 'walk_ticks': blk['episode']['walk_ticks']})
    R = cfg['robot']
    cfg_d['robust']['juan'] = {**cfg_d['robust']['juan'], 'heavy_kg': list(R['train_heavy_kg']), 'heavy_scale': list(R['train_heavy_scale']), 'p_heavy': 1.0,
                               'placements': list(R['placements'])}
    return cfg_d


def c2(x, free, full):
    return min(1.0, (max(0.0, x - free) / max(full - free, 1e-9)) ** 2)


def fmt_cm(x):
    return '-' if x is None or not math.isfinite(x) else f'{100 * x:.2f}'
