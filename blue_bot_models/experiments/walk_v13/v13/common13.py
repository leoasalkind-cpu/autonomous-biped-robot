"""BlueBot Walk V13 shared definitions (SIMULATION ONLY; writes only inside experiments/walk_v13; V8-V12 code is imported, never edited).

Runs: <PARENT>_<objective> for PARENT in (AL, CL) and objective in config13 objective_order. Foot 0 = physical LEFT everywhere.
"""
import copy
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
PKG = EXP.parents[1]
V12DIR = PKG / 'experiments' / 'walk_v12' / 'v12'
for p in (str(V12DIR), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import common12 as C12  # noqa: E402  (also puts V8-V11 on sys.path)

CONFIG = EXP / 'config13.json'
RESULTS = EXP / 'results'
RUNS = EXP / 'runs'
PARENTS = ('AL', 'CL')
OBJECTIVES = ('width', 'straight', 'speed', 'clearance', 'step_length')
RUN_NAMES = tuple(f'{p}_{o}' for o in OBJECTIVES for p in PARENTS)
FOOT = C12.FOOT
EVAL_KG, EVAL_PLACEMENTS = C12.EVAL_KG, C12.EVAL_PLACEMENTS
push_state = C12.push_state
sha = C12.sha
V0_CMD = 0.025
CAP = 0.065


def load_config(path=None):
    return json.loads(Path(path or CONFIG).read_text())


def v12_cfg(cfg):
    return C12.load_config(C12.RUNS / cfg['v12_run'] / 'config_used.json')


def parent_stem(cfg, parent):
    return PKG / cfg['parents'][parent]['stem']


def split(name):
    p, o = name.split('_', 1)
    return p, o


def calib(results=None):
    f = Path(results or RESULTS) / 'calibration.json'
    return json.loads(f.read_text()) if f.exists() else None


def _set(d, dotted, v):
    ks = dotted.split('.')
    for k in ks[:-1]:
        d = d.setdefault(k, {})
    d[ks[-1]] = copy.deepcopy(v)


def block(cfg, parent, objective, cal=None, H=None):
    """the reward / episode block for one run (objective None = evaluation scorer: every V13 measurement on, no objective weights)."""
    c12 = v12_cfg(cfg)
    blk = C12.v12_block(c12, 'AL', cfg['base']['clear_target_m'] if H is None else H, 0.0)     # base = the V12-AL objective
    v11 = blk['v11']
    v11['branch'] = f'{parent}_{objective}' if objective else 'EVAL'
    v11['stage'] = 'V13'
    v11['straight_b'] = copy.deepcopy(c12['straight_b'])
    v11['clearance'] = copy.deepcopy(c12['clearance'])
    v13 = {'objective': objective, 'parent': parent, 'marks_mm': [20, 25, 30, 35, 40]}
    if cal is not None and parent is not None:
        v13['calib'] = cal['parents'][parent]
        v13['reference'] = cal['reference']
    if objective:
        ch = cfg['objectives'][objective]['changes']
        for k, v in ch.items():
            top = k.split('.')[0]
            if top in ('width', 'clearance', 'straight_b'):
                tgt = {'width': v11['width'], 'clearance': v11['clearance'], 'straight_b': v11['straight_b']}[top]
                _set(tgt, k.split('.', 1)[1], v)
            else:
                v13[k] = copy.deepcopy(v)
        if objective == 'width' and cal is not None:
            b = v11['width'].pop('band_from_reference')
            r = cal['reference']['width_ratio_median']
            v11['width'].update({'lo_frac': r - b['lo_minus'], 'hi_frac': r + b['hi_plus'], 'lo_full_frac': r - b['lo_minus'] - b['full_extra'],
                                 'hi_full_frac': r + b['hi_plus'] + b['full_extra']})
        if objective == 'clearance':
            v11['clear_target_m'] = v13['clear13']['target_m']
    blk['v13'] = v13
    return blk


def cfg_d_for(cfg, parent, objective, cal=None, seconds=None, v_cmd=None, H=None):
    pstem = parent_stem(cfg, parent or 'CL')
    cfg_d = json.loads(Path(str(pstem) + '_config.json').read_text())
    blk = block(cfg, parent, objective, cal, H)
    if seconds:
        blk['episode']['walk_ticks'] = int(round(seconds / 0.02))
    if v_cmd is not None:
        blk['episode']['v'] = float(v_cmd)
    cfg_d['robust']['v10'] = blk
    cfg_d['robust'].setdefault('v8', {}).setdefault('episodes', {}).setdefault('pi', {})
    cfg_d['robust']['v8']['episodes']['pi'].update({'v': blk['episode']['v'], 'accel': blk['episode']['accel'], 'walk_ticks': blk['episode']['walk_ticks']})
    return cfg_d


def flat(d, p=''):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            if k.startswith('_doc'):
                continue
            out.update(flat(v, f'{p}.{k}' if p else k))
    else:
        out[p] = d
    return out


def config_diff(cfg, parent, objective, cal):
    """entries of the run's reward block that differ from the shared base block (same parent)."""
    a, b = flat(block(cfg, parent, None, cal)), flat(block(cfg, parent, objective, cal))
    keys = sorted(set(a) | set(b))
    return {k: {'base': a.get(k), 'run': b.get(k)} for k in keys if a.get(k) != b.get(k) and not k.startswith(('v11.branch', 'v12.'))}


def v_target(cal, parent, c):
    v0 = cal['parents'][parent]['v_ss_0p025']
    return v0 * (1.0 + 0.5 * (c - V0_CMD) / (CAP - V0_CMD))
