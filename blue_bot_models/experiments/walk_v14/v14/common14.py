"""BlueBot Walk V14 shared definitions (SIMULATION ONLY; writes only inside experiments/walk_v14; V8-V13 code is imported, never edited).
Lanes: A_straight (from V13 CL straight 4000k), B_clearance (from V13 CL clearance 3500k). Foot 0 = physical LEFT everywhere."""
import copy
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
PKG = EXP.parents[1]
V13DIR = PKG / 'experiments' / 'walk_v13' / 'v13'
for p in (str(V13DIR), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import common13 as C13  # noqa: E402  (puts V8-V12 on sys.path)

CONFIG = EXP / 'config14.json'
RESULTS = EXP / 'results'
RUNS = EXP / 'runs'
LANES = ('A_straight', 'B_clearance')
FOOT = C13.FOOT
push_state = C13.push_state
sha = C13.sha
BALANCE_STOPS = ('tilt', 'gyro', 'fell', 'broke')
FALL_STOPS = ('fell', 'broke')


def load_config(path=None):
    return json.loads(Path(path or CONFIG).read_text())


def cfg13(cfg):
    return C13.load_config(PKG / cfg['v13_config'])


def parent_stem(cfg, lane):
    return PKG / cfg['lanes'][lane]['parent_stem']


def calib(path=None):
    f = Path(path) if path else RESULTS / 'calibration.json'
    return json.loads(f.read_text()) if f.exists() else None


def eval_kg(cfg):
    return float(cfg['robot']['mass_kg'])


def placements(cfg):
    return [(p, eval_kg(cfg)) for p in cfg['robot']['placements']]


def planned_m(cfg, seconds=None):
    ep = cfg['episode']
    T = seconds if seconds else ep['walk_ticks'] * 0.02
    tr = ep['v'] / ep['accel']
    return 0.5 * ep['accel'] * min(T, tr) ** 2 + ep['v'] * max(0.0, T - tr)


def pitch_free(cfg, cal, lane):
    B = cfg['balance']
    p = (cal or {}).get('lanes', {}).get(lane, {}).get('pitch_p75_deg') if lane else None
    if p is None:
        return B['pitch_free_min_deg']
    return float(min(B['pitch_free_max_deg'], max(B['pitch_free_min_deg'], p)))


def block(cfg, lane, cal, training=True, seconds=None):
    """the reward / episode block for a lane (lane None = evaluation scorer: every measurement on, nothing paid)."""
    c13 = cfg13(cfg)
    c13cal = C13.calib(PKG / 'experiments' / 'walk_v13' / 'runs' / 'v13_20261203')
    obj = cfg['lanes'][lane]['objective'] if lane else None
    calsh = dict(c13cal)
    if cal and lane:
        calsh = {'parents': {'CL': cal['lanes'][lane]}, 'reference': c13cal['reference']}
    blk = C13.block(c13, 'CL', obj, calsh)
    blk['episode'].update({k: cfg['episode'][k] for k in ('v', 'accel', 'walk_ticks', 'p_pi')})
    if seconds:
        blk['episode']['walk_ticks'] = int(round(seconds / 0.02))
    B = copy.deepcopy(cfg['balance'])
    B['pitch_free_deg'] = pitch_free(cfg, cal, lane) if lane else pitch_free(cfg, cal, None)
    B['pitch_full_deg'] = B['pitch_free_deg'] + B['pitch_full_extra_deg']
    P = copy.deepcopy(cfg['push']['train'])
    if cal and cal.get('push', {}).get('train_mag_rad_s'):         # the training range is set in preflight from the parents' measured failure rates
        P['mag_rad_s'] = list(cal['push']['train_mag_rad_s'])
    v14 = {'lane': lane, 'balance': B, 'push': P if training else None,
           'lane_cfg': copy.deepcopy(cfg['lanes'][lane]['v14']) if lane else {}}
    if lane == 'A_straight' and cal:
        v14['clear_ref_m'] = [cal['reference_clearance']['toe_med_completed_mm_L'] / 1000.0, cal['reference_clearance']['toe_med_completed_mm_R'] / 1000.0]
    if lane == 'B_clearance' and cal:
        v14['v_ss_parent'] = cal['lanes'][lane]['v_ss']
    blk['v14'] = v14
    return blk


def cfg_d_for(cfg, lane, cal, training=True, seconds=None, scorer_lane=None):
    """the parent's own saved config (controller, gait, limits, Pi profile) + the V14 block as robust.v10 + the 1.76 kg mass model.
    lane: whose parent config to use; scorer_lane: whose reward block (None = evaluation scorer)."""
    cfg_d = json.loads(Path(str(parent_stem(cfg, lane)) + '_config.json').read_text())
    blk = block(cfg, scorer_lane, cal, training, seconds)
    cfg_d['robust']['v10'] = blk
    cfg_d['robust'].setdefault('v8', {}).setdefault('episodes', {}).setdefault('pi', {})
    cfg_d['robust']['v8']['episodes']['pi'].update({'v': blk['episode']['v'], 'accel': blk['episode']['accel'], 'walk_ticks': blk['episode']['walk_ticks']})
    R = cfg['robot']
    cfg_d['robust']['juan'] = {**cfg_d['robust']['juan'], 'heavy_kg': list(R['train_heavy_kg']), 'heavy_scale': list(R['train_heavy_scale']), 'p_heavy': 1.0,
                               'placements': list(R['placements'])}
    return cfg_d


def wilson(k, n, z=1.96):
    if n == 0:
        return [float('nan'), float('nan')]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]
