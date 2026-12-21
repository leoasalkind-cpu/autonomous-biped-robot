"""BlueBot Walk V19.2 "straiter" (SIMULATION ONLY, Mac): child of v19_sess_w6000k's forward walking policy = night V19 walking lane C_L125
checkpoint_6000k (Pi bundle walk_residual_actor.npz sha 49cbdaaef9ef...). Stop (V17 S_hybrid_res 3500k) and turn (V3 15418k) components are frozen
and not trained; the session command interface is unchanged (a child is deployed by replacing walk_residual_actor.npz only)."""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
PKG = EXP.parents[1]
for p in (str(HERE), str(PKG / 'experiments' / 'walk_v16' / 'v16')):
    if p not in sys.path:
        sys.path.insert(0, p)

W19 = PKG / 'experiments' / 'night_v19' / 'runs' / 'w19_20261206'
CFG = W19 / 'config_used.json'
CAL = W19 / 'calibration.json'
LANE = 'C_L125'
PARENT = W19 / 'C_L125' / 'checkpoints' / 'checkpoint_6000k'          # stem: .zip + _vecnormalize.pkl + _config.json
PARENT_SHA256 = None                                                 # filled by the parent record (parents.json)
RESULTS = EXP / 'results'
RUNS = EXP / 'runs'
SEEDS = {'TRAIN': 27300000}
STRAIGHT_B = {'w_lat': 0.5, 'w_head': 0.15, 'xt_free_m': 0.003, 'head_free_deg': 1.5}
SHAPE = {'w_xt': 0.4, 'xt_free_m': 0.010, 'xt_full_m': 0.060, 'w_hs': 0.1, 'hs_free_deg': 2.0, 'hs_full_deg': 12.0,
         'w_fin': 8.0, 'fin_free_m': 0.010, 'fin_full_m': 0.080}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def dumps(o):
    return json.dumps(o, indent=1, default=float)
