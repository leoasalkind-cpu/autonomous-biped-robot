"""BlueBot Walk V11: shared definitions (SIMULATION ONLY; writes only inside experiments/walk_v11).

The PARENT is an explicit input (parent.py select): there is no default. Supported parents = any checkpoint of the V8 controller stack
(frozen V05-A 450K base + its observation normaliser, V06-A2 400K startup module x w(t), learned correction e with K8 = 0.5):
V9-B 6500k, V9-D 2000k, and V10-A / V10-B checkpoints (or their Pi exports). parent.py verifies that the candidate's saved config is
identical to V9-D's outside the reward blocks (same stack, gait, joint-target filter, limits) and that its step-zero rollout in V11Env
is identical to the rollout in its OWN environment, then freezes path + hashes in runs/<tag>/parent.json. Another parent = another tag
(another run folder). The preflight may use an explicitly labelled FIXTURE (V9-D 2000k) under runs_fixture/.
"""
import copy
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
PKG = EXP.parents[1]
V10DIR = PKG / 'experiments' / 'walk_v10' / 'v10'
for p in (str(PKG / 'experiments' / 'walk_v8' / 'v8'), str(PKG / 'experiments' / 'walk_v9' / 'v9'), str(V10DIR), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import common10 as C10  # noqa: E402

CONFIG = EXP / 'config11.json'
RESULTS = EXP / 'results'
RUNS = EXP / 'runs'
RUNS_FIXTURE = EXP / 'runs_fixture'
V9D = C10.V9D
V9B = PKG / 'experiments' / 'walk_v9' / 'runs' / 'v9_B' / 'checkpoints' / 'checkpoint_6500k'
FIXTURE = {'tag': 'FIXTURE_v9d_2000k', 'stem': V9D, 'note': 'PREFLIGHT FIXTURE ONLY - not a selected parent'}
REF_PERIOD = C10.REF_PERIOD
FOOT = C10.FOOT_NAMES                 # foot 0 = physical LEFT (MJCF names mirrored)
BRANCHES = ('A25', 'A50', 'B1', 'B2', 'C1', 'C2')
STAGE_OF = {'A25': 'A', 'A50': 'A', 'B1': 'B', 'B2': 'B', 'C1': 'C', 'C2': 'C'}
EVAL_KG, EVAL_PLACEMENTS = C10.EVAL_KG, C10.EVAL_PLACEMENTS
push_state = C10.push_state


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_config(path=None):
    return json.loads(Path(path or CONFIG).read_text())


def flat(x, p=''):
    o = {}
    if isinstance(x, dict):
        for k, v in x.items():
            o.update(flat(v, p + k + '.'))
    else:
        o[p[:-1] if p.endswith('.') else p] = x
    return o


def v11_block(branch, cfg, clear_target=None):
    """the V11 reward block for one branch: V10's R10 block (arm A values) + the V11 settings + this branch's active terms."""
    c10 = C10.arm_config('A')
    c10['steps']['gap_target_m'] = cfg['shared']['steps.gap_target_m']
    c10['friction_kind'] = cfg['shared']['friction_kind']
    c10['episode'] = copy.deepcopy(cfg['episode'])
    st = cfg['stages'][branch]
    H = st.get('clear_target_m', clear_target)
    if H is None:
        raise SystemExit(f'{branch}: clearance target unknown (B / C take the selected A target)')
    c10['v11'] = {'branch': branch, 'stage': st['stage'], 'terms': list(st['terms']), 'clear_target_m': float(H),
                  'clearance': cfg['clearance'], 'straight_b': cfg['straight_b'], 'width': cfg['width'], 'terminal': cfg['terminal']}
    c10['terminal'] = {k: cfg['terminal'][k] for k in ('stop_penalty', 'ret_ok', 'ret_fail')}
    return c10


def cfg_d_for(parent_stem, branch, cfg, clear_target=None, seconds=None):
    """the parent's own saved config (controller, gait, limits, Pi profile) with the V11 block as robust.v10 (V10Env reads it there)."""
    cfg_d = json.loads(Path(str(parent_stem) + '_config.json').read_text())
    blk = v11_block(branch, cfg, clear_target)
    if seconds:
        t = int(round(seconds / 0.02))
        blk['episode']['walk_ticks'] = t
    cfg_d['robust']['v10'] = blk
    cfg_d['robust'].setdefault('v8', {}).setdefault('episodes', {}).setdefault('pi', {})
    cfg_d['robust']['v8']['episodes']['pi'].update({'v': blk['episode']['v'], 'accel': blk['episode']['accel'], 'walk_ticks': blk['episode']['walk_ticks']})
    return cfg_d


def run_root(tag, fixture=False):
    return (RUNS_FIXTURE if fixture else RUNS) / tag


def load_parent(root):
    p = Path(root) / 'parent.json'
    if not p.exists():
        raise SystemExit(f'{root}: no parent.json - select the parent first (v11/parent.py select ...)')
    return json.loads(p.read_text())


def planned(cfg, seconds=None):
    ep = cfg['episode']
    return _planned(ep['v'], ep['accel'], seconds if seconds else ep['walk_ticks'] * 0.02)


def _planned(v, accel, seconds):
    tr = v / accel
    return 0.5 * accel * min(seconds, tr) ** 2 + v * max(0.0, seconds - tr)
