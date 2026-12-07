"""BlueBot Walk V9: shared definitions (SIMULATION ONLY; nothing outside experiments/walk_v9 is written).

V9 starts every branch from the exact V8-C 8.5M checkpoint the Pi ran (model sha256 499964af..., the zip logged in the Pi's
policy_log.json), with V8's full controller and observation handling (walk_v8/v8/env_v8.V8Env: frozen V05-A 450K base + V06-A2 400K
startup correction + V8-C's learned correction e, a = clip(a_V05A + w d_A2 + 0.5 e, -1, 1), e's inputs = the 116 Pi-available entries).
Only the REWARD (v9/reward9.R9) and the Pi profile length (10 s) change; V8-C itself stays frozen as the baseline.
"""
import copy
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent                                            # experiments/walk_v9
PKG = EXP.parents[1]
V8DIR = PKG / 'experiments' / 'walk_v8' / 'v8'
for p in (str(V8DIR), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import common as CM8  # noqa: E402  (walk_v8: paths, 1.806 kg mass model, local V06A_PASSED, Juan stub)

CONFIG = EXP / 'config9.json'
RESULTS = EXP / 'results'
RUNS = EXP / 'runs'
V8C = PKG / 'experiments' / 'walk_v8' / 'runs' / 'v8_C' / 'checkpoints' / 'checkpoint_8500k'
V8C_SHA256 = '499964af49d870234aa88dcf5d57a7ffdec3f62d2d91e3b4b43ccaae22dc2bf0'      # Pi policy_log.json model_sha256 (V8-C runs, 2026-11-30)
V8C_ACTOR_SHA256_PI = 'e930dd147945f542034feb68a0044ffe1f0e5b4a1eedbed1d00e95db333c0cec'
BRANCHES = ('A', 'B', 'C', 'D', 'E')
SEEDS = {'V9_DEV': 12_100_000, 'V9_FINAL': 12_600_000, 'V9_VIDEO': 12_900_000, 'V9_CHECK': 12_050_000}
REF_PERIOD = 0.5135092091068567                               # Goal V2 stepping reference period (A2 config 'reference.period')


def load_config(path=None):
    return json.loads(Path(path or CONFIG).read_text())


def _set(d, dotted, v):
    ks = dotted.split('.')
    for k in ks[:-1]:
        d = d[k]
    d[ks[-1]] = v


def branch_config(branch, cfg=None):
    """the shared config with the branch's overrides applied; a changed startup share rescales the other shares so they sum to 1."""
    cfg = copy.deepcopy(cfg or load_config())
    b = cfg['branches'][branch] if branch in cfg['branches'] else {'set': {}}
    sets = dict(b.get('set') or {})
    new_start = sets.pop('shares.startup', None)
    for k, v in sets.items():
        _set(cfg, k, v)
    if new_start is not None:
        sh = cfg['shares']
        rest = 1.0 - sh['startup']
        for k in sh:
            if k != 'startup':
                sh[k] = sh[k] * (1.0 - new_start) / rest
        sh['startup'] = float(new_start)
    s = sum(cfg['shares'].values())
    if abs(s - 1.0) > 1e-9:
        raise SystemExit(f'branch {branch}: shares sum to {s}, not 1')
    cfg['branch'] = branch
    return cfg


def branch_diff(branch, cfg=None):
    """flat list of (key, A value, branch value) for every setting that differs from the control A."""
    a, b = flat(branch_config('A', cfg)), flat(branch_config(branch, cfg))
    return [(k, a.get(k), b.get(k)) for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k) and k != 'branch' and not k.startswith('branches.')]


def flat(d, p=''):
    out = {}
    for k, v in d.items():
        if k.startswith('_') or k == 'doc':
            continue
        kk = f'{p}{k}'
        if isinstance(v, dict):
            out.update(flat(v, kk + '.'))
        else:
            out[kk] = v
    return out


def v9_cfg_d(branch, cfg=None):
    """V8-C's own saved training config (= V06-A2's config + the 1.806 kg mass model + V8's block with V8-C's band friction), with the
    episode profile switched to the 10 s Pi launcher; the V9 reward settings travel in robust.v9."""
    import env_v8 as E8
    c9 = branch_config(branch, cfg)
    cfg_d = json.loads(Path(str(V8C) + '_config.json').read_text())
    ep = c9['episode']
    bands = c9['friction']['bands']
    cfg_d['robust']['v8'] = {**cfg_d['robust']['v8'], 'friction': {'kind': 'bands', 'bands': [bands['low'], bands['medium'], bands['normal']]},
                             'episodes': {**E8.EPISODES, 'p_pi': ep['p_pi'], 'pi': {'v': ep['v'], 'accel': ep['accel'], 'walk_ticks': ep['walk_ticks']},
                                          'kick_p': ep['kick_p'], 'settle_s': ep['settle_s'], 'eval_settle_s': ep['eval_settle_s']}}
    cfg_d['robust']['v9'] = c9
    return cfg_d


def planned_distance(c9=None):
    import env_v8 as E8
    ep = (c9 or load_config())['episode']
    return E8.planned_distance(ep['v'], ep['accel'], ep['walk_ticks'] * 0.02)


def n_expected(c9=None):
    ep = (c9 or load_config())['episode']
    return 2.0 / REF_PERIOD * ep['walk_ticks'] * 0.02


sha = CM8.sha
push_state = CM8.push_state
EVAL_KG, EVAL_PLACEMENTS, MASS = CM8.EVAL_KG, CM8.EVAL_PLACEMENTS, CM8.MASS
