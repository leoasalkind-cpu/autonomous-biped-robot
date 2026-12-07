"""Stop and Stand V15 shared definitions (SIMULATION ONLY; writes only inside experiments/stop_and_stand_v15)."""
import copy
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
PKG = EXP.parents[1]
V14DIR = PKG / 'experiments' / 'walk_v14' / 'v14'
for p in (str(V14DIR), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import common14 as C14  # noqa: E402  (V8-V14 on sys.path)

CONFIG = EXP / 'config15.json'
RUNS = EXP / 'runs'
RESULTS = EXP / 'results'
sha = C14.sha
push_state = C14.push_state
FOOT = C14.FOOT


def load_config(path=None):
    return json.loads(Path(path or CONFIG).read_text())


def cfg14():
    return C14.load_config(PKG / 'experiments' / 'walk_v14' / 'runs' / 'v14_20261204' / 'config_used.json')


def cal14():
    return C14.calib(PKG / 'experiments' / 'walk_v14' / 'runs' / 'v14_20261204' / 'calibration.json')


def resolve_parent(cfg, name):
    """-> {'stem', 'zip_sha256', 'label', ...} or {'missing': why}. V14 parents: the lane's DEV-best (best.json, the existing selection rule)
    once DONE.json exists and the checkpoint loads; Lane B also reports its highest reliable-clearance checkpoint."""
    P = cfg['runs'][name]['parent']
    if P['kind'] == 'fixed':
        return {'stem': P['stem'], 'zip_sha256': P['zip_sha256'], 'label': P['label']}
    root = PKG / 'experiments' / 'walk_v14' / 'runs' / P['v14_run'] / P['lane']
    if not (root / 'DONE.json').exists():
        return {'missing': f"V14 {P['lane']} has no DONE.json yet"}
    best = json.loads((root / 'best.json').read_text()) if (root / 'best.json').exists() else None
    if not best:
        return {'missing': f"V14 {P['lane']} finished without an eligible best checkpoint"}
    stem = root / 'checkpoints' / best['checkpoint']
    out = {'stem': str(stem.relative_to(PKG)), 'zip_sha256': sha(str(stem) + '.zip'), 'label': f"{P['label']}: {best['checkpoint']} ({best['steps']:,} steps)",
           'best_json': best}
    if P.get('keep_also') == 'highest_reliable_clearance':
        st = json.loads((root / 'v14_state.json').read_text())
        cks = [c for c in st['checkpoints'] if c['steps'] > 0]
        if cks:
            h = max(cks, key=lambda c: (c.get('reliable_mm') or 0, c['score']))
            hs = root / 'checkpoints' / h['checkpoint']
            out['highest_clearance'] = {'stem': str(hs.relative_to(PKG)), 'zip_sha256': sha(str(hs) + '.zip'), 'checkpoint': h['checkpoint'], 'steps': h['steps'],
                                        'reliable_mm_DEV': h.get('reliable_mm'), 'train_target_mm': h.get('train_target_mm')}
    return out


def loadable(stem):
    from stable_baselines3 import PPO
    try:
        m = PPO.load(str(PKG / stem) + '.zip', device='cpu')
        return m.observation_space.shape[0] == 147
    except Exception:                                         # noqa: BLE001
        return False


def cfg_d_for(cfg, parent_stem, training=True):
    """the parent's own saved config (controller, gait, limits) + the walking scorer (V13 shared base + V14 balance terms, identical for every
    run) + the V15 stop block + the 1.76 kg mass model."""
    c14 = cfg14()
    cal = cal14()
    cfg_d = json.loads(Path(str(PKG / parent_stem) + '_config.json').read_text())
    blk = C14.block(c14, None, cal, training=False)
    blk['episode'].update({'v': cfg['walk']['v'], 'accel': cfg['walk']['accel'], 'walk_ticks': int(round(cfg['walk']['nostop_seconds'] / 0.02)), 'p_pi': 1.0})
    blk['v14']['lane'] = 'S15'                                 # balance terms on, no lane extras
    blk['v14']['push'] = None
    blk['v14']['balance']['pitch_free_deg'] = 6.5
    blk['v14']['balance']['pitch_full_deg'] = 6.5 + blk['v14']['balance']['pitch_full_extra_deg']
    blk['s15'] = {k: copy.deepcopy(cfg[k]) for k in ('stop', 'success', 'reward', 'walk')}
    cfg_d['robust']['v10'] = blk
    cfg_d['robust'].setdefault('v8', {}).setdefault('episodes', {}).setdefault('pi', {})
    cfg_d['robust']['v8']['episodes']['pi'].update({'v': blk['episode']['v'], 'accel': blk['episode']['accel'], 'walk_ticks': blk['episode']['walk_ticks']})
    R = cfg['robot']
    cfg_d['robust']['juan'] = {**cfg_d['robust']['juan'], 'heavy_kg': list(R['train_heavy_kg']), 'heavy_scale': list(R['train_heavy_scale']), 'p_heavy': 1.0,
                               'placements': list(R['placements'])}
    return cfg_d


def expand_policy(model_parent, model_new):
    """copy the parent's actor + critic + log-std into the V15 policy whose observation has 5 stop inputs inserted at 116..120: the new
    first-layer columns are ZERO (the V15 walker is exactly the parent until trained); the mirror map treats the stop inputs as their own
    mirror image; the actor mask covers them."""
    import torch as th
    N, K = 116, 5
    a, b = model_parent.policy.state_dict(), model_new.policy.state_dict()
    out = {}
    for k, v in b.items():
        p = a[k]
        if k.endswith('obs_perm'):
            q = p.clone()
            q = th.where(q >= N, q + K, q)
            out[k] = th.cat([q[:N], th.arange(N, N + K, dtype=q.dtype), q[N:]])
        elif k.endswith('obs_sign'):
            out[k] = th.cat([p[:N], th.ones(K, dtype=p.dtype), p[N:]])
        elif k.endswith('.mask'):
            out[k] = th.cat([p[:N], th.ones(K, dtype=p.dtype), p[N:]])
        elif k in ('mlp_extractor.policy_net.0.weight', 'mlp_extractor.value_net.0.weight'):
            out[k] = th.cat([p[:, :N], th.zeros(p.shape[0], K, dtype=p.dtype), p[:, N:]], dim=1)
        else:
            out[k] = p.clone()
        assert out[k].shape == v.shape, (k, out[k].shape, v.shape)
    model_new.policy.load_state_dict(out)
    return model_new
