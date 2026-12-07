#!/usr/bin/env python3
"""Select, verify and FREEZE the V11 parent (Mac, simulation only). There is NO default parent.

    .venv/bin/python experiments/walk_v11/v11/parent.py select --tag p_v10a_2500k \
        --checkpoint experiments/walk_v10/runs/v10_A/checkpoints/checkpoint_2500k [--label "V10-A 2500k (parquet + mat winner)"]
    .venv/bin/python experiments/walk_v11/v11/parent.py select --tag p_v10b_6000k --from-export <BlueBot_V10_Pi_inputs_*.tar.gz> --walker v10_b_6000k
    .venv/bin/python experiments/walk_v11/v11/parent.py show --tag p_v10a_2500k
    .venv/bin/python experiments/walk_v11/v11/parent.py select --fixture          # PREFLIGHT FIXTURE (V9-D 2000k) under runs_fixture/

select:
 1 files: <stem>.zip, _vecnormalize.pkl, _config.json present; sha256 of each recorded;
 2 compatibility: the saved config is identical to V9-D 2000k's outside the reward blocks (robust.v9 / robust.v10) -> same V8 controller
   stack (frozen V05-A base + observation normaliser, V06-A2 startup module x w(t), K8 = 0.5, joint-target filter 0.6, residual scale
   0.25, gait period, joint and Pi stop limits); policy = mirror-symmetric asymmetric actor-critic, 147 inputs (116 actor), 8 actions;
 3 step-zero parity: the parent driving its OWN environment (V9Env for V9 checkpoints, V10Env for V10) and V11Env on the same CHECK
   episode for 499 ticks: observations, composite actions and joint states identical (max |diff| = 0);
 4 freeze: runs/<tag>/parent.json (path, hashes, stack hashes, parity) + runs/<tag>/config_used.json (config11 as of now). A second
   select with the same tag and the same checkpoint is a no-op; a DIFFERENT checkpoint under an existing tag is refused - a new parent
   is a new run (new tag).
"""
import argparse
import json
import shutil
import sys
import tarfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common11 as C11  # noqa: E402


def compat(stem):
    cfg = json.loads(Path(str(stem) + '_config.json').read_text())
    ref = json.loads(Path(str(C11.V9D) + '_config.json').read_text())
    a, b = C11.flat(cfg), C11.flat(ref)
    diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k) and not k.startswith(('robust.v9.', 'robust.v10.')))
    from stable_baselines3 import PPO
    pol = PPO.load(str(stem) + '.zip', device='cpu').policy
    sd = pol.state_dict()
    det = {'config_keys_differing_from_v9d_outside_reward': diff, 'policy_class': type(pol).__name__, 'obs_dim': int(pol.observation_space.shape[0]),
           'actor_inputs': int(sd['features_extractor.mask'].sum()), 'actions': int(pol.action_space.shape[0]), 'mirror': bool(getattr(pol, 'mirror', False)),
           'own_env': 'V10Env' if 'v10' in cfg['robust'] else 'V9Env' if 'v9' in cfg['robust'] else 'unsupported'}
    ok = (not diff and det['policy_class'] == 'AsymmetricActorCritic' and det['obs_dim'] == 147 and det['actor_inputs'] == 116 and det['actions'] == 8
          and det['mirror'] and det['own_env'] != 'unsupported')
    return ok, det, cfg


def parity(stem, own_cfg, own_env):
    from stable_baselines3 import PPO
    from env_v11 import V11Env
    cfg = C11.load_config()
    pol = PPO.load(str(stem) + '.zip', device='cpu')
    if own_env == 'V10Env':
        from env_v10 import V10Env as E
    else:
        from env_v9 import V9Env as E
    envs = [E(own_cfg), V11Env(C11.cfg_d_for(stem, 'A25', cfg))]
    for env in envs:
        C11.push_state(env)
        env.set_eval('v7_cad', C11.EVAL_KG, 'pi', 0.62)
    seed = cfg['eval']['seeds']['CHECK']
    o = [env.reset(seed=seed)[0] for env in envs]
    dobs, da, dq, n = float(np.abs(o[0] - o[1]).max()), 0.0, 0.0, 0
    for _ in range(499):
        acts = [pol.predict(x[None], deterministic=True)[0][0] for x in o]
        res = [env.step(a) for env, a in zip(envs, acts)]
        o = [r[0] for r in res]
        da = max(da, float(np.abs(acts[0] - acts[1]).max()), float(np.abs(envs[0].last_parts['a'] - envs[1].last_parts['a']).max()))
        dobs = max(dobs, float(np.abs(o[0] - o[1]).max()))
        dq = max(dq, float(np.abs(envs[0].env.data.qpos - envs[1].env.data.qpos).max()))
        n += 1
        if res[0][2] or res[1][2]:
            break
    vn = [env.base.vn for env in envs]
    norm_same = bool(np.array_equal(vn[0].obs_rms.mean, vn[1].obs_rms.mean) and np.array_equal(vn[0].obs_rms.var, vn[1].obs_rms.var) and not vn[1].training)
    det = {'own_env': own_env, 'ticks': n, 'max_obs_diff': dobs, 'max_composite_action_diff': da, 'max_qpos_diff': dq, 'v05a_normaliser_same_frozen': norm_same,
           'k8': envs[1].k8, 'k_startup': envs[1].k_s, 'gait_period': envs[1].env.reference.p.period}
    return dobs == 0 and da == 0 and dq == 0 and norm_same and n >= 499, det


def stack_hashes():
    pf = C11.C10.C9.CM8.PARENT_FILES
    return {k: C11.sha(v)[:16] for k, v in pf.items() if Path(v).exists()}


def select(a):
    if a.fixture and a.checkpoint:                                     # labelled TEST fixture with a real checkpoint (timed end-to-end preflight)
        if not (a.tag or '').startswith('FIXTURE_'):
            raise SystemExit('a fixture run needs a FIXTURE_ tag')
        tag, root = a.tag, C11.run_root(a.tag, fixture=True)
        stem = Path(a.checkpoint).expanduser()
        stem = (C11.PKG / stem) if not stem.is_absolute() else stem
        label = 'FIXTURE (test only): ' + (a.label or stem.name)
    elif a.fixture:
        tag, stem, label = C11.FIXTURE['tag'], Path(C11.FIXTURE['stem']), 'FIXTURE (preflight only): V9-D 2000k'
        root = C11.run_root(tag, fixture=True)
    else:
        if not a.tag or not (a.checkpoint or a.from_export):
            raise SystemExit('select needs --tag and --checkpoint (or --from-export + --walker); there is no default parent')
        if a.tag.upper().startswith('FIXTURE'):
            raise SystemExit('FIXTURE tags are reserved for the preflight fixture')
        tag, root = a.tag, C11.run_root(a.tag)
        if a.from_export:
            stem = from_export(Path(a.from_export).expanduser(), a.walker, root)
        else:
            stem = Path(a.checkpoint).expanduser()
            stem = (C11.PKG / stem) if not stem.is_absolute() else stem
            stem = Path(str(stem)[:-4]) if str(stem).endswith('.zip') else stem
        label = a.label or stem.name
    files = {s: Path(str(stem) + s) for s in ('.zip', '_vecnormalize.pkl', '_config.json')}
    miss = [str(p) for p in files.values() if not p.exists()]
    if miss:
        raise SystemExit(f'missing parent files: {miss}')
    zsha = C11.sha(files['.zip'])
    pj = root / 'parent.json'
    if pj.exists():
        cur = json.loads(pj.read_text())
        if cur['zip_sha256'] != zsha:
            raise SystemExit(f"{pj} already freezes a DIFFERENT parent ({cur['stem']}, {cur['zip_sha256'][:12]}). A new parent is a new run: choose another --tag.")
        print(f"parent already frozen for {tag}: {cur['label']} ({cur['stem']}, sha256 {zsha[:12]}) - nothing changed")
        return cur
    ok_c, det_c, own_cfg = compat(stem)
    print(f"[{'PASS' if ok_c else 'FAIL'}] compatibility: {json.dumps(det_c)}")
    if not ok_c:
        raise SystemExit('parent is not a V8-stack checkpoint compatible with V11 - not frozen')
    ok_p, det_p = parity(stem, own_cfg, det_c['own_env'])
    print(f"[{'PASS' if ok_p else 'FAIL'}] step-zero parity vs its own environment: {json.dumps(det_p, default=float)}")
    if not ok_p:
        raise SystemExit('step-zero parity failed - not frozen')
    root.mkdir(parents=True, exist_ok=True)
    rel = str(stem.relative_to(C11.PKG)) if C11.PKG in stem.parents else str(stem)
    steps = int(stem.name.split('_')[1][:-1]) * 1000 if stem.name.startswith('checkpoint_') else None
    rec = {'tag': tag, 'label': label, 'fixture': bool(a.fixture), 'stem': rel, 'steps': steps, 'zip_sha256': zsha,
           'vecnormalize_sha256': C11.sha(files['_vecnormalize.pkl']), 'config_sha256': C11.sha(files['_config.json']),
           'stack_sha256_16': stack_hashes(), 'compatibility': det_c, 'parity': det_p, 'selected': time.strftime('%Y-%m-%dT%H:%M:%S'),
           'config11_sha256': C11.sha(C11.CONFIG)}
    pj.write_text(json.dumps(rec, indent=1, default=float) + '\n')
    shutil.copy2(C11.CONFIG, root / 'config_used.json')
    bj = C11.RESULTS / 'budget.json'
    if bj.exists():
        shutil.copy2(bj, root / 'budget.json')                       # the measured equal per-stage budgets, frozen for this run
    print(f"FROZEN parent for run '{tag}': {label} | {rel} | zip sha256 {zsha} -> {pj.relative_to(C11.PKG)}")
    return rec


def from_export(tgz, walker, root):
    if not walker:
        raise SystemExit('--from-export needs --walker (e.g. v10_a_2500k)')
    dst = root / 'parent_files'
    dst.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tgz) as tf:
        man = json.load(tf.extractfile('pi_check/MANIFEST.json'))
        if walker not in man['walkers']:
            raise SystemExit(f"{walker} not in the export ({list(man['walkers'])})")
        w = man['walkers'][walker]
        rel = w['source_run'].split('experiments/walk_v10/', 1)[1][:-4]
        for suf in ('.zip', '_vecnormalize.pkl', '_config.json'):
            m = tf.getmember(rel + suf)
            if m.name.startswith('/') or '..' in m.name:
                raise SystemExit('unsafe archive member')
            (dst / Path(rel + suf).name).write_bytes(tf.extractfile(m).read())
    stem = dst / Path(rel).name
    if C11.sha(str(stem) + '.zip') != w['model_sha256 (Pi logs this as policy.model_sha256)']:
        raise SystemExit('export zip sha256 does not match its manifest')
    return stem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=('select', 'show'))
    ap.add_argument('--tag')
    ap.add_argument('--checkpoint')
    ap.add_argument('--from-export')
    ap.add_argument('--walker')
    ap.add_argument('--label')
    ap.add_argument('--fixture', action='store_true')
    a = ap.parse_args()
    if a.cmd == 'show':
        root = C11.run_root(a.tag or C11.FIXTURE['tag'], fixture=bool(a.fixture or (a.tag or '').startswith('FIXTURE')))
        print(json.dumps(C11.load_parent(root), indent=1))
        return
    select(a)


if __name__ == '__main__':
    main()
