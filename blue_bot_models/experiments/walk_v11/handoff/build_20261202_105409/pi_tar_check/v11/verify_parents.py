#!/usr/bin/env python3
"""Verify the two overnight V11 parents against the data they were DEPLOYED from (Mac, read-only, simulation only).

    .venv/bin/python experiments/walk_v11/v11/verify_parents.py

V9-B 6500k  <- ~/Desktop/BlueBot_V9_Pi_inputs_20261201_122703.tar.gz (the V9 Pi inputs) and the V10 export's pi_check/v9_b_6500k (reference)
V10-B 6000k <- experiments/walk_v10/physical/export_20261201_160402/BlueBot_V10_Pi_inputs_20261201_160402.tar.gz (the V10 Pi inputs)
Checks per parent:
 1 identity: the repo checkpoint's .zip / _vecnormalize.pkl / _config.json are byte-identical to the archive members (sha256);
   the zip sha256 equals the manifest's model_sha256 (what the Pi logs as policy.model_sha256);
 2 inherited control layers + observation normalisation: the NumPy walker folder rebuilt on the Mac from the repo checkpoint and the
   frozen stack (V05-A base actor + its VecNormalize obs mean / var / clip / eps, V06-A2 startup module, the residual actor, k_startup,
   k8, window) is array-identical to the deployed pi_check/<walker>/ folder;
 3 replay: the rebuilt NumPy composite reproduces the deployed test vectors (SB3 composite actions recorded at export);
 4 the Pi's actor hash (V10-B prefix 305ef414b6ab, a file the Pi builds itself with np.savez, which embeds timestamps) cannot be
   reproduced byte-for-byte here: pi_actor_check.py (NumPy only, on the Pi) compares that file's arrays with the deployed arrays.
Writes results/parents_verified.json / .md.
"""
import io
import json
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common11 as C11  # noqa: E402

PHYS = C11.PKG / 'experiments' / 'walk_v10' / 'physical'
sys.path.insert(0, str(PHYS))
import v10_collect as VC  # noqa: E402

V10_TGZ = PHYS / 'export_20261201_160402' / 'BlueBot_V10_Pi_inputs_20261201_160402.tar.gz'
V9_TGZ = Path.home() / 'Desktop' / 'BlueBot_V9_Pi_inputs_20261201_122703.tar.gz'
PARENTS = {
    'V9B_6500k': {'stem': C11.PKG / 'experiments/walk_v9/runs/v9_B/checkpoints/checkpoint_6500k', 'tgz': V9_TGZ, 'member': 'runs/v9_B/checkpoints/checkpoint_6500k',
                  'pi_check': 'v9_b_6500k', 'pi_actor_prefix': None},
    'V10B_6000k': {'stem': C11.PKG / 'experiments/walk_v10/runs/v10_B/checkpoints/checkpoint_6000k', 'tgz': V10_TGZ, 'member': 'runs/v10_B/checkpoints/checkpoint_6000k',
                   'pi_check': 'v10_b_6000k', 'pi_actor_prefix': '305ef414b6ab'},
}


def sha_b(b):
    import hashlib
    return hashlib.sha256(b).hexdigest()


def main():
    env = VC.make_env(10.0)
    res, ok_all = {}, True
    with tarfile.open(V10_TGZ) as tf10:
        man10 = json.load(tf10.extractfile('pi_check/MANIFEST.json'))
        deployed = {}
        for m in tf10.getmembers():
            if m.isfile() and m.name.startswith('pi_check/') and m.name.count('/') == 2:
                deployed.setdefault(m.name.split('/')[1], {})[m.name.split('/')[2]] = tf10.extractfile(m).read()
    for name, P in PARENTS.items():
        r = {'stem': str(P['stem'].relative_to(C11.PKG)), 'archive': str(P['tgz']), 'checks': {}}
        with tarfile.open(P['tgz']) as tf:
            for suf in ('.zip', '_vecnormalize.pkl', '_config.json'):
                b = tf.extractfile(P['member'] + suf).read()
                h_repo, h_arc = C11.sha(str(P['stem']) + suf), sha_b(b)
                r['checks'][f'identity {suf}'] = {'ok': h_repo == h_arc, 'repo': h_repo, 'archive': h_arc}
        zsha = r['checks']['identity .zip']['repo']
        w = man10['walkers'].get(P['pi_check'])
        if w:
            r['checks']['manifest model_sha256'] = {'ok': w['model_sha256 (Pi logs this as policy.model_sha256)'] == zsha, 'manifest': w['model_sha256 (Pi logs this as policy.model_sha256)']}
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / P['pi_check']
            VC.build_portable(P['stem'], out, env)
            dep = deployed[P['pi_check']]
            layer = {}
            for f in ('base_norm.npz', 'base_actor.npz', 'startup_actor.npz', 'residual_actor.npz'):
                a, b = np.load(out / f), np.load(io.BytesIO(dep[f]))
                same = sorted(a.files) == sorted(b.files) and all(np.array_equal(a[k], b[k]) for k in a.files)
                layer[f] = {'ok': bool(same), 'arrays': len(a.files)}
            spec_new, spec_dep = json.loads((out / 'controller.json').read_text()), json.loads(dep['controller.json'])
            layer['controller.json (k_startup, k8, window, formula, source sha)'] = {'ok': all(spec_new[k] == spec_dep[k] for k in ('k_startup', 'k8', 'window_s', 'formula', 'source_zip_sha256')),
                                                                                    'k_startup': spec_new['k_startup'], 'k8': spec_new['k8']}
            r['checks']['inherited layers + observation normalisation'] = layer
            npc = VC.NpComposite(out)
            tv = np.load(io.BytesIO(dep['test_vectors.npz']))
            d = max(float(np.abs(npc.act(x, t)[0] - a).max()) for x, t, a in zip(tv['raw'], tv['t'], tv['a']))
            r['checks']['replay of the deployed test vectors'] = {'ok': d < 1e-4, 'vectors': int(len(tv['t'])), 'max_abs_diff': d}
            bn = np.load(out / 'base_norm.npz')
            r['observation_normalisation'] = {'n': int(bn['mean'].shape[0]), 'clip_obs': float(bn['clip_obs']), 'epsilon': float(bn['epsilon']),
                                              'mean_sha256_16': sha_b(bn['mean'].tobytes())[:16], 'var_sha256_16': sha_b(bn['var'].tobytes())[:16]}
        import pickle
        with open(str(P['stem']) + '_vecnormalize.pkl', 'rb') as fh:
            vn = pickle.load(fh)
        r['checkpoint_vecnormalize'] = {'norm_obs': bool(vn.norm_obs), 'norm_reward': bool(vn.norm_reward),
                                        'note': 'the residual reads the V05-A-normalised observation (base_norm); its own VecNormalize carries only the reward normaliser'}
        r['zip_sha256'] = zsha
        r['pi_actor_hash_prefix'] = P['pi_actor_prefix']
        flat = [v['ok'] for k, v in r['checks'].items() if 'ok' in v] + [v['ok'] for v in r['checks']['inherited layers + observation normalisation'].values()]
        r['ok'] = all(flat)
        ok_all &= r['ok']
        res[name] = r
        print(f"[{'PASS' if r['ok'] else 'FAIL'}] {name}: zip {zsha[:12]} | identity {all(v['ok'] for k, v in r['checks'].items() if k.startswith('identity'))} | "
              f"layers {all(v['ok'] for v in layer.values())} | replay {r['checks']['replay of the deployed test vectors']['max_abs_diff']:.1e} over "
              f"{r['checks']['replay of the deployed test vectors']['vectors']} vectors | obs-norm {r['observation_normalisation']}")
    C11.RESULTS.mkdir(exist_ok=True)
    (C11.RESULTS / 'parents_verified.json').write_text(json.dumps(res, indent=1, default=float) + '\n')
    print('ALL PASS' if ok_all else 'FAILED')
    sys.exit(0 if ok_all else 1)


if __name__ == '__main__':
    main()
