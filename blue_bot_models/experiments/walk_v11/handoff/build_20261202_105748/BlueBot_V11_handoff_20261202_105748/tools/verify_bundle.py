#!/usr/bin/env python3
"""Check this bundle on the MacBook (offline; nothing touches the robot).

    .venv/bin/python tools/verify_bundle.py            # checksums, model hashes, packages, Pi tarball rebuild + offline Pi check
    .venv/bin/python tools/verify_bundle.py --sb3      # + per model: SB3 checkpoint replayed in the simulator vs the actions recorded on the mini

1 every file listed in SHA256SUMS.txt is present and unchanged;
2 each model name in models.json maps to a checkpoint whose zip / normaliser / config sha256 match;
3 the installed packages are the versions the mini used;
4 the Pi tarball is rebuilt byte-identically (sha256 in models.json) and pi_check/verify_on_pi.py passes in a clean folder (NumPy port of
  every exported actor reproduces the recorded SB3 composite actions to < 1e-4);
5 (--sb3) for every checkpoint, the SB3 controller is rolled out on the recorded episode (seed 13800900, mu 0.45, 20 s) and its composite
  actions are compared with the mini's recording: same-machine-type replays are expected to be bitwise or within float noise until contact
  chaos (see the control row in models.json); the first ticks must agree.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PINNED = {'mujoco': '4.0.1', 'torch': '2.15.0', 'stable_baselines3': '2.9.2', 'gymnasium': '1.4.0', 'numpy': '2.5.5'}


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sb3', action='store_true')
    a = ap.parse_args()
    ok = True
    lines = [x.split('  ', 1) for x in (ROOT / 'SHA256SUMS.txt').read_text().splitlines() if x.strip()]
    bad = [f for h, f in lines if not (ROOT / f).is_file() or sha(ROOT / f) != h]
    print(f"[{'PASS' if not bad else 'FAIL'}] {len(lines)} files match SHA256SUMS.txt" + (f' - bad: {bad[:8]}' if bad else ''))
    ok &= not bad
    man = json.loads((ROOT / 'models.json').read_text())
    for w, x in man['walkers'].items():
        stem = ROOT / x['source_run'][:-4]
        good = (sha(str(stem) + '.zip') == x['model_sha256 (Pi logs this as policy.model_sha256)'] and sha(str(stem) + '_vecnormalize.pkl') == x['vecnormalize_sha256']
                and sha(str(stem) + '_config.json') == x['config_sha256'] and sha(ROOT / 'pi' / 'pi_check' / w / 'residual_actor.npz') == x['residual_actor_sha256'])
        ok &= good
        print(f"[{'PASS' if good else 'FAIL'}] {w:22s} zip {x['model_sha256 (Pi logs this as policy.model_sha256)'][:12]}  {x['source_run']}")
    import importlib
    for mod, v in PINNED.items():
        try:
            got = importlib.import_module(mod).__version__
        except Exception as e:  # noqa: BLE001
            got = f'not importable ({e})'
        print(f"[{'PASS' if got == v else 'WARN'}] {mod} {got} (mini: {v})")
    sys.path.insert(0, str(ROOT / 'tools'))
    import make_pi_inputs as MPI
    out, info = MPI.build(ROOT)
    s_ok = info['sha256'] == man['pi_inputs']['sha256']
    print(f"[{'PASS' if s_ok else 'FAIL'}] Pi tarball rebuilt byte-identically: {out.name} sha256 {info['sha256'][:16]}")
    for x in info['verify']['output']:
        print('    ' + x)
    v_ok = info['verify']['exit'] == 0
    print(f"[{'PASS' if v_ok else 'FAIL'}] offline Pi check in a clean folder")
    ok &= s_ok and v_ok
    if a.sb3:
        import numpy as np
        sys.path.insert(0, str(ROOT / 'experiments' / 'walk_v10' / 'physical'))
        import v10_collect as VC
        from stable_baselines3 import PPO
        env20 = VC.make_env(20.0)
        for w, x in man['walkers'].items():
            tv = np.load(ROOT / 'pi' / 'pi_check' / w / 'test_vectors.npz')
            pol = PPO.load(str(ROOT / x['source_run']), device='cpu')
            rec, _ = VC.rollout(env20, pol=pol, seed=VC.PHYS_SEED + 900, mu=0.45)
            n = min(len(rec), len(tv['a']))
            d = np.array([np.abs(rec[i]['a'] - tv['a'][i]).max() for i in range(n)])
            first = int(np.argmax(d > 1e-4)) if (d > 1e-4).any() else n
            good = first >= 50
            ok &= good
            print(f"[{'PASS' if good else 'FAIL'}] {w:22s} SB3 sim replay vs mini recording: identical (<1e-4) for {first} of {n} ticks; "
                  f"max diff first 50 ticks {d[:50].max():.1e}; mini closed-loop control {x['replay']['control_sb3_vs_sb3_plus_1e-7_noise_ticks_identical'][0]} ticks")
    print('ALL PASS' if ok else 'FAILED')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
