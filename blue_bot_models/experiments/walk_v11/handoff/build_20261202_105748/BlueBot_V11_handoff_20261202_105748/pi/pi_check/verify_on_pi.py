#!/usr/bin/env python3
"""Offline identity + replay check of V10 / V11 Pi inputs (NumPy only, NO servo / IMU / bus access, nothing moves).

    python3 ~/bluebot_v11_inputs/pi_check/verify_on_pi.py

For every walker in MANIFEST.json:
  1 the checkpoint files under runs/ (relative to the extracted archive) have the manifest sha256 (zip = what the Pi launcher logs as
    policy.model_sha256);
  2 every file listed in the manifest is present and unchanged;
  3 the NumPy port of the full inference path (V05-A normalisation + base actor, V06-A2 startup module x w(t), K8 x residual e, clip)
    reproduces the composite actions recorded on the Mac from the original SB3 controller (test_vectors.npz) to < 1e-4.
Exit code 0 = all pass.
"""
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
N_BASE = 106


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class NpActor:
    def __init__(self, path):
        z = np.load(path)
        n = int(z['n_layers'])
        self.W, self.b = [z[f'W{i}'] for i in range(n)], [z[f'b{i}'] for i in range(n)]
        self.p, self.s, self.ap, self.as_, self.mirror = z['obs_perm'], z['obs_sign'], z['act_perm'], z['act_sign'], bool(z['mirror'])

    def _f(self, x):
        for W, b in zip(self.W[:-1], self.b[:-1]):
            x = W @ x + b
            x = np.where(x > 0, x, np.expm1(np.minimum(x, 0)))
        return self.W[-1] @ x + self.b[-1]

    def __call__(self, x):
        m = self._f(x)
        if self.mirror:
            m = 0.5 * (m + self._f(x[self.p] * self.s)[self.ap] * self.as_)
        return m


def window(t, full=1.5, end=2.5):
    if t <= full:
        return 1.0
    if t >= end:
        return 0.0
    return 0.5 * (1.0 + math.cos(math.pi * (t - full) / (end - full)))


def composite(folder):
    spec = json.loads((folder / 'controller.json').read_text())
    z = np.load(folder / 'base_norm.npz')
    mean, var, clip, eps = z['mean'], z['var'], float(z['clip_obs']), float(z['epsilon'])
    base, su, res = NpActor(folder / 'base_actor.npz'), NpActor(folder / 'startup_actor.npz'), NpActor(folder / 'residual_actor.npz')
    ks, k8 = float(spec['k_startup']), float(spec['k8'])

    def act(raw, t):
        bn = np.clip((np.asarray(raw, float) - mean) / np.sqrt(var + eps), -clip, clip)
        a_b = np.clip(base(bn[:N_BASE]), -1, 1)
        w = window(t)
        x = np.concatenate([bn[:N_BASE], [w, min(t, 2.5) / 2.5], a_b])
        d = np.clip(su(x), -1, 1) if w > 0 else np.zeros(8)
        return np.clip(a_b + ks * w * d + k8 * np.clip(res(x), -1, 1), -1, 1)
    return act


def main():
    man = json.loads((HERE / 'MANIFEST.json').read_text())
    ok_all = True
    bad = [f for f, h in man['files_sha256'].items() if f != 'pi_check/MANIFEST.json' and (not (ROOT / f).exists() or sha(ROOT / f) != h)]
    print(f"[{'PASS' if not bad else 'FAIL'}] {len(man['files_sha256'])} archive files present and unchanged" + (f': {bad[:5]}' if bad else ''))
    ok_all &= not bad
    for name, w in man['walkers'].items():
        rel = re.split(r'experiments/walk_v\d+/', w['source_run'], maxsplit=1)[1]
        z = ROOT / rel
        h = sha(z) if z.exists() else None
        ok = h == w['model_sha256 (Pi logs this as policy.model_sha256)']
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {rel} sha256 {h[:12] if h else 'MISSING'} (expected {w['model_sha256 (Pi logs this as policy.model_sha256)'][:12]}) | {w['label']}")
        ok_all &= ok
    for folder in sorted(p for p in HERE.iterdir() if (p / 'controller.json').exists()):
        act = composite(folder)
        tv = np.load(folder / 'test_vectors.npz')
        d = max(float(np.abs(act(r, t) - a).max()) for r, t, a in zip(tv['raw'], tv['t'], tv['a']))
        ok = d < 1e-4
        print(f"[{'PASS' if ok else 'FAIL'}] {folder.name}: NumPy composite reproduces {len(tv['t'])} recorded SB3 composite actions, max |diff| {d:.2e}")
        ok_all &= ok
    print('ALL PASS' if ok_all else 'FAILED')
    sys.exit(0 if ok_all else 1)


if __name__ == '__main__':
    main()
