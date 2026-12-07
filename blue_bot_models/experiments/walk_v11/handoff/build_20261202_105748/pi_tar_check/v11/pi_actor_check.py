#!/usr/bin/env python3
"""NumPy-only (run it ON THE PI; nothing moves): tie the Pi's own actor file (the one whose sha256 the Pi logs as policy.actor_sha256,
e.g. V10-B prefix 305ef414b6ab) to the deployed checkpoint arrays.

    python3 pi_actor_check.py --actor <the walker's actor file on the Pi> --ref ~/bluebot_v10_inputs/pi_check/v10_b_6000k [--expect-prefix 305ef414b6ab]

Prints the file's sha256 and, for every array in it, which deployed array (residual / startup / base actor, base_norm) it equals exactly
(the Pi may store weights under its own key names, e.g. obs_mean / obs_var). PASS = the hash prefix matches (if given) and every weight
matrix / bias of the file equals a deployed array of the same shape and values.
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--actor', required=True)
    ap.add_argument('--ref', required=True)
    ap.add_argument('--expect-prefix')
    a = ap.parse_args()
    f = Path(a.actor).expanduser()
    h = hashlib.sha256(f.read_bytes()).hexdigest()
    print(f'actor file {f} sha256 {h}' + (f" (expected prefix {a.expect_prefix}: {'MATCH' if h.startswith(a.expect_prefix) else 'MISMATCH'})" if a.expect_prefix else ''))
    ref = {}
    for r in sorted(Path(a.ref).expanduser().glob('*.npz')):
        if r.name == 'test_vectors.npz':
            continue
        z = np.load(r)
        for k in z.files:
            ref[f'{r.stem}:{k}'] = np.asarray(z[k])
    z = np.load(f)
    ok = True
    for k in z.files:
        x = np.asarray(z[k])
        hits = [n for n, y in ref.items() if y.shape == x.shape and y.dtype.kind == x.dtype.kind and np.array_equal(y, x)]
        if not hits and x.ndim >= 1 and x.size > 1:
            hits = [n + ' (prefix)' for n, y in ref.items() if y.ndim == x.ndim and y.shape[1:] == x.shape[1:] and y.shape[0] >= x.shape[0] and np.array_equal(y[:x.shape[0]], x)]
        weight = k[:1] in ('W', 'b') and k[1:].isdigit()
        if weight and not hits:
            ok = False
        print(f"  {k:12s} {str(x.shape):14s} -> {', '.join(hits[:3]) if hits else 'no exact match'}")
    ok &= (not a.expect_prefix) or h.startswith(a.expect_prefix)
    print('PASS' if ok else 'FAIL')


if __name__ == '__main__':
    main()
