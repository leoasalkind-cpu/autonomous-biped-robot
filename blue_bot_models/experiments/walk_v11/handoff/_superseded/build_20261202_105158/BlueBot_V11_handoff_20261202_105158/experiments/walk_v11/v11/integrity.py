#!/usr/bin/env python3
"""Protected-file integrity for V11: existing walkers, turning experiments, Pi deploy packages, BOTH, Walks V7 - V9, Walk V10 (code,
every checkpoint file, the physical-screen tools and Pi exports).

    .venv/bin/python experiments/walk_v11/v11/integrity.py snapshot     # -> experiments/walk_v11/integrity/protected_before.json (once)
    .venv/bin/python experiments/walk_v11/v11/integrity.py verify       # -> integrity/verify_<time>.json; exit 1 on any mismatch

Protected = every .zip / .npz / .pkl / .xml model file and every *_config.json / controller.json in the package; all of repo/deploy,
portable/, experiments/turn*, experiments/walk_v7 (except runs/), walk_v8, walk_v9; walk_v10's code (v10/, config10.json, run_v10.sh) and
its physical tools / exports (.py / .gz / .json); and the 10 BOTH files against the hashes in both_frozen.json. A resumed V10 may ADD
files (new checkpoints); it must not change a protected one. Excluded: .venv, experiments/walk_v11, experiments/walk_v7/runs, caches.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

PKG = Path(__file__).resolve().parents[3]
OUT = PKG / 'experiments' / 'walk_v11' / 'integrity'
SKIP = ('.venv/', 'experiments/walk_v11/', 'experiments/walk_v7/runs/')
DIRS = ('repo/deploy/', 'portable/', 'experiments/turn', 'experiments/walk_v7/', 'experiments/walk_v8/', 'experiments/walk_v9/', 'experiments/walk_v10/v10/')


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def protected():
    files = set()
    for p in PKG.rglob('*'):
        if not p.is_file() or '__pycache__' in p.parts or p.suffix == '.pyc' or p.name == '.DS_Store':
            continue
        rel = p.relative_to(PKG).as_posix()
        if any(rel.startswith(s) for s in SKIP):
            continue
        if (p.suffix in ('.zip', '.npz', '.pkl', '.xml') or p.name.endswith('_config.json') or p.name == 'controller.json' or rel.startswith(DIRS)
                or rel in ('experiments/walk_v10/config10.json', 'experiments/walk_v10/run_v10.sh')
                or (rel.startswith('experiments/walk_v10/physical/') and p.suffix in ('.py', '.gz', '.json'))):
            files.add(rel)
    return sorted(files)


def both_check():
    f = PKG / 'experiments' / 'turn_90_v2' / 'results' / 'physical_cal_prep' / 'both_frozen.json'
    if not f.exists():
        return {'present': False}
    d = json.loads(f.read_text())
    recs = d.get('sha256') or d.get('files') or {}
    res = {}
    for rel, h in recs.items():
        p = PKG / rel if not Path(rel).is_absolute() else Path(rel)
        res[rel] = p.exists() and sha(p) == h
    return {'present': True, 'n': len(res), 'all_match': bool(res) and all(res.values()), 'mismatch': [k for k, v in res.items() if not v]}


def verify():
    before = json.loads((OUT / 'protected_before.json').read_text())
    now = {rel: sha(PKG / rel) for rel in before['files'] if (PKG / rel).exists()}
    missing = [r for r in before['files'] if r not in now]
    changed = [r for r, h in before['files'].items() if r in now and now[r] != h]
    b = both_check()
    rep = {'time': time.strftime('%Y-%m-%dT%H:%M:%S'), 'n': len(before['files']), 'missing': missing, 'changed': changed, 'both': b,
           'all_match': not missing and not changed and b.get('all_match', True)}
    (OUT / f"verify_{time.strftime('%Y%m%d_%H%M%S')}.json").write_text(json.dumps(rep, indent=1) + '\n')
    return rep


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'verify'
    OUT.mkdir(parents=True, exist_ok=True)
    before = OUT / 'protected_before.json'
    if mode == 'snapshot':
        if before.exists():
            print(f'{before} exists (kept)')
            return
        files = protected()
        before.write_text(json.dumps({'time': time.strftime('%Y-%m-%dT%H:%M:%S'), 'files': {r: sha(PKG / r) for r in files}, 'both': both_check()}, indent=1) + '\n')
        print(f'snapshot: {len(files)} protected files; BOTH {both_check()}')
        return
    rep = verify()
    print(f"[V11 integrity] {rep['n']} protected files: missing {len(rep['missing'])}, changed {len(rep['changed'])}; BOTH {rep['both']} -> "
          f"{'ALL MATCH' if rep['all_match'] else 'MISMATCH'}")
    sys.exit(0 if rep['all_match'] else 1)


if __name__ == '__main__':
    main()
