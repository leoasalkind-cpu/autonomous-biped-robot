#!/usr/bin/env python3
"""Protected-file integrity for V7 (existing walkers, turning models, deploy packages, BOTH).

    .venv/bin/python experiments/walk_v7/v7/integrity.py snapshot     # -> experiments/walk_v7/integrity/protected_before.json (once)
    .venv/bin/python experiments/walk_v7/v7/integrity.py verify       # -> integrity/verify_<time>.json; exit 1 on any mismatch

Protected = every .zip / .npz / .pkl / .xml model file and every checkpoint *_config.json / controller.json under the package
(excluding .venv and experiments/walk_v7), all of repo/deploy and portable/, and the 10 files frozen in
experiments/turn_90_v2/results/physical_cal_prep/both_frozen.json (checked against the hashes recorded there).
"""
import hashlib
import json
import sys
import time
from pathlib import Path

PKG = Path(__file__).resolve().parents[3]
OUT = PKG / 'experiments' / 'walk_v7' / 'integrity'
SKIP = ('.venv', 'experiments/walk_v7', '__pycache__')


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def protected():
    files = set()
    for p in PKG.rglob('*'):
        if not p.is_file():
            continue
        rel = p.relative_to(PKG).as_posix()
        if any(rel.startswith(s) or f'/{s}/' in f'/{rel}' for s in SKIP):
            continue
        if p.suffix in ('.zip', '.npz', '.pkl', '.xml') or p.name.endswith('_config.json') or p.name == 'controller.json' \
                or rel.startswith('repo/deploy/') or rel.startswith('portable/'):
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


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'verify'
    OUT.mkdir(parents=True, exist_ok=True)
    before = OUT / 'protected_before.json'
    if mode == 'snapshot':
        if before.exists():
            raise SystemExit(f'{before} exists (snapshot is taken once)')
        rec = {'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'files': {r: sha(PKG / r) for r in protected()}, 'both': both_check()}
        before.write_text(json.dumps(rec, indent=1) + '\n')
        print(f"snapshot: {len(rec['files'])} protected files; BOTH {rec['both']}")
        return
    ref = json.loads(before.read_text())
    now = {r: sha(PKG / r) for r in ref['files'] if (PKG / r).exists()}
    changed = [r for r, h in ref['files'].items() if now.get(r) != h]
    b = both_check()
    ok = not changed and b.get('all_match', False)
    rec = {'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'n': len(ref['files']), 'changed_or_missing': changed, 'both': b, 'ok': ok}
    (OUT / f"verify_{time.strftime('%Y%m%d_%H%M%S')}.json").write_text(json.dumps(rec, indent=1) + '\n')
    print(f"protected {len(ref['files'])} files: {'ALL MATCH' if not changed else f'{len(changed)} CHANGED/MISSING'}; "
          f"BOTH {b.get('n')} files: {'ALL MATCH' if b.get('all_match') else 'MISMATCH ' + str(b.get('mismatch'))}")
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
