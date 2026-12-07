#!/usr/bin/env python3
"""Protected-file integrity for V13 (V12 runs, checkpoints, gallery and code added): everything V11's integrity protects (walkers, turning, Pi deploy packages, BOTH, Walks V7-V10) PLUS all of
experiments/walk_v11 (code, runs, checkpoints, overnight results, handoff builds). V13 may only write inside experiments/walk_v13.

    .venv/bin/python experiments/walk_v12/v12/integrity12.py snapshot   # once, before V12 trains -> experiments/walk_v12/integrity/protected_before.json
    .venv/bin/python experiments/walk_v12/v12/integrity12.py verify     # exit 1 on any missing / changed protected file
"""
import importlib.util
import json
import sys
import time
from pathlib import Path

PKG = Path(__file__).resolve().parents[3]
OUT = PKG / 'experiments' / 'walk_v13' / 'integrity'
spec = importlib.util.spec_from_file_location('integrity11', PKG / 'experiments' / 'walk_v11' / 'v11' / 'integrity.py')
I11 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(I11)


def protected():
    files = set(I11.protected())
    for p in list((PKG / 'experiments' / 'walk_v11').rglob('*')) + list((PKG / 'experiments' / 'walk_v12').rglob('*')):
        if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc' and p.name != '.DS_Store':
            files.add(p.relative_to(PKG).as_posix())
    return sorted(files)


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'verify'
    OUT.mkdir(parents=True, exist_ok=True)
    snap = OUT / 'protected_before.json'
    if cmd == 'snapshot':
        if snap.exists():
            print(f'snapshot exists: {snap}')
            return
        h = {f: I11.sha(PKG / f) for f in protected()}
        snap.write_text(json.dumps({'taken': time.strftime('%Y-%m-%dT%H:%M:%S'), 'files': h}, indent=0) + '\n')
        print(f'{len(h)} protected files -> {snap}')
        return
    ref = json.loads(snap.read_text())['files']
    missing = [f for f in ref if not (PKG / f).exists()]
    changed = [f for f in ref if (PKG / f).exists() and I11.sha(PKG / f) != ref[f]]
    ok = not missing and not changed
    (OUT / f"verify_{time.strftime('%Y%m%d_%H%M%S')}.json").write_text(json.dumps({'missing': missing, 'changed': changed, 'ok': ok}, indent=1) + '\n')
    print(f"[V13 integrity] {len(ref)} protected files: missing {len(missing)}, changed {len(changed)} -> {'ALL MATCH' if ok else 'MISMATCH ' + str((missing + changed)[:5])}")
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
