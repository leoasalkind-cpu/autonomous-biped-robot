#!/usr/bin/env python3
"""Integrity of the verified package around the stop_and_stand_v1 experiment.

    python integrity.py record      # BEFORE: protected-file hashes -> integrity/protected_before.json (refuses to overwrite)
    python integrity.py verify      # AFTER (and any time): recompute; every protected file must match; reports changed /
                                    # missing / added files in the whole package (outside experiments/ and .venv/)
PROTECTED = every model weight (.zip / actor .npz), observation normaliser (*vecnormalize.pkl, normalisation inside the
portable .npz), config (*config.json, *_b3.json, *_v06.json, curriculum.json, selection.json, controller.json), the test vectors,
calibration and MANIFEST / SHA256SUMS - i.e. everything in MANIFEST.json plus calibration/, portable/ and the checkpoint folders of
the five models. The full-package snapshot taken before any work is integrity/pre_experiment_all_files.sha256.
"""
import hashlib
import json
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
PKG = EXP.parents[1]
OUT = EXP / 'integrity'
SKIP_TOP = {'experiments', '.venv'}


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def protected_files():
    man = json.loads((PKG / 'MANIFEST.json').read_text())
    files = set()

    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if isinstance(v, str) and (PKG / 'repo' / v).is_file():
                    files.add(Path('repo') / v)
                elif isinstance(v, str) and (PKG / v).is_file():
                    files.add(Path(v))
                if isinstance(k, str) and (PKG / 'repo' / k).is_file():
                    files.add(Path('repo') / k)
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
        elif isinstance(o, str) and (PKG / 'repo' / o).is_file():
            files.add(Path('repo') / o)
    walk(man)
    for d in ('portable', 'calibration'):
        files |= {p.relative_to(PKG) for p in (PKG / d).rglob('*') if p.is_file()}
    for d in ('repo/runs_v2/walk_v2_goal2_5m/best_goal_policy', 'repo/runs_v2/v04_A_v2/checkpoints', 'repo/runs_v2/v05_A_cons/checkpoints',
              'repo/runs_v2/v06_A2_startup/checkpoints', 'repo/runs_v2/v06_B3_A/checkpoints', 'repo/models'):
        files |= {p.relative_to(PKG) for p in (PKG / d).rglob('*') if p.is_file()}
    files |= {Path('MANIFEST.json'), Path('MANIFEST.md'), Path('SHA256SUMS.txt'), Path('README.md')}
    return sorted(str(f) for f in files if f.name != '.DS_Store')


def package_files():
    return sorted(str(p.relative_to(PKG)) for p in PKG.rglob('*')
                  if p.is_file() and p.relative_to(PKG).parts[0] not in SKIP_TOP and p.name != '.DS_Store'
                  and '__pycache__' not in p.parts)


def record():
    out = OUT / 'protected_before.json'
    if out.exists():
        raise SystemExit(f'{out} exists: the BEFORE record is never overwritten')
    files = protected_files()
    out.write_text(json.dumps({f: sha(PKG / f) for f in files}, indent=1))
    print(f'recorded {len(files)} protected files -> {out}')


def verify(write=True):
    before = json.loads((OUT / 'protected_before.json').read_text())
    bad = {f: 'missing' for f in before if not (PKG / f).is_file()}
    bad.update({f: 'CHANGED' for f in before if (PKG / f).is_file() and sha(PKG / f) != before[f]})
    snap = {}
    for line in (OUT / 'pre_experiment_all_files.sha256').read_text().splitlines():
        h, f = line.split('  ', 1)
        snap[f[2:] if f.startswith('./') else f] = h
    now = package_files()
    changed = [f for f in now if f in snap and sha(PKG / f) != snap[f]]
    missing = [f for f in snap if not (PKG / f).is_file()]
    added = [f for f in now if f not in snap]
    res = {'protected_files': len(before), 'protected_mismatch': bad, 'package_changed': changed, 'package_missing': missing,
           'package_added': added, 'ok': not bad and not changed and not missing}
    if write:
        (OUT / 'verify_after.json').write_text(json.dumps(res, indent=1))
    print(f"protected {len(before)} files: {'ALL MATCH' if not bad else f'MISMATCH {bad}'}; package: {len(changed)} changed, "
          f"{len(missing)} missing, {len(added)} added {added}")
    return res


if __name__ == '__main__':
    {'record': record, 'verify': verify}[sys.argv[1]]()
