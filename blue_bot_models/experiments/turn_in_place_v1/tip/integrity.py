#!/usr/bin/env python3
"""Integrity around the turn_in_place_v1 experiment (SIMULATION ONLY).

    python integrity.py record      # BEFORE: SHA-256 of every protected file -> integrity/protected_before.json (never overwritten)
    python integrity.py verify      # AFTER (and any time): every protected file must still match
PROTECTED =
  * the verified package: every model weight, observation normaliser, config, test vector, calibration file and MANIFEST /
    SHA256SUMS (the same set stop_and_stand_v1 protects: MANIFEST.json entries, portable/, calibration/, the model checkpoint folders);
  * the existing STOPPING work: experiments/stop_and_stand_v1 code (sas/*.py), its baseline parameters, frozen pass criteria,
    integrity records and every PPO-pilot checkpoint / log (runs/ppo_pilot_A, runs/ppo_pilot_B).
New files are written only under experiments/turn_in_place_v1/.
"""
import hashlib
import json
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
PKG = EXP.parents[1]
SAS = PKG / 'experiments' / 'stop_and_stand_v1'
OUT = EXP / 'integrity'
sys.path.insert(0, str(SAS / 'sas'))


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def protected_files():
    import importlib.util
    spec = importlib.util.spec_from_file_location('sas_integrity', SAS / 'sas' / 'integrity.py')
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    files = set(m.protected_files())                                   # the package set (paths relative to PKG)
    for pat in ('sas/*.py', 'results/baseline_params.json', 'results/PASS_CRITERIA.json', 'integrity/*', 'runs/**/*'):
        files |= {str(p.relative_to(PKG)) for p in SAS.glob(pat) if p.is_file() and p.name not in ('.DS_Store', 'verify_after.json') and '__pycache__' not in p.parts}
    return sorted(files)


def record():
    out = OUT / 'protected_before.json'
    if out.exists():
        raise SystemExit(f'{out} exists: the BEFORE record is never overwritten')
    files = protected_files()
    out.write_text(json.dumps({f: sha(PKG / f) for f in files}, indent=1))
    print(f'recorded {len(files)} protected files -> {out}')


def verify(write=True, quiet=False):
    before = json.loads((OUT / 'protected_before.json').read_text())
    bad = {f: 'missing' for f in before if not (PKG / f).is_file()}
    bad.update({f: 'CHANGED' for f in before if (PKG / f).is_file() and sha(PKG / f) != before[f]})
    res = {'protected_files': len(before), 'mismatch': bad, 'ok': not bad}
    if write:
        (OUT / 'verify_after.json').write_text(json.dumps(res, indent=1))
    if not quiet:
        print(f"protected {len(before)} files: {'ALL MATCH' if not bad else f'MISMATCH {bad}'}")
    return res


if __name__ == '__main__':
    {'record': record, 'verify': verify}[sys.argv[1]]()
