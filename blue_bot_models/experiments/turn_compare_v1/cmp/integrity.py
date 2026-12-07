#!/usr/bin/env python3
"""Integrity around turn_compare_v1 (SIMULATION ONLY).

    python integrity.py record      # BEFORE: SHA-256 of every protected file -> integrity/protected_before.json (never overwritten)
    python integrity.py verify      # AFTER (and any time): every protected file must still match
PROTECTED = everything turn_in_place_v1 protected (package weights / normalisers / configs, stop_and_stand_v1 code, parameters,
criteria, checkpoints) PLUS the whole turn_in_place_v1 experiment: its code (tip/*.py), frozen pass criteria, integrity records,
baseline results and every Pilot A checkpoint / log (runs/**). New files are written only under experiments/turn_compare_v1/.
"""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
PKG = EXP.parents[1]
TIP = PKG / 'experiments' / 'turn_in_place_v1'
OUT = EXP / 'integrity'


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def protected_files():
    tip_before = json.loads((TIP / 'integrity' / 'protected_before.json').read_text())
    files = set(tip_before)                                                     # the 146 files turn_in_place_v1 protected
    for pat in ('tip/*.py', 'tip/dev_probes/*', 'results/PASS_CRITERIA.json', 'results/final_baseline/*', 'integrity/protected_before.json',
                'runs/**/*', 'REPORT.md'):
        files |= {str(p.relative_to(PKG)) for p in TIP.glob(pat) if p.is_file() and p.name != '.DS_Store' and '__pycache__' not in p.parts}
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
