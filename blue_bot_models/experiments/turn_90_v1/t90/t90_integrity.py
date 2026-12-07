#!/usr/bin/env python3
"""turn_90_v1 integrity (SIMULATION ONLY).

    python t90_integrity.py record     # BEFORE: hash turn_compare_v1 (code, candidates, checkpoints, records) -> integrity/turn_compare_v1_before.json
                                       #         and copy the two parents to parents/<branch>/ (independent trainable copies), hashed
    python t90_integrity.py freeze     # hash the turn_90_v1 training code -> integrity/t90_code_frozen.json (re-run after any code edit)
    python t90_integrity.py verify     # everything below must match; prints one line
CHECKED: (1) the 362 files turn_compare_v1 protects (package weights / normalisers / configs, stop_and_stand_v1, turn_in_place_v1 incl.
Pilot A) - turn_compare_v1/cmp/integrity.py; (2) turn_compare_v1 itself: every code file, every registered candidate (A1 ... C2),
every training checkpoint under runs/, its integrity records, pass criteria, motion cases and seed ledger; (3) the parent copies under
parents/ equal the turn_compare_v1 originals; (4) the turn_90_v1 training code equals the freeze.
"""
import importlib.util
import json
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t90_common as C  # noqa: E402

INTEG = C.EXP / 'integrity'
BEFORE = INTEG / 'turn_compare_v1_before.json'
FROZEN = INTEG / 't90_code_frozen.json'
PARENTS = C.EXP / 'parents'
CODE = ['t90/t90_common.py', 't90/t90_controllers.py', 't90/t90_dispatch.py', 't90/t90_settings.py', 't90/t90_train.py', 't90/t90_integrity.py',
        't90/select_t90.py']


def _cmp_integrity():
    spec = importlib.util.spec_from_file_location('cmp_integrity', C.CMP / 'integrity.py')
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def cmp_files():
    X = C.CMPX
    files = set()
    for pat in ('cmp/**/*.py', 'candidates/**/*', 'runs/**/checkpoints/*', 'runs/**/mastered/**/*', 'runs/**/*.json', 'integrity/*.json',
                'results/ARC_PASS_CRITERIA.json', 'results/motion_cases.json', 'results/seed_ledger.json', 'results/*_selection.json'):
        files |= {p for p in X.glob(pat) if p.is_file() and p.name != '.DS_Store' and '__pycache__' not in p.parts}
    files -= {X / 'integrity' / 'verify_after.json'}               # rewritten by turn_compare_v1's own verify
    return sorted(str(p.relative_to(C.PKG)) for p in files)


def parent_files():
    from t90_settings import SETTINGS
    out = {}
    for b, s in SETTINGS.items():
        src = C.CMPX / 'candidates' / s['parent']
        for ext in ('.zip', '.actor.npz', '.json'):
            out[f"{b}/{s['parent_ckpt']}{ext}"] = src / f"{s['parent_ckpt']}{ext}"
        out[f"{b}/{s['parent']}.json"] = src / f"{s['parent']}.json"
    return out


def record():
    if BEFORE.exists():
        raise SystemExit(f'{BEFORE} exists: the BEFORE record is never overwritten')
    INTEG.mkdir(parents=True, exist_ok=True)
    files = cmp_files()
    rec = {'time': time.strftime('%Y-%m-%dT%H:%M:%S'), 'files': {f: C.sha(C.PKG / f) for f in files}}
    BEFORE.write_text(json.dumps(rec, indent=1))
    par = {}
    for rel, src in parent_files().items():
        dst = PARENTS / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        assert not dst.exists(), f'{dst} exists'
        shutil.copy2(src, dst)
        par[rel] = {'copy': C.sha(dst), 'original': C.sha(src), 'original_path': str(src.relative_to(C.PKG))}
        assert par[rel]['copy'] == par[rel]['original']
    (INTEG / 'parents.json').write_text(json.dumps(par, indent=1))
    print(f'recorded {len(files)} turn_compare_v1 files; copied {len(par)} parent files -> {PARENTS}')


def freeze():
    INTEG.mkdir(parents=True, exist_ok=True)
    rec = {'time': time.strftime('%Y-%m-%dT%H:%M:%S'), 'files': {f: C.sha(C.EXP / f) for f in CODE}}
    FROZEN.write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1))


def verify(quiet=False):
    out = {}
    p = _cmp_integrity().verify(write=False, quiet=True)
    out['protected_362'] = {'n': p['protected_files'], 'ok': p['ok'], 'mismatch': p['mismatch']}
    b = json.loads(BEFORE.read_text())['files']
    bad = [f for f, h in b.items() if not (C.PKG / f).is_file() or C.sha(C.PKG / f) != h]
    out['turn_compare_v1'] = {'n': len(b), 'ok': not bad, 'mismatch': bad[:20]}
    par = json.loads((INTEG / 'parents.json').read_text())
    badp = [r for r, v in par.items() if C.sha(PARENTS / r) != v['copy'] or C.sha(C.PKG / v['original_path']) != v['original']]
    out['parents'] = {'n': len(par), 'ok': not badp, 'mismatch': badp}
    if FROZEN.exists():
        fz = json.loads(FROZEN.read_text())['files']
        badc = [f for f, h in fz.items() if C.sha(C.EXP / f) != h]
        out['t90_code'] = {'n': len(fz), 'ok': not badc, 'mismatch': badc, 'frozen_at': json.loads(FROZEN.read_text())['time']}
    else:
        out['t90_code'] = {'n': 0, 'ok': False, 'mismatch': ['not frozen yet']}
    out['ok'] = all(v['ok'] for v in out.values() if isinstance(v, dict))
    if not quiet:
        print(f"protected {out['protected_362']['n']} files {'match' if out['protected_362']['ok'] else 'MISMATCH'}; turn_compare_v1 "
              f"{out['turn_compare_v1']['n']} files {'match' if out['turn_compare_v1']['ok'] else 'MISMATCH'}; parents {out['parents']['n']} "
              f"{'match' if out['parents']['ok'] else 'MISMATCH'}; turn_90_v1 code {out['t90_code']['n']} "
              f"{'match' if out['t90_code']['ok'] else 'MISMATCH'}: {'ALL MATCH' if out['ok'] else 'FAILED'}")
    return out


if __name__ == '__main__':
    {'record': record, 'freeze': freeze, 'verify': verify}[sys.argv[1]]()
