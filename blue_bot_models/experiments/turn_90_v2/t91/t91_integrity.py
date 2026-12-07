#!/usr/bin/env python3
"""turn_90_v2 integrity: nothing that existed before turn_90_v2 changes.

    PYTHONPATH=portable .venv/bin/python experiments/turn_90_v2/t91/t91_integrity.py record    # once, before any turn_90_v2 run
    PYTHONPATH=portable .venv/bin/python experiments/turn_90_v2/t91/t91_integrity.py freeze    # after preflight: the turn_90_v2 code
    PYTHONPATH=portable .venv/bin/python experiments/turn_90_v2/t91/t91_integrity.py verify
CHECKS: turn_90_v1's own verify (the 362 protected files, all of turn_compare_v1, the parent copies, the frozen turn_90_v1 code) +
every file under turn_90_v1 that existed when turn_90_v2 began (runs / checkpoints incl. p90_0k and c90_0k, candidates, parents, code,
records, results; turn_90_v1/results/review is included as it was) + the frozen turn_90_v2 code + the baseline hardware profile.
"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t91_common as C  # noqa: E402

INTEG = C.EXP / 'integrity'
V1_BEFORE = INTEG / 'turn_90_v1_before.json'
FROZEN = INTEG / 't91_code_frozen.json'
CODE = ['t91/t91_common.py', 't91/t91_sim.py', 't91/t91_env.py', 't91/t91_settings.py', 't91/t91_train.py', 't91/t91_select.py',
        't91/t91_integrity.py', 'run_c91.sh', 'hardware_profiles/baseline_existing.json']


def _v1():
    sys.path.insert(0, str(C.V1T))
    import t90_integrity as TI
    return TI


def v1_files():
    return sorted(str(p.relative_to(C.PKG)) for p in C.V1.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc')


def record():
    INTEG.mkdir(parents=True, exist_ok=True)
    if V1_BEFORE.exists():
        raise SystemExit(f'{V1_BEFORE} exists (recorded once)')
    files = {f: C.sha(C.PKG / f) for f in v1_files()}
    V1_BEFORE.write_text(json.dumps({'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'n': len(files), 'files': files}, indent=0))
    step0 = {b: {ext: C.sha(str(p) + ext) for ext in ('.zip', '.actor.npz')} for b, p in C.STEP0.items()}
    (C.RESULTS / 'step0_hashes.json').write_text(json.dumps(step0, indent=1))
    print(f'recorded {len(files)} turn_90_v1 files; step-0 hashes {step0}')


def freeze():
    fz = {f: C.sha(C.EXP / f) for f in CODE}
    FROZEN.write_text(json.dumps({'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'files': fz}, indent=1))
    print(f'froze {len(fz)} turn_90_v2 files')


def verify(quiet=False):
    out = {'turn_90_v1_verify': {k: v for k, v in _v1().verify(quiet=True).items()}}
    out['turn_90_v1_verify']['ok'] = bool(out['turn_90_v1_verify']['ok'])
    b = json.loads(V1_BEFORE.read_text())['files']
    bad = [f for f, h in b.items() if not (C.PKG / f).is_file() or C.sha(C.PKG / f) != h]
    out['turn_90_v1_files'] = {'n': len(b), 'ok': not bad, 'mismatch': bad[:20]}
    if FROZEN.exists():
        fz = json.loads(FROZEN.read_text())['files']
        badc = [f for f, h in fz.items() if not (C.EXP / f).is_file() or C.sha(C.EXP / f) != h]
        out['t91_code'] = {'n': len(fz), 'ok': not badc, 'mismatch': badc}
    else:
        out['t91_code'] = {'n': 0, 'ok': False, 'mismatch': ['not frozen yet']}
    try:
        C.assert_baseline_hardware()
        out['hardware_profile'] = {'n': 1, 'ok': True, 'mismatch': []}
    except AssertionError as ex:
        out['hardware_profile'] = {'n': 1, 'ok': False, 'mismatch': [str(ex)]}
    out['ok'] = all(v['ok'] for v in out.values() if isinstance(v, dict))
    if not quiet:
        v1 = out['turn_90_v1_verify']
        print(f"protected {v1['protected_362']['n']} + turn_compare_v1 {v1['turn_compare_v1']['n']} + turn_90_v1 parents/code "
              f"{'match' if v1['ok'] else 'MISMATCH'}; turn_90_v1 files {out['turn_90_v1_files']['n']} "
              f"{'match' if out['turn_90_v1_files']['ok'] else 'MISMATCH'}; turn_90_v2 code {out['t91_code']['n']} "
              f"{'match' if out['t91_code']['ok'] else 'MISMATCH'}; hardware profile {'baseline' if out['hardware_profile']['ok'] else 'MISMATCH'}: "
              f"{'ALL MATCH' if out['ok'] else 'FAILED'}")
    return out


if __name__ == '__main__':
    {'record': record, 'freeze': freeze, 'verify': verify}[sys.argv[1]]()
