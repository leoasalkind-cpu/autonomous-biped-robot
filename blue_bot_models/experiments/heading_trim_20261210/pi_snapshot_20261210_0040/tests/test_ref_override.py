#!/usr/bin/env python3
"""Per-walker reference override scoping (Mac and Pi; nothing moves; the launcher runs use --fake = simulated bus and IMU).

    python3 tests/test_ref_override.py

  1. v18_lref13_1000k (approved bundle) -> effective lift 13 mm; every other installed walker -> shared 8.57 mm, no override
  2. tampered copies are refused: other value, extra key, unapproved name, bundle hash changed
  3. launcher --fake rehearsals: v18 logs effective 13.00 mm (controller value), v13_cl_str_4000k logs 8.57 mm
"""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from bluebot_deploy.ref_override import OverrideRefused, effective_config  # noqa: E402
from bluebot_deploy.stop import load_actor  # noqa: E402

W = HERE / 'artifacts' / 'walkers'
V18 = 'v18_lref13_1000k'
SHARED = 0.008568707491773601
R = []


def check(name, ok, detail=''):
    R.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f': {detail}' if detail else ''))


def eff(name, folder):
    cfg = json.loads((folder / 'deploy_config.json').read_text())
    return effective_config(name, folder, cfg, load_actor(folder).bundle_sha256)


def refused(name, folder):
    try:
        eff(name, folder)
        return False, 'accepted'
    except OverrideRefused as e:
        return True, str(e)[:110]


def main():
    shared = json.loads((HERE / 'artifacts' / 'deploy_config.json').read_text())
    check('shared deploy_config lift_m is 8.57 mm', abs(shared['reference_params']['lift_m'] - SHARED) < 1e-15, str(shared['reference_params']['lift_m']))
    cfg, rec = eff(V18, W / V18)
    check(f'{V18}: effective lift 13 mm (approved override)', cfg['reference_params']['lift_m'] == 0.013 and rec['override'] == {'lift_m': 0.013}, str(rec))
    check(f'{V18}: deploy_config on disk keeps the shared 8.57 mm',
          json.loads((W / V18 / 'deploy_config.json').read_text())['reference_params']['lift_m'] == shared['reference_params']['lift_m'])
    others = [p for p in sorted(W.glob('v1[2-9]_*')) if (p / 'controller.json').exists() and p.name != V18]
    bad = [p.name for p in others if eff(p.name, p)[1]['override'] is not None or eff(p.name, p)[0]['reference_params']['lift_m'] != shared['reference_params']['lift_m']]
    check(f'all {len(others)} other composite walkers run the shared 8.57 mm (incl. v13_cl_str_4000k reference)', not bad, str(bad))
    tmp = Path(tempfile.mkdtemp())
    try:
        def variant(tag, fn, name=V18):
            d = tmp / tag
            shutil.copytree(W / V18, d)
            fn(d)
            return refused(name, d)
        def setv(v):
            def f(d):
                s = json.loads((d / 'controller.json').read_text())
                s['reference_override'] = v
                (d / 'controller.json').write_text(json.dumps(s))
            return f
        for tag, fn, name in (('value 16 mm', setv({'lift_m': 0.016}), V18), ('extra key period', setv({'lift_m': 0.013, 'period': 0.4}), V18),
                              ('same override, unapproved name', lambda d: None, 'v18_other'),
                              ('bundle hash changed (controller.json note edited)', lambda d: (d / 'controller.json').write_text(
                                  (d / 'controller.json').read_text().replace('this walker only', 'this walker only.')), V18)):
            ok, why = variant(tag.replace(' ', '_'), fn, name)
            check(f'refused: {tag}', ok, why)
    finally:
        shutil.rmtree(tmp)
    py = sys.executable
    for wk, want in ((V18, 'swing lift: 13.00 mm (APPROVED'), ('v13_cl_str_4000k', 'swing lift: 8.57 mm (shared)')):
        p = subprocess.run([py, str(HERE / 'ppo_suspended_test.py'), '--walker', wk, '--fake', '--seconds', '1', '--command', '0.025'],
                           capture_output=True, text=True, timeout=180, env={**__import__('os').environ, 'PYTHONDONTWRITEBYTECODE': '1'})
        logp = next((ln.split('log: ', 1)[1].strip() for ln in p.stdout.splitlines() if ln.startswith('log: ')), None)
        lg = json.loads(Path(logp).read_text()).get('reference', {}) if logp else {}
        if logp:
            Path(logp).unlink()                       # fake-hardware log: not a gate record
        check(f'launcher --fake {wk}: prints and logs the effective lift', want in p.stdout and abs(lg.get('controller_lift_m', -1) -
              (0.013 if wk == V18 else SHARED)) < 1e-12, f"controller_lift_m {lg.get('controller_lift_m')}")
    n = sum(R)
    print(f'\n{n}/{len(R)} passed: ' + ('ALL REFERENCE-OVERRIDE TESTS PASSED' if n == len(R) else 'FAILURES'))
    return 0 if n == len(R) else 1


if __name__ == '__main__':
    sys.exit(main())
