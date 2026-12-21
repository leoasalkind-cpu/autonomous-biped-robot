#!/usr/bin/env python3
"""V65 bundle export (SIMULATION + EXPORT ONLY; nothing touches the Pi): session bundle = walk residual + V17 hybrid stop + a turn network
with a turn setting (profile + forward speed during the turn), via physical_campaign/export_session_walker (parity-checked against the
simulator), then an add-only Pi install folder in loco_v65_20261213/pi_install.
    bundle_v65.py NAME WALK_ZIP TURN_ZIP PROFILE V_TURN 'description'"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP / 'physical_campaign'))
sys.path.insert(0, str(EXP / 'friction_v50_20261212'))
import export_session_walker as X  # noqa: E402
import common4 as C4  # noqa: E402
import prep_agent_v50 as P50  # noqa: E402

C4.PROFILES.setdefault('LATE_SLOW', {'kind': 'late', 'T1': 10.0, 'T2': 8.0, 'slow_deg': 25.0})
C4.PROFILES.setdefault('MJ18', {'kind': 'minjerk', 'T': 18.0})

if __name__ == '__main__':
    name, wz, tz, prof, vt, desc = sys.argv[1:7]
    X.BUNDLES[name] = (Path(wz).resolve(), Path(tz).resolve(), dict(profile=prof, v_turn=float(vt), tsp='turn'), desc)
    dst = X.WALKERS / name
    vf = X.V13P / 'work' / f'{name}.verify.json'
    ver = json.loads(vf.read_text()) if dst.exists() and vf.exists() else X.build(name, force=dst.exists())
    P50.HERE = HERE
    out = P50.pi_package(name, dst, ver, name, None)
    sh = out / 'install_on_pi.sh'
    sh.write_text(sh.read_text().replace('(12-12)', '(12-13)'))
    print(json.dumps({'name': name, 'pi_install': str(out), 'bundle_sha256': ver['bundle_sha256'],
                      'parity': max(ver['open_loop_max_action_diff'].values())}, indent=1))
