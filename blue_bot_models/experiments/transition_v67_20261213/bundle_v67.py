#!/usr/bin/env python3
"""V67 bundle export (SIMULATION + EXPORT ONLY; nothing touches the Pi): loco_v65_20261213/bundle_v65.py (V19 session bundle = walk residual +
stop residual + turn residual with the turn profile, parity-checked against the simulator, add-only Pi install folder) + an optional stop
hold authority k_post (controller.json handoff.k_post; deployed 0.15). The Pi launcher reads handoff from the bundle (bluebot_deploy/stop.py
StopWalkController: self.HO = actor.spec['handoff']), so k_post is a BUNDLE SETTING - no Pi code change. The exporter's parity check covers the
networks (open-loop residuals on a simulated sequence; k_post does not enter it); the bundle sha256 and the install checksums are computed
after the k_post edit. Install folders go to transition_v67_20261213/pi_install.
    bundle_v67.py NAME WALK_ZIP TURN_ZIP PROFILE V_TURN 'description' [STOP_ZIP] [K_POST]"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP / 'loco_v65_20261213'))
import bundle_v65 as B  # noqa: E402  (exporter + common4 profiles + use_stop)

X, P50 = B.X, B.P50

if __name__ == '__main__':
    name, wz, tz, prof, vt, desc = sys.argv[1:7]
    sz = sys.argv[7] if len(sys.argv) > 7 and sys.argv[7] not in ('', '-') else None
    kp = float(sys.argv[8]) if len(sys.argv) > 8 else 0.15
    if sz:
        B.use_stop(sz)
    if abs(kp - 0.15) > 1e-9:
        desc = desc + f'; STOP HOLD AUTHORITY k_post {kp:g} (bundle setting; deployed bundles use 0.15)'
    X.BUNDLES[name] = (Path(wz).resolve(), Path(tz).resolve(), dict(profile=prof, v_turn=float(vt), tsp='turn'), desc)
    dst = X.WALKERS / name
    if dst.exists():
        raise SystemExit(f'{dst} exists - not overwriting (new models get new names)')
    ver = X.build(name)
    if abs(kp - 0.15) > 1e-9:
        import importlib
        import bluebot_deploy.session as SS
        importlib.reload(SS)
        for folder in (dst, X.V13P / 'work' / name):
            cj = folder / 'controller.json'
            spec = json.loads(cj.read_text())
            spec['handoff']['k_post'] = kp
            cj.write_text(json.dumps(spec, indent=1) + '\n')
        ver['bundle_sha256'] = SS.SessionComposite(dst).bundle_sha256
        ver['k_post'] = kp
        (X.V13P / 'work' / f'{name}.verify.json').write_text(json.dumps(ver, indent=1, default=float) + '\n')
    P50.HERE = HERE
    out = P50.pi_package(name, dst, ver, name, None)
    sh = out / 'install_on_pi.sh'
    sh.write_text(sh.read_text().replace('(12-12)', '(12-13)'))
    if abs(kp - 0.15) > 1e-9:
        rd = out / 'README.md'
        rd.write_text(rd.read_text().rstrip() + "\n\n## Stop hold authority k_post {kp:g} (differs from deployed bundles)\n\nThis bundle's controller.json sets handoff.k_post = {kp:g} (deployed bundles: 0.15). After a stop, the stop network keeps {pct:.0f} % authority during the standing hold instead of 15 %, so it can actively correct the standing lean. Same Pi code (bluebot_deploy/stop.py reads the value from the bundle); all safety stops and watchdogs are unchanged. Test it after the k_post 0.15 bundles.\n".format(kp=kp, pct=100 * kp))
    print(json.dumps({'name': name, 'pi_install': str(out), 'bundle_sha256': ver['bundle_sha256'], 'k_post': kp,
                      'parity': max(ver['open_loop_max_action_diff'].values())}, indent=1))
