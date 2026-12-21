#!/usr/bin/env python3
"""V65 bundle export (SIMULATION + EXPORT ONLY; nothing touches the Pi): session bundle = walk residual + V17 hybrid stop + a turn network
with a turn setting (profile + forward speed during the turn), via physical_campaign/export_session_walker (parity-checked against the
simulator), then an add-only Pi install folder in loco_v65_20261213/pi_install.
    bundle_v65.py NAME WALK_ZIP TURN_ZIP PROFILE V_TURN 'description' [STOP_ZIP]
STOP_ZIP (optional): a retrained stop network (V65 S track, same 152-input / 121-deployed-input layout as S_hybrid_res). Its
stop_residual_actor.npz is written from the checkpoint (the same _mlp_npz conversion as the walk and turn residuals) instead of copying
the deployed v17_stop_hres_3500k file; the exporter's open-loop parity check then covers the stop network on the simulated sequence."""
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
C4.PROFILES.setdefault('LATE_SLOW2', {'kind': 'late', 'T1': 14.0, 'T2': 10.0, 'slow_deg': 25.0})
C4.PROFILES.setdefault('LATE_SLOW3', {'kind': 'late', 'T1': 12.0, 'T2': 12.0, 'slow_deg': 35.0})
C4.PROFILES.setdefault('MJ24', {'kind': 'minjerk', 'T': 24.0})
C4.PROFILES.setdefault('LATE_SLOW4', {'kind': 'late', 'T1': 18.0, 'T2': 12.0, 'slow_deg': 25.0})   # 30 s
C4.PROFILES.setdefault('LATE_SLOW5', {'kind': 'late', 'T1': 16.0, 'T2': 14.0, 'slow_deg': 35.0})   # 30 s
C4.PROFILES.setdefault('LATE_SLOW6', {'kind': 'late', 'T1': 22.0, 'T2': 14.0, 'slow_deg': 25.0})   # 36 s

def use_stop(szip):
    """route the exporter to a retrained stop network (in this process only; physical_campaign files untouched)"""
    import shutil
    from stable_baselines3 import PPO
    import v10_collect as VC
    szip = str(Path(szip).resolve())
    C4.S_ZIP = szip
    pol = PPO.load(szip, device='cpu').policy
    orig = shutil.copy2

    def copy2(src, dst, *a, **k):
        if Path(str(dst)).name == 'stop_residual_actor.npz':
            VC._mlp_npz(pol, 121, Path(str(dst)))
            return str(dst)
        return orig(src, dst, *a, **k)
    X.shutil.copy2 = copy2


if __name__ == '__main__':
    name, wz, tz, prof, vt, desc = sys.argv[1:7]
    if len(sys.argv) > 7 and sys.argv[7]:
        use_stop(sys.argv[7])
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
