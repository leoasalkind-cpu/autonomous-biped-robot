#!/usr/bin/env python3
"""V61 preparation for the physical test (SIMULATION + EXPORT ONLY; nothing touches the Pi). Run by orchestrate_v61.py after the final.
Session bundles = v19_sess_w6000k with ONLY the turn network replaced by the V61 final (walk = w6000k checkpoint_6000k, V17 hybrid stop,
profile LATE, exporter physical_campaign/export_session_walker.py with its open-loop parity check), add-only Pi install folders
(pi_install/<name>/), COMMANDS_V61.md (copy, install, suspended check, floor test: walk 4 s -> Stop_and_Stand -> Turn_Left at 8 s from the
standing hold, as the session launcher accepts turns only from standing), Desktop zip."""
import json
import sys
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
V50D = EXP / 'friction_v50_20261212'
sys.path.insert(0, str(EXP / 'physical_campaign'))
sys.path.insert(0, str(V50D))
sys.path.insert(0, str(HERE))
import prep_agent_v50 as P50  # noqa: E402  (sha, pi_package)
import v61 as V  # noqa: E402

W6000 = EXP / 'night_v19/runs/w19_20261206/C_L125/checkpoints/checkpoint_6000k.zip'


def export(arm, stem):
    import export_session_walker as X
    K = int(json.loads(Path(stem + '_anchor.json').read_text())['steps']) // 1000
    name = f'v19_sess_{arm}_{K}k'
    X.BUNDLES[name] = (W6000, Path(stem + '.zip'), X.LATE, f"12-12 {arm} {K / 1000:.2f}M turn network (V61: V3 turn ckpt_15418k trained for left turns with a "
                                                         f"forward-pitch minimum {V.ARMS[arm]['band'][0]:g} deg, max 13, momentum / yaw-rate / foot-drag terms) in the "
                                                         'v19_sess_w6000k recipe: w6000k walk + V17 hybrid stop, LATE')
    dst = X.WALKERS / name
    vf = X.V13P / 'work' / f'{name}.verify.json'
    if dst.exists() and vf.exists():
        return name, dst, json.loads(vf.read_text())
    return name, dst, X.build(name)


def main():
    t0 = time.time()
    F = json.loads((HERE / 'results' / 'final.json').read_text())
    res = {'bundles': {}, 'started': time.strftime('%Y-%m-%d %H:%M:%S')}
    for a in V.ARMS:
        stem = F['paths'][a]
        if stem == V.ARMS[a]['start']:
            res['bundles'][a] = {'note': 'no checkpoint beat the parent in selection; nothing exported (parent turn = v19_sess_w6000k)'}
            continue
        try:
            name, dst, ver = export(a, stem)
            res['bundles'][a] = {'name': name, 'bundle_sha256': ver['bundle_sha256'], 'open_loop_max_action_diff': max(ver['open_loop_max_action_diff'].values()),
                                 'stem': stem, 'dst': str(dst)}
            P50.HERE = HERE
            res['bundles'][a]['pi_install'] = str(P50.pi_package(name, dst, ver, a, None))
            rd = Path(res['bundles'][a]['pi_install']) / 'README.md'
            rd.write_text(rd.read_text().replace('Recipe of the agent bundle v19_sess_v3late', 'Recipe of v19_sess_w6000k')
                          .replace('ONLY the walk policy replaced by', 'ONLY the TURN network replaced by (walk = w6000k checkpoint_6000k)'))
            print(f'exported {name}', flush=True)
        except BaseException as ex:                                        # noqa: BLE001
            res['bundles'][a] = {'error': repr(ex)[:400]}
            print(f'export {a} FAILED {ex!r}', flush=True)
        (HERE / 'results' / 'prep_v61.json').write_text(json.dumps(res, indent=1, default=float))
    names = [b['name'] for b in res['bundles'].values() if b.get('name')]
    C = ['# V61 left-turn physical test commands (12-12)', '', 'Walkers: ' + (', '.join(names) or 'none (no V61 checkpoint beat the parent)'), '',
         'Each = v19_sess_w6000k with only the turn network replaced. Turns are accepted only from the standing hold, so the test walks 4 s, stops, stands, '
         'then turns left at 8 s (P50 profile ~12 s + finish + brake + stand).', '', '## Mac: copy to the Pi', '```']
    C += [f'scp -i ~/.ssh/id_ed25519_bluebot -r {HERE}/pi_install/{n} leo@192.168.1.21:~/' for n in names]
    C += ['```', '', '## Pi: install (add-only, sha256 checked)', '```'] + [f'cd ~/{n} && bash install_on_pi.sh' for n in names] + ['```', '',
          '## Pi: test each (suspended check, then the floor test on the rug)', '```', 'cd ~/bluebot_walk_v13_ism330']
    for n in names:
        C += [f'python3 ppo_suspended_test.py --walker {n} --seconds 34 --command 0.025 --script 4:Stop_and_Stand,8:Turn_Left',
              f'BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker {n} --enable-motion --floor --floor-speed 0.025 '
              '--hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 34 --script 4:Stop_and_Stand,8:Turn_Left', '']
    C += ['```']
    (HERE / 'COMMANDS_V61.md').write_text('\n'.join(C) + '\n')
    try:
        zp = Path.home() / 'Desktop' / 'BlueBot_v61_left_turn_20261212.zip'
        with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED) as zf:
            for f in sorted((HERE / 'pi_install').rglob('*')) if (HERE / 'pi_install').exists() else []:
                if f.is_file():
                    zf.write(f, f.relative_to(HERE))
            for f in ('REPORT_V61.md', 'COMMANDS_V61.md', 'results/final.json', 'results/prep_v61.json'):
                if (HERE / f).exists():
                    zf.write(HERE / f, f)
        res['desktop_zip'] = str(zp)
    except Exception as ex:                                                # noqa: BLE001
        print(f'zip FAILED {ex!r}', flush=True)
    res['minutes'] = round((time.time() - t0) / 60, 1)
    (HERE / 'results' / 'prep_v61.json').write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({'bundles': names, 'minutes': res['minutes']}), flush=True)


if __name__ == '__main__':
    main()
