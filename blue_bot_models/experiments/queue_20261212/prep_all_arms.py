#!/usr/bin/env python3
"""Physical-test preparation for EVERY arm of a finished experiment (SIMULATION + EXPORT ONLY; nothing touches the Pi).
User 12-12 ~21:30: "from now on i want to test every model we complete training no matter if it improves or not on the parent in
simulation since in the real world it may be better."  -> every arm gets a bundle; if no checkpoint beat the start in selection, the
NEWEST checkpoint of that arm is exported instead (never the parent itself).
Same recipe as prep_v62.py: session bundle = the arm's walk residual + V17 hybrid stop + V3 turn LATE (only the walk replaced; exporter
parity check), Stop_and_Stand / restart launch check vs the experiment's parent (session simulator, parquet, normal + weak-right robot,
32 starts), add-only Pi install folders, AGENT_<TAG>.md, COMMANDS_<TAG>.md, Desktop zip.
    prep_all_arms.py --exp lock_v52_20261212 --tag V52 --parent-key 'v50_6 g1_19200k (V51 start)' --desc '...' --zip BlueBot_v52_...zip
    prep_all_arms.py --exp bus_v53_20261212  --tag V53 --parent-fork --desc '...' --zip BlueBot_v53_...zip"""
import argparse
import importlib
import json
import sys
import time
import zipfile
from pathlib import Path

EXP = Path(__file__).resolve().parent.parent
V50D = EXP / 'friction_v50_20261212'
sys.path.insert(0, str(V50D / 'agent'))
sys.path.insert(0, str(EXP / 'physical_campaign'))
sys.path.insert(0, str(V50D))
import prep_agent_v50 as P50  # noqa: E402  (sha, pi_package)

N = 32


def stem_of(p):
    p = str(p)
    return p[:-4] if p.endswith('.zip') else p


def steps_of(stem):
    f = Path(stem + '_anchor.json')
    if f.exists():
        try:
            return int(json.loads(f.read_text())['steps'])
        except Exception:                                                  # noqa: BLE001
            pass
    k = Path(stem).name.split('_')[-1].rstrip('k')
    return int(k) * 1000 if k.isdigit() else 0


def newest_ckpt(HERE, arm):
    C = [stem_of(z) for z in (HERE / 'runs' / arm / 'checkpoints').glob('g*_*k.zip')]
    return max(C, key=lambda s: (steps_of(s), Path(s).name)) if C else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp', required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--desc', required=True)
    ap.add_argument('--zip', required=True)
    ap.add_argument('--parent-key', default=None, help='final.json paths key of the parent model for the launch check')
    ap.add_argument('--parent-fork', action='store_true', help='parent = fork.json start (V53)')
    ap.add_argument('--note', default='')
    a = ap.parse_args()
    HERE = EXP / a.exp
    tag, tl = a.tag, a.tag.lower()
    sys.path.insert(0, str(HERE))
    V = importlib.import_module(tl)
    ARMS = list(V.ARMS)
    F = json.loads((HERE / 'results' / 'final.json').read_text())
    if a.parent_fork:
        fk = json.loads((HERE / 'fork.json').read_text())
        pstem, plabel = stem_of(fk['start']), f"parent {fk.get('parent_arm', '')} {Path(fk['start']).name}".strip()
    else:
        pstem, plabel = stem_of(F['paths'][a.parent_key]), f'parent {a.parent_key}'
    t0 = time.time()
    res = {'bundles': {}, 'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'parent': pstem}
    vers = {}
    import export_session_walker as X
    for arm in ARMS:
        pk = arm if arm in F['paths'] else next((k for k in F['paths'] if k.split(' |')[0] == arm), None)   # V53 keys: 'arm | bus A'
        stem, how = (stem_of(F['paths'][pk]) if pk else ''), 'best in selection'
        if not stem or stem == stem_of(V.ARMS[arm].get('start') or '') or not Path(stem + '.zip').exists() or '/runs/' + arm + '/' not in stem:
            stem, how = newest_ckpt(HERE, arm), 'newest checkpoint (no checkpoint beat the start in selection)'
        if not stem:
            res['bundles'][arm] = {'error': 'no checkpoint found'}
            continue
        K = steps_of(stem) // 1000
        name = f'v19_sess_{arm}_{K}k'
        X.BUNDLES[name] = (Path(stem + '.zip'), X.V3_ZIP, X.LATE, f"12-12 {arm} {K / 1000:.2f}M walk residual ({tag}: {a.desc}; {how}) with the "
                                                                   f"v19_sess_v3late recipe: V17 hybrid stop + V3 turn, LATE")
        dst = X.WALKERS / name
        vf = X.V13P / 'work' / f'{name}.verify.json'
        try:
            ver = json.loads(vf.read_text()) if dst.exists() and vf.exists() else X.build(name)
            vers[arm] = ver
            res['bundles'][arm] = {'name': name, 'how': how, 'bundle_sha256': ver['bundle_sha256'],
                                   'open_loop_max_action_diff': max(ver['open_loop_max_action_diff'].values()), 'stem': stem, 'dst': str(dst)}
            print(f'exported {name} ({how})', flush=True)
        except BaseException as ex:                                        # noqa: BLE001
            res['bundles'][arm] = {'error': repr(ex)[:400], 'stem': stem}
            print(f'export {arm} FAILED {ex!r}', flush=True)
        (HERE / 'results' / f'prep_{tl}.json').write_text(json.dumps(res, indent=1, default=float))
    import launch_check as LC
    models = [(f"{arm} ({Path(res['bundles'][arm]['stem']).name})", res['bundles'][arm]['stem'] + '.zip') for arm in ARMS if res['bundles'][arm].get('name')]
    models += [(plabel, pstem + '.zip')]
    S, rows = LC.run(models, N, 'parquet')
    (HERE / 'results' / f'launch_check_{tl}.json').write_text(json.dumps({'summary': S, 'rows': rows}, indent=1, default=float))
    res['launch'] = S
    P50.HERE = HERE                                                        # pi_install/ in this folder
    for arm in ARMS:
        b = res['bundles'][arm]
        if b.get('name'):
            Sa = {k: v for k, v in S.items() if k.startswith(arm + ' ') or k == plabel}
            b['pi_install'] = str(P50.pi_package(b['name'], Path(b['dst']), vers[arm], arm, Sa))
    res['minutes'] = round((time.time() - t0) / 60, 1)
    (HERE / 'results' / f'prep_{tl}.json').write_text(json.dumps(res, indent=1, default=float))
    L = [f'# {tag} preparation for the physical test (12-12, simulation + export only)', '',
         'Every arm is exported (user 12-12: test every finished model on the robot, whatever the simulation says).', '',
         '| model | bundle | which checkpoint | sha256 | export parity |', '|---|---|---|---|---|']
    for arm, b in res['bundles'].items():
        L.append(f"| {arm} | {b.get('name', '-')} | {b.get('how', '-')} | {b.get('bundle_sha256', '-')[:12]} | "
                 f"{('%.1e' % b['open_loop_max_action_diff']) if 'open_loop_max_action_diff' in b else b.get('error', '-')} |")
    L += ['', '## Stopping capabilities: session launch check (parquet, 32 starts per robot)', '',
          '| walker | robot | first launch ok (5 s) | stopped + standing | restart ok of reached | whole sequence |', '|---|---|---|---|---|---|']
    for lab, R in S.items():
        for rb, s in R.items():
            L.append(f"| {lab} | {rb} | {s['launch5_ok']}/{s['n']} | {s['stop_standing']} | {s['restart_ok_given_reached']} | {s['sequence_ok']}/{s['n']} |")
    (HERE / f'AGENT_{tag}.md').write_text('\n'.join(L) + '\n')
    names = [res['bundles'][arm]['name'] for arm in ARMS if res['bundles'][arm].get('name')]
    C = [f'# {tag} physical test commands (12-12)', '', 'Walkers: ' + ', '.join(names), '']
    if a.note:
        C += [a.note, '']
    C += ['All Pi safety stops (floor tilt rule, watchdogs) are unchanged.', '', '## Mac: copy to the Pi', '```']
    C += [f'scp -i ~/.ssh/id_ed25519_bluebot -r {HERE}/pi_install/{n} leo@192.168.1.21:~/' for n in names]
    C += ['```', '', '## Pi: install (add-only, sha256 checked)', '```'] + [f'cd ~/{n} && bash install_on_pi.sh' for n in names] + ['```', '',
          '## Pi: test each (suspended check, then the floor trial on the rug, then a stop test)', '```', 'cd ~/bluebot_walk_v13_ism330']
    for n in names:
        C += [f'python3 ppo_suspended_test.py --walker {n} --seconds 5 --command 0.025 --script 3:Stop_and_Stand',
              f'BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker {n} --enable-motion --floor --floor-speed 0.025 '
              '--hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug"',
              f'BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker {n} --enable-motion --floor --floor-speed 0.025 '
              '--hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"', '']
    C += ['```']
    (HERE / f'COMMANDS_{tag}.md').write_text('\n'.join(C) + '\n')
    try:
        zp = Path.home() / 'Desktop' / a.zip
        with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED) as zf:
            for f in sorted((HERE / 'pi_install').rglob('*')):
                if f.is_file():
                    zf.write(f, f.relative_to(HERE))
            for f in (f'REPORT_{tag}.md', f'AGENT_{tag}.md', f'COMMANDS_{tag}.md', 'results/final.json', f'results/prep_{tl}.json'):
                if (HERE / f).exists():
                    zf.write(HERE / f, f)
        res['desktop_zip'] = str(zp)
        res['desktop_zip_sha256'] = P50.sha(zp)
        (HERE / 'results' / f'prep_{tl}.json').write_text(json.dumps(res, indent=1, default=float))
    except Exception as ex:                                                # noqa: BLE001
        print(f'zip FAILED {ex!r}', flush=True)
    print(json.dumps({'bundles': names, 'minutes': res['minutes']}), flush=True)


if __name__ == '__main__':
    main()
