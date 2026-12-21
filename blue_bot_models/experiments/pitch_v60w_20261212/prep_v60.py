#!/usr/bin/env python3
"""V60 preparation for the physical test (SIMULATION + EXPORT ONLY; nothing touches the Pi). Run by orchestrate_v60.py after the final.
  1. Session bundles for the 3 final models with the agent recipe (v19_sess_v3late = walk residual + V17 hybrid stop for Stop_and_Stand +
     V3 turn LATE; ONLY the walk replaced) -> Mac mirror artifacts/walkers/v19_sess_v60_<n>_pitch_<lo>_<hi>_<K>k (open-loop parity by the
     exporter) + add-only Pi install folders pi_install/<name>/ (same writer as the V50 prep).
  2. Launch check in the V19 session simulator (walk 10 s -> Stop_and_Stand -> hold 3 s -> Walk_Forward 5 s -> stop -> hold 2 s; parquet;
     normal + weak-right robot; 32 starts) for the 3 finals + the parent: does Stop_and_Stand still stop and stand, does Walk_Forward
     restart (stopping capabilities preserved?).
  3. AGENT_V60.md + results/prep_v60.json + COMMANDS_V60.md (Mac copy, Pi install, suspended check, floor trial on the rug) + Desktop zip."""
import json
import sys
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
V50D = EXP / 'friction_v50_20261212'
sys.path.insert(0, str(V50D / 'agent'))
sys.path.insert(0, str(EXP / 'physical_campaign'))
sys.path.insert(0, str(V50D))
import prep_agent_v50 as P50  # noqa: E402  (sha, pi_package)

N = 32
sys.path.insert(0, str(HERE))
import v60 as V  # noqa: E402
ARMS = list(V.ARMS)
PARENTS = [V.FAM[f]['label'] for f in sorted({B['family'] for B in V.ARMS.values()})]


def export(arm, stem):
    import export_session_walker as X
    K = int(json.loads(Path(stem + '_anchor.json').read_text())['steps']) // 1000
    name = f'v19_sess_{arm}_{K}k'
    fam = V.FAM[V.ARMS[arm]['family']]
    X.BUNDLES[name] = (Path(stem + '.zip'), X.V3_ZIP, X.LATE, f"12-12 {arm} {K / 1000:.2f}M walk residual (V60: {fam['label']} trained to a forward "
                                                              f"pitch band {V.ARMS[arm]['band']}, tilt <= 13 deg) with the v19_sess_v3late recipe: V17 hybrid stop + V3 turn, LATE")
    dst = X.WALKERS / name
    vf = X.V13P / 'work' / f'{name}.verify.json'
    if dst.exists() and vf.exists():
        return name, dst, json.loads(vf.read_text())
    return name, dst, X.build(name)


def main():
    t0 = time.time()
    F = json.loads((HERE / 'results' / 'final.json').read_text())
    res = {'bundles': {}, 'started': time.strftime('%Y-%m-%d %H:%M:%S')}
    vers = {}
    for a in ARMS:
        stem = F['paths'][a]
        if stem == V.ARMS[a]['start']:                                  # never beat its parent
            res['bundles'][a] = {'note': f"no checkpoint beat the parent in selection; nothing exported (parent = {V.FAM[V.ARMS[a]['family']]['bundle']})"}
            continue
        try:
            name, dst, ver = export(a, stem)
            vers[a] = ver
            res['bundles'][a] = {'name': name, 'bundle_sha256': ver['bundle_sha256'], 'open_loop_max_action_diff': max(ver['open_loop_max_action_diff'].values()),
                                 'stem': stem, 'dst': str(dst)}
            print(f'exported {name}', flush=True)
        except BaseException as ex:                                        # noqa: BLE001
            res['bundles'][a] = {'error': repr(ex)[:400]}
            print(f'export {a} FAILED {ex!r}', flush=True)
        (HERE / 'results' / 'prep_v60.json').write_text(json.dumps(res, indent=1, default=float))
    import launch_check as LC
    models = [(f'{a} ({Path(F["paths"][a]).name})', F['paths'][a] + '.zip') for a in ARMS if res['bundles'][a].get('name')]
    models += [(pl, F['paths'][pl] + '.zip') for pl in PARENTS]
    S, rows = LC.run(models, N, 'parquet')
    (HERE / 'results' / 'launch_check_v60.json').write_text(json.dumps({'summary': S, 'rows': rows}, indent=1, default=float))
    res['launch'] = S
    P50.HERE = HERE                                                      # pi_install/ in this folder
    for a in ARMS:
        b = res['bundles'][a]
        if b.get('name'):
            Sa = {k: v for k, v in S.items() if k.startswith(a + ' ') or k == V.FAM[V.ARMS[a]['family']]['label']}
            b['pi_install'] = str(P50.pi_package(b['name'], Path(b['dst']), vers[a], a, Sa))
    res['minutes'] = round((time.time() - t0) / 60, 1)
    (HERE / 'results' / 'prep_v60.json').write_text(json.dumps(res, indent=1, default=float))
    L = ['# V60 preparation for the physical test (12-12, simulation + export only)', '', '| model | bundle | sha256 | export parity |', '|---|---|---|---|']
    for a, b in res['bundles'].items():
        L.append(f"| {a} | {b.get('name', '-')} | {b.get('bundle_sha256', '-')[:12]} | "
                 f"{('%.1e' % b['open_loop_max_action_diff']) if 'open_loop_max_action_diff' in b else b.get('error', b.get('note', '-'))} |")
    L += ['', '## Stopping capabilities: session launch check (parquet, 32 starts per robot)', '',
          '| walker | robot | first launch ok (5 s) | stopped + standing | restart ok of reached | whole sequence |', '|---|---|---|---|---|---|']
    for lab, R in S.items():
        for rb, s in R.items():
            L.append(f"| {lab} | {rb} | {s['launch5_ok']}/{s['n']} | {s['stop_standing']} | {s['restart_ok_given_reached']} | {s['sequence_ok']}/{s['n']} |")
    (HERE / 'AGENT_V60.md').write_text('\n'.join(L) + '\n')
    names = [res['bundles'][a]['name'] for a in ARMS if res['bundles'][a].get('name')]
    C = ['# V60 physical test commands (12-12)', '', 'Walkers: ' + ', '.join(names), '', '## Mac: copy to the Pi', '```']
    C += [f'scp -i ~/.ssh/id_ed25519_bluebot -r {HERE}/pi_install/{n} leo@192.168.1.21:~/' for n in names]
    C += ['```', '', '## Pi: install (add-only, sha256 checked)', '```'] + [f'cd ~/{n} && bash install_on_pi.sh' for n in names] + ['```', '',
          '## Pi: test each (suspended check, then the floor trial on the rug)', '```', 'cd ~/bluebot_walk_v13_ism330']
    for n in names:
        C += [f'python3 ppo_suspended_test.py --walker {n} --seconds 5 --command 0.025 --script 3:Stop_and_Stand',
              f'BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker {n} --enable-motion --floor --floor-speed 0.025 '
              '--hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30', '']
    C += ['```']
    (HERE / 'COMMANDS_V60.md').write_text('\n'.join(C) + '\n')
    try:
        zp = Path.home() / 'Desktop' / 'BlueBot_v60w_pitch_20261212.zip'
        with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED) as zf:
            for f in sorted((HERE / 'pi_install').rglob('*')):
                if f.is_file():
                    zf.write(f, f.relative_to(HERE))
            for f in ('REPORT_V60.md', 'AGENT_V60.md', 'COMMANDS_V60.md', 'results/final.json', 'results/prep_v60.json'):
                if (HERE / f).exists():
                    zf.write(HERE / f, f)
        res['desktop_zip'] = str(zp)
        res['desktop_zip_sha256'] = P50.sha(zp)
        (HERE / 'results' / 'prep_v60.json').write_text(json.dumps(res, indent=1, default=float))
    except Exception as ex:                                                # noqa: BLE001
        print(f'zip FAILED {ex!r}', flush=True)
    print(json.dumps({'bundles': names, 'minutes': res['minutes']}), flush=True)


if __name__ == '__main__':
    main()
