#!/usr/bin/env python3
"""V50 10:00 preparation (SIMULATION + EXPORT ONLY; nothing touches the Pi). Run by orchestrate_v50.py after the final evaluation.
User 12-12: "at 10 tomorrow prepare the two winners to be used by the agent with the walk_forward and stop_and_stand commands (if the stop
and stand controller ruins the number of successful launches then see if you can fix that)" + rug test of all 4 models.
  1. Session bundles (physical_campaign/export_session_walker.py, the agent walker's recipe v19_sess_v3late = V13 clearance walk + deployed
     V17 hybrid stop + V3 turn LATE, with ONLY the walk residual replaced) for ALL FOUR final v50 models -> Mac mirror artifacts/walkers/
     v19_sess_v50_<L>_friction_steangth_<K>k (open-loop parity + test vectors by the exporter), add-only Pi install folders in
     pi_install/<name>/ (install_on_pi.sh + README + SHA256.json).
  2. Launch check in the V19 session simulator (agent/launch_check.py; walk 10 s -> Stop_and_Stand -> hold 3 s -> Walk_Forward 5 s ->
     Stop_and_Stand -> hold 2 s; parquet; normal + weak-right robot; 32 starts each) for the 2 winners, the parent (= the agent bundle
     v19_sess_v3late's walk) and w6000k (the agent's walker today): first launch (no stop in the first 5 s) vs restart after the stop.
     'Stop ruins launches' flag: restart success (of the restarts reached) more than 10 points below first-launch success.
  3. AGENT_V50.md (+ results/agent_v50.json)."""
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE / 'agent'))
sys.path.insert(0, str(EXP / 'physical_campaign'))
W6000 = EXP / 'night_v19/runs/w19_20261206/C_L125/checkpoints/checkpoint_6000k.zip'
PARENT_ZIP = EXP / 'walk_v13/runs/v13_20261203/CL_clearance/checkpoints/checkpoint_3500k.zip'
N = 32


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def export(arm, stem):
    import export_session_walker as X
    K = int(json.loads(Path(stem + '_anchor.json').read_text())['steps']) // 1000
    name = f'v19_sess_{arm}_{K}k'
    X.BUNDLES[name] = (Path(stem + '.zip'), X.V3_ZIP, X.LATE, f'12-12 {arm} {K / 1000:.2f}M walk residual (v50: v13_CL_clearance_3500k trained on '
                                                              f'friction level {arm.split("_")[1]}, gait lock to the parent, tilt <= 13 deg) '
                                                              'with the v19_sess_v3late recipe: V17 hybrid stop + V3 turn, LATE')
    dst = X.WALKERS / name
    vf = X.V13P / 'work' / f'{name}.verify.json'
    if dst.exists() and vf.exists():
        return name, dst, json.loads(vf.read_text())
    return name, dst, X.build(name)


def pi_package(name, dst, ver, arm, S=None):
    out = HERE / 'pi_install' / name
    if out.exists():
        shutil.rmtree(out)
    (out / name).mkdir(parents=True)
    for f in sorted(dst.iterdir()):
        shutil.copy2(f, out / name / f.name)
    files = {f.name: sha(f) for f in sorted((out / name).iterdir())}
    (out / 'SHA256.json').write_text(json.dumps(files, indent=1) + '\n')
    (out / 'install_on_pi.sh').write_text(f'''#!/bin/bash
# ADD-ONLY install of the walker bundle {name} (12-12). Run ON THE PI from this folder: bash install_on_pi.sh
# Copies the bundle into ~/bluebot_walk_v13_ism330/artifacts/walkers/{name}/ (refuses if it exists), checks every file's sha256.
# Changes nothing else: no other bundle, no code, no agent setting, no homing, power or motion.
set -euo pipefail
D=~/bluebot_walk_v13_ism330/artifacts/walkers/{name}
if [ -e "$D" ]; then echo "$D exists - nothing changed"; exit 1; fi
cp -r "{name}" "$D"
python3 - "$D" <<'EOF'
import hashlib, json, sys
from pathlib import Path
d = Path(sys.argv[1]); want = json.loads(Path('SHA256.json').read_text())
bad = [f for f, h in want.items() if hashlib.sha256((d / f).read_bytes()).hexdigest() != h]
print('sha256 check:', 'OK' if not bad else f'MISMATCH {{bad}}')
sys.exit(1 if bad else 0)
EOF
echo "installed {name}. Floor test: ppo_suspended_test.py --walker {name} ... ; agent: set \\"walker_bundle\\": \\"{name}\\" in agent.local.json, then restart the agent server"
''')
    tab = ''
    if S:
        tab = ('\n| walker | robot | first launch ok (5 s) | walk 10 s ok | stopped + standing | restart ok | whole sequence ok |\n|---|---|---|---|---|---|---|\n' +
               '\n'.join(f"| {lab} | {rb} | {s['launch5_ok']}/{s['n']} | {s['walk_ok']} | {s['stop_standing']} | {s['restart_ok']} | **{s['sequence_ok']}/{s['n']}** |"
                         for lab, R in S.items() for rb, s in R.items()))
    (out / 'README.md').write_text(f'''# {name}: {arm} (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by {arm}. Bundle sha256 {ver['bundle_sha256']}. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference {max(ver['open_loop_max_action_diff'].values()):.1e}).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker {name} ...`).
3. Agent: `"walker_bundle": "{name}"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.
{tab}
''')
    return out


def main():
    t0 = time.time()
    F = json.loads((HERE / 'results' / 'final.json').read_text())
    S0 = json.loads((HERE / 'orchestrator_state.json').read_text())
    winners = F.get('winners') or S0.get('winners')
    finals = {a: p for a, p in F['paths'].items() if a != 'parent'}
    res = {'winners': winners, 'bundles': {}, 'started': time.strftime('%Y-%m-%d %H:%M:%S')}
    vers = {}
    for a, stem in finals.items():                                         # 1. exports (all four)
        if stem == 'parent':
            res['bundles'][a] = {'note': 'no trained checkpoint beat the parent; nothing exported (use v19_sess_v3late)'}
            continue
        try:
            name, dst, ver = export(a, stem)
            vers[a] = ver
            res['bundles'][a] = {'name': name, 'bundle_sha256': ver['bundle_sha256'], 'open_loop_max_action_diff': max(ver['open_loop_max_action_diff'].values()),
                                 'stem': stem, 'dst': str(dst)}
            print(f'exported {name} {ver["bundle_sha256"][:12]}', flush=True)
        except BaseException as ex:                                        # noqa: BLE001  (SystemExit from the exporter's refusals)
            res['bundles'][a] = {'error': repr(ex)[:400]}
            print(f'export {a} FAILED {ex!r}', flush=True)
        (HERE / 'results' / 'agent_v50.json').write_text(json.dumps(res, indent=1, default=float))
    import launch_check as LC                                                # 2. launch check (winners + references)
    models = [(f'{a} ({Path(finals[a]).name})', finals[a] + '.zip') for a in winners if finals.get(a) not in (None, 'parent')]
    models += [('parent v13_CL_clearance_3500k (= v19_sess_v3late walk)', str(PARENT_ZIP)), ('v19_sess_w6000k walk (agent today)', str(W6000))]
    S, rows = LC.run(models, N, 'parquet')
    (HERE / 'results' / 'launch_check_final.json').write_text(json.dumps({'summary': S, 'rows': rows}, indent=1, default=float))
    flags = {}
    for lab, R in S.items():
        for rb, s in R.items():
            reached = int(s['restart_reached'])
            r_ok = int(s['restart_ok'])
            l5 = s['launch5_ok'] / s['n']
            rr = r_ok / reached if reached else None
            flags[f'{lab} | {rb}'] = {'first_launch': l5, 'restart_given_reached': rr, 'ruined': rr is not None and rr < l5 - 0.10}
    res['launch'] = S
    res['launch_flags'] = flags
    for a in finals:                                                       # 3. Pi install folders
        b = res['bundles'].get(a, {})
        if b.get('name'):
            Sa = {k: v for k, v in S.items() if k.startswith(a + ' ') or not k.startswith('v50_')}
            b['pi_install'] = str(pi_package(b['name'], Path(b['dst']), vers[a], a, Sa if a in winners else None))
    res['minutes'] = round((time.time() - t0) / 60, 1)
    (HERE / 'results' / 'agent_v50.json').write_text(json.dumps(res, indent=1, default=float))
    L = ['# V50 agent preparation (12-12, simulation + export only)', '', f"Winners (natural selection at 5 h): {', '.join(winners)}", '',
         '## Bundles (all four final models; add-only Pi install folders in pi_install/)', '', '| model | bundle | sha256 | export parity |', '|---|---|---|---|']
    for a, b in res['bundles'].items():
        L.append(f"| {a}{' (WINNER)' if a in winners else ''} | {b.get('name', '-')} | {b.get('bundle_sha256', '-')[:12]} | "
                 f"{('%.1e' % b['open_loop_max_action_diff']) if 'open_loop_max_action_diff' in b else b.get('error', b.get('note', '-'))} |")
    L += ['', '## Launch check: does Stop_and_Stand hurt the next launch? (session simulator, parquet, 32 starts per robot)', '',
          '| walker | robot | first launch ok (5 s) | restart reached | restart ok | restart ok of reached | whole sequence | stop ruins launch? |', '|---|---|---|---|---|---|---|---|']
    for lab, R in S.items():
        for rb, s in R.items():
            fl = flags[f'{lab} | {rb}']
            L.append(f"| {lab} | {rb} | {s['launch5_ok']}/{s['n']} | {s['restart_reached']} | {s['restart_ok']} | {s['restart_ok_given_reached']} | {s['sequence_ok']}/{s['n']} | "
                     f"{'YES' if fl['ruined'] else 'no'} |")
    ruined = [k for k, v in flags.items() if v['ruined'] and k.split(' (')[0] in (winners or [])]
    L += ['', ('**Stop_and_Stand lowers the restart success of: ' + '; '.join(ruined) + '** -> fix needed (see notes).') if ruined else
          'No winner loses launch success after Stop_and_Stand (restart success within 10 points of the first launch).']
    (HERE / 'AGENT_V50.md').write_text('\n'.join(L) + '\n')
    try:                                                                   # 4. Desktop zip for the rug test (install folders + reports)
        import zipfile
        zp = Path.home() / 'Desktop' / 'BlueBot_v50_rug_test_20261212.zip'
        with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED) as zf:
            for f in sorted((HERE / 'pi_install').rglob('*')):
                if f.is_file():
                    zf.write(f, f.relative_to(HERE))
            for f in ('REPORT_V50.md', 'AGENT_V50.md', 'results/final.json', 'results/agent_v50.json'):
                if (HERE / f).exists():
                    zf.write(HERE / f, f)
        res['desktop_zip'] = str(zp)
        res['desktop_zip_sha256'] = sha(zp)
        (HERE / 'results' / 'agent_v50.json').write_text(json.dumps(res, indent=1, default=float))
    except Exception as ex:                                                # noqa: BLE001
        print(f'zip FAILED {ex!r}', flush=True)
    print(json.dumps({'winners': winners, 'flags': flags, 'minutes': res['minutes']}, default=float), flush=True)


if __name__ == '__main__':
    main()
