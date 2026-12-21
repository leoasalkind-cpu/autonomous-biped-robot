#!/usr/bin/env python3
"""V67 packaging (SIMULATION + EXPORT ONLY; nothing is sent to the Pi). Standing rule (user 12-12): every trained model gets a Pi bundle and
commands, whether or not it beat its parent in simulation (selected checkpoint, or the NEWEST checkpoint when the parent stayed best; never the
parent itself). Bundles (all V60.2 walking, LATE_SLOW4 30 s turn, 0.025 m/s; bundle_v67.py, parity-checked, add-only install folders):
  V67.1 arm  -> its stop + the L1490 turn (k_post of the arm)        V67.2 arm -> the V17 stop + its turn
  V67.3 S    -> its stop + the V67.2 best turn                          V67.3 T   -> the V67.1 best stop + its turn
  V67.3 pair -> V67.3 S + V67.3 T together (the combined result)
Writes results/bundles_v67.json, COMMANDS_V67.md (ranked by the final comparison; rehearsal, MANUAL floor runs with your own s / w / l / r
keys, and timed scripts), ~/Desktop/BlueBot_v67_transitions_20261213.zip (+ .sha256).
    prep_v67.py [--sheet-only]"""
import hashlib
import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
PY = str(EXP.parent / '.venv/bin/python')
RES = HERE / 'results'
REG = RES / 'bundles_v67.json'
ZIP = Path.home() / 'Desktop' / 'BlueBot_v67_transitions_20261213.zip'
PI, KEY = 'leo@192.168.1.21', '~/.ssh/id_ed25519_bluebot'
FS = '--enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839'
PROFILE = 'LATE_SLOW4'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def steps(stem):
    return stem.split('_')[-1].rstrip('k')


def plan():
    """(name, walker, turn, stop or '', k_post, record) for every trained model"""
    out = []
    E = {k: json.loads((RES / f'v67_{k}.json').read_text()) for k in (1, 2, 3) if (RES / f'v67_{k}.json').exists()}
    for k, d in E.items():
        sp = d['spec']
        for t, b in d['best'].items():
            tr = sp['tracks'][t]
            cfg = tr['config']
            z, stem = b['export_zip'], b['export']
            how = (f"selected: score {b['score']:.3f} vs parent {b['parent_score']:.3f}" if b['name'] != 'parent' else
                   f"newest checkpoint (no checkpoint beat the parent in selection: parent {b['parent_score']:.3f}); exported per the test-every-model rule")
            rec = {'experiment': k, 'track': t, 'idea': tr.get('idea', ''), 'checkpoint': str(Path(z).relative_to(EXP.parent)), 'ckpt_sha256': sha(z), 'how': how,
                   'k_post': float(cfg.get('k_post', 0.15)), 'selection': b['all_parts'].get(stem), 'selection_parent': b['parent_parts'], 'kind': cfg['kind']}
            arm = t[-1].lower() if k in (1, 2) else ''
            if cfg['kind'] == 'stop':
                turn = tr.get('eval_turn', sp['base_turn'])
                name = f'v19_sess_v67_{k}{arm}_S{steps(stem)}' if k in (1, 2) else f'v19_sess_v67_3S_{steps(stem)}'
                out.append((name, sp['walker'], turn, z, rec['k_post'], dict(rec, stop=rec['checkpoint'], turn=str(Path(turn).relative_to(EXP.parent)))))
            else:
                stop = tr.get('eval_stop', sp['base_stop'])
                name = f'v19_sess_v67_{k}{arm}_T{steps(stem)}' if k in (1, 2) else f'v19_sess_v67_3T_{steps(stem)}'
                out.append((name, sp['walker'], z, stop if k == 3 else '', rec['k_post'], dict(rec, turn=rec['checkpoint'], stop=str(Path(stop).relative_to(EXP.parent)))))
        if k == 3 and set(d['best']) >= {'S3', 'T3'}:
            bs, bt = d['best']['S3'], d['best']['T3']
            name = f"v19_sess_v67_3_pair_S{steps(bs['export'])}_T{steps(bt['export'])}"
            out.append((name, sp['walker'], bt['export_zip'], bs['export_zip'], float(bs['k_post']),
                        {'experiment': 3, 'track': 'pair', 'idea': 'V67.3 stop + V67.3 turn together (the combined result)', 'k_post': float(bs['k_post']), 'kind': 'pair',
                         'stop': str(Path(bs['export_zip']).relative_to(EXP.parent)), 'turn': str(Path(bt['export_zip']).relative_to(EXP.parent)),
                         'how': f"S3 {bs['export']} + T3 {bt['export']}"}))
    return out


def final_sim(reg):
    """attach the final shared-seed numbers to the bundles that were in the final comparison (same networks + k_post)"""
    p = RES / 'final_v67.json'
    if not p.exists():
        return
    F = json.loads(p.read_text())
    for nm, c in F['configs'].items():
        for n, e in reg.items():
            if e.get('stop_zip_abs', '') == c['stop'] and e.get('turn_zip_abs', '') == c['turn'] and abs(e['k_post'] - c['k_post']) < 1e-9:
                S = F['summary'].get(nm, {})
                e['final'] = {'config': nm, **{te: {'completed': (S.get(te) or {}).get('completed'), 'rug': ((S.get(te) or {}).get('by_surface') or {}).get('rug')}
                                               for te in ('SS', 'SW', 'SL', 'SR', 'FULL')}}


def export(reg):
    for name, w, turn, stop, kp, rec in plan():
        if name in reg and (HERE / 'pi_install' / name).exists():
            continue
        desc = f"V67.{rec['experiment']} {rec['track']} ({rec['idea']}); {rec['how']}. V60.2 walk; {PROFILE} profile, 0.025 m/s"
        cmd = [PY, str(HERE / 'bundle_v67.py'), name, w, turn, PROFILE, '0.025', desc, stop or '-', str(kp)]
        r = subprocess.run(cmd, cwd=str(HERE), capture_output=True, text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
        if r.returncode != 0:
            print(f'{name}: export FAILED\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}', flush=True)
            reg[name] = dict(rec, error=(r.stderr or r.stdout)[-400:])
            continue
        o = json.loads(r.stdout[r.stdout.rindex('{\n'):])
        S17 = json.loads((HERE / 'cycles' / 'v67_1.json').read_text())['base_stop']
        reg[name] = dict(rec, bundle_sha256=o['bundle_sha256'], parity=o['parity'], stop_zip_abs=(stop or S17), turn_zip_abs=turn)
        print(f'{name}: exported ({rec["how"]}), parity {o["parity"]:.1e}', flush=True)


def rank(reg):
    """ranking: k_post 0.15 bundles first (deployment-identical runtime), then by the final comparison FULL + (SL + SR) / 2 if the bundle was in
    it, else by experiment (3, 2, 1) and selection score"""
    def key(n):
        e = reg[n]
        f = e.get('final') or {}
        fs = ((f.get('FULL') or {}).get('completed') or 0) + (((f.get('SL') or {}).get('completed') or 0) + ((f.get('SR') or {}).get('completed') or 0)) / 2 if f else -1
        return (abs(e['k_post'] - 0.15) > 1e-9, -fs, -e['experiment'], n)
    return sorted([n for n in reg if 'error' not in reg[n] and (HERE / 'pi_install' / n).exists()], key=key)


def sheet(reg):
    names = rank(reg)
    L = ['# V67 physical test commands (12-13): stop / stand / turn-start / combined transitions', '',
         'Written for: whoever runs the BlueBot rug tests. Simulation and export only were done on the Mac; nothing was sent to the Pi.', '',
         'Every bundle = V60.2 walking + a stop network + a turn network, LATE_SLOW4 turn profile (30 s, ~1.6 m arc forward per 90 deg) at 0.025 m/s. '
         'All Pi safety stops are unchanged (floor tilt rule, heading watchdog, gyro / joint / stale-servo watchdogs, session limits).', '',
         '**k_post** = how much of the stop network stays active during the standing hold (bundle controller.json handoff.k_post). Deployed bundles use 0.15. '
         'Bundles marked k_post 0.6 keep 60 % of the stop network in the hold so it can correct the standing lean: same Pi code, but a different '
         'runtime behaviour - test them after the 0.15 ones, with a spotter.', '',
         'Ranked: deployment-identical (k_post 0.15) first, by the final shared-seed comparison (REPORT_V67.md), then the rest.', '',
         '| rank | bundle | experiment | stop | turn | k_post | how | final sim (FULL / SL / SR, rug) | sha256 |', '|---|---|---|---|---|---|---|---|---|']
    for i, n in enumerate(names):
        e = reg[n]
        f = e.get('final') or {}
        fs = ' / '.join(f"{(f.get(te) or {}).get('rug') if (f.get(te) or {}).get('rug') is not None else '-'}" for te in ('FULL', 'SL', 'SR')) if f else 'selection only'
        L.append(f"| {i + 1} | {n} | V67.{e['experiment']} {e['track']} | {Path(e.get('stop', '')).parent.parent.name}/{Path(e.get('stop', '')).stem} | "
                 f"{Path(e.get('turn', '')).parent.parent.name}/{Path(e.get('turn', '')).stem} | {e['k_post']:g} | {e.get('how', '')} | {fs} | {str(e.get('bundle_sha256', ''))[:12]} |")
    L += ['', '## Mac: copy to the Pi', '```', f'cd ~/Desktop && scp -i {KEY} {ZIP.name} {ZIP.name}.sha256 {PI}:~/', '```', '',
          '## Pi: checksum, unpack, install (add-only, sha256 checked, refuses to overwrite)', '```',
          f'cd ~ && sha256sum -c {ZIP.name}.sha256 && python3 -m zipfile -e {ZIP.name} ~/v67_bundles']
    L += [f'cd ~/v67_bundles/pi_install/{n} && bash install_on_pi.sh' for n in names]
    L += ['ls ~/bluebot_walk_v13_ism330/artifacts/walkers | grep v67_', '```', '',
          '## Pi: per bundle (in rank order): read-only rehearsal, then MANUAL floor runs (you press s / w / l / r), then timed scripts', '',
          'Manual runs: the launcher arms the keys for session bundles: s = Stop_and_Stand (after 3 s of walking), w = Walk_Forward, l = Turn_Left(90), '
          'r = Turn_Right(90) (w / l / r only from the standing hold), no Enter needed. 150 s session limit.', '']
    for n in names:
        L += [f'### {n}', '```', 'cd ~/bluebot_walk_v13_ism330', '# read-only rehearsal (nothing moves)',
              f'python3 ppo_suspended_test.py --walker {n} --seconds 5 --command 0.025 --script 3:Stop_and_Stand',
              '# manual: walk, press s, wait for standing, press l (or r / w) yourself',
              f'BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker {n} {FS} --floor-seconds 120 --trial-note "rug, manual s/w/l/r"',
              '# timed: stop and stand; stop, restart, stop; stop then left; stop then right; full sequence',
              f'BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker {n} {FS} --floor-seconds 25 --script 10:Stop_and_Stand --trial-note "rug, stop and stand"',
              f'BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker {n} {FS} --floor-seconds 40 --script 10:Stop_and_Stand,18:Walk_Forward,30:Stop_and_Stand --trial-note "rug, stop restart stop"',
              f'BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker {n} {FS} --floor-seconds 52 --script 4:Stop_and_Stand,8:Turn_Left --trial-note "rug, stop then left"',
              f'BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker {n} {FS} --floor-seconds 52 --script 4:Stop_and_Stand,8:Turn_Right --trial-note "rug, stop then right"',
              f'BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker {n} {FS} --floor-seconds 105 --script 6:Stop_and_Stand,9:Turn_Left,50:Turn_Right,91:Walk_Forward,98:Stop_and_Stand --trial-note "rug, full sequence"',
              '```', '']
    L += ['Afterwards copy the ppo_floor_*.json logs to the Mac: the pitch at S, during the hold and in the first seconds after l / r refit the '
          'simulator-to-robot pitch map (pmap_v67.py) that every V67 pitch target depends on.']
    (HERE / 'COMMANDS_V67.md').write_text('\n'.join(L) + '\n')
    with zipfile.ZipFile(ZIP, 'w', zipfile.ZIP_DEFLATED) as zf:
        for n in names:
            for f in sorted((HERE / 'pi_install' / n).rglob('*')):
                if f.is_file():
                    zf.write(f, str(f.relative_to(HERE)))
        for f in ['COMMANDS_V67.md', 'REPORT_V67.md', 'V67_1.md', 'V67_2.md', 'V67_3.md', 'pmap_v67.py', 'results/bundles_v67.json', 'results/final_v67.json',
                  'results/v67_1.json', 'results/v67_2.json', 'results/v67_3.json', 'results/calib_probe_v67.json'] + [str(p.relative_to(HERE)) for p in sorted((HERE / 'plots').glob('*.png'))]:
            if (HERE / f).exists():
                zf.write(HERE / f, f)
    (ZIP.parent / (ZIP.name + '.sha256')).write_text(f'{sha(ZIP)}  {ZIP.name}\n')
    return names


def main():
    reg = json.loads(REG.read_text()) if REG.exists() else {}
    if '--sheet-only' not in sys.argv:
        export(reg)
    final_sim(reg)
    REG.write_text(json.dumps(reg, indent=1, default=float) + '\n')
    names = sheet(reg)
    print(json.dumps({'bundles': names, 'zip': str(ZIP), 'zip_sha256': sha(ZIP), 'at': time.strftime('%H:%M:%S')}, indent=1), flush=True)


if __name__ == '__main__':
    main()
