#!/usr/bin/env python3
"""SPEEDSTERS preparation for the physical test (SIMULATION + EXPORT ONLY; nothing touches the Pi). Run by orchestrate_speed.py after the
final evaluation, or by hand. EVERY evaluated checkpoint (V80 and V100 window checkpoints + finals; results/final.json 'models') gets a
V19 session bundle (walk residual + V17 hybrid stop + V3 turn LATE, only the walk replaced; exporter parity check; walk_v_cmd 0.025 as
V60.2), an add-only Pi install folder (pi_install/<name>), a Stop_and_Stand + walking-restart check on the simulated rug (session
simulator, N starts), COMMANDS_SPEED.md (commands checked against the Pi launcher's rules as for V66) and a Desktop zip + sha256.
    prep_speed.py [--test] [--only name,name]"""
import hashlib
import json
import os
import sys
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent / 'experiments'
TEST = '--test' in sys.argv
ROOT = Path(os.environ['SPEED_TEST_ROOT']) if TEST else Path(os.environ.get('SPEED_ROOT', str(HERE)))   # 12-14 round 2: SPEED_ROOT
V66D = EXP / 'pitch_v66_20261213'
os.environ.setdefault('V66_ROOT', str(V66D))
V50D = EXP / 'friction_v50_20261212'
for p in (str(V50D / 'agent'), str(EXP / 'physical_campaign'), str(V50D), str(V66D), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import prep_agent_v50 as P50  # noqa: E402
import prep_v66 as P66  # noqa: E402  (rug_check; read-only use)

N = int(os.environ.get('SPEED_PREP_N', '4' if TEST else '16'))
STAMP = time.strftime('%Y%m%d')
ZIPNAME = os.environ.get('SPEED_ZIP') or (f'BlueBot_speedsters_{STAMP}.zip' if not TEST else 'BlueBot_speedsters_PIPELINE_TEST.zip')
PIDIR = ZIPNAME[:-4].lower()                     # unpack folder on the Pi (night run: bluebot_speedsters_20261214, unchanged)
REPORT = os.environ.get('SPEED_REPORT', 'REPORT_SPEED.md')
DOC = {'v80': 'V80 precise fast walker: V60.2 g1_2162k trained to a robot-equivalent pitch of 10 deg (extreme cost outside 9-11), foot lift never '
               'below V60.2 (no upper limit), speed target +20 % every 3 h',
       'v100': 'V100 runner: V60.2 g1_2162k trained for forward speed and not falling only (no pitch / lift / gait constraints, no KL anchor)',
       'v81': 'V81 faster precise walker: V80 final g4_42905k trained for more speed (target 1.25 x its speed, +15 % per review) under the same '
              'pitch 9-11 deg and lift-floor rules, light KL anchor to V80 final',
       'v101': 'V101 reliable runner: V100 final g6_40972k trained for reliability at the same speed (speed floor, launch ramp, margin to the Pi '
               'stops, more low-grip practice) and a little straighter (heading cost)',
       'v82a': 'V82a precise walker: V81 w2 trained with no backward lean (IMU pitch target 12.5 sim, backward side x2; aims ~9.5 deg on the robot) '
               'and +10 % speed, Pi target-step stop in training',
       'v82b': 'V82b precise walker: V81 w2 trained with no backward lean (IMU pitch target 14.5 sim, backward side x2; aims ~11.5 deg on the robot) '
               'and +10 % speed, Pi target-step stop in training',
       'v102': 'V102 runner: V101 w1 trained to hold the physical perfect angle (IMU pitch 8.7 sim = ~11.5 deg on the robot) at the same speed',
       'v103': 'V103 runner: V100 final trained to avoid falls (IMU pitch 7.0 sim = ~11.5 deg on the robot, launch ramp, margin, backward guard)',
       'v83a': 'V83a precise walker: V82A final trained to hold the exact angle (IMU pitch 14.6 sim = ~11.5 deg on the robot), extreme cost '
               'on any shift away (gait-cycle average), speed floor kept',
       'v83b': 'V83b precise walker: V82B final trained to hold the exact angle (IMU pitch 14.6 sim = ~11.5 deg on the robot), extreme cost '
               'on any shift away (gait-cycle average), speed floor kept',
       'v104': 'V104 runner: V102 final trained to hold the exact angle (IMU pitch 8.0 sim = ~11.5 deg on the robot), extreme cost on any '
               'shift away, Pi target-step stop, speed floor kept',
       'v105': 'V105 runner: V103 final trained to hold the exact angle (IMU pitch 6.8 sim = ~11.5 deg on the robot), extreme cost on any '
               'shift away, Pi target-step stop, speed floor kept',
       'v106': 'V106 real-to-sim imitation: V101 w1 trained to copy the joint motion, commands and IMU pitch (11.7) of its own held 12-14 '
               'rug walk, with a simulated wire (2 N pull at the top) faded to 0',
       'v108': 'V108 sprint: the best + fastest model of 12-15 trained alone for 2 h for speed (goal 25 cm/s on the robot, ~33 sim rug); '
               'angle cost, Pi target-step stop and all protective stops kept',
       'v107': 'V107 real-to-sim imitation: V102 final trained to copy the joint motion, commands and IMU pitch (11.7) of the held '
               'V101 w1 12-14 rug walk, no wire'}
for _n, _p, _w in (('v109s', 'V107 w1 g0_70000k', 'LONGER STEPS'), ('v109r', 'V107 w1 g0_70000k', 'RUNNING (alternating flight phase)'),
                   ('v110s', 'V107 w2 g0_72696k', 'LONGER STEPS'), ('v110r', 'V107 w2 g0_72696k', 'RUNNING (alternating flight phase)')):
    DOC[_n] = (f'{_n.upper()} (12-16 gait25): {_p} taught {_w} for speed (goal 25 cm/s on the robot); back-lean guard, launch lunge cost, '
               'random backward pushes in training; angle cost, Pi target-step stop and all protective stops kept')


def bundle_name(display, stem):
    arm = display.split()[0].lower()
    tag = display.split()[1]
    return arm, f'v19_sess_{arm}_{tag}_{Path(stem).name}'


def export(display, stem):
    import export_session_walker as X
    arm, name = bundle_name(display, stem)
    K = int(json.loads(Path(stem + '_anchor.json').read_text())['steps']) // 1000
    X.BUNDLES[name] = (Path(stem + '.zip'), X.V3_ZIP, X.LATE, f"12-14 {arm} {display} {K / 1000:.2f}M walk residual ({DOC[arm]}) with the v19_sess_v3late "
                                                              "recipe: V17 hybrid stop + V3 turn, LATE")
    dst = X.WALKERS / name
    vf = X.V13P / 'work' / f'{name}.verify.json'
    if dst.exists() and vf.exists():
        return arm, name, dst, json.loads(vf.read_text())
    return arm, name, dst, X.build(name)


def commands(rows):
    arms = sorted({r['arm'] for r in rows}, key=lambda x: (len(x), x))
    C = [f"# SPEEDSTERS physical test commands: {' / '.join(a.upper() for a in arms)}", '',
         f'Every finished model has a bundle (standing rule). Suggested order: see {REPORT}.', '',
         'Checked against the Pi launcher (ppo_suspended_test.py, 12-10 rules): a run WITHOUT `--enable-motion` is the read-only rehearsal (nothing moves; '
         '>= 5 s for session walkers) and its gate must pass before any floor trial of that walker; powered session runs are 15-150 s; session walkers only '
         'stop when `--script` (or you: key s) asks. All Pi safety stops (floor tilt rule, heading / gyro watchdogs, fall arrest) are unchanged. '
         'The command speed stays 0.025 m/s (the bundles were trained with it; the extra speed comes from the policy).', '',
         ('**V100 / V101 are runners trained without gait constraints: keep a hand ready for the first runs, start on the rug.**'
          if any(a.startswith('v10') for a in arms) else ''), '',
         '## 1. Mac: copy to the Pi', '```',
         f'scp -i ~/.ssh/id_ed25519_bluebot ~/Desktop/{ZIPNAME} ~/Desktop/{ZIPNAME}.sha256 leo@192.168.1.21:~/', '```', '',
         '## 2. Pi: verify the checksum and unpack', '```', f'cd ~ && sha256sum -c {ZIPNAME}.sha256',
         f'python3 -m zipfile -e {ZIPNAME} ~/{PIDIR}', '```', '',
         '## 3. Pi: install (add-only, every file sha256-checked; refuses to overwrite)', '```']
    C += [f"cd ~/{PIDIR}/pi_install/{r['name']} && bash install_on_pi.sh" for r in rows]
    C += [f'ls ~/bluebot_walk_v13_ism330/artifacts/walkers | grep -E "{"|".join(a + "_" for a in arms)}"', '```', '', '## 4. Pi: test each walker', '']
    for r in rows:
        n = r['name']
        C += [f"### {n} ({r['display']})", '```', 'cd ~/bluebot_walk_v13_ism330',
              '# read-only rehearsal (nothing moves; opens the floor gate for this walker)',
              f'python3 ppo_suspended_test.py --walker {n} --seconds 5 --command 0.025 --script 3:Stop_and_Stand',
              '# continuous 30 s rug walk (no automatic stop)',
              f'BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker {n} --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug, continuous 30 s"',
              '# Stop_and_Stand: walk 10 s, stop, stand until the end (20 s)',
              f'BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker {n} --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"',
              '```', '']
    C += ['Afterwards copy the new `ppo_floor_*.json` logs to the Mac (speed, pitch and lift are measured from them; they also feed hw_analysis.py).']
    return C


def main():
    t0 = time.time()
    F = json.loads((ROOT / 'results' / 'final.json').read_text())
    only = sys.argv[sys.argv.index('--only') + 1].split(',') if '--only' in sys.argv else None
    rows, vers = [], {}
    res = {'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'bundles': []}
    for display, stem in F['models'].items():
        if display.startswith('V60.2') or '(ref)' in display:            # 12-14 round 2: the parents were bundled by the night run
            continue
        arm, name = bundle_name(display, stem)
        if only and name not in only:
            continue
        try:
            arm, name, dst, ver = export(display, stem)
            vers[name] = ver
            rows.append({'display': display, 'arm': arm, 'name': name, 'stem': stem, 'dst': str(dst), 'bundle_sha256': ver['bundle_sha256'],
                         'open_loop_max_action_diff': max(ver['open_loop_max_action_diff'].values()), 'score': F['scores'].get(display)})
            print(f'exported {name}', flush=True)
        except BaseException as ex:                                        # noqa: BLE001
            res['bundles'].append({'display': display, 'stem': stem, 'error': repr(ex)[:400]})
            print(f'export {display} FAILED {ex!r}', flush=True)
    res['bundles'] += rows
    (ROOT / 'results' / 'prep_speed.json').write_text(json.dumps(res, indent=1, default=float))
    models = [(r['display'], r['stem'] + '.zip') for r in rows] + [('V60.2 parent g1_2162k', str(EXP / 'pitch_v60_20261212/runs/v60_2_pitch_8_13/checkpoints/g1_2162k.zip'))]
    try:
        S, R = P66.rug_check(models, N)
        res['rug_check'] = S
        (ROOT / 'results' / 'launch_check_speed_rug.json').write_text(json.dumps({'summary': S, 'rows': R}, indent=1, default=float))
    except Exception as ex:                                                # noqa: BLE001
        res['rug_check'] = {'error': repr(ex)[:300]}
        print(f'rug check FAILED {ex!r}', flush=True)
    P50.HERE = ROOT
    for r in rows:
        try:
            r['pi_install'] = str(P50.pi_package(r['name'], Path(r['dst']), vers[r['name']], r['arm'], None))
            sh = ROOT / 'pi_install' / r['name'] / 'install_on_pi.sh'
            sh.write_text(sh.read_text().replace('(12-12)', '(12-14)'))
        except Exception as ex:                                            # noqa: BLE001
            r['pi_install_error'] = repr(ex)[:300]
            print(f"pi_package {r['name']} FAILED {ex!r}", flush=True)
    rows_ok = [r for r in rows if r.get('pi_install')]
    L = ['# SPEEDSTERS preparation for the physical test (simulation + export only)', '',
         'Every evaluated checkpoint is exported regardless of its simulation score (standing rule).', '',
         '| model | bundle | final score | sha256 | export parity |', '|---|---|---|---|---|']
    for r in rows:
        L.append(f"| {r['display']} | {r['name']} | {r['score'] if r['score'] is None else round(r['score'], 1)} | {r['bundle_sha256'][:12]} | {r['open_loop_max_action_diff']:.1e} |")
    S = res.get('rug_check') or {}
    L += ['', f'## Stop_and_Stand and walking restart on the simulated rug ({N} starts: walk 10 s, stop, hold 3 s, restart 5 s, stop, hold 2 s)', '',
          '| walker | first walk ok | stopped + standing | restart ok of reached | whole sequence |', '|---|---|---|---|---|']
    if 'error' in S:
        L.append(f"| failed: {S['error']} | | | | |")
    else:
        for lab, Rb in S.items():
            s = Rb['nominal']
            L.append(f"| {lab} | {s['launch5_ok']}/{s['n']} | {s['stop_standing']} | {s['restart_ok_given_reached']} | {s['sequence_ok']}/{s['n']} |")
    (ROOT / 'AGENT_SPEED.md').write_text('\n'.join(L) + '\n')
    (ROOT / 'COMMANDS_SPEED.md').write_text('\n'.join(commands(rows_ok)) + '\n')
    try:
        zp = Path.home() / 'Desktop' / ZIPNAME
        with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED) as zf:
            for r in rows_ok:
                for f in sorted((ROOT / 'pi_install' / r['name']).rglob('*')):
                    if f.is_file():
                        zf.write(f, f.relative_to(ROOT))
            for f in (REPORT, 'AGENT_SPEED.md', 'COMMANDS_SPEED.md', 'results/final.json', 'results/prep_speed.json', 'results/baseline_speed.json',
                      'results/launch_check_speed_rug.json'):
                if (ROOT / f).exists():
                    zf.write(ROOT / f, f)
        h = hashlib.sha256(zp.read_bytes()).hexdigest()
        (Path.home() / 'Desktop' / (ZIPNAME + '.sha256')).write_text(f'{h}  {ZIPNAME}\n')
        res['desktop_zip'], res['desktop_zip_sha256'] = str(zp), h
    except Exception as ex:                                                # noqa: BLE001
        print(f'zip FAILED {ex!r}', flush=True)
    res['minutes'] = round((time.time() - t0) / 60, 1)
    (ROOT / 'results' / 'prep_speed.json').write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({'bundles': [r['name'] for r in rows_ok], 'minutes': res['minutes']}), flush=True)


if __name__ == '__main__':
    main()
