#!/usr/bin/env python3
"""V65 per-cycle packaging (SIMULATION + EXPORT ONLY; nothing is sent to the Pi). Standing rule (user 12-12): every finished model gets a
Pi bundle and test commands, whether or not it beat its parent in simulation.
For cycle K (results/cycleK.json): per track the exported model is the selected checkpoint, or the NEWEST checkpoint when the parent stayed
best (never the parent itself). Bundle = V60.2 walk + turn network + stop network, LATE_SLOW profile at 0.025 m/s (the cycle's setting):
  L / R track -> its turn checkpoint + the deployed V17 stop;  S track -> the cycle's base turn + its stop checkpoint (bundle_v65 STOP_ZIP).
Then rewrites results/bundles_v65.json (registry + simulation numbers), COMMANDS_V65.md and the Desktop zip (+ .sha256).
    prep_v65.py K [K ...]      (prep_v65.py --sheet-only rewrites the sheet + zip from the registry)"""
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
V60_2 = str(EXP / 'pitch_v60_20261212/runs/v60_2_pitch_8_13/checkpoints/g1_2162k.zip')
REG = HERE / 'results' / 'bundles_v65.json'
ZIP = Path.home() / 'Desktop' / 'BlueBot_v65_turn_stop_20261213.zip'
PI = 'leo@192.168.1.21'
KEY = '~/.ssh/id_ed25519_bluebot'
QUICK = 'v19_sess_v65q_v602_v3_slowturn'
WALKER_NAMES = {'g0_5200k': 'V63.1 g0_5200k', 'g1_2162k': 'V60.2'}
FS = '--enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839'
PROFILE_T = {'LATE': 14.0, 'LATE_SLOW': 18.0, 'MJ18': 18.0, 'LATE_SLOW2': 24.0, 'LATE_SLOW3': 24.0, 'MJ24': 24.0, 'LATE_SLOW4': 30.0, 'LATE_SLOW5': 30.0,
             'LATE_SLOW6': 36.0}


def tests_for(profile):
    """script timings from the turn profile: simulation = about profile T + 8 s from Turn_* to standing (K3 finish, brake, settle); commands
    run at T or as soon as accepted after T, so late standing only delays the next command"""
    T = PROFILE_T.get(profile, 18.0)
    i = lambda v: int(round(v))  # noqa: E731
    return {
        'L': ('left turn', f'--floor-seconds {i(T + 22)} --script 4:Stop_and_Stand,8:Turn_Left'),
        'R': ('right turn', f'--floor-seconds {i(T + 22)} --script 4:Stop_and_Stand,8:Turn_Right'),
        'S': ('stop, restart, stop', '--floor-seconds 40 --script 10:Stop_and_Stand,18:Walk_Forward,30:Stop_and_Stand'),
        'FULL': ('full sequence: walk, stop, left 90, right 90, walk, stop',
                 f'--floor-seconds {i(2 * T + 45)} --script 6:Stop_and_Stand,9:Turn_Left,{i(T + 20)}:Turn_Right,{i(2 * T + 31)}:Walk_Forward,'
                 f'{i(2 * T + 38)}:Stop_and_Stand'),
    }
ORDER = {'L': ('L', 'FULL', 'R'), 'R': ('R', 'FULL', 'L'), 'S': ('S', 'FULL'), 'Q': ('L', 'R', 'FULL', 'S'), 'X': ('FULL', 'L', 'R', 'S'),
         'J': ('FULL', 'L', 'R')}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_reg():
    if REG.exists():
        return json.loads(REG.read_text())
    return {QUICK: {'track': 'Q', 'cycle': 0, 'what': 'quick win, no training: deployed V3 turn network + V17 stop with the slower LATE_SLOW turn profile '
                    '(65 deg in 10 s, last 25 deg over 8 s) and 0.025 m/s during the turn', 'turn': 'V3 ckpt_15418k', 'stop': 'V17 S_hybrid_res 3500k',
                    'sim': {}}}


def ok(s, sf):
    v = ((s or {}).get(sf) or {}).get('ok')
    return None if v is None else round(float(v), 2)


def sim_of(S, key, test):
    s = (S.get(key) or {}).get(test) or {}
    return {sf: ok(s, sf) for sf in s if sf not in ('errors',)} | {'pi_rule': round(float(((s.get('all') or {}).get('pi_rule') or 0.0)), 2),
                                                                   'fails': (s.get('all') or {}).get('fails')}


def cycle(k, reg, prof_override=None):
    d = json.loads((HERE / 'results' / f'cycle{k}.json').read_text())
    spec, S, best = d['spec'], d['summary'], d['best']
    prof, vt = prof_override or spec.get('profile', 'LATE_SLOW'), spec.get('v_turn', 0.025)
    if k == 1 or 'Q_sim' not in reg.get(QUICK, {}):                         # the cycle-1 parents ARE the quick-win configuration
        if spec.get('profile') == 'LATE_SLOW' and float(vt) == 0.025 and 'parent' in best.get('L', {}).get('scores', {}):
            reg[QUICK]['sim'] = {'L': sim_of(S, 'L|parent', 'L'), 'R': sim_of(S, 'R|parent', 'R'), 'S': sim_of(S, 'S|parent', 'S'),
                                 'FULL': sim_of(d['full'], 'parent turn + parent stop', 'FULL'), 'source': f'cycle {k} parents (same seeds)'}
            reg[QUICK]['Q_sim'] = k
    for t, tr in spec['tracks'].items():
        b = best[t]
        run = HERE / 'runs' / tr['run']
        st = json.loads((run / 'state.json').read_text())
        if not st['checkpoints']:
            continue
        if b['name'] == 'parent':
            stem, how = st['checkpoints'][-1]['stem'], 'newest checkpoint (no checkpoint beat the parent in simulation; exported per the test-every-model rule)'
        else:
            stem, how = b['name'], f"selected: score {b['score']:.3f} vs parent {b['parent_score']:.3f}"
        z = run / 'checkpoints' / f'{stem}.zip'
        steps = stem.split('_')[-1].rstrip('k')
        name = f'v19_sess_v65c{k}_{t}{steps}' + ('' if not prof_override else '_' + {'LATE_SLOW4': 'slow30', 'LATE_SLOW6': 'slow36'}.get(prof_override, prof_override.lower()))
        tests = list(tr.get('eval_tests') or {'L': ['L'], 'R': ['R'], 'S': ['S']}.get(t, ['L', 'R']))
        sim = {}
        for te in tests:
            sim[te] = sim_of(S, f'{t}|{stem}', te)
            sim['parent_' + te] = sim_of(S, f'{t}|parent', te)
        xo = d.get('other_direction') or {}
        if f'X{t}|{stem}' in xo:
            v = xo[f'X{t}|{stem}']
            sim[v['test']] = {sf: (None if v.get(sf) is None else round(float(v[sf]), 2)) for sf in ('rug', 'parquet', 'fric8')}
        for nm, v in d['full'].items():
            if (t != 'S' and nm == f'best {t} turn + best stop' and b['name'] != 'parent') or (t == 'S' and nm == 'parent turn + best stop' and b['name'] != 'parent' and not tr.get('eval_walker')):
                sim['FULL'] = sim_of(d['full'], nm, 'FULL')
        if not (t == 'S' and tr.get('eval_walker')):      # the FULL runs walk with V60.2
            sim['FULL_parent'] = sim_of(d['full'], 'parent turn + parent stop', 'FULL')
        walker, wname, turn_lab = V60_2, 'V60.2', ''
        if t == 'S':
            turn, stop = spec['base_turn'], str(z)
            if tr.get('eval_walker'):                    # stop adapted to another walker: bundle it with that walker + the cycle's best turn
                walker, wname = tr['eval_walker'], WALKER_NAMES.get(Path(tr['eval_walker']).stem, Path(tr['eval_walker']).stem)
                cand = [((d['full'][f'best {u} turn + best stop'].get('FULL', {}).get('rug') or {}).get('ok', 0), u) for u in spec['tracks']
                        if u != 'S' and best[u]['name'] != 'parent' and f'best {u} turn + best stop' in d['full']]
                if cand:
                    u = max(cand)[1]
                    turn = str(HERE / 'runs' / spec['tracks'][u]['run'] / 'checkpoints' / f"{best[u]['name']}.zip")
                    turn_lab = f"{spec['tracks'][u]['run']}/{best[u]['name']}"
        else:
            turn, stop = str(z), ''
        desc = f"V65 cycle {k} {t} track ({tr.get('idea', '')}); {how}. {wname} walk; {prof} profile, {vt} m/s"
        e = reg.get(name) or {}
        if not (HERE / 'pi_install' / name).exists():
            cmd = [PY, str(HERE / 'bundle_v65.py'), name, walker, turn, prof, str(vt), desc] + ([stop] if stop else [])
            r = subprocess.run(cmd, cwd=str(HERE), capture_output=True, text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
            if r.returncode != 0:
                print(f'{name}: export FAILED\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}', flush=True)
                reg[name] = {'track': t, 'cycle': k, 'error': (r.stderr or r.stdout)[-400:]}
                continue
            out = json.loads(r.stdout[r.stdout.rindex('{\n'):])
            e.update(bundle_sha256=out['bundle_sha256'], parity=out['parity'])
        vf = EXP / 'walk_v13' / 'physical' / 'work' / f'{name}.verify.json'
        if 'bundle_sha256' not in e and vf.exists():
            ver = json.loads(vf.read_text())
            e.update(bundle_sha256=ver['bundle_sha256'], parity=max(ver['open_loop_max_action_diff'].values()))
        e.update(track=t, cycle=k, checkpoint=str(z.relative_to(EXP.parent)), ckpt_sha256=sha(z), how=how, idea=tr.get('idea', ''),
                 turn=(turn_lab or Path(turn).stem) if t == 'S' else f'{tr["run"]}/{stem}', walker=wname, stop=f'{tr["run"]}/{stem}' if t == 'S' else 'V17 S_hybrid_res 3500k',
                 profile=prof, v_turn=vt, sim=sim, sim_note=(f"cycle {k} numbers at {spec.get('profile')}" if prof != spec.get('profile') else ''))
        reg[name] = e
        print(f'{name}: {how}', flush=True)


def fmt(sim, test):
    s = (sim or {}).get(test) or {}
    keys = [k for k in s if k not in ('pi_rule', 'fails', 'all')]
    return ', '.join(f'{k} {s[k]:.2f}' for k in keys if s[k] is not None) or '-'


def sheet(reg):
    names = [n for n in reg if (HERE / 'pi_install' / n).exists() and 'error' not in reg[n]]
    for n in names:
        vf = EXP / 'walk_v13' / 'physical' / 'work' / f'{n}.verify.json'
        if 'bundle_sha256' not in reg[n] and vf.exists():
            ver = json.loads(vf.read_text())
            reg[n].update(bundle_sha256=ver['bundle_sha256'], parity=max(ver['open_loop_max_action_diff'].values()))
    notes = json.loads((HERE / 'results' / 'notes_v65.json').read_text()) if (HERE / 'results' / 'notes_v65.json').exists() else {}
    order = notes.get('test_order') or []                      # priority list (final shared-seed comparison); the rest by cycle, newest first
    names.sort(key=lambda n: (order.index(n) if n in order else len(order), -reg[n].get('cycle', 0), reg[n].get('track', '')))
    why = notes.get('test_order_why') or {}
    L = ['# V65 turn / stop models: physical test commands (12-13)', '',
         'Written for: whoever runs the BlueBot floor tests. Simulation and export only were done on the Mac; nothing was sent to the Pi.', '',
         'Every bundle = a walker (column "walker"; V60.2 unless stated) + a turn network + a stop network, with a slow turn profile (column "profile": LATE_SLOW = 65 deg in 10 s then '
         'the last 25 deg over 8 s, 18 s; LATE_SLOW4 = 18 s + 12 s, 30 s; LATE_SLOW6 = 22 s + 14 s, 36 s) and 0.025 m/s forward speed during the turn. '
         'In simulation a turn takes about profile + 8 s from Turn_Left / Turn_Right to standing, and the robot walks an ARC: about 1.0 m (18 s), '
         '1.6 m (30 s) or 1.9 m (36 s) of forward travel per 90 deg turn - leave room on the rug. The Pi turn.py already supports this profile kind '
         '(read from the bundle), so there is no Pi code change. All Pi safety stops are unchanged (floor tilt rule, heading watchdog, gyro / joint '
         'watchdogs, session limits). Script commands run at T or as soon as accepted after T (turns and Walk_Forward only from the standing hold); '
         'the script times below follow each bundle\'s profile.', '',
         'Simulation success (1.839 kg, measured Pi bus timing, Pi tilt rule, new seeds per cycle): L / R = the turn from standing after a V60.2 walk + '
         'stop; S = stop + restart + stop; FULL = walk, stop, left, right, walk, stop.', '',
         'Order: bundles are listed in the recommended test order (priority 1 first; see the "priority" column). The rest follow by cycle, newest first.', '',
         '| priority | bundle | walker | profile | what | sim (its own test) | sim parent, same seeds | sim FULL | sha256 (bundle) |', '|---|---|---|---|---|---|---|---|---|']
    for n in names:
        e = reg[n]
        t = e.get('track')
        sim = e.get('sim') or {}
        tests = [te for te in ('L', 'R', 'S') if te in sim]
        own_s = '; '.join(f'{te}: {fmt(sim, te)}' for te in tests) or '-'
        par = '; '.join(f'{te}: {fmt(sim, "parent_" + te)}' for te in tests if 'parent_' + te in sim) or '-'
        full = fmt(e['sim'], 'FULL') if 'FULL' in (e['sim'] or {}) else (f"(parent pair) {fmt(e['sim'], 'FULL_parent')}" if 'FULL_parent' in (e['sim'] or {}) else '-')
        what = e.get('what') or f"cycle {e['cycle']} {t}: {e.get('idea', '')}; {e.get('how', '')}"
        L.append(f"| {(str(order.index(n) + 1) + ' ' + why.get(n, '')) if n in order else '-'} | {n} | {e.get('walker', 'V60.2')} | {e.get('profile', 'LATE_SLOW')} | {what} | {own_s} | {par} | {full} | {str(e.get('bundle_sha256', ''))[:12]} |")
    L += ['', '## Mac: copy to the Pi (the zip or the folders)', '```', f'cd ~/Desktop && scp -i {KEY} {ZIP.name} {ZIP.name}.sha256 {PI}:~/', '```', '',
          '## Pi: checksum, unpack, install (add-only, sha256 checked)', '```', f'cd ~ && sha256sum -c {ZIP.name}.sha256 && python3 -m zipfile -e {ZIP.name} ~/v65_bundles']
    L += [f'cd ~/v65_bundles/pi_install/{n} && bash install_on_pi.sh' for n in names]
    L += ['```', '', '## Pi: tests (per bundle: read-only rehearsal first, then the floor runs on the rug, in this order)', '']
    for n in names:
        e = reg[n]
        L += [f'### {n}', '```', 'cd ~/bluebot_walk_v13_ism330', f'python3 ppo_suspended_test.py --walker {n} --seconds 5 --command 0.025 --script 3:Stop_and_Stand']
        TESTS = tests_for(e.get('profile', 'LATE_SLOW'))
        for tk in ORDER.get(e.get('track'), ORDER['X']):
            lab, args = TESTS[tk]
            L.append(f'BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker {n} {FS} {args} --trial-note "rug, {lab}"')
        L += ['```', '']
    (HERE / 'COMMANDS_V65.md').write_text('\n'.join(L) + '\n')
    with zipfile.ZipFile(ZIP, 'w', zipfile.ZIP_DEFLATED) as zf:
        for n in names:
            for f in sorted((HERE / 'pi_install' / n).rglob('*')):
                if f.is_file():
                    zf.write(f, f.relative_to(HERE))
        for f in ('COMMANDS_V65.md', 'REPORT_V65_ANALYSIS.md', 'REPORT_V65.md', 'results/bundles_v65.json'):
            if (HERE / f).exists():
                zf.write(HERE / f, f)
        for f in sorted(x for x in HERE.glob('CYCLE_*.md') if '_orig' not in x.name):
            zf.write(f, f.name)
    (ZIP.parent / (ZIP.name + '.sha256')).write_text(f'{sha(ZIP)}  {ZIP.name}\n')
    return names


def main():
    a = sys.argv[1:]
    reg = load_reg()
    po = a[a.index('--profile') + 1] if '--profile' in a else None
    for k in [int(x) for x in a if x.isdigit()]:
        cycle(k, reg, po)
    names = sheet(reg)
    REG.write_text(json.dumps(reg, indent=1, default=float) + '\n')
    print(json.dumps({'bundles': names, 'zip': str(ZIP), 'zip_sha256': sha(ZIP), 'at': time.strftime('%H:%M:%S')}, indent=1), flush=True)


if __name__ == '__main__':
    main()
