#!/usr/bin/env python3
"""V63 preparation for the physical test (SIMULATION + EXPORT ONLY; nothing touches the Pi). Run by orchestrate_v63.py after the final.
BOTH arms are always exported (standing rule 12-12: every finished model gets a bundle), from results/final.json['arms'] (the selected
checkpoint, or the best trained one if none replaced V60.2). Session bundle = walk residual + V17 hybrid stop + V3 turn LATE (only the walk
replaced; exporter parity check). Stop_and_Stand + walking-restart launch check on parquet AND rug (session simulator, normal + weak-right
robot, 32 starts) for V63.1, V63.2, V60.2, V62.1, V62.2. Add-only Pi install folders, training / evaluation plots, AGENT_V63.md,
COMMANDS_V63.md (commands checked against the Pi launcher's rules: rehearsal >= 5 s without --enable-motion; powered session runs
15-150 s; no automatic stop unless --script asks for one), Desktop zip + sha256."""
import hashlib
import json
import os
import sys
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
ROOT = Path(os.environ.get('V63_ROOT', str(HERE)))           # _test_orch for the pipeline test
os.environ.setdefault('V63_RUNS', str(ROOT / 'runs'))
V50D = EXP / 'friction_v50_20261212'
sys.path.insert(0, str(V50D / 'agent'))
sys.path.insert(0, str(EXP / 'physical_campaign'))
sys.path.insert(0, str(V50D))
import prep_agent_v50 as P50  # noqa: E402  (sha, pi_package)

sys.path.insert(0, str(HERE))
import v63 as V  # noqa: E402

N = int(os.environ.get('V63_PREP_N', '32'))
ZIPNAME = 'BlueBot_v63_pitch_clearance_20261213.zip' if ROOT == HERE else 'BlueBot_v63_PIPELINE_TEST.zip'
SHORT = {'v63_1_pitch_10': 'V63.1', 'v63_2_pitch_11': 'V63.2'}


def export(arm, stem):
    import export_session_walker as X
    K = int(json.loads(Path(stem + '_anchor.json').read_text())['steps']) // 1000
    name = f'v19_sess_{arm}_{K}k'
    X.BUNDLES[name] = (Path(stem + '.zip'), X.V3_ZIP, X.LATE, f"12-13 {arm} {K / 1000:.2f}M walk residual (V63: V60.2 g1_2162k trained to a forward pitch of "
                                                              f"{V.ARMS[arm]['target']:g} deg (robot-equivalent) with foot-clearance preservation) with the v19_sess_v3late "
                                                              "recipe: V17 hybrid stop + V3 turn, LATE")
    dst = X.WALKERS / name
    vf = X.V13P / 'work' / f'{name}.verify.json'
    if dst.exists() and vf.exists():
        return name, dst, json.loads(vf.read_text())
    return name, dst, X.build(name)


def plots(F):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out = ROOT / 'plots'
    out.mkdir(exist_ok=True)
    col = {'v63_1_pitch_10': '#2a6fdb', 'v63_2_pitch_11': '#d9822b'}
    H = {a: json.loads((V.RUNS / a / 'train_state.json').read_text()).get('history', []) for a in V.ARMS if (V.RUNS / a / 'train_state.json').exists()}
    panels = [('q_pitch_mean', 'forward pitch, robot-equivalent (deg)'), ('q_abs_err', 'mean |pitch - target| (deg)'),
              ('q_lift_L', 'lift, left foot (mm)'), ('q_lift_R', 'lift, right foot (mm)'), ('q_apex_L', 'sole clearance, left (mm)'),
              ('q_apex_R', 'sole clearance, right (mm)'), ('completed', 'walks completed (share)'), ('rug_dist_m', 'rug distance per walk (m)'),
              ('q_clear_per_tick', 'clearance cost per tick'), ('q_pen_per_tick', 'pitch cost per tick'),
              ('entropy', 'policy entropy'), ('approx_kl', 'approx. KL per update'), ('explained_variance', 'critic explained variance'),
              ('dev_deg', 'deviation from the anchor walk (deg)'), ('q_steps_per_s', 'steps per second'), ('q_low_share', 'share of low steps')]
    fig, axs = plt.subplots(4, 4, figsize=(18, 13))
    for ax, (k, ttl) in zip(axs.flat, panels):
        for a, h in H.items():
            xs = [e['steps'] / 1e6 for e in h]
            ys = [(e.get('anchor') or {}).get(k) if k in ('entropy', 'approx_kl', 'explained_variance', 'dev_deg') else e.get(k) for e in h]
            pts = [(x, y) for x, y in zip(xs, ys) if y is not None and y == y]
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], lw=1.5, color=col[a], label=SHORT[a])
        if k == 'q_pitch_mean':
            for a in V.ARMS:
                ax.axhline(V.ARMS[a]['target'], color=col[a], lw=0.8, ls='--')
        if k in ('q_lift_L', 'q_lift_R', 'q_apex_L', 'q_apex_R'):
            leg = 0 if k.endswith('L') else 1
            key_ = 'lift_mean' if 'lift' in k else 'apex_mean'
            for cl, ls in (('rug', ':'), ('hard', '-.')):
                ax.axhline(V.BASE['ref'][cl][leg][key_.replace('_mean', '_median') if False else key_], color='#777', lw=0.8, ls=ls)
        ax.set_title(ttl, fontsize=9)
        ax.set_xlabel('training steps (M)', fontsize=8)
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=8)
    axs.flat[0].legend(fontsize=8)
    fig.suptitle('V63 training (rolling 100 walks; grey lines = V60.2 reference, dotted rug / dash-dot hard)', fontsize=11)
    fig.tight_layout()
    fig.savefig(out / 'training_v63.png', dpi=110)
    plt.close(fig)
    M = F['models']
    names = list(M)
    keys = [('all30', 'p_mean', 'pitch, robot-eq. (deg)'), ('all30', 'p_abs_err', '|pitch - target| (deg)'), ('all30', 'p_std', 'pitch std within walk (deg)'),
            ('all30', 'speed_cm_s', 'speed (cm/s)'), ('all30', 'good', 'good walks (share)'), ('all30', 'fall_forward', 'forward falls (share)'),
            ('all30', 'fall_backward', 'backward falls (share)'), ('rug|30s', 'good', 'rug: good walks'), ('rug|60s', 'good', 'rug 60 s: good walks')]
    fig, axs = plt.subplots(3, 4, figsize=(18, 11))
    pal = ['#2a6fdb', '#d9822b', '#5b5b5b', '#9a9a9a', '#c4c4c4']
    for ax, (st, k, ttl) in zip(axs.flat, keys):
        vals = [((M[m]['sets'].get(st) or {}).get(k) or 0.0) for m in names]
        ax.bar(range(len(names)), vals, color=pal[:len(names)])
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels([m.split(' (')[0] for m in names], fontsize=8)
        ax.set_title(ttl, fontsize=9)
        ax.grid(axis='y', alpha=0.3)
    for ax, (k, ttl) in zip(list(axs.flat)[len(keys):], (('lift_mean', 'mean lift per step, L | R (mm)'), ('apex_mean', 'mean sole clearance per step, L | R (mm)'),
                                                         ('scuff_share', 'scuffed steps, L | R (share)'))):
        w = 0.38
        for leg, off, a_ in ((0, -w / 2, 1.0), (1, w / 2, 0.55)):
            vals = [((M[m]['sets']['all30']['feet'][leg]).get(k) or 0.0) for m in names]
            ax.bar([i + off for i in range(len(names))], vals, width=w, color=pal[:len(names)], alpha=a_)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels([m.split(' (')[0] for m in names], fontsize=8)
        ax.set_title(ttl, fontsize=9)
        ax.grid(axis='y', alpha=0.3)
    fig.suptitle('V63 final held-out evaluation, all 30 s walks without pushes (left bar = left foot, lighter = right foot)', fontsize=11)
    fig.tight_layout()
    fig.savefig(out / 'final_v63.png', dpi=110)
    plt.close(fig)
    return [str(out / 'training_v63.png'), str(out / 'final_v63.png')]


def commands(names, res):
    W = res['bundles']
    C = ['# V63 physical test commands (12-13): forward pitch 10 / 11 deg with foot-clearance preservation, from V60.2', '',
         'Walkers: ' + ', '.join(names), '',
         'Checked against the Pi launcher (ppo_suspended_test.py, deployed 12-10 rules): a run WITHOUT `--enable-motion` is the read-only rehearsal '
         '(nothing moves; >= 5 s for session walkers) and its gate must pass before any floor trial of that walker; powered session runs are 15-150 s; '
         'session walkers only stop when `--script` (or you: key s) asks, so the continuous walks below have NO automatic stop. '
         'All Pi safety stops (floor tilt rule, heading / gyro watchdogs, fall arrest) are unchanged.', '',
         '**First:** `python3 ~/v13_imu/joint_check.py` - every servo should read about 11-12 V (the last suspended check stopped on servo 8 at 4.04 V).', '',
         '## 1. Mac: copy to the Pi', '```',
         f'scp -i ~/.ssh/id_ed25519_bluebot ~/Desktop/{ZIPNAME} ~/Desktop/{ZIPNAME}.sha256 leo@192.168.1.21:~/', '```', '',
         '## 2. Pi: verify the checksum and unpack', '```', f'cd ~ && sha256sum -c {ZIPNAME}.sha256', f'python3 -m zipfile -e {ZIPNAME} ~/bluebot_v63_20261213', '```', '',
         '## 3. Pi: install (add-only, every file sha256-checked; refuses to overwrite)', '```']
    C += [f'cd ~/bluebot_v63_20261213/pi_install/{n} && bash install_on_pi.sh' for n in names]
    C += ['ls ~/bluebot_walk_v13_ism330/artifacts/walkers | grep v63_', '```', 'Expect `sha256 check: OK` twice and both names listed.', '',
          '## 4-8. Pi: test each walker, in this order (recommended order: see REPORT_V63.md)', '']
    for n in names:
        C += [f'### {n}', '```', 'cd ~/bluebot_walk_v13_ism330',
              '# 4. read-only rehearsal (nothing moves; opens the floor gate for this walker)',
              f'python3 ppo_suspended_test.py --walker {n} --seconds 5 --command 0.025 --script 3:Stop_and_Stand',
              '# 5. continuous 30 s rug walk (no automatic stop)',
              f'BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker {n} --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30 --trial-note "rug, continuous 30 s"',
              '# 6. continuous 60 s rug walk (no automatic stop)',
              f'BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker {n} --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 60 --trial-note "rug, continuous 60 s"',
              '# 7. Stop_and_Stand: walk 10 s, stop, stand until the end (20 s)',
              f'BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker {n} --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 20 --script 10:Stop_and_Stand --trial-note "rug, stop test"',
              '# 8. walking restart: walk 10 s, stop, restart at 18 s (accepted once standing), stop again at 30 s, stand (40 s)',
              f'BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker {n} --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 40 --script 10:Stop_and_Stand,18:Walk_Forward,30:Stop_and_Stand --trial-note "rug, restart test"',
              '```', '']
    C += ['Afterwards copy the new `ppo_floor_*.json` logs to the Mac (they feed the hardware analysis and the next calibration of the pitch offset).']
    return C


def _rug_task(task):
    for q in (EXP / 'overnight_20261208', EXP / 'surface_20261209'):
        if str(q) not in sys.path:
            sys.path.insert(0, str(q))
    import surf as S
    try:
        return S.run_surf(task)
    except Exception as ex:                                                # noqa: BLE001
        return {'label': task['label'], 'seed': task['seed'], 'error': repr(ex)[:300]}


def rug_check(models, n, seed0=30200000):
    """Stop_and_Stand + restart on the simulated RUG (surface study session: walk 10 s -> Stop_and_Stand -> hold 3 s -> Walk_Forward 5 s
    -> Stop_and_Stand -> hold 2 s; V17 hybrid stop; 1.839 kg; nominal robot) - launch_check only knows parquet / mat"""
    import multiprocessing as mp
    rug = json.loads((EXP / 'surface_20261209/results/surface_ranges.json').read_text())['eval_surfaces']['rug']
    T = [{'label': lab, 'zip': str(z), 'family': 'v19', 'seed': seed0 + i, 'surface': 'rug', 'placement': 'v7_cad', 'cond': 'nominal', 'set': 'SURF',
          'mass': '1.839', 'surf': rug} for lab, z in models for i in range(n)]
    with mp.get_context('spawn').Pool(10, maxtasksperchild=40) as pl:
        R = list(pl.imap_unordered(_rug_task, T, chunksize=1))
    S = {}
    for lab, _ in models:
        X = [r for r in R if r.get('label') == lab and 'error' not in r]
        rows = []
        for r in X:
            b, rs = r.get('brake') or {}, r.get('restart') or {}
            w = not (r.get('stop') and (r.get('stop_t') or 0) <= 10.02)
            st = bool(b.get('standing')) and not b.get('protective_during_stop')
            row = {'walk_ok': w, 'stop_standing': w and st, 'hold1_ok': w and st and bool(b.get('hold_ok')), 'restart_reached': bool(r.get('restart_reached')),
                   'restart_ok': bool(r.get('restart_reached')) and bool(rs.get('walk_completed')), 'restart_hold_ok': bool(rs.get('hold_ok'))}
            row['sequence_ok'] = all(row[k] for k in ('walk_ok', 'stop_standing', 'hold1_ok', 'restart_ok', 'restart_hold_ok'))
            rows.append(row)
        reached = [x for x in rows if x['restart_reached']]
        S[lab] = {'nominal': {'n': len(rows), 'launch5_ok': sum(x['walk_ok'] for x in rows), 'walk_ok': sum(x['walk_ok'] for x in rows),
                              'stop_standing': sum(x['stop_standing'] for x in rows), 'hold1_ok': sum(x['hold1_ok'] for x in rows),
                              'restart_reached': len(reached), 'restart_ok': sum(x['restart_ok'] for x in rows),
                              'restart_ok_given_reached': f"{sum(x['restart_ok'] for x in reached)}/{len(reached)}", 'sequence_ok': sum(x['sequence_ok'] for x in rows),
                              'errors': len([r for r in R if r.get('label') == lab and 'error' in r])}}
    return S, R


def main():
    t0 = time.time()
    F = json.loads((ROOT / 'results' / 'final.json').read_text())
    res = {'bundles': {}, 'started': time.strftime('%Y-%m-%d %H:%M:%S')}
    vers = {}
    for a in V.ARMS:
        stem = F['arms'][a]['stem']
        try:
            name, dst, ver = export(a, stem)
            vers[a] = ver
            res['bundles'][a] = {'name': name, 'how': F['arms'][a]['how'], 'bundle_sha256': ver['bundle_sha256'],
                                 'open_loop_max_action_diff': max(ver['open_loop_max_action_diff'].values()), 'stem': stem, 'dst': str(dst)}
            print(f'exported {name}', flush=True)
        except BaseException as ex:                                        # noqa: BLE001
            res['bundles'][a] = {'error': repr(ex)[:400], 'stem': stem}
            print(f'export {a} FAILED {ex!r}', flush=True)
        (ROOT / 'results' / 'prep_v63.json').write_text(json.dumps(res, indent=1, default=float))
    import launch_check as LC
    models = [(f"{SHORT[a]} ({Path(res['bundles'][a]['stem']).name})", res['bundles'][a]['stem'] + '.zip') for a in V.ARMS if res['bundles'][a].get('name')]
    models += [(k, v + '.zip') for k, v in (('V60.2 parent g1_2162k', str(V.START)),
                                            ('V62.1 g0_6858k', str(EXP / 'pitch_v62_20261212/runs/v62_1_pitch_13/checkpoints/g0_6858k')),
                                            ('V62.2 g1_5036k', str(EXP / 'pitch_v62_20261212/runs/v62_2_pitch_14/checkpoints/g1_5036k')))]
    LCS = {}
    for sf in ('rug', 'parquet'):
        try:
            S, rows = rug_check(models, N) if sf == 'rug' else LC.run(models, N, sf)
            LCS[sf] = S
            (ROOT / 'results' / f'launch_check_v63_{sf}.json').write_text(json.dumps({'summary': S, 'rows': rows}, indent=1, default=float))
        except Exception as ex:                                            # noqa: BLE001
            LCS[sf] = {'error': repr(ex)[:300]}
            print(f'launch check {sf} FAILED {ex!r}', flush=True)
    res['launch'] = LCS
    P50.HERE = ROOT
    for a in V.ARMS:
        b = res['bundles'][a]
        if b.get('name'):
            Sa = {k: v for k, v in (LCS.get('parquet') or {}).items() if k.startswith(SHORT[a] + ' ') or k.startswith('V60.2')} if 'error' not in LCS.get('parquet', {}) else None
            b['pi_install'] = str(P50.pi_package(b['name'], Path(b['dst']), vers[a], a, Sa))
            sh = ROOT / 'pi_install' / b['name'] / 'install_on_pi.sh'
            sh.write_text(sh.read_text().replace('(12-12)', '(12-13)'))
    try:
        res['plots'] = plots(F)
    except Exception as ex:                                                # noqa: BLE001
        res['plots'] = {'error': repr(ex)[:300]}
        print(f'plots FAILED {ex!r}', flush=True)
    res['minutes'] = round((time.time() - t0) / 60, 1)
    (ROOT / 'results' / 'prep_v63.json').write_text(json.dumps(res, indent=1, default=float))
    L = ['# V63 preparation for the physical test (12-13, simulation + export only)', '',
         'Both models are exported regardless of the simulation result (standing rule).', '',
         '| model | bundle | which checkpoint | sha256 | export parity |', '|---|---|---|---|---|']
    for a, b in res['bundles'].items():
        L.append(f"| {SHORT[a]} ({a}) | {b.get('name', '-')} | {b.get('how', '-')} | {b.get('bundle_sha256', '-')[:12]} | "
                 f"{('%.1e' % b['open_loop_max_action_diff']) if 'open_loop_max_action_diff' in b else b.get('error', '-')} |")
    for sf, S in LCS.items():
        L += ['', f'## Stop_and_Stand and walking restart: session check on {sf} ({N} starts per robot)' + (' - walk 10 s, stop, hold 3 s, restart 5 s, stop, hold 2 s' if sf == 'rug' else ' - launch 5 s, walk, stop, hold, restart, stop, hold'), '',
              '| walker | robot | first walk ok | stopped + standing | restart ok of reached | whole sequence |', '|---|---|---|---|---|---|']
        if 'error' in S:
            L.append(f"| failed: {S['error']} | | | | | |")
            continue
        for lab, R in S.items():
            for rb, s in R.items():
                L.append(f"| {lab} | {rb} | {s['launch5_ok']}/{s['n']} | {s['stop_standing']} | {s['restart_ok_given_reached']} | {s['sequence_ok']}/{s['n']} |")
    (ROOT / 'AGENT_V63.md').write_text('\n'.join(L) + '\n')
    names = [res['bundles'][a]['name'] for a in V.ARMS if res['bundles'][a].get('name')]
    (ROOT / 'COMMANDS_V63.md').write_text('\n'.join(commands(names, res)) + '\n')
    try:
        zp = Path.home() / 'Desktop' / ZIPNAME
        with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED) as zf:
            for f in sorted((ROOT / 'pi_install').rglob('*')):
                if f.is_file():
                    zf.write(f, f.relative_to(ROOT))
            for f in ('REPORT_V63.md', 'AGENT_V63.md', 'COMMANDS_V63.md', 'results/final.json', 'results/prep_v63.json', 'results/baseline_v63.json',
                      'results/baseline_harness_v63.json', 'results/cal_eval_v63.json', 'results/launch_check_v63_rug.json', 'results/launch_check_v63_parquet.json',
                      'plots/training_v63.png', 'plots/final_v63.png'):
                src = ROOT / f if (ROOT / f).exists() else HERE / f
                if src.exists():
                    zf.write(src, f)
        h = hashlib.sha256(zp.read_bytes()).hexdigest()
        (Path.home() / 'Desktop' / (ZIPNAME + '.sha256')).write_text(f'{h}  {ZIPNAME}\n')
        res['desktop_zip'], res['desktop_zip_sha256'] = str(zp), h
        (ROOT / 'results' / 'prep_v63.json').write_text(json.dumps(res, indent=1, default=float))
    except Exception as ex:                                                # noqa: BLE001
        print(f'zip FAILED {ex!r}', flush=True)
    print(json.dumps({'bundles': names, 'minutes': res['minutes']}), flush=True)


if __name__ == '__main__':
    main()
