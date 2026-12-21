#!/usr/bin/env python3
"""V111-V113 preparation for the physical test (SIMULATION + EXPORT ONLY; nothing touches the Pi). Run by orchestrate_v111.py after the
final evaluation, or by hand. As prep_speed.py (every evaluated checkpoint -> V19 session bundle with only the walk replaced, add-only Pi
install folder, Stop_and_Stand + restart check on the simulated rug, COMMANDS_SPEED.md, Desktop zip + sha256), plus 12-16:
  - walk_v_cmd = the walk command the checkpoint was trained with (results/final.json 'cmd'; V112 / V113 ramp 0.03 -> 0.05). The bundle's
    controller.json walk_v_cmd is set after the standard export and the bundle hash / verify record recomputed. deploy_config.json stays the
    shared one (command_range_mps [0, 0.05]: the Pi launcher refuses any other), so the Pi software and configuration are unchanged.
  - the rug Stop_and_Stand + restart check runs each walker at its own walk command (evalc.run19 with the command substituted).
    prep_v111.py [--test] [--only name,name]"""
import hashlib
import inspect
import json
import os
import sys
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import prep_speed as PS  # noqa: E402  (export / commands / paths; read-only use)

EXP, ROOT, TEST, N = PS.EXP, PS.ROOT, PS.TEST, PS.N
ZIPNAME = os.environ.get('SPEED_ZIP') or (f'BlueBot_speedsters_v111_{time.strftime("%Y%m%d")}.zip' if not TEST else 'BlueBot_speedsters_V111_PIPELINE_TEST.zip')
REPORT = os.environ.get('SPEED_REPORT', 'REPORT_V111.md')
CMD0 = 0.025
for _n, _w in (('v111', 'FOOTPRINT LINE (each foot lands on its own start line, cost d^2)'),
               ('v112', 'RUNNING-LIKE MOTION (flight steps, bounce, handover, stride, knee drive), looser angle / pitch / joint-speed costs, '
                        'walk command raised toward 0.05 m/s'),
               ('v113', 'FOOTPRINT LINE + RUNNING-LIKE MOTION, looser constraints, walk command raised toward 0.05 m/s')):
    PS.DOC[_n] = (f'{_n.upper()} (12-16): V109R w1 g1_74800k taught {_w}; back-lean guard, launch lunge cost, backward pushes, angle cost, '
                  'Pi target-step stop and all protective stops kept')


def set_walk_cmd(name, dst, ver, cmd):
    """walk_v_cmd in the exported bundle (walkers/<name> and work/<name>) -> cmd; recompute the bundle hash and the verify record"""
    import export_session_walker as X
    import importlib
    import bluebot_deploy.session as SS
    importlib.reload(SS)
    if not (0.0 < cmd <= 0.05 + 1e-12):
        raise SystemExit(f'{name}: walk command {cmd} outside the Pi command range [0, 0.05]')
    cfg = json.loads((Path(dst) / 'deploy_config.json').read_text())
    if cfg['command_range_mps'] != [0.0, 0.05]:
        raise SystemExit(f'{name}: deploy_config command_range_mps {cfg["command_range_mps"]} != the Pi shared [0, 0.05]')
    for d in (Path(dst), X.V13P / 'work' / name):
        if not d.exists():
            continue
        f = d / 'controller.json'
        spec = json.loads(f.read_text())
        if abs(float(spec['walk_v_cmd']) - cmd) > 1e-12:
            spec['walk_v_cmd'] = float(cmd)
            spec['doc'] = spec['doc'] + f' (12-16: walk command {cmd} m/s, as trained)'
            f.write_text(json.dumps(spec, indent=1) + '\n')
    npc = SS.SessionComposite(Path(dst))
    ver = dict(ver, bundle_sha256=npc.bundle_sha256, walk_v_cmd=float(cmd))
    (X.V13P / 'work' / f'{name}.verify.json').write_text(json.dumps(ver, indent=1, default=float) + '\n')
    return ver


def _rug_task(task):
    """prep_v66._rug_task with the walker's own walk command (evalc.run19's 0.025 substituted; both walk segments, the Pi ramp unchanged)"""
    for q in (EXP / 'overnight_20261208', EXP / 'surface_20261209'):
        if str(q) not in sys.path:
            sys.path.insert(0, str(q))
    try:
        import surf as S
        import evalc as E
        cmd = float(task.get('cmd', CMD0))
        if not getattr(E, '_v111_cmd', None) == cmd:
            # 12-16 21:20 fix: the original source, read once. After one exec the replaced run19's code starts at line 1 of evalc.py, so a
            # second getsource (same worker, another command) returned the module head and the check failed for every non-0.025 walker.
            if getattr(E, '_v111_src0', None) is None:
                E._v111_src0 = inspect.getsource(E.run19)
            src = E._v111_src0
            assert src.count("'v': 0.025") == 2 and src.count('env.set_cmd(0.025)') == 1, 'evalc.run19 changed'
            src = src.replace("'v': 0.025", f"'v': {cmd!r}").replace('env.set_cmd(0.025)', f'env.set_cmd({cmd!r})')
            ns = E.__dict__
            exec(compile(src, E.__file__, 'exec'), ns)                 # replaces E.run19 in this worker process only
            E._v111_cmd = cmd
        return S.run_surf(task)
    except Exception as ex:                                                # noqa: BLE001
        return {'label': task['label'], 'seed': task['seed'], 'error': repr(ex)[:300]}


def rug_check(models, n, seed0=30200000):
    """prep_v66.rug_check with a per-walker command (models: (label, zip, cmd))"""
    import multiprocessing as mp
    rug = json.loads((EXP / 'surface_20261209/results/surface_ranges.json').read_text())['eval_surfaces']['rug']
    T = [{'label': lab, 'zip': str(z), 'family': 'v19', 'seed': seed0 + i, 'surface': 'rug', 'placement': 'v7_cad', 'cond': 'nominal', 'set': 'SURF',
          'mass': '1.839', 'surf': rug, 'cmd': float(c)} for lab, z, c in models for i in range(n)]
    T.sort(key=lambda t: t['cmd'])
    with mp.get_context('spawn').Pool(10, maxtasksperchild=40) as pl:
        R = list(pl.imap_unordered(_rug_task, T, chunksize=1))
    S = {}
    for lab, _, c in models:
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
        S[lab] = {'cmd': c, 'nominal': {'n': len(rows), 'launch5_ok': sum(x['walk_ok'] for x in rows), 'walk_ok': sum(x['walk_ok'] for x in rows),
                                        'stop_standing': sum(x['stop_standing'] for x in rows), 'hold1_ok': sum(x['hold1_ok'] for x in rows),
                                        'restart_reached': len(reached), 'restart_ok': sum(x['restart_ok'] for x in rows),
                                        'restart_ok_given_reached': f"{sum(x['restart_ok'] for x in reached)}/{len(reached)}",
                                        'sequence_ok': sum(x['sequence_ok'] for x in rows),
                                        'errors': len([r for r in R if r.get('label') == lab and 'error' in r])}}
    return S, R


def main():
    t0 = time.time()
    F = json.loads((ROOT / 'results' / 'final.json').read_text())
    CM = F.get('cmd') or {}
    only = sys.argv[sys.argv.index('--only') + 1].split(',') if '--only' in sys.argv else None
    rows, vers = [], {}
    res = {'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'bundles': []}
    for display, stem in F['models'].items():
        if '(parent)' in display or '(ref)' in display:                    # the parents are bundled already (gait25 / imitation runs)
            continue
        arm, name = PS.bundle_name(display, stem)
        if only and name not in only:
            continue
        cmd = float(CM.get(display) or CMD0)
        try:
            arm, name, dst, ver = PS.export(display, stem)
            ver = set_walk_cmd(name, dst, ver, cmd)
            vers[name] = ver
            rows.append({'display': display, 'arm': arm, 'name': name, 'stem': stem, 'dst': str(dst), 'bundle_sha256': ver['bundle_sha256'],
                         'open_loop_max_action_diff': max(ver['open_loop_max_action_diff'].values()), 'score': F['scores'].get(display), 'cmd': cmd})
            print(f'exported {name} (walk command {cmd})', flush=True)
        except BaseException as ex:                                        # noqa: BLE001
            res['bundles'].append({'display': display, 'stem': stem, 'error': repr(ex)[:400]})
            print(f'export {display} FAILED {ex!r}', flush=True)
    res['bundles'] += rows
    (ROOT / 'results' / 'prep_v111.json').write_text(json.dumps(res, indent=1, default=float))
    models = ([(r['display'], r['stem'] + '.zip', r['cmd']) for r in rows]
              + [('V109R w1 parent g1_74800k', str(HERE / 'gait25_20261216/runs/v109r/checkpoints/g1_74800k.zip'), CMD0)])
    try:
        S, R = rug_check(models, N)
        res['rug_check'] = S
        (ROOT / 'results' / 'launch_check_v111_rug.json').write_text(json.dumps({'summary': S, 'rows': R}, indent=1, default=float))
    except Exception as ex:                                                # noqa: BLE001
        res['rug_check'] = {'error': repr(ex)[:300]}
        print(f'rug check FAILED {ex!r}', flush=True)
    PS.P50.HERE = ROOT
    for r in rows:
        try:
            r['pi_install'] = str(PS.P50.pi_package(r['name'], Path(r['dst']), vers[r['name']], r['arm'], None))
            sh = ROOT / 'pi_install' / r['name'] / 'install_on_pi.sh'
            sh.write_text(sh.read_text().replace('(12-12)', '(12-16)'))
        except Exception as ex:                                            # noqa: BLE001
            r['pi_install_error'] = repr(ex)[:300]
            print(f"pi_package {r['name']} FAILED {ex!r}", flush=True)
    rows_ok = [r for r in rows if r.get('pi_install')]
    L = ['# V111-V113 preparation for the physical test (simulation + export only)', '',
         'Every evaluated checkpoint is exported regardless of its simulation score (standing rule). Walk command = the one each checkpoint was '
         'trained with (bundle controller.json walk_v_cmd; the Pi session walks at it, ramped at 0.01 m/s^2; Pi config unchanged).', '',
         '| model | bundle | walk command m/s | final score | sha256 | export parity |', '|---|---|---|---|---|---|']
    for r in rows:
        L.append(f"| {r['display']} | {r['name']} | {r['cmd']} | {r['score'] if r['score'] is None else round(r['score'], 1)} | "
                 f"{r['bundle_sha256'][:12]} | {r['open_loop_max_action_diff']:.1e} |")
    S = res.get('rug_check') or {}
    L += ['', f'## Stop_and_Stand and walking restart on the simulated rug ({N} starts: walk 10 s, stop, hold 3 s, restart 5 s, stop, hold 2 s; '
          'each walker at its own walk command)', '',
          '| walker | command | first walk ok | stopped + standing | restart ok of reached | whole sequence |', '|---|---|---|---|---|---|']
    if 'error' in S:
        L.append(f"| failed: {S['error']} | | | | | |")
    else:
        for lab, Rb in S.items():
            s = Rb['nominal']
            L.append(f"| {lab} | {Rb['cmd']} | {s['launch5_ok']}/{s['n']} | {s['stop_standing']} | {s['restart_ok_given_reached']} | {s['sequence_ok']}/{s['n']} |")
    (ROOT / 'AGENT_SPEED.md').write_text('\n'.join(L) + '\n')
    C = PS.commands(rows_ok)
    C = [ln.replace('The command speed stays 0.025 m/s (the bundles were trained with it; the extra speed comes from the policy).',
                    'V19 session walkers walk at their bundle\'s own walk_v_cmd (V111 0.025; V112 / V113 up to 0.05 m/s, as trained), whatever '
                    '--floor-speed says; the Pi command range [0, 0.05] and every Pi safety stop are unchanged.') for ln in C]
    (ROOT / 'COMMANDS_SPEED.md').write_text('\n'.join(C) + '\n')
    try:
        zp = Path.home() / 'Desktop' / ZIPNAME
        if zp.exists():
            raise SystemExit(f'{zp} exists - not overwriting')
        with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED) as zf:
            for r in rows_ok:
                for f in sorted((ROOT / 'pi_install' / r['name']).rglob('*')):
                    if f.is_file():
                        zf.write(f, f.relative_to(ROOT))
            for f in (REPORT, 'REVIEWS.md', 'AGENT_SPEED.md', 'COMMANDS_SPEED.md', 'results/final.json', 'results/prep_v111.json',
                      'results/launch_check_v111_rug.json'):
                if (ROOT / f).exists():
                    zf.write(ROOT / f, f)
        h = hashlib.sha256(zp.read_bytes()).hexdigest()
        (Path.home() / 'Desktop' / (ZIPNAME + '.sha256')).write_text(f'{h}  {ZIPNAME}\n')
        res['desktop_zip'], res['desktop_zip_sha256'] = str(zp), h
    except BaseException as ex:                                            # noqa: BLE001
        print(f'zip FAILED {ex!r}', flush=True)
    res['minutes'] = round((time.time() - t0) / 60, 1)
    (ROOT / 'results' / 'prep_v111.json').write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({'bundles': [r['name'] for r in rows_ok], 'minutes': res['minutes']}), flush=True)


if __name__ == '__main__':
    main()
