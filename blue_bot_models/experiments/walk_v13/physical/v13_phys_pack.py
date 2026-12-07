#!/usr/bin/env python3
"""V13 physical comparison: package the 12 walkers exactly as shown in the V13 gallery (Mac only; nothing touches the Pi).

    .venv/bin/python experiments/walk_v13/physical/v13_phys_pack.py walker <NAME>   # NumPy port + replay/tracking/stop checks for one walker
    .venv/bin/python experiments/walk_v13/physical/v13_phys_pack.py assemble        # archive + manifest + trial log + scorecard

Walker identity comes from runs/v13_20261203/final/selected.json, the file the gallery videos were rendered from (so walkers whose
monitor kept the parent use the final 4000k checkpoint, exactly as the video shows). Every checkpoint is loaded with its own
_vecnormalize.pkl / _config.json siblings; the V8 composite's observation normalisation is the frozen V05-A normaliser inside the stack
(verified identical across all 12 by the config check below), and the residual's VecNormalize has norm_obs=False.
Verification reuses the V10 physical exporter (experiments/walk_v10/physical/v10_collect.py): NumPy port open/closed loop vs SB3,
joint tracking, injected yaw / tilt stops at the Pi thresholds.
"""
import argparse
import hashlib
import json
import pickle
import shutil
import sys
import tarfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
PKG = EXP.parents[1]
RUN = EXP / 'runs' / 'v13_20261203'
sys.path.insert(0, str(PKG / 'experiments' / 'walk_v10' / 'physical'))
sys.path.insert(0, str(PKG / 'experiments' / 'walk_v10' / 'v10'))

OBJ = {'width': 'wid', 'straight': 'str', 'speed': 'spd', 'clearance': 'clr', 'step_length': 'stp'}
WORK = HERE / 'work'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def manifest_rows():
    sel = json.loads((RUN / 'final' / 'selected.json').read_text())
    rep = json.loads((RUN / 'final' / 'report.json').read_text())
    rows = []
    for name, v in sel.items():
        par = v['parent']
        stem = PKG / v['stem']
        ck = stem.name
        steps = int(ck.split('_')[1][:-1]) * 1000
        if v['objective'] is None:
            trial = f'P-{par}'
            walker = f'v12_{par.lower()}_{steps // 1000}k'
            vid = [f"gallery/videos/{o}_{par}/walk_1x.mp4" for o in OBJ]
            log = f"experiments/walk_v12/runs/v12_c1_20261202/{par}"
        else:
            trial = f"{par}-{OBJ[v['objective']]}"
            walker = f"v13_{par.lower()}_{OBJ[v['objective']]}_{steps // 1000}k"
            vid = [f"gallery/videos/{v['objective']}_{par}/walk_1x.mp4"]
            log = f"experiments/walk_v13/runs/v13_20261203/logs/{name}.log"
        vn = pickle.load(open(str(stem) + '_vecnormalize.pkl', 'rb'))
        rows.append({'name': name, 'trial': trial, 'walker': walker, 'parent': par, 'objective': v['objective'], 'checkpoint': ck,
                     'steps_in_run': steps, 'stem': str(stem.relative_to(PKG)), 'note': v.get('flag', ''),
                     'dev_best': (v.get('dev_best') or {}).get('checkpoint'),
                     'zip_sha256': sha(str(stem) + '.zip'), 'vecnormalize_sha256': sha(str(stem) + '_vecnormalize.pkl'),
                     'config_sha256': sha(str(stem) + '_config.json'),
                     'vecnormalize': {'norm_obs': bool(vn.norm_obs), 'norm_reward': bool(vn.norm_reward)},
                     'videos': vid, 'log': log,
                     'verdict': (rep['verdict'].get(name) or {}).get('note', 'parent')})
        assert rows[-1]['zip_sha256'] == v.get('zip_sha256', rows[-1]['zip_sha256']), name
    return rows


def do_walker(name):
    import v10_collect as V
    row = {r['name']: r for r in manifest_rows()}[name]
    out = WORK / row['walker']
    if out.exists():
        shutil.rmtree(out)
    env = V.make_env(10.0)
    npz = V.build_portable(PKG / row['stem'], out, env)
    ver = V.verify({row['walker']: PKG / row['stem']}, {row['walker']: out}, quick=False)[row['walker']]
    ver['npz'] = npz
    (WORK / f"{row['walker']}.verify.json").write_text(json.dumps(ver, indent=1, default=float) + '\n')
    r = ver['replay']
    print(f"{name}: open-loop max action diff {r['open_loop_max_action_diff']:.2e}; config diffs vs V9-D outside reward: "
          f"{ver['config_same_as_v9d_outside_reward'] or 'none'}; stops {ver['stops']}", flush=True)


def assemble():
    rows = manifest_rows()
    stamp = time.strftime('%Y%m%d_%H%M%S')
    out = HERE / f'export_{stamp}'
    stage = out / 'stage'
    (stage / 'runs').mkdir(parents=True)
    shutil.copytree(PKG / 'experiments' / 'walk_v10' / 'v10', stage / 'v10', ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy2(PKG / 'experiments' / 'walk_v10' / 'runs' / 'config_used.json', stage / 'runs' / 'config_used.json')
    ver = {}
    for r in rows:
        vj = WORK / f"{r['walker']}.verify.json"
        if not vj.exists():
            raise SystemExit(f"missing verification for {r['name']}: run `walker {r['name']}` first")
        ver[r['walker']] = json.loads(vj.read_text())
        dst = stage / 'runs' / r['walker'] / 'checkpoints'
        dst.mkdir(parents=True)
        for suf in ('.zip', '_vecnormalize.pkl', '_config.json'):
            shutil.copy2(PKG / (r['stem'] + suf), dst / (r['checkpoint'] + suf))
        shutil.copytree(WORK / r['walker'], stage / 'pi_check' / r['walker'])
    shutil.copy2(HERE / 'verify_on_pi.py', stage / 'pi_check' / 'verify_on_pi.py')
    man = {'built': stamp, 'source': 'V13 gallery final/selected.json (the exact checkpoints behind each gallery video)',
           'layout': 'V9/V10 Pi-inputs layout: v10/ stack package, runs/config_used.json, runs/<walker>/checkpoints/checkpoint_<N>k.*, pi_check/',
           'walkers': {r['walker']: {**{k: r[k] for k in ('trial', 'name', 'parent', 'objective', 'checkpoint', 'stem', 'zip_sha256',
                                                           'vecnormalize_sha256', 'config_sha256', 'note', 'dev_best')},
                                     'pi_path': f"runs/{r['walker']}/checkpoints/{r['checkpoint']}.zip"} for r in rows},
           'files_sha256': {}}
    for p in sorted(stage.rglob('*')):
        if p.is_file():
            man['files_sha256'][str(p.relative_to(stage))] = sha(p)
    (stage / 'pi_check' / 'MANIFEST.json').write_text(json.dumps(man, indent=1) + '\n')
    tgz = out / f'BlueBot_V13_Pi_inputs_{stamp}.tar.gz'
    with tarfile.open(tgz, 'w:gz') as tf:
        for p in sorted(stage.rglob('*')):
            tf.add(p, arcname=str(p.relative_to(stage)), recursive=False)
    shutil.copy2(stage / 'pi_check' / 'MANIFEST.json', out / 'MANIFEST.json')
    shutil.rmtree(stage)
    (out / 'verify.json').write_text(json.dumps(ver, indent=1, default=float) + '\n')
    (out / 'walkers.json').write_text(json.dumps(rows, indent=1) + '\n')
    write_trial_log(out, rows)
    print(f'{out.relative_to(PKG)}\n{tgz.name} sha256 {sha(tgz)}')


LOG_COLS = ['order', 'pass', 'trial', 'walker', 'model_sha256_expected', 'surface', 'command_mps', 'seconds', 'start_pose',
            'video_front', 'video_side', 'video_top', 'pi_log', 'trial_id', 'walking_ticks', 'walking_s', 'stop_reason', 'interrupted',
            'interrupt_reason', 'model_sha256_logged', 'forward_mm', 'lateral_mm', 'heading_deg_log', 'heading_deg_visual',
            'ankle_spacing_mm', 'inward_lean', 'step_length_mm', 'toe_clearance_mm', 'completed_steps', 'stops', 'slips', 'toe_catches',
            'servo_temp_max_c', 'measured_or_visual', 'notes']


def trial_order(rows):
    """baseline, then the CL family and the AL family, each bracketed by its parent (start and end) so drift in battery, servo
    temperature or floor shows up as a parent-vs-parent difference rather than as a model effect."""
    t = {r['trial']: r for r in rows}
    order = [('baseline', None)]
    for par in ('CL', 'AL'):
        fam = [f'P-{par}'] + [f'{par}-{o}' for o in OBJ.values()] + [f'P-{par}']
        order += [('pass1', t[x]) for x in fam]
    return order


def write_trial_log(out, rows):
    import csv
    with open(out / 'trial_log.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, LOG_COLS)
        w.writeheader()
        for i, (ps, r) in enumerate(trial_order(rows), 1):
            w.writerow({'order': i, 'pass': ps, 'trial': r['trial'] if r else 'BASE', 'walker': r['walker'] if r else '(existing reference walker)',
                        'model_sha256_expected': r['zip_sha256'] if r else '', 'command_mps': 0.025})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['walker', 'assemble', 'list'])
    ap.add_argument('name', nargs='?')
    a = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    if a.cmd == 'list':
        for r in manifest_rows():
            print(r['name'], r['trial'], r['walker'], r['checkpoint'], r['zip_sha256'][:12], r['vecnormalize'])
    elif a.cmd == 'walker':
        do_walker(a.name)
    else:
        assemble()


if __name__ == '__main__':
    main()
