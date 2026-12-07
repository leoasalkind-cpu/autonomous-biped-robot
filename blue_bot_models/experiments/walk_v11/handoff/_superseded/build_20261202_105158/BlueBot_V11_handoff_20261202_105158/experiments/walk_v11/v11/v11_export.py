#!/usr/bin/env python3
"""Export V11 checkpoints for a physical comparison (Mac; verified offline; you install and operate the robot).

    .venv/bin/python experiments/walk_v11/v11/v11_export.py --run <tag> --branches A25 A50          # each branch's selected checkpoint
    .venv/bin/python experiments/walk_v11/v11/v11_export.py --run <tag> --branches C1 C2 --checkpoint C1=checkpoint_4500k

Same checks and layout as the V10 physical screen (experiments/walk_v10/physical/v10_collect.py): identity (zip sha256 = the Pi's
policy.model_sha256), the controller stack, a NumPy port of the full inference path replayed against the SB3 composite (open loop and closed
loop, with the 1e-7 chaos control), tracking, injected Pi-threshold stops; then runs/<tag>/exports/<stamp>/BlueBot_V11_Pi_inputs_<stamp>.tar.gz
(v11/ package, runs/<tag>/config_used.json + parent.json, runs/<tag>/<branch>/checkpoints/<ck>.*, pi_check/ with verify_on_pi.py), plus
TRIAL_PLAN.md (Mac / Pi commands per trial), trial_log.csv and one insights_<walker>.txt per checkpoint. Walker names: v11_<branch>_<N>k.
"""
import argparse
import json
import shutil
import sys
import tarfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common11 as C11  # noqa: E402

PHYS = C11.PKG / 'experiments' / 'walk_v10' / 'physical'
sys.path.insert(0, str(PHYS))
import v10_collect as VC  # noqa: E402

SURF = ('parquet', 'regular_mat')
INS = VC.INSIGHTS.replace('BlueBot V10 insights', 'BlueBot V11 insights')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--fixture', action='store_true')
    ap.add_argument('--branches', nargs='+', required=True, choices=C11.BRANCHES)
    ap.add_argument('--checkpoint', nargs='*', default=[], help='BRANCH=checkpoint_<N>k overrides of the selected checkpoint')
    ap.add_argument('--quick', action='store_true')
    a = ap.parse_args()
    root = C11.run_root(a.run, fixture=a.fixture)
    over = dict(x.split('=', 1) for x in a.checkpoint)
    stamp = time.strftime('%Y%m%d_%H%M%S')
    picks, info = {}, {}
    for br in a.branches:
        d = root / br
        b = json.loads((d / 'best.json').read_text()) if (d / 'best.json').exists() else None
        ck = over.get(br) or (b['checkpoint'] if b else None)
        if not ck or ck == 'checkpoint_0k':
            raise SystemExit(f'{br}: no selected checkpoint beyond its init (best.json {b}); nothing to export')
        stem = d / 'checkpoints' / ck
        ok, why = VC.VP.complete(stem)
        if not ok:
            raise SystemExit(f'{br} {ck} incomplete: {why}')
        steps = int(ck.split('_')[1][:-1]) * 1000
        name = f'v11_{br.lower()}_{steps // 1000}k'
        picks[name] = stem
        st = json.loads((d / 'v11_state.json').read_text())
        rec = next((c for c in st['checkpoints'] if c['checkpoint'] == ck), None)
        info[name] = {'branch': br, 'checkpoint': ck, 'steps': steps, 'stem': str(stem.relative_to(C11.PKG)), 'zip_sha256': C11.sha(str(stem) + '.zip'),
                      'state': 'complete' if (d / 'DONE.json').exists() else 'PARTIAL', 'evaluation': rec['verdict'] if rec else 'not monitor-evaluated',
                      'dev_score11': rec['score'] if rec else None, 'label': f'V11-{br} {steps // 1000}k'}
    out = root / 'exports' / stamp
    tmp = out / '.portable'
    env = VC.make_env(10.0)
    folders = {}
    for n, s in picks.items():
        folders[n] = tmp / n
        VC.build_portable(s, folders[n], env)
    ver = VC.verify(picks, folders, a.quick)
    stage = out / 'stage'
    shutil.copytree(C11.EXP / 'v11', stage / 'v11', ignore=shutil.ignore_patterns('__pycache__'))
    rr = stage / 'runs' / a.run
    rr.mkdir(parents=True)
    for f in ('config_used.json', 'parent.json'):
        shutil.copy2(root / f, rr / f)
    for n, s in picks.items():
        dst = rr / info[n]['branch'] / 'checkpoints'
        dst.mkdir(parents=True, exist_ok=True)
        for suf in ('.zip', '_vecnormalize.pkl', '_config.json'):
            shutil.copy2(str(s) + suf, dst / (s.name + suf))
    pc = stage / 'pi_check'
    for n, f in folders.items():
        shutil.copytree(f, pc / n)
    shutil.copy2(C11.HERE / 'verify_on_pi.py', pc / 'verify_on_pi.py')
    man = {'built': stamp, 'run': a.run, 'walkers': {n: {'label': i['label'], 'source_run': f"experiments/walk_v11/runs/{a.run}/{i['branch']}/checkpoints/{i['checkpoint']}.zip",
                                                         'model_sha256 (Pi logs this as policy.model_sha256)': i['zip_sha256'], 'steps': i['steps'], 'state': i['state'],
                                                         'evaluation': i['evaluation']} for n, i in info.items()}, 'files_sha256': {}}
    for p in sorted(stage.rglob('*')):
        if p.is_file():
            man['files_sha256'][str(p.relative_to(stage))] = C11.sha(p)
    (pc / 'MANIFEST.json').write_text(json.dumps(man, indent=1) + '\n')
    tgz = out / f'BlueBot_V11_Pi_inputs_{stamp}.tar.gz'
    with tarfile.open(tgz, 'w:gz') as tf:
        for p in sorted(stage.rglob('*')):
            tf.add(p, arcname=str(p.relative_to(stage)), recursive=False)
    shutil.copy2(pc / 'MANIFEST.json', out / 'MANIFEST.json')
    shutil.rmtree(stage)
    shutil.rmtree(tmp)
    with open(out / 'trial_log.csv', 'w') as f:
        f.write('order,walker,label,model_sha256_expected,surface,video_file,trial_id,walking_ticks,walking_s,stop_reason,attempt_kind,model_sha256_logged,notes\n')
        k = 0
        for n, i in info.items():
            for s in SURF:
                k += 1
                f.write(f"{k},{n},{i['label']},{i['zip_sha256']},{s},,,,,,,,\n")
    for n, i in info.items():
        (out / f'insights_{n}.txt').write_text(INS.format(label=i['label'], walker=n, sha=i['zip_sha256'][:12], date=time.strftime('%d %B %Y')))
    L = [f"# V11 physical comparison: {', '.join(i['label'] for i in info.values())} (run {a.run})", '', 'Prepared on the Mac. You install and operate the robot.', '',
         '| walker | checkpoint | state | dev score11 | zip sha256 (= Pi policy.model_sha256) | replay open loop | injected stops |', '|---|---|---|---|---|---|---|']
    for n, i in info.items():
        v = ver[n]
        L.append(f"| `{n}` | `{i['stem']}` | {i['state']} | {i['dev_score11']} | `{i['zip_sha256']}` | {v['replay']['open_loop_max_action_diff']:.1e} | "
                 f"{', '.join(s['stop'] for s in v['stops'].values())} |")
    L += ['', '**Mac:**', '```bash', 'cd ~/BlueBot-turning-20261127/BlueBot_models_20261123', f'scp {tgz.relative_to(C11.PKG)} leo@leos-pi.local:~/', '```',
          '**Pi:**', '```bash', 'mkdir -p ~/bluebot_v11_inputs', f'tar xzf ~/{tgz.name} -C ~/bluebot_v11_inputs', 'python3 ~/bluebot_v11_inputs/pi_check/verify_on_pi.py', '```',
          'Register the walkers with the floor launcher the same way as the V9 / V10 walkers (the launcher and its registry are only on the Pi), '
          'then confirm each walker on the fake bus (`--fake`) prints the expected `policy.model_sha256`.', '']
    for n, i in info.items():
        for s in SURF:
            L += [f"### {i['label']} on {s.replace('_', ' ')}", '**Pi:**', '```bash', './run robot_joint_reset',
                  f'python3 walk_from_home.py --walker {n} --enable-motion --floor-speed 0.025 --floor-seconds 20 --cover both --mass-kg 1.806 --surface {s}', '```', '']
    (out / 'TRIAL_PLAN.md').write_text('\n'.join(L) + '\n')
    print(f'export -> {out.relative_to(C11.PKG)}')
    for n, i in info.items():
        print(f"  {n}: {i['stem']} sha {i['zip_sha256'][:16]} {i['state']} | replay {ver[n]['replay']['open_loop_max_action_diff']:.1e}")


if __name__ == '__main__':
    main()
