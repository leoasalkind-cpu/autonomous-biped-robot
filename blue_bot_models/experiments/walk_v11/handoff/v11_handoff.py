#!/usr/bin/env python3
"""Portable V11 handoff bundle for a MacBook (Mac mini build; simulation + offline checks only; nothing touches the robot).

    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python experiments/walk_v11/handoff/v11_handoff.py --wheels <dir> --python <cpython tar.gz> [--workers 8]

Source of truth: experiments/walk_v11/runs/overnight_p_v9b_6500k__p_v10b_6000k/final.json (evaluated policies) + lineage.json (shared A).
Builds experiments/walk_v11/handoff/build_<stamp>/BlueBot_V11_handoff_<stamp>/ and zips it to ~/Desktop/BlueBot_V11_handoff_<stamp>.zip.
Every checkpoint is stored ONCE at its repo-relative path (aliases in models.json); the frozen V05-A / V06-A2 stack once; the NumPy
base / startup actors and the observation normaliser once (pi/pi_check/_shared); the Pi tarball is rebuilt deterministically on the
MacBook by tools/make_pi_inputs.py (its expected sha256 is recorded here and checked there).
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import shutil
import sys
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
PKG = EXP.parents[1]
OVER = EXP / 'runs' / 'overnight_p_v9b_6500k__p_v10b_6000k'
TOOLS = HERE / 'bundle_tools'
STORED = ('.whl', '.zip', '.gz', '.mp4', '.npz', '.pth')

CODE_DIRS = ['repo/blue_bot_rl', 'repo/juan_imitation', 'repo/ss10m_exp', 'repo/startup_stability_exp', 'repo/v03_balance_juan',
             'repo/v04_impact_robust', 'repo/v05_safe_acceleration', 'repo/v06_stable_start', 'experiments/walk_v8/v8', 'experiments/walk_v9/v9',
             'experiments/walk_v10/v10', 'experiments/walk_v10/physical', 'experiments/walk_v11/v11']
DATA_FILES = ['repo/models', 'repo/runs_v2/v05_A_cons/checkpoints', 'repo/runs_v2/v06_A2_startup/checkpoints',
              'repo/requirements-mac.txt', 'repo/requirements-lock.txt', 'repo/README_MAC.md',
              'experiments/walk_v9/runs/v9_D/checkpoints/checkpoint_2000k_config.json', 'experiments/walk_v8/results/stub_juan_cycle_a.json',
              'experiments/walk_v9/config9.json', 'experiments/walk_v10/config10.json', 'experiments/walk_v11/config11.json',
              'experiments/walk_v11/README.md', 'experiments/walk_v11/run_v11.sh', 'experiments/walk_v11/run_overnight.sh']
RUN_META = ['config_used.json', 'parent.json', 'budget.json', 'select_A.json', 'select_A_eval.md', 'select_B.json']
BRANCH_META = ['best.json', 'DONE.json', 'lineage.json', 'v11_state.json', 'config_v2.json', 'monitor.csv']


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def models():
    fin = json.loads((OVER / 'final.json').read_text())
    lin = json.loads((OVER / 'lineage.json').read_text())
    uniq, alias = {}, {}
    for key, p in fin['policies'].items():
        lab, br = key.split(':')
        stem = p['stem'][:-4]
        run = fin['runs'][fin['labels'].index(lab)]
        short = f"{lab.lower()}_{'shared_a' if br == 'A' else br.lower()}"
        ck = Path(stem).name
        if br == 'parent':
            walker = {'V9B': 'v9_b_6500k', 'V10B': 'v10_b_6000k'}[lab]
        else:
            walker = f"v11_{lab.lower()}_{Path(stem).parts[-3].lower()}_{ck.split('_')[1]}"
        if stem not in uniq:
            uniq[stem] = {'walker': walker, 'stem': stem, 'run': run, 'label_set': [], 'zip_sha256': p['sha256'], 'how': []}
        uniq[stem]['label_set'].append(key)
        uniq[stem]['how'].append(p['how'])
        alias[short] = {'policy_key': key, 'stem': stem, 'walker': uniq[stem]['walker'], 'run': run, 'how': p['how']}
    for lab, x in lin.items():                       # shared A that equals another evaluated checkpoint (V10B: A25@2000k = B2's init)
        short = f'{lab.lower()}_shared_a'
        stem = x['select_A']['stem']
        if short not in alias and stem in uniq:
            k = uniq[stem]['label_set'][0]
            alias[short] = {'policy_key': k, 'stem': stem, 'walker': uniq[stem]['walker'], 'run': uniq[stem]['run'], 'how': f"shared A {x['select_A']['choice']} (= {k})"}
    return fin, lin, uniq, alias


def _verify_worker(job):
    """runs in a fresh process: NumPy port + SB3-vs-NumPy replay + determinism for one checkpoint."""
    import os
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    sys.path.insert(0, str(PKG / 'experiments' / 'walk_v10' / 'physical'))
    import numpy as np
    import torch as th
    th.set_num_threads(1)
    import v10_collect as VC
    from stable_baselines3 import PPO
    name, stem, folder = job['walker'], Path(job['stem_abs']), Path(job['folder'])
    env = VC.make_env(10.0)
    VC.build_portable(stem, folder, env)
    ver = VC.verify({name: stem}, {name: folder}, quick=False)[name]
    env20 = VC.make_env(20.0)
    pol = PPO.load(str(stem) + '.zip', device='cpu')
    sd = VC.PHYS_SEED + 950
    r1, _ = VC.rollout(env20, pol=pol, seed=sd, mu=0.9)
    r2, _ = VC.rollout(env20, pol=pol, seed=sd, mu=0.9)
    n = min(len(r1), len(r2))
    ver['determinism'] = {'ticks': [len(r1), len(r2)], 'max_action_diff_same_seed_twice': float(max(np.abs(r1[i]['a'] - r2[i]['a']).max() for i in range(n))),
                          'max_target_diff': float(max(np.abs(r1[i]['target'] - r2[i]['target']).max() for i in range(n)))}
    npc = VC.NpComposite(folder)
    tv = np.load(folder / 'test_vectors.npz')
    a1 = np.array([npc.act(r, t)[0] for r, t in zip(tv['raw'], tv['t'])])
    a2 = np.array([npc.act(r, t)[0] for r, t in zip(tv['raw'], tv['t'])])
    ver['numpy_replay'] = {'vectors': int(len(tv['t'])), 'max_diff_vs_sb3': float(np.abs(a1 - tv['a']).max()), 'repeat_identical': bool(np.array_equal(a1, a2))}
    return name, ver


def copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def copy_tree(rel, root, py_only):
    src = PKG / rel
    if src.is_file():
        copy(src, root / rel)
        return
    for p in sorted(src.rglob('*')):
        if p.is_file() and '__pycache__' not in p.parts and (not py_only or p.suffix in ('.py', '.json', '.md', '.sh', '.txt')):
            if py_only and p.stat().st_size > 2_000_000:
                continue
            copy(p, root / p.relative_to(PKG))


def summary_row(fin, key):
    s = fin['summary'][key]['20s']['both']
    g = lambda k: s.get(k)
    return {'n_episodes_20s': g('n'), 'score11': g('score11'), 'stopped': g('stopped'), 'travel_m': g('travel_m'), 'slip_rate_mmps': g('slip_rate'),
            'drag_share': g('drag_share'), 'clear_med_mm_L': g('clear_med_mm_L'), 'clear_med_mm_R': g('clear_med_mm_R'), 'hit25_L': g('hit25_L'),
            'hit25_R': g('hit25_R'), 'kick_drag_L': g('kick_drag_L'), 'kick_drag_R': g('kick_drag_R'), 'xt_final_abs_m': g('xt_final_abs_m'),
            'width_ratio_L': g('width_ratio_L'), 'width_ratio_R': g('width_ratio_R'), 'frontal_deg_L': g('frontal_deg_L'), 'frontal_deg_R': g('frontal_deg_R'),
            'bilateral': g('bilateral'), 'ret_success': g('ret_success')}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--wheels', required=True)
    ap.add_argument('--python', required=True, help='python-build-standalone cpython-3.12 aarch64-apple-darwin install_only tar.gz')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--stamp', default=time.strftime('%Y%m%d_%H%M%S'))
    ap.add_argument('--desktop', default=str(Path.home() / 'Desktop'))
    a = ap.parse_args()
    t0 = time.time()
    name = f'BlueBot_V11_handoff_{a.stamp}'
    build = HERE / f'build_{a.stamp}'
    root = build / name
    if root.exists():
        raise SystemExit(f'{root} exists')
    root.mkdir(parents=True)
    fin, lin, uniq, alias = models()
    print(f'{len(uniq)} unique checkpoints, {len(alias)} model names', flush=True)

    # 1 code + frozen stack + run metadata + overnight results
    for rel in CODE_DIRS:
        copy_tree(rel, root, py_only=True)
    for rel in DATA_FILES:
        if (PKG / rel).exists():
            copy_tree(rel, root, py_only=False)
    for run in fin['runs']:
        rr = EXP / 'runs' / run
        for f in RUN_META:
            if (rr / f).exists():
                copy(rr / f, root / (rr / f).relative_to(PKG))
        for br in ('A25', 'A50', 'B1', 'B2', 'C1', 'C2'):
            for f in BRANCH_META:
                if (rr / br / f).exists():
                    copy(rr / br / f, root / (rr / br / f).relative_to(PKG))
    for p in sorted(OVER.rglob('*')):
        if p.is_file() and p.name != 'rows.json':
            copy(p, root / p.relative_to(PKG))
    for stem in uniq:
        for suf in ('.zip', '_vecnormalize.pkl', '_config.json'):
            copy(PKG / (stem + suf), root / (stem + suf))
    for f in sorted((HERE / 'bundle_tools').rglob('*')):
        if f.is_file():
            rel = f.relative_to(HERE / 'bundle_tools')
            copy(f, root / rel)
    for f in ('setup_mac.sh', 'sim.sh'):
        (root / f).chmod(0o755)
    (root / 'wheels').mkdir()
    for w in sorted(Path(a.wheels).glob('*.whl')):
        copy(w, root / 'wheels' / w.name)
    copy(Path(a.python), root / 'runtime' / Path(a.python).name)
    print(f'[1] files copied ({round(time.time() - t0)} s)', flush=True)

    # 2 NumPy actors + replay verification (parallel, one fresh process per checkpoint)
    pc = root / 'pi' / 'pi_check'
    tmp = build / 'actors_full'
    jobs = [{'walker': u['walker'], 'stem_abs': str(PKG / stem), 'folder': str(tmp / u['walker'])} for stem, u in uniq.items()]
    ctx = mp.get_context('spawn')
    with ctx.Pool(min(a.workers, len(jobs))) as pool:
        ver = dict(pool.map(_verify_worker, jobs, chunksize=1))
    (build / 'verify.json').write_text(json.dumps(ver, indent=1, default=float) + '\n')
    shared = {}
    for j in jobs:
        f = Path(j['folder'])
        for n in ('base_norm.npz', 'base_actor.npz', 'startup_actor.npz'):
            h = sha(f / n)
            if shared.setdefault(n, h) != h:
                raise SystemExit(f'{n} differs between walkers ({j["walker"]}): not a shared asset')
        dst = pc / j['walker']
        dst.mkdir(parents=True)
        for n in ('controller.json', 'residual_actor.npz', 'test_vectors.npz'):
            copy(f / n, dst / n)
    for n in shared:
        copy(Path(jobs[0]['folder']) / n, pc / '_shared' / n)
    copy(EXP / 'v11' / 'verify_on_pi.py', pc / 'verify_on_pi.py')
    print(f'[2] actors built + verified ({round(time.time() - t0)} s)', flush=True)

    # 3 manifests
    walkers = {}
    for stem, u in uniq.items():
        w = u['walker']
        v = ver[w]
        walkers[w] = {'label': ' / '.join(u['label_set']), 'source_run': stem + '.zip', 'model_sha256 (Pi logs this as policy.model_sha256)': u['zip_sha256'],
                      'vecnormalize_sha256': sha(PKG / (stem + '_vecnormalize.pkl')), 'config_sha256': sha(PKG / (stem + '_config.json')),
                      'residual_actor_sha256': sha(pc / w / 'residual_actor.npz'), 'test_vectors_sha256': sha(pc / w / 'test_vectors.npz'),
                      'run': u['run'], 'how': u['how'],
                      'replay': {'open_loop_max_action_diff': v['replay']['open_loop_max_action_diff'],
                                 'closed_loop_ticks_identical_to_1e-4_rad': v['replay']['closed_loop_ticks_identical_to_1e-4_rad'],
                                 'control_sb3_vs_sb3_plus_1e-7_noise_ticks_identical': v['replay']['control_sb3_vs_sb3_plus_1e-7_noise_ticks_identical'],
                                 'numpy_vs_sb3_test_vectors': v['numpy_replay'], 'sb3_same_seed_twice': v['determinism']},
                      'tracking_max_abs_deg': v['tracking_deg']['max_abs'], 'injected_stops': {k: s['stop'] for k, s in v['stops'].items()}}
    names = {}
    for short, al in alias.items():
        names[short] = dict(al)
        names[short]['final_20s_both_grips'] = summary_row(fin, al['policy_key']) if al['policy_key'] in fin['summary'] else None
    man = {'built': a.stamp, 'source': str(OVER.relative_to(PKG)), 'shared_actor_files_sha256': shared,
           'frozen_stack_sha256': {str(p.relative_to(root)): sha(p) for p in sorted((root / 'repo' / 'runs_v2').rglob('*')) if p.is_file()},
           'names': names, 'walkers': walkers}
    (root / 'models.json').write_text(json.dumps(man, indent=1, default=float) + '\n')
    pim = {'built': a.stamp, 'runs': fin['runs'], 'walkers': {w: {k: x[k] for k in ('label', 'source_run', 'model_sha256 (Pi logs this as policy.model_sha256)')}
                                                             for w, x in walkers.items()}}
    (root / 'pi' / 'walkers.json').write_text(json.dumps(pim, indent=1) + '\n')
    # deterministic Pi tarball: build it here once with the bundle's own tool and record its sha256
    sys.path.insert(0, str(root / 'tools'))
    import make_pi_inputs as MPI
    tgz, info = MPI.build(root, build / 'pi_tar_check')
    man['pi_inputs'] = {'file': tgz.name, 'sha256': sha(tgz), 'files': info['n_files'], 'verify_on_pi_here': info.get('verify')}
    if info['verify']['exit'] != 0:
        raise SystemExit('offline Pi check FAILED: ' + '\n'.join(info['verify']['output']))
    shutil.move(str(tgz), build / tgz.name)          # not shipped twice: tools/make_pi_inputs.py rebuilds it byte-identically
    (root / 'models.json').write_text(json.dumps(man, indent=1, default=float) + '\n')
    import write_docs as WD
    WD.write(root, man, fin, lin)
    print(f'[3] manifests + docs; Pi tar {tgz.name} sha {man["pi_inputs"]["sha256"][:16]} ({round(time.time() - t0)} s)', flush=True)

    # 4 checksums + zip
    sums = []
    for p in sorted(root.rglob('*')):
        if p.is_file() and p.name != 'SHA256SUMS.txt':
            sums.append(f'{sha(p)}  {p.relative_to(root)}')
    (root / 'SHA256SUMS.txt').write_text('\n'.join(sums) + '\n')
    zp = Path(a.desktop) / f'{name}.zip'
    part = zp.with_suffix('.zip.part')
    with zipfile.ZipFile(part, 'w', allowZip64=True) as z:
        for p in sorted(root.rglob('*')):
            if p.is_file():
                arc = f'{name}/{p.relative_to(root)}'
                zi = zipfile.ZipInfo(arc, date_time=time.localtime(p.stat().st_mtime)[:6])
                zi.external_attr = ((0o755 if p.stat().st_mode & 0o111 else 0o644) | 0o100000) << 16
                zi.compress_type = zipfile.ZIP_STORED if p.suffix in STORED else zipfile.ZIP_DEFLATED
                with open(p, 'rb') as fh:
                    z.writestr(zi, fh.read())
    part.rename(zp)
    print(f'[4] {zp} {zp.stat().st_size / 1e6:.1f} MB sha256 {sha(zp)} ({round(time.time() - t0)} s)', flush=True)


if __name__ == '__main__':
    main()
