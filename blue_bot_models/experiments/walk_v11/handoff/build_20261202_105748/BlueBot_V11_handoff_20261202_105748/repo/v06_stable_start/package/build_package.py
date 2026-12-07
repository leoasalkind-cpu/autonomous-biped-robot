#!/usr/bin/env python3
"""Build the portable Blue Bot model package (READ-ONLY on every existing file; no training; nothing touches the Pi).

    .venv/bin/python v06_stable_start/package/build_package.py --zip ~/Downloads/BlueBot_models_20261123.zip --stage <scratch dir>
Contents (see the package README): repo/ (minimal mirrored project copy + the five models), portable/ (numpy exports, composite specs, test
vectors), calibration/, results/, env/, tools/, MANIFEST.json / MANIFEST.md / SHA256SUMS.txt.
"""
import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
V6 = HERE.parent
ROOT = V6.parent
for p in (str(ROOT), str(V6), str(V6 / 'a2'), str(V6 / 'b'), str(V6 / 'b3'), str(V6 / 'c'), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import v06_common  # noqa: E402,F401  (adds the experiment folders to the path)

NAME = 'BlueBot_models_20261123'
CK = 'runs_v2/{}/checkpoints/{}'
MODELS = {
    'goal_v2': dict(title='Goal V2', files=['runs_v2/walk_v2_goal2_5m/best_goal_policy/' + f for f in ('final_model.zip', 'vecnormalize.pkl', 'config_v2.json', 'curriculum.json', 'selection.json')],
                    kind='single', zip='runs_v2/walk_v2_goal2_5m/best_goal_policy/final_model.zip', pkl='runs_v2/walk_v2_goal2_5m/best_goal_policy/vecnormalize.pkl',
                    operating_mps=0.05, status='reference baseline (deployed earlier as deploy/walk_v2_goal2_pi)'),
    'v04a_500k': dict(title='V04-A 500K', files=[CK.format('v04_A_v2', 'checkpoint_500k') + s for s in ('.zip', '_vecnormalize.pkl', '_config.json', '_curriculum.json')],
                      kind='single', zip=CK.format('v04_A_v2', 'checkpoint_500k') + '.zip', pkl=CK.format('v04_A_v2', 'checkpoint_500k') + '_vecnormalize.pkl',
                      operating_mps=0.05, status='reference (V04 impact-robust; passed the V05 gate)'),
    'v05a_450k': dict(title='V05-A 450K', files=[CK.format('v05_A_cons', 'checkpoint_450k') + s for s in ('.zip', '_vecnormalize.pkl', '_config.json', '_curriculum.json')],
                      kind='single', zip=CK.format('v05_A_cons', 'checkpoint_450k') + '.zip', pkl=CK.format('v05_A_cons', 'checkpoint_450k') + '_vecnormalize.pkl',
                      operating_mps=0.065, status='promoted V05 model; FROZEN BASE of the V06 composites'),
    'v06a2_400k': dict(title='V06-A2 400K', files=[CK.format('v06_A2_startup', 'checkpoint_400k') + s for s in ('.zip', '_vecnormalize.pkl', '_config.json', '_v06.json')],
                       kind='composite', operating_mps=0.065, status='promoted (stable startup); its startup correction is FROZEN inside V06-B3-A',
                       parts={'base': 'v05a_450k', 'startup': CK.format('v06_A2_startup', 'checkpoint_400k') + '.zip'}),
    'v06b3a_300k': dict(title='V06-B3-A 300K', files=[CK.format('v06_B3_A', 'checkpoint_300k') + s for s in ('.zip', '_vecnormalize.pkl', '_config.json', '_b3.json')],
                        kind='composite', operating_mps=0.070, status='BEST PROMOTED SIMULATION MODEL (passed all 10 mastery criteria at 0.070 m/s on the V06-B3 locked final)',
                        parts={'base': 'v05a_450k', 'startup': CK.format('v06_A2_startup', 'checkpoint_400k') + '.zip', 'cruise': CK.format('v06_B3_A', 'checkpoint_300k') + '.zip'}),
}
CODE_DIRS = ['blue_bot_rl', 'juan_imitation', 'ss10m_exp', 'startup_stability_exp', 'v03_balance_juan', 'v04_impact_robust', 'v05_safe_acceleration', 'v06_stable_start', 'scripts']
TOP_FILES = ['README.md', 'README_V2.md', 'README_MAC.md', 'requirements.txt', 'requirements-mac.txt', 'requirements-lock.txt', 'run_mac.sh']
RESULTS = {
    'V04_review': 'v04_impact_robust/results/review_20261122_125827', 'V05_review': 'v05_safe_acceleration/results/review_20261122_144607',
    'V06A_review_failed': 'v06_stable_start/results/review_20261122_174443', 'V06A2_review': 'v06_stable_start/results/review_A2_20261122_191956',
    'V06B2_review': 'v06_stable_start/results/review_B2_20261122_203907', 'V06B3_review': 'v06_stable_start/results/review_B3_20261123_000843',
    'V06C_review_NOT_PROMOTED': 'v06_stable_start/results/review_C_20261123_032301'}
EXTRA_RESULTS = ['v06_stable_start/results/pm_b2.md', 'v06_stable_start/results/pm_b2_tables.md', 'v06_stable_start/results/diag_a2.md', 'v06_stable_start/results/diag_startup.md',
                 'v06_stable_start/results/FINAL_LOCK_B3.json', 'v06_stable_start/results/FINAL_LOCK_C.json']
DEPLOY = 'deploy/walk_v2_goal2_imu_bus_stage'


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def cp(src_rel, dst_root, dst_rel=None):
    s = ROOT / src_rel
    d = dst_root / (dst_rel or src_rel)
    d.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(s, d)
    return d


def copy_code(repo):
    n = 0
    for d in CODE_DIRS:
        for p in (ROOT / d).rglob('*'):
            rel = p.relative_to(ROOT)
            if '__pycache__' in rel.parts or 'results' in rel.parts or p.is_dir():
                continue
            if p.suffix in ('.py', '.sh') or p.name.startswith('README'):
                cp(str(rel), repo); n += 1
    for p in (ROOT / 'models').rglob('*'):
        if p.is_file() and '__pycache__' not in p.parts:
            cp(str(p.relative_to(ROOT)), repo); n += 1
    for f in TOP_FILES:
        if (ROOT / f).exists():
            cp(f, repo); n += 1
    for p in (ROOT / DEPLOY).rglob('*'):
        rel = p.relative_to(ROOT)
        if p.is_dir() or '__pycache__' in rel.parts or 'logs' in rel.parts or p.name in ('hardware_config.json', 'imu_calibration.json', 'hardware_config.json.bak'):
            continue
        cp(str(rel), repo); n += 1
    return n


def export_actor(zip_path, pkl_path, out_npz):
    """SB3 actor -> numpy npz in the Pi deploy format (deploy/.../bluebot_deploy/actor.py). Modules without observation normalisation get
    an identity normaliser (mean 0, var 1, eps 0, no clipping)."""
    import pickle
    from stable_baselines3 import PPO
    model = PPO.load(str(zip_path), device='cpu')
    pol = model.policy
    A = int(model.policy_kwargs['actor_obs_dim'])
    lin = [m for m in pol.mlp_extractor.policy_net if hasattr(m, 'weight')] + [pol.action_net]
    w = {}
    for i, layer in enumerate(lin):
        W = layer.weight.detach().numpy().astype(np.float64)
        w[f'W{i}'] = W[:, :A] if i == 0 else W
        w[f'b{i}'] = layer.bias.detach().numpy().astype(np.float64)
    norm = None
    if pkl_path is not None:
        vn = pickle.load(open(pkl_path, 'rb'))
        if getattr(vn, 'norm_obs', True):
            norm = (vn.obs_rms.mean[:A], vn.obs_rms.var[:A], float(vn.clip_obs), float(vn.epsilon))
    if norm is None:
        norm = (np.zeros(A), np.ones(A), 1e12, 0.0)
    perm, sign = pol.obs_perm.cpu().numpy()[:A], pol.obs_sign.cpu().numpy()[:A]
    if np.any(perm >= A):
        raise ValueError('mirror permutation leaves the actor inputs')
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_npz, **w, obs_mean=norm[0], obs_var=norm[1], clip_obs=np.array(norm[2]), epsilon=np.array(norm[3]), obs_perm=perm, obs_sign=sign,
             act_perm=pol.act_perm.cpu().numpy(), act_sign=pol.act_sign.cpu().numpy(), mirror=np.array(bool(pol.mirror)), n_layers=np.array(len(lin)),
             actor_obs_dim=np.array(A))
    return {'actor_obs_dim': A, 'layers': [list(w[f'W{i}'].shape) for i in range(len(lin))], 'normalised': pkl_path is not None and norm[2] < 1e11,
            'mirror': bool(pol.mirror), 'std': float(np.exp(pol.log_std.detach().numpy()).mean())}


def record_vectors(name, m, seconds=10.0, cmd=None):
    """simulate one robot-start nominal episode with the ORIGINAL SB3 controller; store raw observations, controller time and actions."""
    import v06_common as C
    import v06_startup as S
    import b_common as B
    from blue_bot_rl.v2 import gait_lab as G
    v = cmd or m['operating_mps']
    env, obs, cfg_d = C.make(dict(ref='v2', cell='nominal', seed=0, seconds=seconds + 1.0, start='robot', target=v))
    env._max_steps = int(round((seconds + 1.0) / env.dt))
    if name == 'v06a2_400k':
        spec = B.a2_spec()
        base_model, vn = G.load_policy((spec[2], spec[3]), cfg_d)
        base = S.FrozenBase.__new__(S.FrozenBase); base.model, base.vn = base_model, vn
        model = S.Composite(base, S.StartupModule(spec[1]), lambda: env.episode.t, S.spec_k(spec))
    elif name == 'v06b3a_300k':
        model, vn = B.load_b(B.b_spec(str(ROOT / m['parts']['cruise'])), G.load_policy, cfg_d, lambda: env.episode.t)
    else:
        model, vn = G.load_policy((str(ROOT / m['zip']), str(ROOT / m['pkl'])) if name != 'goal_v2' else str(ROOT / 'runs_v2/walk_v2_goal2_5m/best_goal_policy'), cfg_d)
    O, Tt, Aa = [], [], []
    for _ in range(int(round(seconds / env.dt))):
        t = env.episode.t
        a = model.predict(vn.normalize_obs(obs[None]), deterministic=True)[0][0]
        O.append(np.array(obs, np.float64)); Tt.append(t); Aa.append(np.array(a, np.float64))
        obs, _, term, trunc, _ = env.step(a)
        if term or trunc:
            break
    return np.array(O), np.array(Tt), np.array(Aa), v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--zip', required=True)
    ap.add_argument('--stage', required=True)
    a = ap.parse_args()
    zpath = Path(a.zip).expanduser().resolve()
    if zpath.exists():
        raise SystemExit(f'{zpath} exists - refusing to overwrite')
    stage = Path(a.stage).resolve()
    if stage.exists():
        shutil.rmtree(stage)
    pkg = stage / NAME
    repo = pkg / 'repo'
    t0 = time.time()
    n_code = copy_code(repo)
    print(f'code: {n_code} files', flush=True)
    # models at their original relative paths
    for nm, m in MODELS.items():
        for f in m['files']:
            cp(f, repo)
    # V06A_PASSED.json (relocated by tools/relocate.py after extraction)
    P = json.loads((V6 / 'results' / 'V06A_PASSED.json').read_text())
    tmpl = {**P, 'review': 'see results/V06A2_review', 'run': '{ROOT}/runs_v2/v06_A2_startup', 'module_zip': '{ROOT}/' + MODELS['v06b3a_300k']['parts']['startup'],
            'spec': ['v06', '{ROOT}/' + MODELS['v06b3a_300k']['parts']['startup'], '{ROOT}/' + MODELS['v05a_450k']['zip'], '{ROOT}/' + MODELS['v05a_450k']['pkl'], P['spec'][4]]}
    (repo / 'v06_stable_start' / 'results').mkdir(parents=True, exist_ok=True)
    (repo / 'v06_stable_start' / 'results' / 'V06A_PASSED.template.json').write_text(json.dumps(tmpl, indent=1))
    # portable exports + composite specs + test vectors
    port = pkg / 'portable'
    exports = {}
    for nm, m in MODELS.items():
        if m['kind'] == 'single':
            exports[nm] = {'base': export_actor(ROOT / m['zip'], ROOT / m['pkl'], port / nm / 'actor.npz')}
            comp = {'type': 'single', 'actor': 'actor.npz', 'actor_obs_dim': exports[nm]['base']['actor_obs_dim']}
        else:
            base = MODELS[m['parts']['base']]
            e = {'base': export_actor(ROOT / base['zip'], ROOT / base['pkl'], port / nm / 'base_actor.npz'),
                 'startup': export_actor(ROOT / m['parts']['startup'], None, port / nm / 'startup_actor.npz')}
            comp = {'type': 'composite', 'base_actor': 'base_actor.npz', 'startup_actor': 'startup_actor.npz', 'startup_k': 1.0, 'window_s': [1.5, 2.5],
                    'n_base_actor': 106, 'formula': 'a = clip(a_base + K_s*w(t)*delta' + (' + K_c*(1-w(t))*rho' if 'cruise' in m['parts'] else '') + ', -1, 1)'}
            if 'cruise' in m['parts']:
                e['cruise'] = export_actor(ROOT / m['parts']['cruise'], None, port / nm / 'cruise_actor.npz')
                comp.update({'cruise_actor': 'cruise_actor.npz', 'cruise_k': 1.0})
            exports[nm] = e
        comp['operating_mps'] = m['operating_mps']
        (port / nm / 'controller.json').write_text(json.dumps(comp, indent=1))
        O, Tt, Aa, v = record_vectors(nm, m)
        np.savez_compressed(port / nm / 'test_vectors.npz', obs=O, t=Tt, action_sb3=Aa, command_mps=np.array(v))
        print(f'{nm}: exported, {len(O)} test steps', flush=True)
    shutil.copy2(HERE / 'bluebot_portable.py', port / 'bluebot_portable.py')
    # calibration references
    cal = pkg / 'calibration'
    cp('models/blue_bot_mujoco_calibration_model_verified.json', cal, 'blue_bot_mujoco_calibration_model_verified.json')
    cp(DEPLOY + '/hardware_config.json', cal, 'hardware_config.REFERENCE_COPY.json')
    for f in ('artifacts/deploy_config.json', 'floor_limits.json', 'recovery_limits.json'):
        cp(f'{DEPLOY}/{f}', cal, Path(f).name)
    # results
    res = pkg / 'results'
    for key, d in RESULTS.items():
        for f in ('REVIEW.md', 'review.json'):
            if (ROOT / d / f).exists():
                cp(f'{d}/{f}', res, f'{key}/{f}')
    vid = 'v06_stable_start/results/review_B3_20261123_000843/video_robot/startup_3s_0.25x.mp4'
    cp(vid, res, 'V06B3_review/video_robot_startup_3s_0.25x.mp4')
    for f in EXTRA_RESULTS:
        if (ROOT / f).exists():
            cp(f, res, Path(f).name)
    for f in ('runs_v2/v06_C_accel/DONE.json', 'runs_v2/v06_C_accel/c_state.json', 'runs_v2/v06_C_accel/mastered/INDEX.json'):
        cp(f, res, 'V06C_run_NOT_PROMOTED/' + Path(f).name)
    for p in (ROOT / 'model_registry').glob('*'):
        cp(str(p.relative_to(ROOT)), res, 'model_registry/' + p.name)
    # environment
    env = pkg / 'env'
    env.mkdir(parents=True)
    frz = subprocess.run([str(ROOT / '.venv' / 'bin' / 'python'), '-m', 'pip', 'freeze'], capture_output=True, text=True).stdout
    (env / 'pip_freeze.txt').write_text(frz)
    (env / 'platform.json').write_text(json.dumps({'python': sys.version, 'platform': platform.platform(), 'machine': platform.machine(), 'built': time.strftime('%Y-%m-%d %H:%M:%S')}, indent=1))
    for f in ('requirements-lock.txt', 'requirements-mac.txt', 'requirements.txt'):
        if (ROOT / f).exists():
            cp(f, env, f)
    # tools
    for f in ('verify_package.py', 'relocate.py'):
        shutil.copy2(HERE / f, pkg / 'tools' / f) if (pkg / 'tools').exists() else ((pkg / 'tools').mkdir(), shutil.copy2(HERE / f, pkg / 'tools' / f))
    # manifest
    perf = performance()
    man = {'package': NAME, 'built': time.strftime('%Y-%m-%d %H:%M:%S'), 'simulation_only_results': True, 'models': {}, 'not_promoted': {
        'V06-C 0.075': 'overnight progressive acceleration plateaued at 600K steps without mastering 0.075 m/s; NO checkpoint of it is included or promoted. '
                       'Results only: results/V06C_review_NOT_PROMOTED/, results/V06C_run_NOT_PROMOTED/.'}}
    for nm, m in MODELS.items():
        files = {f: sha(repo / f) for f in m['files']}
        deps = {}
        if m['kind'] == 'composite':
            deps = {'frozen_base': {'model': m['parts']['base'], 'files': {f: sha(repo / f) for f in MODELS[m['parts']['base']]['files']}}}
            if 'cruise' in m['parts']:
                deps['frozen_startup'] = {'model': 'v06a2_400k', 'files': {f: sha(repo / f) for f in MODELS['v06a2_400k']['files']}}
        man['models'][nm] = {'title': m['title'], 'status': m['status'], 'kind': m['kind'], 'operating_command_mps': m['operating_mps'],
                             'source_checkpoint': m.get('zip') or m['parts'].get('cruise') or m['parts'].get('startup'), 'files_sha256': files, 'dependencies': deps,
                             'portable': {f.name: sha(f) for f in sorted((port / nm).glob('*'))}, 'export_info': exports[nm], 'measured_simulation': perf.get(nm, {})}
    (pkg / 'MANIFEST.json').write_text(json.dumps(man, indent=1, default=float))
    (pkg / 'MANIFEST.md').write_text(manifest_md(man))
    shutil.copy2(HERE / 'PACKAGE_README.md', pkg / 'README.md')
    lines = []
    for p in sorted(pkg.rglob('*')):
        if p.is_file() and p.name != 'SHA256SUMS.txt':
            lines.append(f'{sha(p)}  {p.relative_to(pkg)}')
    (pkg / 'SHA256SUMS.txt').write_text('\n'.join(lines) + '\n')
    # zip
    with zipfile.ZipFile(zpath, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in sorted(pkg.rglob('*')):
            if p.is_file():
                z.write(p, p.relative_to(stage))
    print(f'package -> {zpath} ({zpath.stat().st_size / 1e6:.1f} MB, {len(lines) + 1} files) in {time.time() - t0:.0f} s', flush=True)


def performance():
    """measured simulation results from the LOCKED finals (paired, 40 seeds per goal cell, both start protocols)."""
    keys = ['cruise_mps', 'cruise_ratio', 'unsafe_goal', 'unsafe_stiffslow3', 'unsafe_late', 'broke_rate', 'hard25_per_td', 'peak_p99_bw', 'ds_med_ms',
            'st_surge_mm_06', 'st_pitch_max', 'ho_rate_p_peak', 'step_len_mm', 'cadence_steps_s', 'reached_1m', 'time_to_1m_s', 'speed_ratio_p99', 'tau_ratio_p99']
    b3 = json.loads((ROOT / RESULTS['V06B3_review'] / 'review.json').read_text())['final']
    v5 = json.loads((ROOT / RESULTS['V05_review'] / 'review.json').read_text())['final']
    pick = lambda S_, k: {x: S_[k][x] for x in keys if x in S_[k]}
    out = {}
    src = 'V06-B3 locked final (V06B3_FINAL seeds, 40 / goal cell)'
    for nm, k, v in (('goal_v2', 'goal_v2@0.050', 0.05), ('v06a2_400k', 'v06a2@0.065', 0.065), ('v06b3a_300k', 'A@0.070', 0.070)):
        out[nm] = {f'{src}, command {v:.3f}': {p: pick(b3[p], k) for p in ('legacy', 'robot')}}
    for nm, k in (('goal_v2', 'goal_v2@0.070'), ('v04a_500k', 'v04a_500k@0.070'), ('v05a_450k', 'v05a_450k@0.070'), ('v06a2_400k', 'v06a2@0.070')):
        out.setdefault(nm, {})[f'{src}, command 0.070 (matched comparison)'] = {p: pick(b3[p], k) for p in ('legacy', 'robot')}
    for nm, (t, k) in (('v04a_500k', ('0.050', 'v04a_500k')), ('v05a_450k', ('0.065', 'V05-A_cons'))):
        out[nm]['V05 locked final (V05_FINAL seeds, 40 / cell, legacy start), command ' + t] = {x: v5[t][k][x] for x in keys + ['unsafe_all'] if x in v5[t][k]}
    return out


def manifest_md(man):
    L = [f"# {man['package']} - manifest\n", f"Built {man['built']}. Simulation results only (no physical validation yet).\n",
         '| model | status | kind | operating command | source checkpoint |', '|---|---|---|---|---|']
    for nm, m in man['models'].items():
        L.append(f"| **{m['title']}** (`{nm}`) | {m['status']} | {m['kind']} | {m['operating_command_mps']:.3f} m/s | `{m['source_checkpoint']}` |")
    L.append(f"\n**Not promoted:** {man['not_promoted']['V06-C 0.075']}\n")
    for nm, m in man['models'].items():
        L += [f"\n## {m['title']} (`{nm}`)\n", f"Status: {m['status']}.\n", '| file (repo/...) | sha256 |', '|---|---|']
        L += [f'| `{f}` | `{h}` |' for f, h in m['files_sha256'].items()]
        for dk, dv in m['dependencies'].items():
            L += [f"\nDependency **{dk}** = `{dv['model']}`:\n", '| file | sha256 |', '|---|---|'] + [f'| `{f}` | `{h}` |' for f, h in dv['files'].items()]
        L += ['\nPortable export (portable/' + nm + '/):\n', '| file | sha256 |', '|---|---|'] + [f'| `{f}` | `{h}` |' for f, h in m['portable'].items()]
        for src, d in m['measured_simulation'].items():
            L.append(f'\nMeasured ({src}):\n')
            rows = d if 'legacy' in d else {'legacy': d}
            keys = sorted({k for v in rows.values() for k in v})
            L += ['| metric | ' + ' | '.join(rows) + ' |', '|' + '---|' * (len(rows) + 1)]
            L += [f'| {k} | ' + ' | '.join(f"{rows[p].get(k, float('nan')):.4f}" for p in rows) + ' |' for k in keys]
    return '\n'.join(L) + '\n'


if __name__ == '__main__':
    main()
