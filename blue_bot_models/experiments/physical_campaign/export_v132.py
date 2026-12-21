#!/usr/bin/env python3
"""Export a V13.2 (walk_v13_2, train132) checkpoint as a V8-stack composite walker, MAC ONLY. Same arithmetic as export_walker.py
(v10_collect.build_portable + v10_collect.verify); the only difference: train132 saves no <stem>_config.json, because V13.2 trains the
parent's own V13Env / CL_straight config block unchanged (policy inputs unchanged; only reward shaping differs, env_v132.py docstring).
Verification therefore stages the checkpoint next to the PARENT's config (experiments/walk_v13_2/parent/checkpoint_4000k_config.json),
recorded as such in <walker>.verify.json and deploy_config.json.

    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python experiments/physical_campaign/export_v132.py v13_2_strait_6500k \
        experiments/walk_v13_2/runs/v132_strait_improved/best/v13_2_strait_improved_6500k "V13.2 strait improved, DEV-selected 6500k"

Refuses an existing destination; refuses unless base_norm / base_actor / startup_actor equal the deployed parent bundle v13_cl_str_4000k.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parents[2]
V13P = PKG / 'experiments' / 'walk_v13' / 'physical'
WORK = V13P / 'work'
WALKERS = V13P / 'pi_controller_ism330' / 'artifacts' / 'walkers'
REF = 'v13_cl_str_4000k'
PARENT_CFG = PKG / 'experiments' / 'walk_v13_2' / 'parent' / 'checkpoint_4000k_config.json'
sys.path.insert(0, str(PKG / 'experiments' / 'walk_v10' / 'physical'))
sys.path.insert(0, str(PKG / 'experiments' / 'walk_v10' / 'v10'))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    walker, stem, selection = sys.argv[1], PKG / sys.argv[2], sys.argv[3]
    dst = WALKERS / walker
    if dst.exists():
        raise SystemExit(f'{dst} exists - not overwriting')
    import pickle
    vn = pickle.loads(Path(str(stem) + '_vecnormalize.pkl').read_bytes())
    if vn.__dict__.get('norm_obs'):
        raise SystemExit('refused: checkpoint normalises its observations (the composite layout has no slot for it)')
    stage = WORK / f'{walker}_stage'
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    st = stage / 'ckpt'
    shutil.copy2(str(stem) + '.zip', str(st) + '.zip')
    shutil.copy2(str(stem) + '_vecnormalize.pkl', str(st) + '_vecnormalize.pkl')
    shutil.copy2(PARENT_CFG, str(st) + '_config.json')
    import v10_collect as V
    out = WORK / walker
    if out.exists():
        shutil.rmtree(out)
    env = V.make_env(10.0)
    npz = V.build_portable(st, out, env)
    for f in ('base_norm.npz', 'base_actor.npz', 'startup_actor.npz'):
        if sha(out / f) != sha(WALKERS / REF / f):
            raise SystemExit(f'{f} differs from the deployed {REF}')
    spec = json.loads((out / 'controller.json').read_text())
    ref_spec = json.loads((WALKERS / REF / 'controller.json').read_text())
    for k in ('type', 'formula', 'k_startup', 'k8', 'window_s', 'inputs'):
        if spec.get(k) != ref_spec.get(k):
            raise SystemExit(f'controller.json {k} differs from {REF}: {spec.get(k)} vs {ref_spec.get(k)}')
    spec.update(source_zip=str(Path(str(stem) + '.zip').relative_to(PKG)), source_zip_sha256=sha(str(stem) + '.zip'))
    (out / 'controller.json').write_text(json.dumps(spec, indent=1) + '\n')
    ver = V.verify({walker: st}, {walker: out}, quick=False)[walker]
    ver['npz'] = npz
    ver['config_note'] = f'train132 saves no config; verified with the parent config {PARENT_CFG.relative_to(PKG)} (V13.2 = parent V13Env / CL_straight block)'
    ver['source_stem'] = str(stem.relative_to(PKG))
    (WORK / f'{walker}.verify.json').write_text(json.dumps(ver, indent=1, default=float) + '\n')
    if ver['replay']['open_loop_max_action_diff'] > 1e-5:
        raise SystemExit(f"open-loop port check failed: {ver['replay']['open_loop_max_action_diff']}")
    shutil.copytree(out, dst)
    cfg = json.loads((WALKERS / REF / 'deploy_config.json').read_text())
    cfg.update(source_run=str(stem.relative_to(PKG)), model_sha256=sha(str(stem) + '.zip'),
               vecnormalize_sha256=sha(str(stem) + '_vecnormalize.pkl'), selection=selection, walker=walker)
    (dst / 'deploy_config.json').write_text(json.dumps(cfg, indent=1) + '\n')
    shutil.rmtree(stage)
    r = ver['replay']
    print(json.dumps({'walker': walker, 'zip_sha256': cfg['model_sha256'], 'open_loop_max_action_diff': r['open_loop_max_action_diff'],
                      'open_loop_max_e_diff': r['open_loop_max_e_diff'], 'closed_loop_ticks_identical': r['closed_loop_ticks_identical_to_1e-4_rad'],
                      'stops': ver['stops'], 'npz': npz}, indent=1, default=float))


if __name__ == '__main__':
    main()
