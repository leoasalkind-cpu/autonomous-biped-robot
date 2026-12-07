#!/usr/bin/env python3
"""Export the V18 lift pilot L_ref13 checkpoint_1000k as Pi walker v18_lref13_1000k. MAC ONLY.

    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python experiments/physical_campaign/export_lift_walker.py

Identity: checkpoint zip / vecnormalize sha256, parent (run_info loaded_from = V14 Lane B checkpoint_13000k, the deployed v14_b_clr_13000k).
Environment: the training env (LiftEnv18, lift_pilot_20261205 config, arm L_ref13). Its controller configuration must equal the shared
deploy_config except reference_params.lift_m (13 mm). Bundle: the V8-stack composite exactly as the walkers (v10_collect.build_portable),
controller.json + 'reference_override': {'lift_m': 0.013} (approved for this walker only, enforced in bluebot_deploy/ref_override.py),
deploy_config.json = the parent walker's (SHARED reference, 8.57 mm) with identity fields replaced. Open-loop check vs the SB3 policy.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parents[2]
V13P = PKG / 'experiments' / 'walk_v13' / 'physical'
PI = V13P / 'pi_controller_ism330'
WALKERS = PI / 'artifacts' / 'walkers'
NAME = 'v18_lref13_1000k'
RUN = PKG / 'experiments' / 'v18_followups' / 'runs' / 'lift_pilot_20261205'
STEM = RUN / 'L_ref13' / 'checkpoints' / 'checkpoint_1000k'
PARENT_WALKER = 'v14_b_clr_13000k'
EXPECT = {'zip': '83508dd34d2e8acbf71eeb6383cbd0b9971023c9c9985a0d746e632a3a04b51d',
          'vecnormalize': 'aafa7d24d2435823a52e7bbe481c63f648281446d32b6c888c8f00d0c057dd54'}
for p in (PKG / 'experiments' / 'walk_v10' / 'physical', PKG / 'experiments' / 'walk_v10' / 'v10', PI, PI / 'tests'):
    sys.path.insert(0, str(p))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    dst = WALKERS / NAME
    if dst.exists():
        raise SystemExit(f'{dst} exists - not overwriting')
    ident = {'zip_sha256': sha(str(STEM) + '.zip'), 'vecnormalize_sha256': sha(str(STEM) + '_vecnormalize.pkl')}
    if ident['zip_sha256'] != EXPECT['zip'] or ident['vecnormalize_sha256'] != EXPECT['vecnormalize']:
        raise SystemExit(f'checkpoint identity mismatch: {ident}')
    ri = json.loads(sorted((RUN / 'L_ref13').glob('run_info_*.json'))[-1].read_text())
    parent_zip = Path(ri['loaded_from'])
    pcfg = json.loads((WALKERS / PARENT_WALKER / 'deploy_config.json').read_text())
    ident.update(parent_zip=str(parent_zip.relative_to(PKG)), parent_zip_sha256=sha(parent_zip), parent_walker=PARENT_WALKER,
                 parent_walker_model_sha256=pcfg['model_sha256'], best_json=json.loads((RUN / 'L_ref13' / 'best.json').read_text()),
                 ckpt_meta=json.loads((Path(str(STEM) + '_v17.json')).read_text()))
    if ident['parent_zip_sha256'] != pcfg['model_sha256']:
        raise SystemExit('parent checkpoint is not the deployed v14_b_clr_13000k')
    from composite_vs_sim import make_lift18_env
    import v10_collect as V
    from stable_baselines3 import PPO
    env = make_lift18_env(15.0)
    # ---- controller configuration of the training env vs the shared deploy_config -------------------------------------------------
    shared = json.loads((PI / 'artifacts' / 'deploy_config.json').read_text())
    env.set_eval('v7_cad', 1.76, 'pi', 0.9)
    env.set_cmd(0.025)
    env.set_push(None)
    env.reset(seed=18_100_000)                         # LiftEnv18 applies ref_lift_m at reset
    e = env.env
    ref = e.reference.p.to_dict() if hasattr(e.reference.p, 'to_dict') else vars(e.reference.p)
    diffs = {k: (shared['reference_params'][k], ref.get(k)) for k in shared['reference_params'] if abs(float(ref.get(k, np.nan)) - float(shared['reference_params'][k])) > 1e-12}
    if set(diffs) != {'lift_m'} or abs(float(ref['lift_m']) - 0.013) > 1e-12:
        raise SystemExit(f'reference differs from the shared one in more than lift_m=0.013: {diffs}')
    other = {'ref_amp': (shared['ref_amp'], float(e.ref_amp)), 'residual_scale': (shared['residual_scale'], float(e.cfg2.residual.residual_scale)),
             'residual_filter': (shared['residual_filter'], float(e.cfg2.residual.residual_filter)),
             'home_rad': (shared['home_rad'], np.asarray(e.home_joint).tolist()),
             'controller_limits_lo': ([x[0] for x in shared.get('controller_limits_rad', shared['training_limits_rad'])], np.asarray(e.joint_lo).tolist()),
             'controller_limits_hi': ([x[1] for x in shared.get('controller_limits_rad', shared['training_limits_rad'])], np.asarray(e.joint_hi).tolist()),
             'extra_rad': (0.0, float(env.extra_rad))}
    bad = {k: v for k, v in other.items() if not np.allclose(np.asarray(v[0], float), np.asarray(v[1], float), atol=1e-9)}
    if bad:
        raise SystemExit(f'training env differs from the shared deploy_config: {bad}')
    out = V13P / 'work' / NAME
    if out.exists():
        shutil.rmtree(out)
    npz = V.build_portable(STEM, out, env)
    spec = json.loads((out / 'controller.json').read_text())
    spec['reference_override'] = {'lift_m': 0.013}
    spec['reference_override_doc'] = ('trained 13 mm swing reference (V18 lift pilot arm L_ref13); approved for hardware 2026-12-05 for this '
                                      'walker only; the launcher applies it only to the approved bundle hash (bluebot_deploy/ref_override.py)')
    (out / 'controller.json').write_text(json.dumps(spec, indent=1) + '\n')
    # ---- open loop: NumPy residual vs the SB3 policy on a training-env episode -------------------------------------------------------
    from bluebot_deploy.composite import CompositeActor
    npc = CompositeActor(out)
    model = PPO.load(str(STEM) + '.zip', device='cpu')
    env.set_eval('v7_cad', 1.76, 'pi', 0.9)
    env.set_cmd(0.025)
    env.set_push(None)
    obs, _ = env.reset(seed=18_100_001)
    X, Y, worst, n = [], [], 0.0, 0
    while True:
        a = model.predict(obs[None], deterministic=True)[0][0]
        x = np.asarray(obs[:116], float)
        ev = np.clip(npc.res(x), -1, 1)
        worst = max(worst, float(np.abs(ev - a).max()))
        if len(X) < 400 or n % 5 == 0:
            X.append(x)
            Y.append(ev)
        n += 1
        obs, _, term, trunc, info = env.step(a)
        if term or trunc:
            break
    np.savez(out / 'test_vectors.npz', x=np.array(X), e=np.array(Y))
    if worst > 1e-5:
        raise SystemExit(f'open-loop residual differs from the checkpoint by {worst:.2e}')
    ver = {'walker': NAME, 'identity': ident, 'open_loop_max_action_diff': worst, 'open_loop_ticks': n, 'reference_diff_vs_shared': diffs,
           'npz': npz}
    (V13P / 'work' / f'{NAME}.verify.json').write_text(json.dumps(ver, indent=1, default=float) + '\n')
    shutil.copytree(out, dst)
    cfg = dict(pcfg)
    cfg.update(source_run=str(STEM.relative_to(PKG)), model_sha256=ident['zip_sha256'], vecnormalize_sha256=ident['vecnormalize_sha256'],
               selection='V18 lift pilot L_ref13 checkpoint_1000k (best balanced; trained with the 13 mm swing reference)', walker=NAME)
    (dst / 'deploy_config.json').write_text(json.dumps(cfg, indent=1) + '\n')
    print(json.dumps({'walker': NAME, 'bundle_sha256': CompositeActor(dst).bundle_sha256, 'open_loop_max_action_diff': worst, 'identity': ident,
                      'reference_diff_vs_shared': diffs}, indent=1, default=float))


if __name__ == '__main__':
    main()
