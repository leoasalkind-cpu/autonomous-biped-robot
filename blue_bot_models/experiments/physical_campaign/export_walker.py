#!/usr/bin/env python3
"""Export one V8-stack composite walker (V14 / V16 descendants of the V13 CL walkers) into the Pi launcher's bundle layout,
exactly as the V13 walkers were exported (walk_v10/physical/v10_collect.build_portable + verify), Mac only.

    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python experiments/physical_campaign/export_walker.py v14_a_str_5000k \
        experiments/walk_v14/runs/v14_20261204/A_straight/checkpoints/checkpoint_5000k "V14-A-str (Lane A straight, checkpoint_5000k)"

Writes walk_v13/physical/work/<walker>/ (npz + controller.json + test_vectors) + <walker>.verify.json, then
walk_v13/physical/pi_controller_ism330/artifacts/walkers/<walker>/ = those files + deploy_config.json, which is the reference
walker's (v13_cl_str_4000k) deploy_config with ONLY the identity fields replaced (source_run, model_sha256, vecnormalize_sha256,
selection, walker). Refuses unless the checkpoint's config equals the reference walker's outside the reward block.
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
REF_STEM = PKG / 'experiments/walk_v13/runs/v13_20261203/CL_straight/checkpoints/checkpoint_4000k'
sys.path.insert(0, str(PKG / 'experiments' / 'walk_v10' / 'physical'))
sys.path.insert(0, str(PKG / 'experiments' / 'walk_v10' / 'v10'))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def flat(d, pre=''):
    o = {}
    for k, v in d.items():
        o.update(flat(v, pre + k + '.') if isinstance(v, dict) else {pre + k: v})
    return o


def main():
    walker, stem, selection = sys.argv[1], PKG / sys.argv[2], sys.argv[3]
    a, b = flat(json.loads(Path(str(stem) + '_config.json').read_text())), flat(json.loads(Path(str(REF_STEM) + '_config.json').read_text()))
    diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k) and 'reward' not in k)
    if diff:
        raise SystemExit(f'refused: config differs from {REF} outside the reward block: {diff}')
    import v10_collect as V
    out = WORK / walker
    if out.exists():
        shutil.rmtree(out)
    env = V.make_env(10.0)
    npz = V.build_portable(stem, out, env)
    ver = V.verify({walker: stem}, {walker: out}, quick=False)[walker]
    ver['npz'] = npz
    (WORK / f'{walker}.verify.json').write_text(json.dumps(ver, indent=1, default=float) + '\n')
    dst = WALKERS / walker
    if dst.exists():
        raise SystemExit(f'{dst} exists - not overwriting')
    shutil.copytree(out, dst)
    cfg = json.loads((WALKERS / REF / 'deploy_config.json').read_text())
    cfg.update(source_run=str(stem.relative_to(PKG)), model_sha256=sha(str(stem) + '.zip'),
               vecnormalize_sha256=sha(str(stem) + '_vecnormalize.pkl'), selection=selection, walker=walker)
    (dst / 'deploy_config.json').write_text(json.dumps(cfg, indent=1) + '\n')
    r = ver['replay']
    print(json.dumps({'walker': walker, 'zip_sha256': cfg['model_sha256'], 'open_loop_max_action_diff': r['open_loop_max_action_diff'],
                      'config_same_as_v9d_outside_reward': ver['config_same_as_v9d_outside_reward'], 'stops': ver['stops'],
                      'npz': npz}, indent=1, default=float))


if __name__ == '__main__':
    main()
