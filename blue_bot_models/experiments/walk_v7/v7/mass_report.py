#!/usr/bin/env python3
"""Item 1: V06's simulated mass vs the assembled robot (1,806 g). EVALUATION ONLY (no stepping beyond the env's own resets).

    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python experiments/walk_v7/v7/mass_report.py

1. the MuJoCo model as built (per body);
2. V06-B3-A's nominal mass placements (its training env: cad_scaled / cover_shell at 1.66-1.76 kg) and V7's (v7_shell / v7_cad at 1.806):
   total, torso, legs, whole-body CoM at the home pose (robot frame: x forward, z up), torso inertia;
3. the ACTUAL per-episode masses V06-B3-A trained on: N resets of its own training env (V06B3Env, its saved config), after every
   randomization (placement + per-body x0.95-1.05 + total / torso x0.98-1.02 + CoM fore-aft -35..+25 mm + +-10 mm CoM offset),
   and the same for V7's training env;
-> results/mass_report.json and results/mass_report.md
"""
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as CM  # noqa: E402

N_RESETS = 400


def _sample(args):
    which, seeds = args
    import common as _CM  # noqa: F401
    import mujoco
    from blue_bot_rl import robot as R
    if which == 'v06':
        from b3_env import V06B3Env
        env = V06B3Env(json.loads(CM.PARENT_FILES['b3a_config'].read_text()))
    else:
        from env_v7 import V7Env
        env = V7Env(CM.v7_config())
    CM.push_state(env)
    e = env.env
    out = []
    for s in seeds:
        env.reset(seed=int(s))
        m, d = e.model, e.data
        mujoco.mj_setConst(m, d)                     # body_subtreemass is only refreshed by setConst
        mujoco.mj_forward(m, d)
        com = 1000 * (R.BODY_FROM_ROBOT.T @ (d.subtree_com[e.root] - d.xpos[e.root]))
        out.append({'seed': int(s), 'total_kg': float(m.body_mass[1:].sum()), 'torso_kg': float(m.body_mass[e.root]),
                    'legs_kg': float(m.body_mass[1:].sum() - m.body_mass[e.root]), 'variant': e.mass_info.get('variant'),
                    'nominal_kg': e.mass_info.get('mass_kg'), 'com_x_mm': float(com[0]), 'com_z_mm': float(com[2]),
                    'start': env._ep['kind']})
    return out


def nominal(name, kg):
    """placement applied to the as-built model, no randomization; CoM at the home pose."""
    import mujoco
    from env_v7 import V7Env
    env = V7Env(CM.v7_config())
    e = env.env
    e._restore_mass()
    mujoco.mj_setConst(e.model, e.data)
    info = CM.MV.apply(e, name, kg) if name != 'model' else {'variant': 'model'}
    e.reset_to_home()
    m = e.model
    com = CM.robot_frame_com(e)
    return {'placement': name, 'kg_requested': kg, 'total_kg': float(m.body_mass[1:].sum()), 'torso_kg': float(m.body_mass[e.root]),
            'legs_kg': float(m.body_mass[1:].sum() - m.body_mass[e.root]), 'com_x_mm': float(com[0]), 'com_y_mm': float(com[1]),
            'com_z_mm': float(com[2]), 'torso_inertia_diag': [float(x) for x in m.body_inertia[e.root]],
            'torso_com_robot_mm': info.get('torso_com_robot_mm')}


def stats(rows, key):
    x = np.array([r[key] for r in rows])
    return {'mean': float(x.mean()), 'sd': float(x.std()), 'min': float(x.min()), 'p5': float(np.percentile(x, 5)),
            'p50': float(np.median(x)), 'p95': float(np.percentile(x, 95)), 'max': float(x.max())}


def main():
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(CM.REPO / 'models' / 'blue_bot_rl.xml'))
    bodies = {m.body(b).name: round(1000 * float(m.body_mass[b]), 1) for b in range(1, m.nbody)}
    noms = [nominal('model', None)]
    for name in ('cad_scaled', 'cover_shell'):
        for kg in (1.66, 1.711, 1.76):
            noms.append(nominal(name, kg))
    for name in ('v7_shell', 'v7_cad'):
        noms.append(nominal(name, CM.EVAL_KG))
    seeds = np.arange(N_RESETS) + 9_800_000
    chunks = np.array_split(seeds, 8)
    with mp.get_context('spawn').Pool(8) as pool:
        v06 = [r for part in pool.map(_sample, [('v06', c) for c in chunks]) for r in part]
        v07 = [r for part in pool.map(_sample, [('v7', c) for c in chunks]) for r in part]
    meas = CM.MEAS
    tr06 = {k: stats(v06, k) for k in ('total_kg', 'torso_kg', 'legs_kg', 'com_x_mm', 'com_z_mm')}
    tr07 = {k: stats(v07, k) for k in ('total_kg', 'torso_kg', 'legs_kg', 'com_x_mm', 'com_z_mm')}
    frac_ge = float(np.mean([r['total_kg'] >= meas['total_kg'] for r in v06]))
    rep = {
        'measured': meas,
        'model_as_built': {'total_kg': float(m.body_subtreemass[0]), 'bodies_g': bodies,
                           'legs_feet_g': round(sum(v for k, v in bodies.items() if k != 'torso'), 1)},
        'nominal_placements': noms,
        'v06_training_env': {'config': str(CM.PARENT_FILES['b3a_config']), 'mass_cfg': json.loads(CM.PARENT_FILES['b3a_config'].read_text())['robust']['juan'],
                             'resets': len(v06), 'stats': tr06, 'share_ge_1806g': frac_ge},
        'v7_training_env': {'mass_cfg': CM.MASS, 'resets': len(v07), 'stats': tr07},
        'differences_g': {
            'measured_minus_model_as_built': 1000 * (meas['total_kg'] - float(m.body_subtreemass[0])),
            'measured_minus_v06_nominal_centre_1711': 1000 * (meas['total_kg'] - CM.V06_TRAIN_CENTRE_KG),
            'measured_minus_v06_nominal_max_1760': 1000 * (meas['total_kg'] - 1.76),
            'measured_minus_v06_trained_mean': 1000 * (meas['total_kg'] - tr06['total_kg']['mean']),
            'measured_minus_v06_trained_p95': 1000 * (meas['total_kg'] - tr06['total_kg']['p95']),
        },
    }
    out = CM.RESULTS / 'mass_report.json'
    out.write_text(json.dumps(rep, indent=1) + '\n')
    L = ['# Mass: V06 in MuJoCo vs the assembled robot', '',
         f"Measured: {1000 * meas['no_cover_kg']:.0f} g without covers (LiDAR, camera, electronics in) + front cover {1000 * meas['cover_front_kg']:.0f} g "
         f"+ back cover {1000 * meas['cover_back_kg']:.0f} g = **{1000 * meas['total_kg']:.0f} g**. LiDAR + camera + mount = "
         f"{1000 * meas['no_cover_kg']:.0f} - {1000 * meas['prev_no_cover_no_lidar_kg']:.0f} g (21 Nov, no LiDAR/camera) = {1000 * meas['lidar_camera_kg']:.0f} g.", '',
         f"Model as built: {1000 * rep['model_as_built']['total_kg']:.1f} g; torso {bodies['torso']} g; legs + feet {rep['model_as_built']['legs_feet_g']} g.", '',
         '| placement | total g | torso g | legs+feet g | CoM fwd mm | CoM height mm |', '|---|---|---|---|---|---|']
    for r in noms:
        L.append(f"| {r['placement']} {'' if r['kg_requested'] is None else r['kg_requested']} | {1000 * r['total_kg']:.1f} | {1000 * r['torso_kg']:.1f} | "
                 f"{1000 * r['legs_kg']:.1f} | {r['com_x_mm']:+.1f} | {r['com_z_mm']:.1f} |")
    L += ['', f'Per-episode mass after all randomization ({len(v06)} resets of each training env):', '',
          '| env | mean g | sd | p5 | p95 | min | max | CoM fwd mean (p5..p95) mm |', '|---|---|---|---|---|---|---|---|']
    for name, t in (('V06-B3-A (trained)', tr06), ('V7', tr07)):
        s, c = t['total_kg'], t['com_x_mm']
        L.append(f"| {name} | {1000 * s['mean']:.0f} | {1000 * s['sd']:.0f} | {1000 * s['p5']:.0f} | {1000 * s['p95']:.0f} | {1000 * s['min']:.0f} | "
                 f"{1000 * s['max']:.0f} | {c['mean']:+.1f} ({c['p5']:+.1f}..{c['p95']:+.1f}) |")
    D = rep['differences_g']
    L += ['', f"1,806 g minus: model as built {D['measured_minus_model_as_built']:+.0f} g; V06 nominal centre (1,711) {D['measured_minus_v06_nominal_centre_1711']:+.0f} g; "
          f"V06 nominal max (1,760) {D['measured_minus_v06_nominal_max_1760']:+.0f} g; V06 trained mean {D['measured_minus_v06_trained_mean']:+.0f} g; "
          f"V06 trained p95 {D['measured_minus_v06_trained_p95']:+.0f} g. Share of V06 training episodes at >= 1,806 g: {100 * frac_ge:.1f} %."]
    (CM.RESULTS / 'mass_report.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
