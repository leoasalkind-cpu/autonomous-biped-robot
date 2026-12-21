#!/usr/bin/env python3
"""Verifies the simulator's assembled mass before / after the 2026-12-09 hardware update (SIMULATION ONLY) -> results/hardware_model_1839.json.
For each family's evaluation env and each cover placement: placed total (torso subtree after the placement, before per-seed randomization),
torso mass, whole-robot CoM in the torso frame (fwd, left, up, mm), and the episode total on one fixed seed (randomization on top)."""
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evalc as E  # noqa: E402
import common132  # noqa: E402,F401
from blue_bot_rl import robot as R  # noqa: E402


def placed(env_wrap, fam, pl, mkey):
    e = env_wrap.env
    import mass_variants as MV
    kg = E.set_mass(mkey)
    e._restore_mass()
    mujoco.mj_setConst(e.model, e.data)
    info = MV.apply(e, pl, kg)
    m, d, root = e.model, e.data, e.root
    mujoco.mj_forward(m, d)
    com = R.BODY_FROM_ROBOT.T @ (d.subtree_com[root] - d.xpos[root])
    rec = {'placed_total_kg': round(float(m.body_subtreemass[root]), 5), 'sum_body_masses_kg': round(float(m.body_mass[1:].sum()), 5),
           'torso_kg': round(float(m.body_mass[root]), 5), 'whole_com_robot_mm': (1000 * com).round(2).tolist(), 'apply_info_variant': info.get('variant')}
    env_wrap.set_eval(pl, kg, 'pi', 0.45, trace=False)
    if fam == 'v19':
        env_wrap.set_cmd(0.025)
        env_wrap.set_push(None)
        env_wrap.set_sequence([{'kind': 'walkstop', 'v': 0.025, 't_stop': 10.0, 'hold': 3.0, 'walk_drv': 'W', 'stop_drv': 'S17'}])
    env_wrap.reset(seed=E.SEEDS['FINAL'])
    rec['episode_total_kg_seed27500000'] = round(float(e.model.body_mass[1:].sum()), 5)
    return rec


def main():
    out = {'measured_walking_mass_kg': 1.839, 'measured_by': 'user, 2026-12-09', 'previous_sim_setting_kg': 1.76, 'converter': E.CONV, 'masses': E.MASSES,
           'families': {}}
    for fam, mk in (('v13', E._env13), ('v19', E._env19)):
        w = mk()
        out['families'][fam] = {f'{pl}@{mkey}': placed(w, fam, pl, mkey) for pl in E.PLACEMENTS for mkey in ('1.760', '1.839')}
    chk = []
    for fam, F in out['families'].items():
        for k, r in F.items():
            want = 1.839 if k.endswith('1.839') else 1.76
            chk.append(abs(r['placed_total_kg'] - want) < 5e-4 and abs(r['sum_body_masses_kg'] - want) < 5e-4)
    out['verified'] = all(chk)
    (HERE / 'results' / 'hardware_model_1839.json').write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out['families'], indent=1), '\nverified:', out['verified'])


if __name__ == '__main__':
    main()
