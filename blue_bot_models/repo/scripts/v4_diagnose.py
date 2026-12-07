#!/usr/bin/env python3
"""Goal V4 Task 1: quantitative diagnosis of Goal V2's gait at stride x1.15 (original cadence). SIMULATION ONLY.

  1. trajectories of the unchanged Goal V2 policy (stride 1.15 and the original 1.0) in nominal / randomized / backfall
     physics: torso pitch / roll / rates, CoM lateral motion, CoM vs stance foot and support polygon, swing-foot
     forward and sideways excursion in the heading frame, timing, joint contributions, tracking, limits, success;
  2. backward-lean decomposition by STATIC holds (zero residual, frozen reference): home pose -> mean reference pose
     (crouch) -> mean reference + the policy's mean residual, vs the walking mean;
  3. lateral-foot decomposition from the reference kinematics: hip-roll sway + swing abduction vs fore-aft sweep.

    .venv/bin/python scripts/v4_diagnose.py            # ~2 min, 10 processes -> results/v4/diagnosis.json (+ .md)
"""
import json
import math
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from blue_bot_rl.v2 import gait_lab as G  # noqa: E402
from blue_bot_rl.v2 import v4_metrics as M  # noqa: E402

OUT = ROOT / 'results' / 'v4'
V2 = str(G.V2_BEST)


def static_hold(args):
    """Hold a fixed joint pose (reference frozen, zero residual) on nominal physics; returns pitch / CoM vs feet."""
    name, pose_deg, spec = args
    cfg_d = G.variant_config(spec)
    env, _ = G.make_env(cfg_d, 'nominal', 'speed', speed=0.0)
    pose = np.radians(pose_deg)
    env._ref_targets = lambda *a, **k: pose.copy()
    env.reference.last_clipped = np.zeros(8, bool)
    rec = M.Recorder4(env)
    for _ in range(int(3.0 / env.dt)):
        env.step(np.zeros(env.nu))
        rec.step()
    R = rec.R[-50:]
    d = env.data
    feet = np.array([d.geom_xpos[g] for g in M.sole_geoms(env)])
    com = d.subtree_com[env.root]
    fwd_ax = np.array([math.cos(env.yaw()), math.sin(env.yaw())])
    return {'name': name, 'pitch_deg': float(np.mean([r['pitch'] for r in R])),
            'com_ahead_of_sole_centre_mm': float(1000 * (com[:2] - feet[:, :2].mean(0)) @ fwd_ax), 'com_z_mm': float(1000 * com[2]),
            'support_margin_mm': float(np.mean([r['support_margin_mm'] for r in R])), 'pose_deg': list(np.round(pose_deg, 2))}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = []
    for tag, spec in (('v2_stride115', {'stride': 1.15}), ('v2_stride100', {})):
        for case, n in (('nominal', 4), ('randomized', 24), ('backfall', 4)):
            tasks += [dict(tag=tag, spec=spec, case=case, mode='speed', seed=s, seconds=20.0, policy=V2) for s in range(960000, 960000 + n)]
        for case, n in (('randomized', 24), ('backfall', 4)):
            tasks += [dict(tag=tag, spec=spec, case=case, mode='goal', seed=s, seconds=40.0, policy=V2) for s in range(997000, 997000 + n)]
    tasks.append(dict(tag='series', spec={'stride': 1.15}, case='nominal', mode='speed', seed=960000, seconds=12.0, policy=V2, series=True))
    with mp.get_context('spawn').Pool(10) as pool:
        rows = pool.map(M.run_episode, tasks, chunksize=1)
        series = next(r for r in rows if r['tag'] == 'series')
        rows = [r for r in rows if r['tag'] != 'series']
        cells = {}
        for tag in ('v2_stride115', 'v2_stride100'):
            for mode in ('speed', 'goal'):
                for case in ('nominal', 'randomized', 'backfall'):
                    rs = [r for r in rows if r['tag'] == tag and r['mode'] == mode and r['case'] == case]
                    if rs:
                        cells[f'{tag}/{mode}_{case}'] = M.aggregate(rs)
        # ---- lean decomposition (static holds, nominal physics, stride 1.15 reference)
        from blue_bot_rl.v2.env_goal3 import BlueBotGoal3Env
        env = BlueBotGoal3Env(G.variant_config({'stride': 1.15}))
        home = np.degrees(env.home_joint)
        ph = np.linspace(0, 1, 200, endpoint=False)
        mean_ref = np.degrees(np.mean([env._ref_targets(x, speed=0.05, amplitude=G.REF_AMP) for x in ph], axis=0))
        walk = cells['v2_stride115/speed_nominal']
        res_mean = np.zeros(8)
        for i, n in enumerate(('hip_roll', 'hip_pitch', 'knee', 'ankle')):
            res_mean[[i, i + 4]] = walk['joints'][n]['residual_mean_deg']
        holds = pool.map(static_hold, [('home pose (calibrated crouch)', home, {'stride': 1.15}),
                                       ('mean reference pose (reference crouch)', mean_ref, {'stride': 1.15}),
                                       ('mean reference + mean policy residual', mean_ref + res_mean, {'stride': 1.15}),
                                       ('proposal: reference with crouch_m 8 mm', None, {'stride': 1.15})][:3])
    # lateral-foot kinematics of the reference: hip roll x leg length vs fore-aft sweep
    roll = np.degrees(np.array([env._ref_targets(x, speed=0.05, amplitude=G.REF_AMP)[0] for x in ph]))
    leg_len = float(env.data.xpos[env.root][2]) if False else 0.20
    ref_lat_mm = 1000 * leg_len * math.radians(np.ptp(roll))
    prof = G.reference_profile(G.variant_config({'stride': 1.15}))
    rep = {'cells': cells, 'lean_holds': holds, 'walking_pitch_mean_deg': walk['pitch_mean_deg'],
           'reference': {**prof, 'hip_roll_range_deg': float(np.ptp(roll)), 'sway_deg': env.reference.p.sway_deg,
                         'swing_abd_deg': env.reference.p.swing_abd_deg, 'crouch_m': env.reference.p.crouch_m,
                         'lateral_foot_motion_from_hip_roll_mm': ref_lat_mm, 'mean_ref_pose_deg': mean_ref.round(2).tolist(),
                         'home_pose_deg': home.round(2).tolist(), 'hip_roll_out_sign': env.reference.out_sign.tolist()}}
    (OUT / 'diagnosis.json').write_text(json.dumps(rep, indent=1, default=float) + '\n')
    (OUT / 'series_v2_stride115_nominal.json').write_text(json.dumps(series['series'], default=float) + '\n')

    K = ('unsafe', 'success', 'speed_mm_s', 'pitch_mean_deg', 'pitch_back_peak_deg', 'roll_rms_deg', 'roll_amp_deg', 'roll_rate_rms_dps',
         'com_lat_amp_mm', 'com_lat_v_rms_mm_s', 'com_vs_stance_lat_mm', 'stance_width_mm', 'support_margin_p5_mm', 'com_outside_support_share',
         'swing_fwd_exc_mm', 'swing_lat_exc_mm', 'fwd_lat_ratio', 'stride_mm', 'step_len_mm', 'swing_s', 'stance_s',
         'single_support_share', 'double_support_share', 'clear_peak_mm', 'stance_slip_mm_s', 'slip_per_forward', 'lim_episodes',
         'ankle_floor_margin_deg', 'com_z_v_rms_mm_s', 'heading_dev_deg')
    names = list(cells)
    lines = ['| metric | ' + ' | '.join(n.replace('v2_', '') for n in names) + ' |', '|' + '---|' * (len(names) + 1)]
    for k in K:
        lines.append(f'| {k} | ' + ' | '.join(f'{cells[n].get(k, float("nan")):.2f}' for n in names) + ' |')
    lines += ['', '| joint (stride 1.15, nominal walk) | range deg | reference RMS | residual RMS | residual mean L/R | tracking RMS | min limit margin |',
              '|---|---|---|---|---|---|---|']
    for n, j in walk['joints'].items():
        lines.append(f'| {n} | {j["range_deg"]:.1f} | {j["ref_rms_deg"]:.1f} | {j["residual_rms_deg"]:.1f} | {j["residual_mean_deg"]} | '
                     f'{j["track_rms_deg"]:.1f} | {j["min_limit_margin_deg"]:.1f} |')
    lines += ['', '| static hold (nominal, zero residual) | torso pitch deg | CoM ahead of sole centres mm | support margin mm |', '|---|---|---|---|']
    for h in holds:
        lines.append(f'| {h["name"]} | {h["pitch_deg"]:+.2f} | {h["com_ahead_of_sole_centre_mm"]:+.1f} | {h["support_margin_mm"]:.1f} |')
    lines.append(f'| walking (Goal V2, stride 1.15, mean) | {walk["pitch_mean_deg"]:+.2f} | | |')
    lines += ['', f'reference: hip-roll range {np.ptp(roll):.1f} deg (sway {env.reference.p.sway_deg:.2f} + swing abduction '
              f'{env.reference.p.swing_abd_deg:.2f}) -> ~{ref_lat_mm:.0f} mm lateral foot motion at 0.20 m leg length vs '
              f'{prof["ankle_fore_aft_excursion_mm"]:.1f} mm fore-aft sweep; ankle at the -19.8 floor {100 * prof["ankle_at_floor_share"]:.0f} % of the cycle']
    lines.append(f'hip-roll outward sign per leg (+1: + roll swings that leg outward): {env.reference.out_sign.tolist()}')
    md = '\n'.join(lines)
    (OUT / 'diagnosis.md').write_text(md + '\n')
    print(md)
    print(f'\nwrote {OUT / "diagnosis.json"}, diagnosis.md, series_v2_stride115_nominal.json')


if __name__ == '__main__':
    main()
