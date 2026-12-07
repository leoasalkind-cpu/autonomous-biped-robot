#!/usr/bin/env python3
"""Goal V4 Task 5: reference-crouch proposals evaluated with the UNCHANGED Goal V2 policy (SIMULATION ONLY).
The calibrated home pose and servo calibration are NOT touched - only the scripted reference's crouch / foot offset /
ankle offset, applied to a fresh evaluation config. Reports the ankle margin to the -19.8 deg floor, the reference's
time at the floor, torso pitch, CoM behind the soles, sway and safety / success.

    .venv/bin/python scripts/v4_reference_proposals.py      # ~1-2 min -> results/v4/reference_proposals.json
"""
import json
import multiprocessing as mp
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from blue_bot_rl.v2 import gait_lab as G  # noqa: E402
from blue_bot_rl.v2 import v4_metrics as M  # noqa: E402

PROPOSALS = {
    'current (stride 1.15)': {'stride': 1.15},
    'crouch 12.8 -> 9 mm': {'stride': 1.15, 'ref': {'crouch_m': 0.009}},
    'feet 10 -> 5 mm forward': {'stride': 1.15, 'ref': {'foot_fwd_m': 0.005}},
    'crouch 9 mm + feet 5 mm': {'stride': 1.15, 'ref': {'crouch_m': 0.009, 'foot_fwd_m': 0.005}},
    'ankle offset +1.5 deg (toes down)': {'stride': 1.15, 'ref': {'ankle_offset_deg': 1.5}},
}


def main():
    tasks = []
    for name, spec in PROPOSALS.items():
        tasks += [dict(tag=name, spec=spec, case='randomized', mode='goal', seed=s, seconds=40.0, policy=str(G.V2_BEST)) for s in range(997000, 997024)]
        tasks += [dict(tag=name, spec=spec, case='nominal', mode='speed', seed=s, seconds=20.0, policy=str(G.V2_BEST)) for s in range(960000, 960004)]
        tasks += [dict(tag=name, spec=spec, case='backfall', mode='goal', seed=s, seconds=40.0, policy=str(G.V2_BEST)) for s in range(998000, 998004)]
    with mp.get_context('spawn').Pool(10) as pool:
        rows = pool.map(M.run_episode, tasks, chunksize=1)
    out = {}
    print(f'{"proposal":36s} {"ref@floor%":>10s} {"ankle margin":>12s} {"pitch":>6s} {"back pk":>7s} {"roll rms":>8s} {"unsafe":>6s} '
          f'{"1m ok":>5s} {"backfall ok":>11s} {"stride":>6s}')
    for name, spec in PROPOSALS.items():
        prof = G.reference_profile(G.variant_config(spec))
        r = M.aggregate([x for x in rows if x['tag'] == name and x['case'] == 'randomized'])
        n = M.aggregate([x for x in rows if x['tag'] == name and x['case'] == 'nominal'])
        b = M.aggregate([x for x in rows if x['tag'] == name and x['case'] == 'backfall'])
        out[name] = {'spec': spec, 'reference_ankle_at_floor_share': prof['ankle_at_floor_share'], 'reference_ankle_min_deg': prof['ankle_min_deg'],
                     'randomized_goal': r, 'nominal_speed': n, 'backfall_goal': b}
        print(f'{name:36s} {100 * prof["ankle_at_floor_share"]:10.0f} {r["ankle_floor_margin_deg"]:12.2f} {r["pitch_mean_deg"]:+6.2f} '
              f'{r["pitch_back_peak_deg"]:7.2f} {r["roll_rms_deg"]:8.2f} {r["unsafe"]:6.2f} {r["success"]:5.2f} {b["success"]:11.2f} {r["stride_mm"]:6.1f}')
    (ROOT / 'results' / 'v4').mkdir(parents=True, exist_ok=True)
    (ROOT / 'results' / 'v4' / 'reference_proposals.json').write_text(json.dumps(out, indent=1, default=float) + '\n')


if __name__ == '__main__':
    main()
