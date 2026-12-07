#!/usr/bin/env python3
"""Record directly comparable gait time series (SIMULATION ONLY): Goal V2 stride x1.15 vs the proposed changes (and a
Goal V4 checkpoint once one exists), same seed / physics / command. Writes results/v4/compare/*.json and, if Anaconda's
matplotlib is available, results/v4/compare/gait_comparison.png (scripts/v4_plot.py).

    .venv/bin/python scripts/v4_compare.py                                    # Goal V2 x1.15 vs x1.15 + crouch 9 mm
    .venv/bin/python scripts/v4_compare.py --case randomized --seed 3
    .venv/bin/python scripts/v4_compare.py --candidate runs_v2/walk_v4_human_gait_30m_pilot/checkpoints/checkpoint_500k.zip
"""
import argparse
import json
import multiprocessing as mp
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from blue_bot_rl.v2 import gait_lab as G  # noqa: E402
from blue_bot_rl.v2 import v4_eval as E  # noqa: E402
from blue_bot_rl.v2 import v4_metrics as M  # noqa: E402

OUT = ROOT / 'results' / 'v4' / 'compare'
PLOT_PY = Path('/opt/anaconda3/bin/python')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--candidate', help='Goal V4 checkpoint .zip (its _vecnormalize.pkl / _config.json next to it)')
    ap.add_argument('--case', default='nominal', choices=G.CASES)
    ap.add_argument('--seed', type=int, default=960000)
    ap.add_argument('--seconds', type=float, default=12.0)
    a = ap.parse_args()
    runs = {'goal_v2_x1.15': (str(G.V2_BEST), {'stride': 1.15}),
            'goal_v2_x1.15_crouch9': (str(G.V2_BEST), {'stride': 1.15, 'ref': {'crouch_m': 0.009}})}
    if a.candidate:
        z = Path(a.candidate)
        cfg = json.loads(Path(str(z.with_suffix('')) + '_config.json').read_text())
        runs[z.stem] = ((str(z), str(z.with_suffix('')) + '_vecnormalize.pkl'), E.policy_spec(cfg))
    tasks = [dict(tag=n, spec=s, case=a.case, mode='speed', seed=a.seed, seconds=a.seconds, policy=p, series=True) for n, (p, s) in runs.items()]
    with mp.get_context('spawn').Pool(len(tasks)) as pool:
        res = pool.map(M.run_episode, tasks)
    OUT.mkdir(parents=True, exist_ok=True)
    files = []
    for r in res:
        f = OUT / f'{r["tag"]}_{a.case}_{a.seed}.json'
        f.write_text(json.dumps({'tag': r['tag'], 'summary': {k: v for k, v in r.items() if k not in ('series', 'joints')}, 'series': r['series']},
                                default=float) + '\n')
        files.append(str(f))
        print(f'{r["tag"]:28s} roll RMS {r.get("roll_rms_deg", float("nan")):.2f} deg, pitch {r.get("pitch_mean_deg", float("nan")):+.2f} '
              f'(back peak {r.get("pitch_back_peak_deg", float("nan")):.2f}), CoM lat v {r.get("com_lat_v_rms_mm_s", float("nan")):.0f} mm/s, '
              f'swing fwd/lat {r.get("swing_fwd_exc_mm", float("nan")):.1f}/{r.get("swing_lat_exc_mm", float("nan")):.1f} mm, step '
              f'{r.get("step_len_mm", float("nan")):.1f} mm, speed {r["speed_mm_s"]:.0f} mm/s, stop {r["stop"] or "-"}')
    if PLOT_PY.exists():
        png = OUT / f'gait_comparison_{a.case}_{a.seed}.png'
        subprocess.run([str(PLOT_PY), str(ROOT / 'scripts' / 'v4_plot.py'), 'gait', '--out', str(png), *files], check=False)
    else:
        print('matplotlib python not found: plot later with any python that has matplotlib: scripts/v4_plot.py gait <files>')


if __name__ == '__main__':
    main()
