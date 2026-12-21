#!/usr/bin/env python3
"""Quick check of the 1 h footprint-line run (SIMULATION ONLY), 2026-12-10. Models: the start (tilt-fix walker v13_line_tilt_6258k
= v13_line30p_slope final 6258k) and each line.ACTIVE_FOOT arm's 800k checkpoints + final. Robots: nominal, weak RIGHT hip roll
(kp x0.45, like the real robot), weak LEFT hip roll (kp x0.45). DEV starts 30100000.. x 8, parquet, v7_cad, 30 s walks, eval_line
harness via crab_hiproll_20261210/sim_crab_sweep.walk. Per model x robot: completed, torso travel angle, nose, crab (travel - nose),
footprint-line angle (mean of the feet, signed and |.|), sideways at the end, time above 13 deg (est), speed. -> REPORT_FOOT.md"""
import json
import sys
import time
import multiprocessing as mp
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'crab_hiproll_20261210'))
import line as L  # noqa: E402
import eval_line as EL  # noqa: E402
import sim_crab_sweep as SW  # noqa: E402

ROBOTS = {'nominal': {}, 'weak R hip roll x0.45': {'kp': {4: .45}}, 'weak L hip roll x0.45': {'kp': {0: .45}}}
SW.CONDS.update(ROBOTS)
N = 8


def models():
    out = [('start v13_line_tilt_6258k', L.TILT_FINAL + '.zip')]
    for arm in L.ACTIVE_FOOT:
        out += EL.ckpts(arm)
    return out


def med(v):
    v = [a for a in v if a is not None]
    return float(np.median(v)) if v else float('nan')


def main():
    M = models()
    T = [{'label': lab, 'zip': z, 'family': 'v13', 'seed': L.SEEDS['DEV'] + i, 'surface': 'parquet', 'placement': 'v7_cad', 'cond': 'nominal',
          'set': 'X', 'mass': '1.839', 'cond_name': rb} for lab, z in M for rb in ROBOTS for i in range(N)]
    out = []
    with mp.get_context('spawn').Pool(10, maxtasksperchild=20) as p:
        for i, r in enumerate(p.imap_unordered(SW.walk, T, chunksize=1)):
            out.append(r)
            if (i + 1) % 100 == 0:
                print(f'{time.strftime("%H:%M:%S")} {i + 1}/{len(T)}', flush=True)
    (L.RES / 'foot_dev_rows.json').write_text(L.dumps(out))
    lines = ['# V13 footprint-line run - 1 h check (SIMULATION ONLY)', '', f'Generated {time.strftime("%Y-%m-%d %H:%M")}. ' + __doc__.split('\n', 1)[1].replace('\n', ' '), '']
    for arm in L.ACTIVE_FOOT:
        st = json.loads((L.RUNS / arm / 'train_state.json').read_text())
        lines.append(f"**{arm}** hw {st.get('hw')}; weight updates: " + ', '.join(f"{u['steps'] // 1000}k {u['wd_old']:.2f}->{u['wd']:.2f} ({u['walk_slope_mean']:.1f} deg{', back off' if 'back' in u['why'] else ''})"
                                                                      for u in st.get('dir', {}).get('updates', [])))
        lines.append('')
    lines += ['| model | robot | completed | travel deg | nose deg | crab deg | footprint line deg | abs footprint line | sideways end cm | >13 deg s/walk | speed m/s |',
              '|---|---|---|---|---|---|---|---|---|---|---|']
    for lab, _ in M:
        for rb in ROBOTS:
            R = [r for r in out if r['label'] == lab and r['cond'] == rb]
            fl = [np.mean([v for v in (r['foot']['L']['line_deg'], r['foot']['R']['line_deg']) if v is not None]) if any(
                v is not None for v in (r['foot']['L']['line_deg'], r['foot']['R']['line_deg'])) else None for r in R]
            lines.append(f"| {lab} | {rb} | {sum(r['completed'] for r in R)}/{len(R)} | {med([r['travel_deg'] for r in R]):+.1f} | {med([r['nose_deg'] for r in R]):+.1f} | "
                         f"{med([r['crab_deg'] for r in R]):+.1f} | {med(fl):+.1f} | {med([abs(v) for v in fl if v is not None]):.1f} | {med([r['lat_end_cm'] for r in R]):+.1f} | "
                         f"{np.mean([r['above13_s'] or 0 for r in R]):.2f} | {med([r['speed_mps'] for r in R]):.4f} |")
    (HERE / 'REPORT_FOOT.md').write_text('\n'.join(lines) + '\n')
    print('foot eval done', flush=True)


if __name__ == '__main__':
    main()
