#!/usr/bin/env python3
"""Single-start comparison videos for final_1211.py: v36 / v38 / v40 at step K, normal and weak-right robot, the 12-10 format
(behind view on the start line, front + side, map, direction-vector section, slow-motion launch). Start 30200022 / v7_cad as before.
    final_videos_1211.py K"""
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
VID = HERE.parent / 'videos_20261209'
sys.path.insert(0, str(VID))
import straight_line_videos as S  # noqa: E402

ROLE = {'v36': 'foot / torso direction x weight', 'v38': 'v37 + stronger direction', 'v40': 'v36 + stop charge, launch limits, twist limit'}


def main():
    K = int(sys.argv[1])
    models = [(f'{a} {K / 1000:.1f}M', ROLE[a], S.LN + f'{a}/checkpoints/ln_{K}k.zip') for a in ('v36', 'v38', 'v40')]
    names = []
    for rb, kp, desc in (('nominal', None, 'normal sim robot'), ('weakR', {4: 0.45}, 'sim robot with WEAK RIGHT HIP ROLL (servo x0.45, like the real robot)')):
        nm = f'final_{K}k_{rb}_parquet'
        S.VIDEOS.append({'name': nm, 'title': f'v36 vs v38 vs v40 at {K / 1000:.1f}M steps - {desc}, parquet, start 30200022 / v7_cad', 'family': 'v13',
                         'seed': 30200022, 'placement': 'v7_cad', 'surface': 'parquet', 'models': models, 'walk_s': 30.0, 'kp': kp, 'vectors': True})
        names.append(nm)
    sys.argv = ['straight_line_videos.py', '--only'] + names + ['--workers', '6']
    S.main()
    for nm in names:                                             # the uncompressed frame caches are only needed while composing
        for d in (S.OUT / nm).glob('*_npy'):
            shutil.rmtree(d, ignore_errors=True)


if __name__ == '__main__':
    main()
