#!/usr/bin/env python3
"""Single-start comparison videos for any models (the 12-10 format: behind view on the start line, front + side, map, direction-vector
section, slow-motion launch), normal + weak-right robot, start 30200022 / v7_cad.
    top_videos_1211.py NAME ARM:K [ARM:K ...]      -> videos_20261209/out/NAME_{nominal,weakR}_parquet.mp4"""
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
VID = HERE.parent / 'videos_20261209'
sys.path.insert(0, str(VID))
import straight_line_videos as S  # noqa: E402

ROLE = {'v34': 'v33 + hip roll at home', 'v36': 'foot / torso direction x weight', 'v37': 'v36 + distance 3d + 0.2d^2',
        'v38': 'v37 + stronger direction', 'v40': 'v36 + stop charge, launch limits, twist limit', 'v41.1': 'v40 + stronger distance',
        'v41.2': 'v40 + distance from the first cm', 'v41.3': 'v40 + both (stronger, from the first cm)'}


def main():
    name = sys.argv[1]
    models = []
    for a in sys.argv[2:]:
        arm, k = a.split(':')
        models.append((f'{arm} {int(k) / 1000:.1f}M', ROLE.get(arm, arm), S.LN + f'{arm}/checkpoints/ln_{int(k)}k.zip'))
    names = []
    for rb, kp, desc in (('nominal', None, 'normal sim robot'), ('weakR', {4: 0.45}, 'sim robot with WEAK RIGHT HIP ROLL (servo x0.45, like the real robot)')):
        nm = f'{name}_{rb}_parquet'
        S.VIDEOS.append({'name': nm, 'title': f'{" vs ".join(m[0] for m in models)} - {desc}, parquet, start 30200022 / v7_cad', 'family': 'v13',
                         'seed': 30200022, 'placement': 'v7_cad', 'surface': 'parquet', 'models': models, 'walk_s': 30.0, 'kp': kp, 'vectors': True})
        names.append(nm)
    sys.argv = ['straight_line_videos.py', '--only'] + names + ['--workers', '6']
    S.main()
    for nm in names:
        for d in (S.OUT / nm).glob('*_npy'):
            shutil.rmtree(d, ignore_errors=True)


if __name__ == '__main__':
    main()
