#!/usr/bin/env python3
"""V123 walking video (SIMULATION ONLY), the usual layout (experiments/videos_20261209/straight_line_videos.py): 3D view from behind with
footprints, FRONT + SIDE views, top-down map, live stats, slow-motion 5 s launch with torso + joint plots. 12-17 ~10:30 (user: "show me
videos of the new models running").
  V113 w1 g0_81200k (the parent) | V123 early | V123 latest, simulated rug, bus A, 30 s, the walk command 0.04 m/s that V113 w1 and V123
  were trained with (Pi ramp 0.01 m/s per s). Start = a typical held-out V111 final-evaluation rug start (V113 w1's speed there is its
  median).
    video_v123.py [early_ckpt] [late_ckpt]   (names like g0_4000k; default g0_4000k and the newest)"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SP = HERE.parent
EXP = SP.parent / 'experiments'
for p in (str(EXP / 'videos_20261209'), str(EXP / 'dual_controller_20261211'), str(SP)):
    if p not in sys.path:
        sys.path.insert(0, p)
import straight_line_videos as S  # noqa: E402
import friction_study as FS  # noqa: E402

CK = HERE / 'runs_v123' / 'v123' / 'checkpoints'


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('-')]
    allc = sorted(CK.glob('g0_*k.zip'), key=lambda p: int(p.stem.split('_')[-1][:-1]))
    early = args[0] if len(args) > 0 else 'g0_4000k'
    late = args[1] if len(args) > 1 else allc[-1].stem
    R = [json.loads(l) for l in (SP / 'v111_20261216' / 'results' / 'final.jsonl').read_text().splitlines() if l.strip()]
    cal = float(np.median([r['cal_eval'] for r in R if r.get('cal_eval') is not None]))
    off = S.OFFSET + cal
    par = 'V113 w1 g0_81200k'
    rug = [r for r in R if r['model'] == par and r['surface'] == 'rug' and r['completed'] and float(r.get('walk_s', 30)) == 30.0]
    vs = np.array([r['v_ss'] for r in rug])
    seed = int(rug[int(np.argmin(np.abs(vs - np.median(vs))))]['seed'])
    rel = lambda p: str(Path('..') / Path(p).resolve().relative_to(SP.parent.resolve()))        # noqa: E731  (relative to experiments/)
    cols = [(f'{par} (parent)', 'V113 w1: the Pi-deployable walker V123 starts from', rel(SP / 'v111_20261216' / 'runs' / 'v113' / 'checkpoints' / 'g0_81200k.zip'), 0.0, 'A'),
            (f'V123 {early}', 'V113 stack + imitation of teacher A7 (early)', rel(CK / f'{early}.zip'), 0.0, 'A'),
            (f'V123 {late}', 'V113 stack + imitation of teacher A7 (latest)', rel(CK / f'{late}.zip'), 0.0, 'A')]
    nm = f'v123_rug_{late}'
    S.VIDEOS.append({'surf': FS.surf_spec('rug'), 'name': nm,
                     'title': f'V123 (V113 + imitation of the 45 cm/s teacher A7) - simulated rug (ESTIMATE), held-out start {seed}, command 0.04 m/s',
                     'family': 'v13', 'seed': seed, 'placement': 'v7_cad', 'surface': 'parquet', 'models': cols, 'cmd': 0.04,
                     'walk_s': 30.0, 'launch': True, 'bus': 'A', 'pitch_offset': off, 'band': (9.0, 11.0), 'role_bus': False,
                     'pitch_note': f'Pitch = robot-equivalent (sim + {off:.2f}); green 9-11 deg, red 15 deg.'})
    print(nm, seed, flush=True)
    sys.argv = ['straight_line_videos.py', '--only', nm, '--workers', '3']
    S.main()
    for d in (S.OUT / nm).glob('*_npy'):
        shutil.rmtree(d, ignore_errors=True)
    Mt = [json.loads(p.read_text()) for p in sorted((S.OUT / nm).glob('*.json'))]
    src = S.OUT / f'{nm}.mp4'
    dst = HERE / 'videos' / f'{nm}.mp4'
    shutil.copy2(src, dst)
    print('wrote', dst, json.dumps([{'label': m['label'], 'stop': m['stop'], 'dist_m': m['dist_m']} for m in Mt], default=str))


if __name__ == '__main__':
    main()
