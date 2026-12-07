#!/usr/bin/env python3
"""Side-view replay of a saved Lane B milestone walker (SIMULATION ONLY): the fixed comparison episode (config14 curriculum.compare_episode,
15 s profile, 1.76 kg), side view with the floor ruler and a red line at the milestone's target height (two lines along the walk, just outside
each foot). Started in the background by train14 when a milestone is saved; can be rerun by hand:
    .venv/bin/python experiments/walk_v14/v14/milestone_video14.py --dir <run>/B_clearance/milestones/<H>mm"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common14 as C14  # noqa: E402
import eval14 as E14  # noqa: E402


def add_line(views, z):
    r = views.r

    class Proxy:
        def __getattr__(self, k):
            return getattr(r, k)

        def render(self):
            sc = r.scene
            p = views.d.xpos[1]
            h = views._h
            ax = np.array([math.cos(h), math.sin(h)])
            lat = np.array([-ax[1], ax[0]])
            rot = np.array([[ax[0], lat[0], 0.0], [ax[1], lat[1], 0.0], [0.0, 0.0, 1.0]]).flatten()
            red = np.array([0.9, 0.05, 0.05, 1.0], np.float32)
            for sgn in (-1.0, 1.0):
                c = np.array([p[0], p[1]]) + sgn * 0.075 * lat
                views._add(sc, views.mj.mjtGeom.mjGEOM_BOX, [0.20, 0.0012, 0.0012], [c[0], c[1], z], red, rot)
            return r.render()
    views.r = Proxy()
    orig = views.render

    def render(qpos, view, h, origin, ruler=True, paths=None):
        views._h = h
        return orig(qpos, view, h, origin, ruler, paths)
    views.render = render


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True)
    ap.add_argument('--run-root', default=None)
    a = ap.parse_args()
    import v11_video as VV
    import v9_video as V9V
    from env_v14 import V14Env
    d = Path(a.dir)
    m = json.loads((d / 'milestone.json').read_text())
    root = Path(a.run_root) if a.run_root else d.parents[2]
    cfg = C14.load_config(root / 'config_used.json')
    cal_path = root / 'calibration.json'
    ce = cfg['lanes']['B_clearance']['v14']['curriculum']['compare_episode']
    seed = cfg['eval']['seeds'][ce['seed_block']] + ce['seed_offset']
    z = str(d / m['best_checkpoint']) + '.zip'
    x = E14.run({'name': m['best_checkpoint'], 'zip': z, 'lane': 'B_clearance', 'seconds': 15.0, 'placement': ce['placement'], 'seed': seed, 'grip': ce['grip'],
                 'mu': E14.grip_mu(cfg, ce['grip'], seed), 'push': None, 'cal': str(cal_path), 'set': 'compare', 'cond': 'none', 'capture': True})
    stop = f" STOP {x['stop']} {x['stop_t']:.1f}s" if x['stop'] else ''
    lab = (f"{m['label']} | {m['best_checkpoint']} ({m['best_steps']:,} steps) | toe L/R {x['toe_med_completed_mm_L']:.0f}/{x['toe_med_completed_mm_R']:.0f} mm | "
           f"{x['travel_m']:.2f} m{stop} | red line = {m['train_target_mm']} mm")
    V9V.VW, V9V.VH = 640, 400
    env = V14Env(C14.cfg_d_for(cfg, 'B_clearance', C14.calib(cal_path), training=False, scorer_lane=None))
    views = V9V.Views(env.env.model)
    add_line(views, m['train_target_mm'] / 1000.0)
    runs = {lab: x}
    VV.render([lab], runs, views, d, 'side_1x', np.arange(0.0, x['capture']['t'][-1] + 1e-9, 1 / 30.0), ('side',))
    (d / 'replay.json').write_text(json.dumps({'episode': {'seed': seed, **ce}, 'label': lab, 'toe_med_completed_mm_L': x['toe_med_completed_mm_L'],
                                               'toe_med_completed_mm_R': x['toe_med_completed_mm_R'], 'travel_m': x['travel_m'], 'stop': x['stop'],
                                               'pitch_max_deg': x['pitch_max_deg'], 'video': 'side_1x.mp4'}, indent=1, default=float) + '\n')
    print('rendered', d / 'side_1x.mp4')


if __name__ == '__main__':
    main()
