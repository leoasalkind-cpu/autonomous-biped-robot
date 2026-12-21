"""One V23 arm-C walking trial, three-quarter view (SIMULATION ONLY): the FINAL harness (eval22 / V22Env, every Pi protection), arm C's target
pattern at its primary command 0.02 m/s, first 10 s; an early stop stays on screen (last frame held 2 s with the stop banner)."""
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common23 as C3  # noqa: E402
import common22 as C22  # noqa: E402

sys.path.insert(0, str(C22.PKG / 'experiments' / 'walk_v9' / 'v9'))
import v9_video as V9V  # noqa: E402

ZIP = str(C3.ROOT / 'runs/v23_20261208/best_C/v23C_22500k.zip') if hasattr(C3, 'ROOT') else None
SEED, SURF, PL, CMD = C3.SEEDS['FINAL'], 'mat', 'v7_cad', 0.02
OUT = Path(sys.argv[1])
V9V.VW, V9V.VH = 640, 480


class ThreeQ(V9V.Views):
    def render_q(self, qpos, h):
        self.d.qpos[:] = qpos
        self.mj.mj_forward(self.m, self.d)
        p = self.d.xpos[1]
        c = self.cam
        c.lookat[:] = [p[0], p[1], 0.17]
        c.distance, c.elevation, c.azimuth = 1.15, -18.0, math.degrees(h) + 135.0      # front-left three-quarter, feet in frame
        self.r.update_scene(self.d, camera=c)
        return self.r.render().copy()


def main():
    import eval22
    from PIL import Image
    z = sys.argv[2]
    r = eval22.run({'label': 'V23C', 'zip': z, 'pattern': C3.ARMS['C']['target'], 'cmd': CMD, 'seed': SEED, 'surface': SURF, 'placement': PL,
                    'set': 'FINAL', 'capture': True})
    cp = r['_capture']
    Q = cp['qpos'][:int(round(10.0 / 0.02))]
    h = cp['yaw0']
    views = ThreeQ(eval22.env().env.model)
    fd = OUT.parent / 'frames_threeq'
    fd.mkdir(parents=True, exist_ok=True)
    stop_t = r.get('stop_t')
    done = bool(r.get('completed')) or (stop_t is not None and stop_t > 10.0)
    banner = ('WALKING 10 s: no stop' if done else f"STOP: {r['stop']} at {stop_t:.2f} s", (21, 128, 61) if done else (185, 28, 28))
    fi = 0
    ks = list(range(0, len(Q), 2))
    for k in ks:
        im = views.render_q(np.asarray(Q[k]), h)
        last = k >= len(Q) - 2
        lines = [('V23 arm C  v23C_22500k (level 0.75)  0.02 m/s', (20, 20, 20)), ('FINAL seed %d  mat-like  v7_cad  1.76 kg  Pi protections' % SEED, (60, 60, 60)),
                 (f't {(k + 1) * 0.02:5.2f} s', (60, 60, 60))] + ([banner] if last else [])
        Image.fromarray(np.asarray(V9V.text(im, lines, size=13))).save(fd / f'f{fi:05d}.png')
        fi += 1
    for _ in range(50 if not done else 0):                      # hold the stop frame 2 s
        shutil.copy(fd / f'f{fi - 1:05d}.png', fd / f'f{fi:05d}.png')
        fi += 1
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', '25', '-i', str(fd / 'f%05d.png'), '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '22',
                    '-movflags', '+faststart', str(OUT)], check=True)
    shutil.rmtree(fd)
    info = {k: r.get(k) for k in ('completed', 'stop', 'stop_t', 'stop_phase', 'dist_m', 'lat_end_m', 'head_end_deg', 'toe_apex_mm', 'seconds')}
    info.update({'zip': z, 'seed': SEED, 'surface': SURF, 'placement': PL, 'cmd': CMD, 'frames': fi, 'video_s': fi / 25})
    (OUT.with_suffix('.json')).write_text(json.dumps(info, indent=1, default=float))
    print(json.dumps(info, default=float))


if __name__ == '__main__':
    main()
