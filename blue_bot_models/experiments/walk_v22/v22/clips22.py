"""V22 matched clips (SIMULATION ONLY): every condition on the SAME start (seed, mat-like floor, v7_cad cover placement), 0.025 m/s.
  side_<seed>.mp4  side view (camera azimuth fixed to the start heading), real time: clearance and step length; per-foot overlay.
  top_<seed>.mp4   top-down, camera heading fixed to the START heading: the intended straight line (blue dots from the start position along the
                   start heading) and the torso trail (red); lateral offset and heading error printed."""
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

import common22 as C

sys.path.insert(0, str(C.PKG / 'experiments' / 'walk_v9' / 'v9'))


def make(outdir, conds, seeds, cmd=0.025):
    import eval22
    import v9_video as V9V
    from PIL import Image
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    V9V.VW, V9V.VH = 360, 300
    out = []
    for seed in seeds:
        caps = []
        for label, z, pattern in conds:
            r = eval22.run({'label': label, 'zip': z, 'pattern': pattern, 'cmd': cmd, 'seed': seed, 'surface': 'mat', 'placement': 'v7_cad', 'set': 'FINAL',
                            'capture': True})
            caps.append((label, r))
        env = eval22.env()
        views = V9V.Views(env.env.model)
        for kind in ('side', 'top'):
            fd = outdir / f'frames_{kind}_{seed}'
            fd.mkdir(exist_ok=True)
            n = max(len(r['_capture']['qpos']) for _, r in caps)
            for fi, k in enumerate(range(0, n, 2)):
                blocks = []
                for label, r in caps:
                    cp = r['_capture']
                    j = min(k, len(cp['qpos']) - 1)
                    q = np.asarray(cp['qpos'][j])
                    h, o = cp['yaw0'], np.asarray(cp['xy0'])
                    ax = np.array([math.cos(h), math.sin(h)])
                    lat = np.array([-ax[1], ax[0]])
                    d = q[0:2] - o
                    if kind == 'side':
                        im = views.render(q, 'side', h, o)
                        lines = [(label, (20, 20, 20)), (f"t {j * 0.02:4.1f} s  toe apex L/R {_f(r['toe_apex_mm']['phys_left'])}/{_f(r['toe_apex_mm']['phys_right'])} mm  "
                                                         f"step L/R {_f(r['step_mm']['phys_left'])}/{_f(r['step_mm']['phys_right'])} mm", (60, 60, 60))]
                    else:
                        line = [(o + s * ax, np.array([0.15, 0.35, 0.95, 1.0], np.float32)) for s in np.arange(-0.1, 2.0, 0.01)]
                        trail = [(np.asarray(cp['qpos'][i][0:2]), np.array([0.85, 0.15, 0.15, 1.0], np.float32)) for i in range(0, j + 1, 5)]
                        im = views.render(q, 'top', h, o, ruler=False, paths=line + trail)
                        q0 = np.asarray(cp['qpos'][0])
                        hd = math.degrees((_byaw(q) - _byaw(q0) + math.pi) % (2 * math.pi) - math.pi)     # heading change since the start
                        lines = [(label, (20, 20, 20)), (f"t {j * 0.02:4.1f} s  along line {100 * float(d @ ax):5.1f} cm  off line {100 * float(d @ lat):+5.1f} cm  heading {hd:+5.1f} deg",
                                                         (60, 60, 60)), ('blue = intended line (start pose)   red = torso trail', (90, 90, 90))]
                    if j >= len(cp['qpos']) - 1:
                        lines.append(('COMPLETED 15 s' if r['completed'] else f"STOP: {r['stop']} at {r['stop_t']:.1f} s", (21, 128, 61) if r['completed'] else (185, 28, 28)))
                    blocks.append(np.asarray(V9V.text(im, lines, size=10)))
                    blocks.append(np.full((V9V.VH, 4, 3), 40, np.uint8))
                g = np.concatenate(blocks[:-1], axis=1)
                g = g[:g.shape[0] - g.shape[0] % 2, :g.shape[1] - g.shape[1] % 2]
                Image.fromarray(g.astype(np.uint8)).save(fd / f'f{fi:05d}.png')
            mp4 = outdir / f'{kind}_{seed}.mp4'
            subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', '25', '-i', str(fd / 'f%05d.png'), '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '24',
                            '-movflags', '+faststart', str(mp4)], check=True)
            shutil.rmtree(fd)
            out.append({'clip': str(mp4), 'seed': seed, 'kind': kind, 'outcomes': {l: {'completed': r['completed'], 'stop': r['stop'], 'stop_t': r['stop_t']} for l, r in caps}})
    return out


def _byaw(q):
    return math.atan2(2 * (q[3] * q[6] + q[4] * q[5]), 1 - 2 * (q[5] ** 2 + q[6] ** 2))


def _f(x):
    return '-' if x is None else f'{x:.0f}'
