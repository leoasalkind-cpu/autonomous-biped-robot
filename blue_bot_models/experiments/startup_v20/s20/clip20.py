"""startup_v20 synchronized start clips (SIMULATION ONLY): parent and candidate on the SAME attempt (seed, surface, placement, stress, family,
order), side view (camera azimuth fixed to the start heading), the first 3 s after each chosen start command, real time (25 fps, 0.04 s per
frame). Overlay: signed pitch (+ = nose down) and pitch rate from the start log trace, the start kind, the outcome."""
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PKG = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PKG / 'experiments' / 'walk_v9' / 'v9'))


def _trace_at(st, t):
    tr = st.get('trace') or []
    best = None
    for x in tr:
        if x[0] <= t + 1e-9:
            best = x
    return best


def make_start_clip(cols, labels, out_mp4, window=3.0, dt=0.04):
    """cols: list of (name, row) with row['capture'] and row['starts'] (traces kept); labels: start labels to show, in order."""
    import run20
    import v9_video as V9V
    from PIL import Image
    V9V.VW, V9V.VH = 480, 360
    env = run20.env_for(cols[0][1]['profile'], cols[0][1]['v_turn'])
    views = V9V.Views(env.env.model)
    out_mp4 = Path(out_mp4)
    fd = out_mp4.parent / f'frames_{out_mp4.stem}'
    fd.mkdir(parents=True, exist_ok=True)
    fi = 0
    for lab in labels:
        for k in range(int(round(window / dt)) + 13):                     # + ~0.5 s hold at the end of each start
            tt = min(k * dt, window)
            blocks = []
            for name, r in cols:
                st = next((s for s in r['starts'] if s['label'] == lab), None)
                seg = next((s for s in r['segs'] if st is not None and s['i'] == st['i']), None)
                cap = r['capture']
                T = np.asarray(cap['t'])
                if st is None or seg is None:
                    im = np.full((V9V.VH, V9V.VW, 3), 235, np.uint8)
                    im = V9V.text(im, [(f'{name}: start "{lab}" not reached', (185, 28, 28))], size=12)
                    blocks.append(np.asarray(im))
                    blocks.append(np.full((V9V.VH, 4, 3), 40, np.uint8))
                    continue
                tg = seg['t0_glob'] + tt
                j = int(np.clip(np.searchsorted(T, tg, side='right') - 1, 0, len(T) - 1))
                q = np.asarray(cap['qpos'][j])
                yaw0 = st['yaw0']                                                 # radians (env yaw at the start command)
                side = views.render(q, 'side', yaw0, np.asarray(st['xy0']))
                x = _trace_at(st, tt)
                lines = [(f'{name}', (20, 20, 20)), (f'start: {lab}   t = {tt:4.2f} s after the command', (60, 60, 60))]
                if x is not None:
                    col = (185, 28, 28) if x[1] > 10 else (20, 20, 20)
                    lines.append((f'pitch {x[1]:+5.1f} deg (+ nose down)  rate {x[2]:+5.0f} deg/s  roll {x[3]:+4.1f}', col))
                if st.get('stop') and st.get('stop_t') is not None and tt >= st['stop_t'] - 1e-9:
                    lines.append((f"PROTECTIVE STOP: {st['stop']} at {st['stop_t']:.2f} s", (185, 28, 28)))
                blocks.append(np.asarray(V9V.text(side, lines, size=12)))
                blocks.append(np.full((V9V.VH, 4, 3), 40, np.uint8))
            g = np.concatenate(blocks[:-1], axis=1)
            g = g[:g.shape[0] - g.shape[0] % 2, :g.shape[1] - g.shape[1] % 2]
            Image.fromarray(g.astype(np.uint8)).save(fd / f'f{fi:05d}.png')
            fi += 1
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', '25', '-i', str(fd / 'f%05d.png'), '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '23',
                    '-movflags', '+faststart', str(out_mp4)], check=True)
    shutil.rmtree(fd)
    return out_mp4
