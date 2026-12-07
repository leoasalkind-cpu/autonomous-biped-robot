"""Night V19 synchronized sequence clips (SIMULATION ONLY): each column = one candidate on the SAME episode (seed, surface, placement, order), re-run
with qpos captured every tick; rows = side view (camera azimuth fixed to the start heading, so turns are visible), top view (world-fixed, the
robot's path), heading panel (measured IMU heading vs the watchdog reference: start heading / clock-anchored plan during turns / commanded
heading) with segment phases. Rendered every 0.08 s of simulation at 25 fps (2x real time)."""
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PKG = HERE.parents[2]
sys.path.insert(0, str(PKG / 'experiments' / 'turn_models' / 'turn_90_v4' / 't4'))
sys.path.insert(0, str(PKG / 'experiments' / 'walk_v9' / 'v9'))
PHASE_COL = {'walk': (37, 99, 235), 'start': (37, 99, 235), 'turn': (147, 51, 234), 'finish': (147, 51, 234), 'braking': (234, 88, 12), 'standing': (21, 128, 61)}


def heading_panel(trace, t, W=420, H=220, h0=None):
    from PIL import Image, ImageDraw
    im = Image.new('RGB', (W, H), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    if not trace:
        return np.asarray(im)
    h0 = trace[0][3] if h0 is None else h0
    T = [x[0] for x in trace]
    t0, t1 = 0.0, max(T[-1], 1.0)
    unw = lambda a: (a - h0 + 180.0) % 360.0 - 180.0   # noqa: E731
    ys = [unw(x[3]) for x in trace] + [unw(x[4]) for x in trace]
    lo, hi = min(ys + [-110]) - 5, max(ys + [110]) + 5
    X = lambda tt: 40 + (W - 50) * (tt - t0) / (t1 - t0)   # noqa: E731
    Y = lambda yy: H - 22 - (H - 50) * (yy - lo) / (hi - lo)   # noqa: E731
    for v in (-90, 0, 90):
        dr.line([(40, Y(v)), (W - 10, Y(v))], fill=(225, 225, 225))
        dr.text((8, Y(v) - 6), f'{v:+d}', fill=(120, 120, 120))
    prev = None
    for x in trace:                                        # phase band along the bottom
        if prev is not None:
            dr.rectangle([X(prev[0]), H - 14, X(x[0]), H - 6], fill=PHASE_COL.get(prev[6], (180, 180, 180)))
        prev = x
    for col, idx in (((37, 99, 235), 4), ((220, 38, 38), 3)):
        pts = [(X(x[0]), Y(unw(x[idx]))) for x in trace if x[0] <= t]
        if len(pts) > 1:
            dr.line(pts, fill=col, width=2)
    dr.text((44, 4), 'heading (deg from start): blue = watchdog reference, red = measured', fill=(20, 20, 20))
    dr.text((44, 16), 'band: blue walk, purple turn, orange braking, green standing', fill=(90, 90, 90))
    dr.line([(X(t), 28), (X(t), H - 16)], fill=(0, 0, 0))
    return np.asarray(im)


def seg_label(row, t):
    for s, nm, ok in zip(row['segs'], row['seg_names'], row['seg_ok']):
        if s['t0_glob'] - 1e-6 <= t <= s['t_end_glob'] + 1e-6:
            return nm, ok, s
    return None, None, None


def make_clip(cols, out_mp4, title, fps_sim=0.08):
    """cols: list of (label, row_with_capture_and_trace)."""
    import seq4
    import v9_video as V9V
    from PIL import Image
    V9V.VW, V9V.VH = 420, 300
    env = seq4.env_for(cols[0][1]['profile'], cols[0][1]['v_turn'])
    views = V9V.Views(env.env.model)
    out_mp4 = Path(out_mp4)
    fd = out_mp4.parent / f'frames_{out_mp4.stem}'
    fd.mkdir(parents=True, exist_ok=True)
    tmax = max(r['capture']['t'][-1] for _, r in cols)
    times = list(np.arange(0.0, tmax, fps_sim)) + [tmax] * 25            # hold the final frame for 1 s
    for fi, t in enumerate(times):
        blocks = []
        for label, r in cols:
            cap = r['capture']
            te = min(t, cap['t'][-1])
            k = int(np.clip(np.searchsorted(np.asarray(cap['t']), te, side='right') - 1, 0, len(cap['t']) - 1))
            q = np.asarray(cap['qpos'][k])
            h0 = cap['yaw0']
            side = views.render(q, 'side', h0, np.asarray(cap['xy0']))
            top = views.render(q, 'top', h0, np.asarray(cap['xy0']), ruler=False)
            nm, ok, s = seg_label(r, te)
            lines = [(f'{label}', (20, 20, 20)), (f"{r['surface']} | order {r['order']} | t {te:5.1f} s", (60, 60, 60))]
            if nm:
                lines.append((f'segment: {nm}', (37, 99, 235)))
            if te >= cap['t'][-1] - 1e-6:
                if r['completed']:
                    lines.append(('SEQUENCE COMPLETED', (21, 128, 61)))
                else:
                    f = r['first_fail'] or {}
                    lines.append((f"FAILED at {f.get('segment')}: {f.get('why')}", (185, 28, 28)))
            side = V9V.text(side, lines, size=11)
            tr = [x for x in r['trace']]
            blocks.append(np.concatenate([np.asarray(side), np.asarray(top), heading_panel(tr, te, W=420, H=220, h0=math.degrees(h0))], axis=0))
            blocks.append(np.full((blocks[-1].shape[0], 4, 3), 40, np.uint8))
        g = np.concatenate(blocks[:-1], axis=1)
        g = V9V.text(np.ascontiguousarray(g.astype(np.uint8)), [(title, (0, 0, 0))], xy=(5, g.shape[0] - 16), size=11) if False else g
        g = g[:g.shape[0] - g.shape[0] % 2, :g.shape[1] - g.shape[1] % 2]
        Image.fromarray(g.astype(np.uint8)).save(fd / f'f{fi:05d}.png')
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', '25', '-i', str(fd / 'f%05d.png'), '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '24',
                    '-movflags', '+faststart', str(out_mp4)], check=True)
    shutil.rmtree(fd)
    return out_mp4
