#!/usr/bin/env python3
"""Side-by-side video, turn_left(A) | turn_right(A) on the SAME (cell, seed), for one candidate (SIMULATION ONLY).

    .venv/bin/python experiments/turn_compare_v1/cmp/cmp_video.py --cand B --out experiments/turn_compare_v1/results/video_scripted_B [--angle 15]
          [--cell nominal] [--seed N] [--policy ckpt.actor.npz]          (--cand A takes a turn_in_place_v1 .actor.npz as --policy)
Each half: settled HOLD_HOME -> the command -> the turn -> HOLD_HOME -> 3 s hold. Camera above and behind the start heading, following
the torso slowly. Overlays: controller status; SIMULATOR-ONLY heading change and (arcs) endpoint error; an inset top-down map with
the intended arc (dashed), its endpoint (ring) and the torso path so far.
"""
import argparse
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cmp_sim as CS  # noqa: E402
import cmp_scenarios as SC  # noqa: E402

PW, H = 640, 720
COL = {'left': (37, 125, 224), 'right': (244, 114, 48)}
STATUS_COL = {'hold_home': (140, 230, 140), 'turning': (255, 210, 90), 'settling': (150, 210, 255)}


def font(sz, bold=False):
    from PIL import ImageFont
    for p in ('/System/Library/Fonts/Helvetica.ttc', '/System/Library/Fonts/Supplemental/Arial.ttf'):
        try:
            return ImageFont.truetype(p, sz, index=1 if bold and p.endswith('.ttc') else 0)
        except OSError:
            continue
    return ImageFont.load_default()


def cand_spec(name, policy):
    if name == 'A':
        return {'name': 'A', 'kind': 'pivot', 'policy': policy}
    return {'name': name, 'kind': 'arc', 'radius': CS.RADII[name], 'policy': policy}


def render(row, side, angle, label):
    import mujoco
    from PIL import Image, ImageDraw
    TR, plant = row['trace'], row['plant']
    xy0, yaw0 = row['start']
    m = plant.env.model
    m.vis.global_.offwidth, m.vis.global_.offheight = max(m.vis.global_.offwidth, PW), max(m.vis.global_.offheight, H)
    ren = mujoco.Renderer(m, H, PW)
    d = mujoco.MjData(m)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth, cam.elevation, cam.distance = math.degrees(yaw0) + 180.0 + 25.0, -42.0, 1.45
    fB, fM, fS = font(25, True), font(22), font(17)
    R = row['radius_m']
    sg = 1 if side == 'left' else -1
    A = sg * math.radians(angle)
    poly = CS.arc_polyline(R, A, 60) if R else None
    c = COL[side]
    i_cmd = next(i for i, s in enumerate(TR['status']) if s != 'hold_home')
    frames, look, path = [], None, []
    chord = float(np.linalg.norm(CS.arc_point(R, A))) if R else 0.06
    span = max(0.10, 1.6 * (chord + 0.02))
    for i in range(len(TR['t'])):
        d.qpos[:] = TR['qpos'][i]
        mujoco.mj_kinematics(m, d)
        tor = d.qpos[0:3].copy()
        look = tor.copy() if look is None else look + 0.05 * (tor - look)
        cam.lookat[:] = [look[0], look[1], 0.09]
        ren.update_scene(d, cam)
        img = Image.fromarray(ren.render())
        dr = ImageDraw.Draw(img, 'RGBA')
        st = TR['status'][i]
        P = CS.to_start_frame(np.array([TR['x'][i], TR['y'][i]]), xy0, yaw0)
        if i >= i_cmd:
            path.append(P)
        dr.rectangle([0, 0, PW, 92], fill=(0, 0, 0, 175))
        dr.text((16, 10), label, font=fB, fill=c)
        dr.text((16, 52), f'status: {st.upper()}', font=fM, fill=STATUS_COL.get(st, (255, 90, 90)))
        dr.text((PW - 150, 54), f't = {TR["t"][i]:5.1f} s', font=fM, fill=(230, 230, 230))
        rel = math.degrees(TR['yaw'][i] - yaw0) if i >= i_cmd else 0.0
        dr.rectangle([0, H - 74, PW, H], fill=(0, 0, 0, 175))
        dr.text((16, H - 66), f'[sim-only] heading change {rel:+6.1f}°  (target {sg * angle:+.0f}°)', font=fM, fill=(235, 235, 235))
        if poly is not None:
            e = 1000 * float(np.linalg.norm(P - CS.arc_point(R, A))) if i >= i_cmd else float('nan')
            dr.text((16, H - 34), f'[sim-only] distance to the intended endpoint {e:5.0f} mm', font=fS, fill=(200, 200, 200))
        else:
            dist = 1000 * float(np.linalg.norm(P)) if i >= i_cmd else 0.0
            dr.text((16, H - 34), f'[sim-only] torso distance from start {dist:5.0f} mm', font=fS, fill=(200, 200, 200))
        # inset map (start heading up)
        S0, ix, iy = 190, PW - 200, 104
        dr.rectangle([ix, iy, ix + S0, iy + S0], fill=(0, 0, 0, 140), outline=(200, 200, 200))
        sc = S0 / span
        ocx, ocy = ix + S0 / 2, iy + S0 * 0.82

        def Q(v):
            return (ocx - v[1] * sc, ocy - v[0] * sc)
        if poly is not None:
            for k in range(0, len(poly) - 1, 2):
                dr.line([Q(poly[k]), Q(poly[k + 1])], fill=(220, 220, 220), width=2)
            ep = Q(CS.arc_point(R, A))
            dr.ellipse([ep[0] - 5, ep[1] - 5, ep[0] + 5, ep[1] + 5], outline=(220, 220, 220), width=2)
        o = Q((0, 0))
        dr.line([(o[0] - 5, o[1]), (o[0] + 5, o[1])], fill=(230, 230, 230), width=2)
        dr.line([(o[0], o[1] - 5), (o[0], o[1] + 5)], fill=(230, 230, 230), width=2)
        if len(path) > 1:
            dr.line([Q(p) for p in path], fill=c, width=2)
        if path:
            q = Q(path[-1])
            yw = math.radians(rel)
            t = Q((path[-1][0] + 0.12 * span * math.cos(yw), path[-1][1] + 0.12 * span * math.sin(yw)))
            dr.line([q, t], fill=c, width=3)
        dr.text((ix + 6, iy + 4), 'top-down [sim-only]', font=fS, fill=(200, 200, 200))
        frames.append(img)
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cand', required=True, choices=['A', 'B', 'C'])
    ap.add_argument('--out', required=True)
    ap.add_argument('--angle', type=float, default=15.0)
    ap.add_argument('--cell', default='nominal')
    ap.add_argument('--seed', type=int, default=None)
    ap.add_argument('--policy', default=None)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f'{out} exists and is not empty')
    seed = a.seed if a.seed is not None else next(s for s in CS.seed_list('CMP_DEV', a.cell, 20, offset=500) if CS.TurnPlant(a.cell, s).standable)
    from PIL import Image
    cand = cand_spec(a.cand, a.policy)
    who = 'learned' if a.policy else 'scripted baseline'
    what = 'pivot' if a.cand == 'A' else f'arc R {100 * CS.RADII[a.cand]:.0f} cm'
    halves, meta = [], {}
    for side, sg in (('left', 1), ('right', -1)):
        row = SC.run_episode(dict(cand=cand, cell=a.cell, seed=seed, angle_deg=sg * a.angle, post_hold_s=3.0, sweep=False), trace=True)
        halves.append(render(row, side, a.angle, f'{a.cand}: turn_{side}({a.angle:.0f}°)  {what}, {who}'))
        meta[side] = {k: v for k, v in row.items() if k not in ('events', 'trace', 'plant', 'sweep_mask', 'start')}
    n = max(len(h) for h in halves)
    fr = out / 'frames'
    fr.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        im = Image.new('RGB', (2 * PW, H))
        for k, h in enumerate(halves):
            im.paste(h[min(i, len(h) - 1)], (k * PW, 0))
        im.save(fr / f'{i:05d}.jpg', quality=90)
    mp4 = out / f"turn_compare_v1_{a.cand}_{who.replace(' ', '_')}_left_right_{a.angle:.0f}deg.mp4"
    r = subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', '50', '-i', str(fr / '%05d.jpg'), '-c:v', 'libx264',
                        '-pix_fmt', 'yuv420p', '-crf', '21', str(mp4)], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(r.stderr)
    shutil.rmtree(fr)
    meta.update(cand=a.cand, cell=a.cell, seed=seed, angle=a.angle, policy=a.policy, video=str(mp4), seconds=n / 50.0)
    (out / 'video_episodes.json').write_text(json.dumps(meta, indent=1, default=float))
    print('video ->', mp4, f'({n / 50:.1f} s)', {s: (round(meta[s]['heading_err_deg'], 1), round(meta[s].get('end_err_mm', float('nan'))),
                                                     meta[s]['unsafe_reason'] or 'ok') for s in ('left', 'right')})


if __name__ == '__main__':
    main()
