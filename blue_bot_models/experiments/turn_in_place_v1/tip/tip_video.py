#!/usr/bin/env python3
"""Side-by-side video: turn_left(A) | turn_right(A) on the SAME (cell, seed) (SIMULATION ONLY).

    .venv/bin/python experiments/turn_in_place_v1/tip/tip_video.py --out experiments/turn_in_place_v1/results/video_baseline [--angle 15]
          [--cell nominal] [--seed N] [--policy ckpt.actor.npz]
Each half: settled HOLD_HOME -> the command -> compact pivot steps -> HOLD_HOME -> 3 s hold. Fixed camera above and behind the start
heading (so the rotation is visible), following the torso position slowly. Overlays: status / sub-phase from the controller, and the
SIMULATOR-ONLY heading change, distance from the start and a compass (start grey, target dashed, now in colour).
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
import tip_scenarios as SC  # noqa: E402
import tip_sim as SIM  # noqa: E402

PW, H = 640, 720
COL = {'left': (37, 125, 224), 'right': (244, 114, 48)}
STATUS_COL = {'hold_home': (140, 230, 140), 'turning': (255, 210, 90), 'settling': (150, 210, 255)}


def font(sz, bold=False):
    for p in (('/System/Library/Fonts/Supplemental/Arial Bold.ttf' if bold else '/System/Library/Fonts/Supplemental/Arial.ttf'),
              '/System/Library/Fonts/Helvetica.ttc'):
        try:
            from PIL import ImageFont
            return ImageFont.truetype(p, sz)
        except OSError:
            continue
    from PIL import ImageFont
    return ImageFont.load_default()


def render(row, TR, plant, side, angle, label):
    import mujoco
    from PIL import Image, ImageDraw
    m = plant.env.model
    m.vis.global_.offwidth, m.vis.global_.offheight = max(m.vis.global_.offwidth, PW), max(m.vis.global_.offheight, H)
    ren = mujoco.Renderer(m, H, PW)
    d = mujoco.MjData(m)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    i_cmd = next(i for i, s in enumerate(TR['status']) if s != 'hold_home')
    yaw0 = TR['yaw'][i_cmd]
    cam.azimuth, cam.elevation, cam.distance = math.degrees(yaw0) + 180.0 + 25.0, -42.0, 1.35
    fB, fM, fS = font(30, True), font(22), font(17)
    x0 = np.array([TR['x'][i_cmd], TR['y'][i_cmd]])
    frames, look = [], None
    c = COL[side]
    sg = 1 if side == 'left' else -1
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
        sub = TR['sub'][i] if st != 'hold_home' else ''
        dr.rectangle([0, 0, PW, 92], fill=(0, 0, 0, 175))
        dr.text((16, 10), label, font=fB, fill=c)
        dr.text((16, 52), f"status: {st.upper()}" + (f"  ({sub})" if sub else ''), font=fM, fill=STATUS_COL.get(st, (255, 90, 90)))
        dr.text((PW - 150, 16), f't = {TR["t"][i]:5.1f} s', font=fM, fill=(230, 230, 230))
        rel = math.degrees(TR['yaw'][i] - yaw0) if i >= i_cmd else 0.0
        dist = 1000 * float(np.linalg.norm(np.array([TR['x'][i], TR['y'][i]]) - x0)) if i >= i_cmd else 0.0
        dr.rectangle([0, H - 74, PW, H], fill=(0, 0, 0, 175))
        dr.text((16, H - 66), f'[sim-only] heading change {rel:+6.1f}°  (target {sg * angle:+.0f}°)', font=fM, fill=(235, 235, 235))
        dr.text((16, H - 34), f'[sim-only] torso distance from start {dist:5.0f} mm', font=fS, fill=(200, 200, 200))
        # compass: start heading up
        cx, cy, R = PW - 70, 160, 48
        dr.ellipse([cx - R, cy - R, cx + R, cy + R], fill=(0, 0, 0, 120), outline=(200, 200, 200))
        for a, colr, w in ((0.0, (170, 170, 170), 3), (math.radians(sg * angle), (230, 230, 230), 1), (math.radians(rel), c, 4)):
            dr.line([(cx, cy), (cx - R * math.sin(a), cy - R * math.cos(a))], fill=colr, width=w)
        frames.append(img)
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--angle', type=float, default=15.0)
    ap.add_argument('--cell', default='nominal')
    ap.add_argument('--seed', type=int, default=None)
    ap.add_argument('--policy', default=None)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f'{out} exists and is not empty')
    seed = a.seed
    if seed is None:                                   # the same pair as the top-down plot's first panel entry
        seed = next(s for s in SIM.seed_list('TIP_DEV', a.cell, 10, offset=900) if SIM.TurnPlant(a.cell, s).standable)
    from PIL import Image
    halves, meta = [], {}
    for side, sg in (('left', 1), ('right', -1)):
        row = SC.run_episode(dict(cell=a.cell, seed=seed, angle_deg=sg * a.angle, turn_policy=a.policy, post_hold_s=3.0), trace=True)
        TR, plant = row.pop('trace'), row.pop('plant')
        who = 'learned' if a.policy else 'scripted'
        halves.append(render(row, TR, plant, side, a.angle, f'turn_{side}({a.angle:.0f}°)  {who}'))
        meta[side] = {k: v for k, v in row.items() if k not in ('events',)}
    n = max(len(h) for h in halves)
    fr = out / 'frames'
    fr.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        im = Image.new('RGB', (2 * PW, H))
        for k, h in enumerate(halves):
            im.paste(h[min(i, len(h) - 1)], (k * PW, 0))
        im.save(fr / f'{i:05d}.jpg', quality=90)
    mp4 = out / f"turn_in_place_v1_left_right_{a.angle:.0f}deg.mp4"
    r = subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', '50', '-i', str(fr / '%05d.jpg'), '-c:v', 'libx264',
                        '-pix_fmt', 'yuv420p', '-crf', '21', str(mp4)], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(r.stderr)
    shutil.rmtree(fr)
    meta.update(cell=a.cell, seed=seed, angle=a.angle, policy=a.policy, video=str(mp4), seconds=n / 50.0)
    (out / 'video_episodes.json').write_text(json.dumps(meta, indent=1, default=float))
    print('video ->', mp4, f'({n / 50:.1f} s)', {s: (round(meta[s]['heading_change_deg'], 2), round(meta[s]['max_dist_mm']), meta[s]['unsafe_reason'] or 'ok')
                                                for s in ('left', 'right')})


if __name__ == '__main__':
    main()
