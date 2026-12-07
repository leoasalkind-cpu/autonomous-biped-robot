#!/usr/bin/env python3
"""stop_and_stand_v1 video (SIMULATION ONLY): walk -> stop_and_stand() requested mid-swing -> both feet settle -> 'standing' reported ->
hold (with a repeated stop and a re-delivered copy of the cancelled walk command, both ignored) -> explicitly commanded restart
move_forward(0.25) -> stops and stands again.

    .venv/bin/python experiments/stop_and_stand_v1/sas/sas_video.py --out experiments/stop_and_stand_v1/results/video [--cell nominal]
          [--seed N] [--swing left] [--stand-policy path.npz]
Rendering: MuJoCo offscreen renderer from the recorded qpos; overlays drawn with PIL; encoded with ffmpeg (H.264). The foot-load
bars and distances are SIMULATOR-ONLY measurements (labelled); the controller never sees them.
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
import sas_scenarios as SC  # noqa: E402

W, H = 1280, 720


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--cell', default='nominal')
    ap.add_argument('--seed', type=int, default=SC.SIM.SEEDS['SAS_FINAL'] + 900)
    ap.add_argument('--swing', default='left', choices=('left', 'right'))
    ap.add_argument('--params', default=None, help='JSON file with controller parameters (default: the V1 parameters)')
    ap.add_argument('--stand-policy', default=None)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f'{out} exists and is not empty')
    params = json.loads(Path(a.params).read_text())['params'] if a.params else None
    row = SC.run_episode(dict(scenario='repeat_restart', cell=a.cell, seed=a.seed, params=params, stand_policy=a.stand_policy,
                              stop_at_swing=a.swing, hold_s=5.0), trace=True)
    TR, plant = row.pop('trace'), row.pop('plant')
    import mujoco
    from PIL import Image, ImageDraw, ImageFont
    m = plant.env.model
    m.vis.global_.offwidth, m.vis.global_.offheight = max(m.vis.global_.offwidth, W), max(m.vis.global_.offheight, H)
    ren = mujoco.Renderer(m, H, W)
    d = mujoco.MjData(m)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    ev = row['events']
    yaw0 = plant.env.command.heading0                     # heading at the start of the episode
    cam.azimuth, cam.elevation, cam.distance = math.degrees(yaw0) + 70.0, -12.0, 0.95
    try:
        font = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', 26)
        small = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', 19)
        big = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Bold.ttf', 34)
    except OSError:
        font = small = big = ImageFont.load_default()
    fr = out / 'frames'
    fr.mkdir(parents=True, exist_ok=True)
    t = np.array(TR['t'])
    x0 = np.array([TR['x'][0], TR['y'][0]])
    ahead = np.array([math.cos(yaw0), math.sin(yaw0)])
    look = None
    # event banners: (t, text, colour)
    banners = []
    for e in ev:
        if not e.get('kind'):
            continue
        k = e['kind']
        if k == 'stop_and_stand':
            banners.append((e['t'], f"stop_and_stand(id={e['command_id']})  ->  {'ACCEPTED' if e['accepted'] and 'no change' not in e['why'] else 'no change'}: {e['why']}",
                            (255, 200, 80)))
        elif k == 'move_forward':
            col = (120, 220, 255) if e['accepted'] else (255, 140, 140)
            banners.append((e['t'], f"move_forward(id={e['command_id']})  ->  {'ACCEPTED' if e['accepted'] else 'IGNORED'}: {e['why']}", col))
        elif k == 'standing':
            banners.append((e['t'], f"'standing' reported ({e['settle_s']:.2f} s after the stop request)", (140, 255, 140)))
    for i in range(len(t)):
        d.qpos[:] = TR['qpos'][i]
        mujoco.mj_kinematics(m, d)
        tor = d.qpos[0:3].copy()
        look = tor.copy() if look is None else look + 0.05 * (tor - look)
        cam.lookat[:] = [look[0], look[1], 0.16]
        ren.update_scene(d, cam)
        img = Image.fromarray(ren.render())
        dr = ImageDraw.Draw(img, 'RGBA')
        st = TR['status'][i]
        col = {'walking': (120, 220, 255), 'stopping': (255, 200, 80), 'standing': (140, 255, 140)}.get(st, (255, 90, 90))
        dr.rectangle([0, 0, W, 60], fill=(0, 0, 0, 170))
        dr.text((16, 12), f'stop_and_stand_v1   status: {st.upper()}', font=big, fill=col)
        dr.text((W - 330, 18), f't = {t[i]:6.2f} s  (real time)', font=font, fill=(230, 230, 230))
        fwd = float(ahead @ (np.array([TR['x'][i], TR['y'][i]]) - x0))
        dr.rectangle([0, H - 110, W, H], fill=(0, 0, 0, 170))
        dr.text((16, H - 102), f"command {TR['cmd'][i]:.3f} m/s   reference amplitude {TR['amp'][i]:.2f}   gait phase {TR['phase'][i]:.2f}"
                f"   pitch {TR['pitch'][i]:+.1f}°  roll {TR['roll'][i]:+.1f}°", font=font, fill=(235, 235, 235))
        dr.text((16, H - 66), f'[sim-only] torso distance from start {100 * fwd:+.1f} cm', font=small, fill=(190, 190, 190))
        # foot loads (sim-only)
        for j, (lab, v) in enumerate((('L foot', TR['load_l'][i]), ('R foot', TR['load_r'][i]))):
            y = H - 40 + 0 * j
            x = 16 + j * 330
            dr.text((x, y), f'[sim-only] {lab} load', font=small, fill=(190, 190, 190))
            bx = x + 190
            dr.rectangle([bx, y + 2, bx + 120, y + 20], outline=(150, 150, 150))
            dr.rectangle([bx, y + 2, bx + 120 * min(max(v, 0.0), 1.0), y + 20], fill=(140, 255, 140) if v > 0.1 else (255, 120, 120))
        # banners: show each for 3 s, newest on top
        live = [b for b in banners if b[0] <= t[i] + 1e-9 < b[0] + 3.0][-3:]
        for k, (bt, txt, c) in enumerate(reversed(live)):
            dr.rectangle([0, 70 + 40 * k, W, 106 + 40 * k], fill=(0, 0, 0, 150))
            dr.text((16, 74 + 40 * k), txt[:120], font=small, fill=c)
        img.save(fr / f'{i:05d}.jpg', quality=90)
    mp4 = out / 'stop_and_stand_v1_stop_hold_restart.mp4'
    fps = 1.0 / plant.dt
    r = subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', f'{fps:g}', '-i', str(fr / '%05d.jpg'), '-c:v', 'libx264',
                        '-pix_fmt', 'yuv420p', '-crf', '20', str(mp4)], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(r.stderr)
    shutil.rmtree(fr)
    meta = {k: v for k, v in row.items() if k != 'events'}
    meta['events'] = ev
    meta['video'] = str(mp4)
    (out / 'video_episode.json').write_text(json.dumps(meta, indent=1, default=float))
    print('video ->', mp4, '| stop phase', row['stop_phase'], 'swing (sim)', row['stop_swing_sim'], '| settle', row['settle_s'],
          '| restart ok', row['restart_ok'], '| unsafe', row['unsafe_reason'] or 'none')


if __name__ == '__main__':
    main()
