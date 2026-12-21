#!/usr/bin/env python3
"""Teacher running forward (SIMULATION ONLY, kinematic playback = the mechanical motion only, no physics): the teacher's joint cycle and
body path repeated until it has covered DIST metres, real speed. Views: side camera following the robot, front camera following it, and
a fixed wide side view of the whole track. Floor marks every 10 cm (white), every 50 cm (yellow), start (green) and finish (red).
    teacher_run_video_v120.py [expert name, default A3_exact_form] [--dist 2.0]"""
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import expert_video_v120 as EV  # noqa: E402

W, H, FPS = 1440, 810, 30


def add_marks(scn, start, fwd, lat, dist):
    import mujoco
    def box(p, size, rgba):
        if scn.ngeom >= scn.maxgeom:
            return
        g = scn.geoms[scn.ngeom]
        R = np.stack([fwd, lat, [0.0, 0.0, 1.0]], 1)
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_BOX, np.asarray(size, float), np.asarray(p, float), R.reshape(-1), np.asarray(rgba, np.float32))
        scn.ngeom += 1
    n = int(round(dist / 0.1))
    for k in range(n + 1):
        x = k * 0.1
        p = start + x * fwd + np.array([0.0, 0.0, 0.0006])
        if k == 0:
            box(p, (0.004, 0.12, 0.0006), (0.1, 0.9, 0.2, 1))
        elif k == n:
            box(p, (0.004, 0.12, 0.0006), (0.95, 0.15, 0.1, 1))
        elif k % 5 == 0:
            box(p, (0.0025, 0.10, 0.0006), (1.0, 0.85, 0.1, 1))
        else:
            box(p, (0.0015, 0.07, 0.0006), (0.95, 0.95, 0.95, 1))


def main():
    import mujoco
    name = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith('--') else 'A3_exact_form'
    dist = float(sys.argv[sys.argv.index('--dist') + 1]) if '--dist' in sys.argv else 2.0
    env = EV.X.make_env()
    R = EV.load_expert(name)
    pose = EV.Pose(env)
    m = env.model
    m.vis.global_.offwidth, m.vis.global_.offheight = max(m.vis.global_.offwidth, 1440), max(m.vis.global_.offheight, 810)
    cam = mujoco.MjvCamera()
    rA = mujoco.Renderer(m, 540, 960, max_geom=12000)
    rB = mujoco.Renderer(m, 540, 480, max_geom=12000)
    rC = mujoco.Renderer(m, 270, 1440, max_geom=12000)
    T = R['period_s']
    v = R['speed_mps']
    t_end = dist / v + 0.03
    x0 = EV.root_x(R, 0.0)
    start = np.array([0.0, 0.0, 0.0]) + (x0 + 0.0) * pose.fwd          # robot root at t = 0 (the mark sits under it)
    out = HERE / 'videos' / f'teacher_run_{name}_{int(round(dist * 100))}cm.mp4'
    ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                           '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', '-movflags', '+faststart', str(out)], stdin=subprocess.PIPE)

    def shot(rend, look, az, d_, el):
        cam.lookat[:] = look
        cam.distance, cam.elevation, cam.azimuth = d_, el, math.degrees(pose.yaw) + az
        rend.update_scene(pose.d, camera=cam)
        add_marks(rend.scene, start, pose.fwd, pose.ax, dist)
        return rend.render()

    def lab(img, lines, big=True):
        im = Image.fromarray(img)
        dr = ImageDraw.Draw(im)
        h_ = 8 + 30 * len(lines)
        dr.rectangle([0, 0, im.width, h_], fill=(0, 0, 0))
        for i, ln in enumerate(lines):
            dr.text((10, 4 + 30 * i), ln, font=EV.F22 if (i == 0 and big) else EV.F18, fill=(255, 255, 255) if i == 0 else (210, 210, 210))
        return np.asarray(im)

    n = int(math.ceil((t_end + 1.0) * FPS))
    for k in range(n):
        t = min(k / FPS, t_end)
        ph = (t / T) % 1.0
        x = EV.root_x(R, t)
        pose.set(EV.at(R, ph, 'q'), x, EV.at(R, ph, 'root_z'), R['pitch_rad'])
        st = R['stance'][int(ph * R['bins']) % R['bins']]
        foot = 'BOTH FEET IN THE AIR' if st.max() < 0.5 else ('left foot on the ground' if st[0] > 0.5 else 'right foot on the ground')
        p = pose.d.xpos[env.root]
        dx = x - x0
        A = lab(shot(rA, [p[0], p[1], 0.15], 90.0, 1.05, -6.0),
                [f'{name}: mechanical motion only (kinematic playback, no physics)   real speed',
                 f't = {t:5.2f} s    distance {100 * dx:5.1f} cm / {100 * dist:.0f} cm    {foot}'])
        B = lab(shot(rB, [p[0], p[1], 0.15], 180.0, 0.95, -6.0), ['front'])
        mid = start + 0.5 * dist * pose.fwd
        C = lab(shot(rC, [mid[0], mid[1], 0.12], 90.0, 2.35, -10.0),
                [f'whole track: green = start, yellow every 50 cm, red = {100 * dist:.0f} cm    '
                 f'{100 * v:.0f} cm/s, {R["cadence_steps_per_s"]:.1f} steps/s, step {100 * R["step_m"]:.1f} cm, flight {1000 * R["flight_s_per_step"]:.0f} ms per step'], big=False)
        frame = np.concatenate([np.concatenate([A, B], 1), C], 0)
        ff.stdin.write(frame.astype(np.uint8).tobytes())
    ff.stdin.close()
    ff.wait()
    print('wrote', out, f'{t_end:.2f} s for {dist} m')


if __name__ == '__main__':
    main()
