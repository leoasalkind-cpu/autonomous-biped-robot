#!/usr/bin/env python3
"""V120 expert video (SIMULATION ONLY, kinematic playback - no physics): the photo frame for the current phase, expert A (the photo's
exact form in BlueBot's joint ranges, servo-speed tempo) and expert B (robot-sized, the student's reference) side by side at the same
phase; then expert B at its real speed (side + front) and in slow motion; joint curves with a cursor.
    expert_video_v120.py  -> videos/expert_v120.mp4"""
import glob
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import expert_v120 as X  # noqa: E402

W, H = 1440, 810
FPS = 30
BOXES = X.__dict__.get('BOXES') or {1: (5, 5, 100, 102), 2: (100, 5, 200, 102), 3: (200, 5, 300, 102), 4: (300, 5, 400, 102),
                                    5: (5, 125, 100, 226), 6: (100, 125, 200, 226), 7: (200, 125, 300, 226), 8: (300, 125, 400, 226)}


def font(sz):
    for f in ('/System/Library/Fonts/Supplemental/Arial.ttf', '/System/Library/Fonts/Helvetica.ttc', '/Library/Fonts/Arial.ttf'):
        try:
            return ImageFont.truetype(f, sz)
        except OSError:
            pass
    return ImageFont.load_default()


F18, F22, F28 = font(18), font(22), font(28)


def load_expert(name):
    R = json.loads((HERE / 'results' / f'expert_v120_{name}.json').read_text())
    for k in ('q', 'qd', 'root_x', 'root_z', 'root_vx', 'root_vz', 'stance', 'sole_z'):
        R[k] = np.asarray(R[k], float)
    return R


def at(R, phase, key):
    A = R[key]
    nb = A.shape[0]
    x = (phase % 1.0) * nb - 0.5
    i0 = int(math.floor(x)); f = x - i0
    return (1 - f) * A[i0 % nb] + f * A[(i0 + 1) % nb]


def root_x(R, t):
    """forward position at time t (cycles add their advance)"""
    T = R['period_s']
    n, ph = divmod(t / T, 1.0)
    cyc = 2.0 * R['step_m']
    return n * cyc + at(R, ph, 'root_x')


class Pose:
    def __init__(self, e):
        import mujoco
        self.mj, self.e = mujoco, e
        self.m = e.model
        self.d = mujoco.MjData(self.m)
        mujoco.mj_resetDataKeyframe(self.m, self.d, e.home_key)
        self.base_quat = self.d.qpos[3:7].copy()
        mujoco.mj_forward(self.m, self.d)
        Rr = self.d.xmat[e.root].reshape(3, 3) @ X._body_from_robot()
        f = Rr[:, 0]
        self.fwd = np.array([f[0], f[1], 0.0]) / np.linalg.norm(f[:2])
        self.ax = np.cross([0.0, 0.0, 1.0], self.fwd)
        self.yaw = math.atan2(self.fwd[1], self.fwd[0])

    def set(self, q8, x, z, pitch, lateral=0.0):
        mj, d = self.mj, self.d
        d.qpos[:] = 0.0
        p = x * self.fwd + lateral * self.ax
        d.qpos[0:3] = [p[0], p[1], z]
        qp = np.empty(4)
        mj.mju_mulQuat(qp, np.concatenate([[math.cos(pitch / 2)], math.sin(pitch / 2) * self.ax]), self.base_quat)
        d.qpos[3:7] = qp
        d.qpos[self.e.qpos_idx] = q8
        mj.mj_forward(self.m, d)


def render(rend, pose, cam, az_deg, dist, look_z=0.17, elev=-6.0):
    dist = dist * 1.45
    p = pose.d.xpos[pose.e.root]
    cam.lookat[:] = [p[0], p[1], look_z]
    cam.distance, cam.elevation, cam.azimuth = dist, elev, math.degrees(pose.yaw) + az_deg
    rend.update_scene(pose.d, camera=cam)
    return rend.render()


def photo_frames():
    f = glob.glob(str(HERE.parent.parent / 'experiments' / 'example_images' / 'Screenshot 2026-12-16*'))[0]
    im = Image.open(f).convert('RGB')
    return {k: im.crop(b) for k, b in BOXES.items()}


LEAD_PHASE = {5: 0.833, 6: 0.917, 1: 0.917, 2: 0.0, 7: 0.0, 3: 0.083, 8: 0.083, 4: 0.167}


def photo_for(phase_photo):
    """the frame whose leading-leg phase is nearest (either leg can lead: half a cycle apart)"""
    best, bd = None, 9
    for k, p in LEAD_PHASE.items():
        for off in (0.0, 0.5):
            dd = abs(((phase_photo - p - off) + 0.5) % 1.0 - 0.5)
            if dd < bd:
                best, bd = k, dd
    return best, bd


def plot_img(A, B, w, h):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(w / 100, h / 100), dpi=100)
    ph = (np.arange(A['bins']) + 0.5) / A['bins']
    for j, (k, lab) in enumerate((('hip_pitch', 'hip pitch (+ = leg back)'), ('knee', 'knee bend'), ('ankle', 'ankle (- = toes up)'))):
        a = ax[j]
        a.plot(ph, A['curves_deg'][k], color='#d9822b', lw=2, label='A exact form')
        a.plot(ph, B['curves_deg'][k], color='#2b6cd9', lw=2.5, label='B robot-sized')
        a.axvspan(0, B['duty'], color='0.92', zorder=0)
        a.set_title(f'left {lab}, deg', fontsize=10)
        a.set_xlabel('phase (grey: B foot on the ground)', fontsize=8)
        a.tick_params(labelsize=8)
        if j == 0:
            a.legend(fontsize=8, loc='lower right')
    fig.tight_layout()
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    boxes = [a.get_position() for a in ax]
    plt.close(fig)
    return img, boxes


def main():
    import mujoco
    env = X.make_env()
    import os
    A, B = load_expert(os.environ.get('V120_EXP_A', 'A_exact_form')), load_expert(os.environ.get('V120_EXP_B', 'B_robot'))
    frames = photo_frames()
    pose = Pose(env)
    m = env.model
    cam = mujoco.MjvCamera()
    rS = mujoco.Renderer(m, 405, 540, max_geom=12000)
    rF = mujoco.Renderer(m, 405, 360, max_geom=12000)
    pimg, pboxes = plot_img(A, B, 1080, 405)
    out = HERE / 'videos' / os.environ.get('V120_VIDEO', 'expert_v120.mp4')
    ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                           '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', str(out)], stdin=subprocess.PIPE)
    pwB = X.warp(B['duty'])
    global LAB_A, LAB_B
    LAB_A = 'A3: photo form, full swing' if os.environ.get('V120_EXP_A', '').startswith('A3') else 'expert A: exact form'
    LAB_B = 'A3 half swing' if os.environ.get('V120_EXP_A', '').startswith('A3') else 'expert B: robot-sized (student target)'                                      # B phase -> photo phase

    def photo_panel(pph, w, h, title):
        k, dd = photo_for(pph)
        fr = frames[k].resize((w, int(w * frames[k].height / frames[k].width)), Image.LANCZOS)
        canvas = Image.new('RGB', (w, h), (20, 20, 20))
        canvas.paste(fr, (0, (h - fr.height) // 2))
        dr = ImageDraw.Draw(canvas)
        dr.text((8, 6), title, font=F18, fill=(255, 255, 255))
        dr.text((8, h - 26), f'photo frame {k}' + (' (nearest)' if dd > 0.03 else ''), font=F18, fill=(255, 230, 120))
        return np.asarray(canvas)

    def label(img, txt, sub=None, color=(255, 255, 255)):
        im = Image.fromarray(img)
        dr = ImageDraw.Draw(im)
        dr.rectangle([0, 0, im.width, 30 if sub is None else 54], fill=(0, 0, 0))
        dr.text((8, 4), txt, font=F22, fill=color)
        if sub:
            dr.text((8, 30), sub, font=F18, fill=(200, 200, 200))
        return np.asarray(im)

    def plot_panel(phA, phB):
        im = Image.fromarray(pimg.copy())
        dr = ImageDraw.Draw(im)
        for bx in pboxes:
            for ph, col in ((phA, (217, 130, 43)), (phB, (43, 108, 217))):
                x = (bx.x0 + (ph % 1.0) * (bx.x1 - bx.x0)) * im.width
                dr.line([(x, (1 - bx.y1) * im.height), (x, (1 - bx.y0) * im.height)], fill=col, width=2)
        return np.asarray(im)

    def frame_compare(t_cyc):
        """phase-synced A | B (both at photo phase pph); t_cyc = cycles"""
        phB = t_cyc % 1.0
        pph = float(np.interp(phB, (np.arange(B['bins']) + 0.5) / B['bins'], pwB, period=1.0))
        phA = pph
        qA, qB = at(A, phA, 'q'), at(B, phB, 'q')
        pose.set(qA, at(A, phA, 'root_x'), at(A, phA, 'root_z'), A['pitch_rad'])
        a_img = label(render(rS, pose, cam, 90.0, 0.75), LAB_A, f"{A['cadence_steps_per_s']:.1f} steps/s, {100 * A['speed_mps']:.0f} cm/s, flight {1000 * A['flight_s_per_step']:.0f} ms/step")
        pose.set(qB, at(B, phB, 'root_x'), at(B, phB, 'root_z'), B['pitch_rad'])
        b_img = label(render(rS, pose, cam, 90.0, 0.75), LAB_B, f"{B['cadence_steps_per_s']:.1f} steps/s, {100 * B['speed_mps']:.0f} cm/s, flight {1000 * B['flight_s_per_step']:.0f} ms/step")
        top = np.concatenate([photo_panel(pph, 360, 405, 'Muybridge (same phase)'), a_img, b_img], 1)
        pose.set(qB, at(B, phB, 'root_x'), at(B, phB, 'root_z'), B['pitch_rad'])
        fimg = label(render(rF, pose, cam, 180.0, 0.7), 'B front')
        bot = np.concatenate([fimg, plot_panel(phA, phB)], 1)
        return np.concatenate([top, bot], 0)

    def frame_real(t, slow):
        """expert B at its real speed (t seconds of expert time)"""
        T = B['period_s']
        phB = (t / T) % 1.0
        pph = float(np.interp(phB, (np.arange(B['bins']) + 0.5) / B['bins'], pwB, period=1.0))
        qB = at(B, phB, 'q')
        x = root_x(B, t)
        pose.set(qB, x, at(B, phB, 'root_z'), B['pitch_rad'])
        st = B['stance'][int(phB * B['bins']) % B['bins']]
        air = 'BOTH FEET IN THE AIR' if st.max() < 0.5 else ('left foot down' if st[0] > 0.5 else 'right foot down')
        s_img = label(render(rS, pose, cam, 90.0, 0.8, elev=-4.0), f"{LAB_B.split(':')[0]} {'slow motion x' + str(slow) if slow > 1 else 'real speed'}  t = {t:.2f} s",
                      f'{100 * x:.1f} cm   {air}', color=(255, 255, 255) if st.max() > 0.5 else (255, 120, 120))
        f_img = label(render(rS, pose, cam, 180.0, 0.75), 'front')
        top = np.concatenate([photo_panel(pph, 360, 405, 'Muybridge (same phase)'), s_img, f_img], 1)
        bot = np.concatenate([label(render(rF, pose, cam, 135.0, 0.8, elev=-15.0), 'three-quarter view'), plot_panel(pph, phB)], 1)
        return np.concatenate([top, bot], 0)

    def title(txt, lines, n):
        im = Image.new('RGB', (W, H), (12, 12, 16))
        dr = ImageDraw.Draw(im)
        dr.text((60, 60), txt, font=F28, fill=(255, 255, 255))
        y = 130
        for ln in lines:
            dr.text((60, y), ln, font=F22, fill=(220, 220, 220)); y += 38
        a = np.asarray(im)
        for _ in range(n):
            ff.stdin.write(a.tobytes())

    if os.environ.get('V120_EXP_A', '').startswith('A3'):
        title('Teacher A3: the photo pose sequence, re-timed for BlueBot (kinematic playback, no physics)', [
            "Same poses as expert A (the one you preferred), with your fixes so far:",
            "  - knee limit raised to 85 deg in the simulation, so the back knee folds up like the photo (the real left knee is limited to 67.7 deg)",
            "  - no big vertical jump: each step has a 40 ms flight, the take-off speed the robot can actually make",
            "  - swing feet lifted where they hit the floor (still dipping ~10 mm in places: see part 2)",
            f"  - re-timed so no joint moves faster than BlueBot's servos: left = full swing, {A['period_s']:.2f} s per cycle, {100 * A['speed_mps']:.0f} cm/s",
            f"    right = the same at half the swing, {B['period_s']:.2f} s per cycle, {100 * B['speed_mps']:.0f} cm/s",
            'Part 1: both at the same phase next to the photo (slowed to 4 s per cycle). Part 2: the half-swing version at real speed, then slow motion.'], int(5 * FPS))
    else:
        title('V120 running expert from the Muybridge photo (kinematic playback, no physics)', [
        'Joint angles read from the 8 photo frames (both legs per frame), smoothed into one running cycle.',
        f"A = the photo's exact form in BlueBot's joint ranges. At BlueBot's servo speed it takes {A['period_s']:.2f} s per cycle,",
        f"   and a third of each step in the air means {A['apex_rise_mm']:.0f} mm jumps (take-off {A['takeoff_vz_mps']:.1f} m/s): impossible for the robot",
        '   (its best simulated two-leg jump: 0.26 m/s).',
        f"B = the same joint curves with the largest swing the servos allow at {B['period_s']:.2f} s per cycle ({B['cadence_steps_per_s']:.0f} steps/s):",
        f"   {100 * B['speed_mps']:.0f} cm/s, both feet off the ground {1000 * B['flight_s_per_step']:.0f} ms every step. This is what the student copies.",
        'Part 1: A and B side by side at the same phase (slowed to 4 s per cycle).',
        'Part 2: B at real speed, then 4x slow motion.'], int(4.5 * FPS))
    for i in range(int(2 * 4.0 * FPS)):                           # 2 cycles, 4 s each
        ff.stdin.write(frame_compare(i / (4.0 * FPS)).astype(np.uint8).tobytes())
    for i in range(int(3.0 * FPS)):                               # real speed 3 s
        ff.stdin.write(frame_real(i / FPS, 1).astype(np.uint8).tobytes())
    for i in range(int(6.0 * FPS)):                               # 4x slow motion: 1.5 s of expert time
        ff.stdin.write(frame_real(i / FPS / 4.0, 4).astype(np.uint8).tobytes())
    ff.stdin.close()
    ff.wait()
    print('wrote', out)


if __name__ == '__main__':
    main()
