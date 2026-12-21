#!/usr/bin/env python3
"""V120 student video (SIMULATION ONLY): a checkpoint of the imitation student (physics, realistic servo + Pi bus model, the Pi's
tilt 30 deg / gyro 3 rad/s stops ON) next to expert B (kinematic) started from the same pose at the same phase; joint angles of the
left leg (student solid, expert dashed) and the distance run. Best of N attempts (deterministic policy, different random starts and
physics), real speed, then 4x slow motion of the first 2 s.
    student_video_v120.py <checkpoint stem> [--tries 6] [--out videos/name.mp4] [--label text]"""
import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import expert_video_v120 as EV  # noqa: E402
import imit120 as I  # noqa: E402

W_, H_ = 1440, 810
VID_GYRO = float(os.environ.get('V120_VIDEO_GYRO', I.PI_GYRO))     # 12-17: default = the Pi's real gyro stop
FPS = 30


def load_policy(stem):
    import speed  # noqa: F401
    import common132  # noqa: F401
    import common13  # noqa: F401
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    m = PPO.load(stem + '.zip', device='cpu', custom_objects={'learning_rate': 3e-4, 'lr_schedule': lambda _: 3e-4, 'clip_range': lambda _: 0.2})
    dummy = DummyVecEnv([I.make_env(0, 1)])
    vn = VecNormalize.load(stem + '_vecnormalize.pkl', dummy)
    vn.training, vn.norm_reward = False, False
    st = json.loads(Path(stem + '_state.json').read_text()) if Path(stem + '_state.json').exists() else {}
    return m, vn, st


def run_attempt(m, vn, seed, v_tgt):
    mon = I.make_env(0, seed)()
    e = mon.env
    e.set_limits(VID_GYRO, v_tgt)                        # the Pi's own gyro stop for the video (V120_VIDEO_GYRO: diagnostic override, labelled)
    obs, _ = mon.reset(seed=seed)
    rec = []
    x0 = e.data.qpos[0:2].copy()
    h = e.command.heading_target
    hv = np.array([math.cos(h), math.sin(h)])
    done, info = False, {}
    while not done:
        ph = e.phase()
        rec.append({'qpos': e.data.qpos.copy(), 'phase': ph, 'q': e.data.qpos[e.qpos_idx].copy(), 'qe': I.at(e.X['q'], ph),
                    'x': float((e.data.qpos[0:2] - x0) @ hv), 'on': (e.foot_forces() > 0.05 * e.weight).copy()})
        a, _ = m.predict(vn.normalize_obs(obs[None])[0], deterministic=True)
        obs, r, te, tr, info = mon.step(a)
        done = te or tr
    rec.append({'qpos': e.data.qpos.copy(), 'phase': e.phase(), 'q': e.data.qpos[e.qpos_idx].copy(), 'qe': I.at(e.X['q'], e.phase()),
                'x': float((e.data.qpos[0:2] - x0) @ hv), 'on': (e.foot_forces() > 0.05 * e.weight).copy()})
    return e, rec, info.get('imit', {}), x0, h


def main():
    import mujoco
    ap = argparse.ArgumentParser()
    ap.add_argument('stem')
    ap.add_argument('--tries', type=int, default=6)
    ap.add_argument('--out', default=None)
    ap.add_argument('--label', default='')
    a = ap.parse_args()
    m, vn, st = load_policy(a.stem)
    v_tgt = float(st.get('v_tgt', 0.2))
    tries = []
    for k in range(a.tries):
        e, rec, im, x0, h = run_attempt(m, vn, 4_400_000 + 37 * k, v_tgt)
        tries.append((len(rec), e, rec, im, x0, h))
    tries.sort(key=lambda t: -t[0])
    _, e, rec, im, x0, h = tries[0]
    summary = [{'len_s': t[3].get('len_s'), 'stop': t[3].get('stop'), 'v': t[3].get('v'), 'dist_m': t[3].get('dist_m'),
                'flight_match': t[3].get('flight_match'), 'pose_rms_deg': t[3].get('pose_rms_deg')} for t in tries]
    X = e.X
    B = EV.load_expert(I.EXPERT.stem.replace('expert_v120_', ''))          # 12-17: the teacher the student trained on (V120_EXPERT)
    XN = 'teacher ' + B['name'].split('_')[0]
    m_ = e.model
    pose = EV.Pose(e)
    pose.fwd = np.array([math.cos(h), math.sin(h), 0.0])
    pose.ax = np.cross([0.0, 0.0, 1.0], pose.fwd)
    pose.yaw = h
    d = mujoco.MjData(m_)
    cam = mujoco.MjvCamera()
    rS = mujoco.Renderer(m_, 405, 480, max_geom=12000)
    # expert ghost: same start phase, its own path from the student's start point
    ph0 = rec[0]['phase']
    T = X['period_s']

    def expert_state(t):
        ph = ph0 + t / T
        n, f = divmod(ph, 1.0)
        n0, f0 = divmod(ph0, 1.0)
        xe = (n * 2 * B['step_m'] + EV.at(B, f, 'root_x')) - (n0 * 2 * B['step_m'] + EV.at(B, f0, 'root_x'))
        return EV.at(B, f, 'q'), xe, EV.at(B, f, 'root_z')

    def render_student(i, az, dist, elev=-6.0):
        d.qpos[:] = rec[i]['qpos']
        mujoco.mj_forward(m_, d)
        p = d.xpos[e.root]
        cam.lookat[:] = [p[0], p[1], 0.17]
        cam.distance, cam.elevation, cam.azimuth = dist * 1.45, elev, math.degrees(h) + az
        rS.update_scene(d, camera=cam)
        return rS.render()

    def render_expert(t):
        q, xe, z = expert_state(t)
        pose.d.qpos[:] = 0.0
        p = np.array([x0[0], x0[1], 0.0]) + xe * pose.fwd
        pose.d.qpos[0:3] = [p[0], p[1], z]
        qp = np.empty(4)
        base = np.empty(4)
        mujoco.mju_mulQuat(base, np.array([math.cos(h / 2), 0, 0, math.sin(h / 2)]), np.array([math.cos(-EV_YAW0[0] / 2), 0, 0, math.sin(-EV_YAW0[0] / 2)]))
        mujoco.mju_mulQuat(qp, base, pose.base_quat)
        q2 = np.empty(4)
        mujoco.mju_mulQuat(q2, np.concatenate([[math.cos(X['pitch_rad'] / 2)], math.sin(X['pitch_rad'] / 2) * pose.ax]), qp)
        pose.d.qpos[3:7] = q2
        pose.d.qpos[e.qpos_idx] = q
        mujoco.mj_forward(m_, pose.d)
        pp = pose.d.xpos[e.root]
        cam.lookat[:] = [pp[0], pp[1], 0.17]
        cam.distance, cam.elevation, cam.azimuth = 0.8 * 1.45, -6.0, math.degrees(h) + 90.0
        rS.update_scene(pose.d, camera=cam)
        return rS.render()

    # the home orientation's own yaw (so the ghost faces the student's heading)
    dd = mujoco.MjData(m_)
    mujoco.mj_resetDataKeyframe(m_, dd, e.home_key)
    mujoco.mj_forward(m_, dd)
    f0 = (dd.xmat[e.root].reshape(3, 3) @ EV.X._body_from_robot())[:, 0]
    EV_YAW0 = [math.atan2(f0[1], f0[0])]

    # static plot: left leg joints vs time + distance
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    tt = np.arange(len(rec)) * 0.02
    Q = np.degrees(np.array([r['q'] for r in rec]))
    QE = np.degrees(np.array([r['qe'] for r in rec]))
    xs = np.array([r['x'] for r in rec])
    xe = np.array([expert_state(t)[1] for t in tt])
    fig, ax = plt.subplots(1, 4, figsize=(14.4, 4.05), dpi=100)
    for j, (ji, lab) in enumerate(((1, 'left hip pitch'), (2, 'left knee'), (3, 'left ankle'))):
        ax[j].plot(tt, QE[:, ji], 'k--', lw=1.2, label=XN)
        ax[j].plot(tt, Q[:, ji], color='#2b6cd9', lw=1.6, label='student')
        ax[j].set_title(f'{lab} (deg)', fontsize=10); ax[j].tick_params(labelsize=8); ax[j].set_xlabel('s', fontsize=8)
    ax[0].legend(fontsize=8)
    ax[3].plot(tt, 100 * xe, 'k--', lw=1.2, label=f"{XN} {100 * B['speed_mps']:.0f} cm/s")
    ax[3].plot(tt, 100 * xs, color='#2b6cd9', lw=1.6, label='student')
    ax[3].set_title('distance (cm)', fontsize=10); ax[3].tick_params(labelsize=8); ax[3].legend(fontsize=8); ax[3].set_xlabel('s', fontsize=8)
    fig.tight_layout(); fig.canvas.draw()
    pimg = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    boxes = [x.get_position() for x in ax]
    xlims = [x.get_xlim() for x in ax]
    plt.close(fig)

    out = Path(a.out) if a.out else HERE / 'videos' / (Path(a.stem).name + '.mp4')
    ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W_}x{H_}', '-r', str(FPS), '-i', '-',
                           '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', str(out)], stdin=subprocess.PIPE)

    def lab(img, t1, t2=None, col=(255, 255, 255)):
        im_ = Image.fromarray(img)
        dr = ImageDraw.Draw(im_)
        dr.rectangle([0, 0, im_.width, 30 if t2 is None else 54], fill=(0, 0, 0))
        dr.text((8, 4), t1, font=EV.F22, fill=col)
        if t2:
            dr.text((8, 30), t2, font=EV.F18, fill=(200, 200, 200))
        return np.asarray(im_)

    def frame(t, slow):
        i = min(int(round(t / 0.02)), len(rec) - 1)
        r = rec[i]
        on = r['on']
        air = 'BOTH FEET IN THE AIR' if not on.any() else ('both feet down' if on.all() else ('left foot down' if on[0] else 'right foot down'))
        ex = lab(render_expert(i * 0.02), f'{XN} (target)', f"{100 * expert_state(i * 0.02)[1]:.1f} cm")
        stu = lab(render_student(i, 90.0, 0.8), f"student {a.label}", f"t {i * 0.02:.2f} s  {100 * r['x']:.1f} cm  {air}",
                  col=(255, 255, 255) if on.any() else (255, 120, 120))
        fr = lab(render_student(i, 180.0, 0.75), 'student front' + (f'   slow motion x{slow}' if slow > 1 else '   real speed'))
        top = np.concatenate([ex, stu, fr], 1)
        im_ = Image.fromarray(pimg.copy())
        dr = ImageDraw.Draw(im_)
        for bx, xl in zip(boxes, xlims):
            x = (bx.x0 + (i * 0.02 - xl[0]) / (xl[1] - xl[0]) * (bx.x1 - bx.x0)) * im_.width
            dr.line([(x, (1 - bx.y1) * im_.height), (x, (1 - bx.y0) * im_.height)], fill=(220, 40, 40), width=2)
        return np.concatenate([top, np.asarray(im_)], 0)

    def title(lines, n):
        im_ = Image.new('RGB', (W_, H_), (12, 12, 16))
        dr = ImageDraw.Draw(im_)
        y = 60
        for k, ln in enumerate(lines):
            dr.text((60, y), ln, font=EV.F28 if k == 0 else EV.F22, fill=(255, 255, 255) if k == 0 else (220, 220, 220)); y += 44 if k == 0 else 36
        arr = np.asarray(im_)
        for _ in range(n):
            ff.stdin.write(arr.tobytes())

    dur = (len(rec) - 1) * 0.02
    title([f"V120 student {a.label}: copying {XN} (physics; tilt stop 30 deg, gyro stop {VID_GYRO:.1f} rad/s" + (" = the real Pi)" if VID_GYRO == I.PI_GYRO else " - RELAXED, the Pi's is %.1f)" % I.PI_GYRO),
           f"checkpoint {Path(a.stem).name}; best of {a.tries} attempts from random points of the cycle:",
           *[f"   attempt: {s['len_s']:.2f} s, stop {s['stop'] or 'none (full 10 s)'}, distance {100 * (s['dist_m'] or 0):.1f} cm"
             + (f", speed {100 * s['v']:.1f} cm/s" if s['v'] else '') + (f", flight steps matched {100 * s['flight_match']:.0f} %" if s['flight_match'] is not None else '')
             for s in summary],
           f"shown: the longest ({dur:.2f} s), real speed then 4x slow motion of the first 2 s"], int(4 * FPS))
    n_rt = max(int(dur * FPS), 1)
    for k in range(n_rt + int(0.5 * FPS)):
        ff.stdin.write(frame(min(k / FPS, dur), 1).astype(np.uint8).tobytes())
    for k in range(int(min(dur, 2.0) * 4 * FPS)):
        ff.stdin.write(frame(k / FPS / 4.0, 4).astype(np.uint8).tobytes())
    ff.stdin.close()
    ff.wait()
    (out.with_suffix('.json')).write_text(json.dumps({'stem': a.stem, 'attempts': summary, 'shown_s': dur, 'v_tgt': v_tgt}, indent=1, default=float))
    print('wrote', out, json.dumps(summary, default=float))


if __name__ == '__main__':
    main()
