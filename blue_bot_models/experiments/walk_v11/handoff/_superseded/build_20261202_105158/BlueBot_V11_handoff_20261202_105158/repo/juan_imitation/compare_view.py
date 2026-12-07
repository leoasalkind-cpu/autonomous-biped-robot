#!/usr/bin/env python3
"""Synchronized 2x2 MuJoCo comparison of four walking policies (SIMULATION ONLY; no training, nothing existing is written).

  1 ORIGINAL JUAN   Juan's pretrained policy (juan_learns_to_walk-main/checkpoints/juan_v7_12b_pushes_best) on JUAN'S OWN
                    robot and environment (biped_rl BipedEnv), his own VecNormalize, at his own command speed. Different
                    morphology / mass / servos: NOT physics-matched to Blue Bot (labelled in the panel).
  2 GOAL V2         runs_v2/walk_v2_goal2_5m/best_goal_policy in Goal V2's evaluation environment (BlueBotGoal3Env,
                    Goal V2 reference), vecnormalize.pkl
  3 JUAN 500K       runs_v2/juan_50m_measured/checkpoints/checkpoint_500k.zip in BlueBotJuanEnv (Juan reference, 9 mm
                    crouch) built from that checkpoint's own _config.json, with its _vecnormalize.pkl
  4 JUAN LATEST     the newest FULLY WRITTEN checkpoint of the same run (zip + vecnormalize + config present, untouched
                    for >= 60 s, zip integrity checked), same environment
The three Blue Bot panels share: start pose (calibrated crouch), seed, physics case, mass (measured robot 1.711 kg,
'cover_shell' placement), command and ramp. Default command = the floor trial's (0.025 m/s, 0.01 m/s^2 ramp from t = 0),
so the first 2 s show the startup lunge; --mode goal uses the 0.5 m goal task of the evaluations.

Pipeline: simulate each policy once (deterministic) and record its state every control step -> render all four with
MuJoCo's offscreen renderer (side camera following the robot) -> 2x2 frames with labels, live speed / distance / torso
pitch / roll / safety stop and a pitch strip -> MP4s (full + startup at 0.25x, macOS AVFoundation encoder) -> player.

    .venv/bin/python juan_imitation/compare_view.py                      # simulate, render, encode, open the player
    .venv/bin/python juan_imitation/compare_view.py --play comparisons/compare_view_<stamp>   # replay without re-simulating

Player keys: SPACE pause/play | LEFT/RIGHT one 20 ms step (paused) | 1 2 3 4 = speed 1x 0.5x 0.25x 0.1x |
             B replay the startup (t = 0, 0.25x, pauses at 2.5 s) | R restart | slider = scrub | Q / Esc quit
Outputs only in a NEW folder: comparisons/compare_view_<stamp>/ (frames/, compare.mp4, startup_0.25x.mp4, meta.json).
"""
import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
JUAN_REPO = Path.home() / 'Downloads' / 'juan_learns_to_walk-main'
JUAN_CKPT = JUAN_REPO / 'checkpoints' / 'juan_v7_12b_pushes_best'
V2_DIR = ROOT / 'runs_v2' / 'walk_v2_goal2_5m' / 'best_goal_policy'
CK_DIR = ROOT / 'runs_v2' / 'juan_50m_measured' / 'checkpoints'
OUT_ROOT = ROOT / 'comparisons'
for p in (str(ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

PANEL_W, RENDER_H, STRIP_H = 720, 405, 90
FRAME_DT = 0.02                 # 50 frames per simulated second (Blue Bot control rate)
MASS = ('cover_shell', 1.711)   # measured robot with covers
STOP_TILT = 15.0


# ---------------------------------------------------------------------------------------------- checkpoints
def latest_checkpoint(ck_dir=CK_DIR, min_age_s=60.0):
    """Newest checkpoint whose zip, _vecnormalize.pkl and _config.json all exist, none modified for min_age_s, and
    whose zip passes an integrity check. Returns (steps_k, zip, pkl, config) or None."""
    now = time.time()
    cands = sorted((int(m.group(1)), p) for p in ck_dir.glob('checkpoint_*k.zip') if (m := re.fullmatch(r'checkpoint_(\d+)k\.zip', p.name)))
    for k, z in reversed(cands):
        pkl, cfg = ck_dir / f'checkpoint_{k}k_vecnormalize.pkl', ck_dir / f'checkpoint_{k}k_config.json'
        files = (z, pkl, cfg)
        if not all(f.exists() and f.stat().st_size > 0 for f in files):
            continue
        if any(now - f.stat().st_mtime < min_age_s for f in files):
            continue
        try:
            with zipfile.ZipFile(z) as zf:
                if zf.testzip() is not None:
                    continue
            json.loads(cfg.read_text())
        except (zipfile.BadZipFile, OSError, ValueError):
            continue
        return k, z, pkl, cfg
    return None


def load_sb3(zip_path, pkl_path, make_dummy):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    vn = VecNormalize.load(str(pkl_path), DummyVecEnv([make_dummy]))
    vn.training, vn.norm_reward = False, False
    return PPO.load(str(zip_path), device='cpu'), vn


# ---------------------------------------------------------------------------------------------- simulation
def _bluebot_command(env, mode, speed):
    if mode == 'robot':                          # the floor trial: constant command, 0.01 m/s^2 ramp from t = 0
        from blue_bot_rl.v2.command_seq import CommandSequence
        from blue_bot_rl.v2.env_goal3 import _SeqCtrl
        seq = CommandSequence(env.np_random, env.cfg.episode_seconds, accel=(0.01, 0.01))
        seq.segments, seq.pattern = [(speed, 1e9)], 'constant'
        env.ctrl, env.mode = _SeqCtrl(seq), 'velocity'
        env.target = env.start_xy + 1e3 * env.ahead


def sim_bluebot(spec, a):
    """spec: dict(kind 'v2' | 'juan', zip, pkl, cfg_d). Identical seed / case / mass / command for every Blue Bot."""
    from blue_bot_rl.v2 import gait_lab as G
    if spec['kind'] == 'v2':
        from blue_bot_rl.v2.env_goal3 import BlueBotGoal3Env as Env
    else:
        from env_juan import BlueBotJuanEnv as Env
    import mass_variants as MV
    cfg_d = json.loads(json.dumps(spec['cfg_d']))
    cfg_d['base']['episode_seconds'] = a.seconds + 1.0
    env = Env(cfg_d)
    if spec['kind'] == 'juan':
        env.forced_mass = MASS                     # BlueBotJuanEnv applies it inside its own physics reset
    else:
        MV.apply(env, *MASS)                       # as juan_imitation/ji_eval.py does for BlueBotGoal3Env
    obs = G.reset_episode(env, a.case, 'goal', target=a.target if a.mode == 'goal' else 5.0, speed=a.speed, seed=a.seed)
    _bluebot_command(env, a.mode, a.speed)
    env._max_steps = int(round((a.seconds + 1.0) / env.dt))
    model, vn = load_sb3(spec['zip'], spec['pkl'], lambda: Env(cfg_d))
    m, d = env.model, env.data
    rec = {'qpos': [], 't': [], 'com': [], 'pitch': [], 'roll': [], 'cmd': []}
    stop, h0 = None, env.yaw()
    for _ in range(int(round(a.seconds / env.dt))):
        act = model.predict(vn.normalize_obs(obs[None]), deterministic=True)[0][0]
        obs, _, term, trunc, info = env.step(act)
        g = env.gravity_robot()
        rec['qpos'].append(d.qpos.copy()); rec['t'].append(env.episode.t); rec['com'].append(d.subtree_com[env.root].copy())
        rec['pitch'].append(math.degrees(math.atan2(g[0], -g[2]))); rec['roll'].append(math.degrees(math.atan2(g[1], -g[2])))
        rec['cmd'].append(float(env.command.vec[0]))
        if term or trunc:
            mm = info.get('episode_metrics', {})
            why = next((k for k in ('tilt', 'gyro', 'heading') if mm.get(f'stop_{k}')), None)
            why = why or ('fell' if mm.get('fell') else 'broke' if mm.get('broke') else 'goal reached' if mm.get('reached') else 'episode end')
            if term:
                stop = {'t': env.episode.t, 'reason': {'tilt': f'tilt > {STOP_TILT:.0f} deg', 'gyro': 'body rotation rate',
                                                       'heading': 'heading off > 20 deg'}.get(why, why)}
            break
    return env, rec, stop, h0, env.dt


def sim_juan_original(a):
    sys.path.insert(0, str(JUAN_REPO))
    from biped_rl.runs import load_policy
    from biped_rl.tasks.locomotion import BipedEnv, EnvConfig
    cfg = EnvConfig.load(JUAN_CKPT)                # his policy's own training servo model (as juan_replay.py)
    cfg.randomization.push_velocity = 0.0
    cfg.randomization.physics_curriculum = False
    cfg.randomization.enabled = a.case == 'randomized'
    model, norm = load_policy(JUAN_CKPT, cfg)
    env = BipedEnv(cfg.to_dict())
    obs, _ = env.reset(seed=a.seed, options={'speed': a.juan_speed})
    m, d, rb = env.model, env.data, env.robot
    rec = {'qpos': [], 't': [], 'com': [], 'pitch': [], 'roll': [], 'cmd': []}
    stop, h0, t = None, env.yaw(), 0.0
    for _ in range(int(round(a.seconds / env.dt))):
        obs, _, term, trunc, info = env.step(model.predict(norm.normalize_obs(obs), deterministic=True)[0])
        t += env.dt
        g = env.root_rot().T @ np.array([0.0, 0.0, -1.0])
        rec['qpos'].append(d.qpos.copy()); rec['t'].append(t); rec['com'].append(d.subtree_com[rb.root].copy())
        rec['pitch'].append(math.degrees(math.atan2(g[0], -g[2]))); rec['roll'].append(math.degrees(math.atan2(g[1], -g[2])))
        rec['cmd'].append(a.juan_speed)
        if term:
            stop = {'t': t, 'reason': 'terminated by Juan env (fall)'}
            break
        if trunc:
            break
    return env, rec, stop, h0, env.dt


# ---------------------------------------------------------------------------------------------- rendering
def _font(size):
    from PIL import ImageFont
    for f in ('/System/Library/Fonts/Supplemental/Arial.ttf', '/System/Library/Fonts/Helvetica.ttc', '/Library/Fonts/Arial.ttf'):
        if os.path.exists(f):
            return ImageFont.truetype(f, size)
    return ImageFont.load_default(size=size)


def derive(p):
    """forward distance along the start heading, forward speed (0.5 s window) from the recorded CoM."""
    com = np.array(p['rec']['com']); t = np.array(p['rec']['t'])
    c, s = math.cos(p['h0']), math.sin(p['h0'])
    fwd = c * (com[:, 0] - com[0, 0]) + s * (com[:, 1] - com[0, 1])
    w = max(1, int(round(0.5 / p['dt'])))
    v = np.zeros_like(fwd)
    for i in range(len(fwd)):
        j = max(0, i - w)
        v[i] = (fwd[i] - fwd[j]) / max(t[i] - t[j], 1e-9) if i > j else 0.0
    p['fwd'], p['v'] = fwd, v
    p['pitch0'] = p['rec']['pitch'][0]


def _floor_marks(p):
    """10 cm marks across the walking line (white, every 50 cm longer) and a red start line, drawn into the scene."""
    import mujoco
    sc = p['renderer'].scene
    c, s_ = math.cos(p['h0']), math.sin(p['h0'])
    R = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]], float).flatten()
    x0 = np.array(p['rec']['com'][0][:2])
    for j in range(-2, int(p['marks_m'] * 10) + 1):
        if sc.ngeom >= sc.maxgeom:
            break
        start = j == 0
        half_w = 0.09 if start else (0.07 if j % 5 == 0 else 0.04)
        pos = [x0[0] + c * 0.1 * j, x0[1] + s_ * 0.1 * j, 0.0006]
        rgba = [0.95, 0.15, 0.15, 1] if start else [0.92, 0.92, 0.92, 0.9]
        mujoco.mjv_initGeom(sc.geoms[sc.ngeom], mujoco.mjtGeom.mjGEOM_BOX, [0.003 if start else 0.0018, half_w, 0.0005], pos, R, rgba)
        sc.ngeom += 1


def render_all(panels, out, seconds):
    import mujoco
    from PIL import Image, ImageDraw
    fr = out / 'frames'
    fr.mkdir(parents=True, exist_ok=True)
    f_title, f_sub, f_val, f_small = _font(22), _font(14), _font(15), _font(12)
    for p in panels:
        m = p['env'].model
        m.vis.global_.offwidth, m.vis.global_.offheight = max(m.vis.global_.offwidth, PANEL_W), max(m.vis.global_.offheight, RENDER_H)
        p['renderer'] = mujoco.Renderer(m, RENDER_H, PANEL_W)
        p['data'] = mujoco.MjData(m)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.azimuth, cam.elevation = math.degrees(p['h0']) + 90.0, -8.0
        cam.distance = p['cam_dist']
        p['cam'] = cam
        opt = mujoco.MjvOption()
        opt.geomgroup[:] = 1                       # Juan's robot bodies are in geom group 3 (hidden by default)
        p['opt'] = opt
    n = int(round(seconds / FRAME_DT))
    for k in range(n):
        t = k * FRAME_DT
        canvas = Image.new('RGB', (2 * PANEL_W, 2 * (RENDER_H + STRIP_H)), (18, 18, 22))
        for idx, p in enumerate(panels):
            rec = p['rec']
            i = min(int(round(t / p['dt'])) - 1, len(rec['t']) - 1)
            i = max(i, 0)
            d = p['data']
            d.qpos[:] = rec['qpos'][i]
            mujoco.mj_kinematics(p['env'].model, d)
            if p['follow']:
                com = rec['com'][i]
                p['cam'].lookat[:] = [com[0], com[1], p['look_z']]
            else:
                p['cam'].lookat[:] = p['fixed_lookat']
            p['renderer'].update_scene(d, p['cam'], p['opt'])
            _floor_marks(p)
            img = Image.fromarray(p['renderer'].render())
            dr = ImageDraw.Draw(img, 'RGBA')
            stopped = p['stop'] is not None and t >= p['stop']['t'] - 1e-9
            dr.rectangle([0, 0, PANEL_W, 74], fill=(0, 0, 0, 150))
            dr.text((10, 6), p['title'], font=f_title, fill=p['color'])
            dr.text((10, 34), p['sub'], font=f_sub, fill=(220, 220, 220))
            dr.text((10, 53), p['sub2'], font=f_sub, fill=(255, 210, 120) if p['warn'] else (190, 190, 190))
            pit = rec['pitch'][i] - p['pitch0']
            vals = [f"t {t:5.2f} s", f"cmd {rec['cmd'][i]:.3f} m/s", f"speed {p['v'][i]:+.3f} m/s", f"distance {100 * p['fwd'][i]:+6.1f} cm",
                    f"pitch {pit:+5.1f} deg", f"roll {rec['roll'][i]:+5.1f} deg"]
            dr.rectangle([0, RENDER_H - 30, PANEL_W, RENDER_H], fill=(0, 0, 0, 150))
            x = 10
            for v in vals:
                col = (255, 90, 90) if v.startswith('pitch') and abs(pit) >= 10 else (235, 235, 235)
                dr.text((x, RENDER_H - 25), v, font=f_val, fill=col)
                x += dr.textlength(v, font=f_val) + 13
            if t <= 2.0:
                dr.text((PANEL_W - 170, 80), 'STARTUP (first 2 s)', font=f_sub, fill=(255, 210, 120))
            if stopped:
                dr.rectangle([0, 150, PANEL_W, 200], fill=(170, 20, 20, 210))
                msg = f"SAFETY STOP at {p['stop']['t']:.2f} s: {p['stop']['reason']}"
                dr.text((PANEL_W / 2 - dr.textlength(msg, font=f_val) / 2, 163), msg, font=f_val, fill=(255, 255, 255))
            ox, oy = (idx % 2) * PANEL_W, (idx // 2) * (RENDER_H + STRIP_H)
            canvas.paste(img, (ox, oy))
            # pitch strip: whole run, -15..+20 deg, 15 deg tilt-stop line, cursor
            sd = ImageDraw.Draw(canvas)
            y0, y1 = oy + RENDER_H + 6, oy + RENDER_H + STRIP_H - 16
            lo, hi = -15.0, 20.0
            ymap = lambda v: y1 - (min(max(v, lo), hi) - lo) / (hi - lo) * (y1 - y0)
            xmap = lambda tt: ox + 50 + tt / seconds * (PANEL_W - 60)
            sd.rectangle([ox, oy + RENDER_H, ox + PANEL_W, oy + RENDER_H + STRIP_H], fill=(30, 30, 36))
            for lv, col in ((15, (200, 60, 60)), (0, (90, 90, 100)), (-15, (200, 60, 60))):
                sd.line([xmap(0), ymap(lv), xmap(seconds), ymap(lv)], fill=col, width=1)
                sd.text((ox + 6, ymap(lv) - 7), f'{lv:+d}°', font=f_small, fill=(170, 170, 170))
            sd.rectangle([xmap(0), y0, xmap(2.0), y1], outline=(120, 100, 40))
            P = np.array(rec['pitch']) - p['pitch0']
            T = np.array(rec['t'])
            pts = [(xmap(tt), ymap(pv)) for tt, pv in zip(T, P)]
            if len(pts) > 1:
                sd.line(pts, fill=p['color'], width=2)
            sd.line([xmap(t), y0, xmap(t), y1], fill=(255, 255, 255), width=1)
            sd.text((ox + 50, y1 + 1), 'torso pitch [deg] (+ = forward) over the whole run; box = first 2 s; red = 15° floor tilt stop',
                    font=f_small, fill=(160, 160, 160))
        canvas.save(fr / f'{k:05d}.jpg', quality=88)
        if k % 100 == 0:
            print(f'  frame {k}/{n}', flush=True)
    return n


# ---------------------------------------------------------------------------------------------- MP4 (AVFoundation)
SWIFT = r'''
import AVFoundation
import AppKit
let a = CommandLine.arguments
let dir = a[1], out = a[2], fps = Double(a[3])!, limit = a.count > 4 ? Int(a[4])! : Int.max
let fm = FileManager.default
let files = try! fm.contentsOfDirectory(atPath: dir).filter { $0.hasSuffix(".jpg") }.sorted().prefix(limit)
let first = NSImage(contentsOfFile: dir + "/" + files.first!)!
var r0 = CGRect(origin: .zero, size: first.size)
let cg0 = first.cgImage(forProposedRect: &r0, context: nil, hints: nil)!
let w = cg0.width, h = cg0.height
try? fm.removeItem(atPath: out)
let wr = try! AVAssetWriter(outputURL: URL(fileURLWithPath: out), fileType: .mp4)
let inp = AVAssetWriterInput(mediaType: .video, outputSettings: [AVVideoCodecKey: AVVideoCodecType.h264, AVVideoWidthKey: w, AVVideoHeightKey: h,
    AVVideoCompressionPropertiesKey: [AVVideoAverageBitRateKey: 8_000_000]])
let ad = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: inp, sourcePixelBufferAttributes: [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32ARGB, kCVPixelBufferWidthKey as String: w, kCVPixelBufferHeightKey as String: h])
wr.add(inp); wr.startWriting(); wr.startSession(atSourceTime: .zero)
for (i, f) in files.enumerated() {
    autoreleasepool {
        let im = NSImage(contentsOfFile: dir + "/" + f)!
        var r = CGRect(origin: .zero, size: im.size)
        let cg = im.cgImage(forProposedRect: &r, context: nil, hints: nil)!
        var pb: CVPixelBuffer?
        CVPixelBufferPoolCreatePixelBuffer(nil, ad.pixelBufferPool!, &pb)
        CVPixelBufferLockBaseAddress(pb!, [])
        let ctx = CGContext(data: CVPixelBufferGetBaseAddress(pb!), width: w, height: h, bitsPerComponent: 8, bytesPerRow: CVPixelBufferGetBytesPerRow(pb!), space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.noneSkipFirst.rawValue)!
        ctx.draw(cg, in: CGRect(x: 0, y: 0, width: w, height: h))
        CVPixelBufferUnlockBaseAddress(pb!, [])
        while !inp.isReadyForMoreMediaData { usleep(2000) }
        ad.append(pb!, withPresentationTime: CMTime(value: Int64(i) * 1000, timescale: Int32(fps * 1000)))
    }
}
inp.markAsFinished()
let sem = DispatchSemaphore(value: 0)
wr.finishWriting { sem.signal() }
sem.wait()
print("wrote \(out) (\(files.count) frames, \(fps) fps)")
'''


def encode_mp4(frames_dir, out_mp4, fps, limit=None):
    bin_dir = OUT_ROOT / '.bin'
    exe = bin_dir / 'encode_mp4'
    if not exe.exists():
        bin_dir.mkdir(parents=True, exist_ok=True)
        src = bin_dir / 'encode_mp4.swift'
        src.write_text(SWIFT)
        r = subprocess.run(['swiftc', '-O', str(src), '-o', str(exe)], capture_output=True, text=True)
        if r.returncode != 0:
            print('MP4 encoder could not be compiled (frames and the player still work):', r.stderr[-400:])
            return False
    cmd = [str(exe), str(frames_dir), str(out_mp4), str(fps)] + ([str(limit)] if limit else [])
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(r.stdout.strip() or r.stderr[-400:])
    return r.returncode == 0


# ---------------------------------------------------------------------------------------------- player
def play(folder, scale=None):
    import tkinter as tk
    from PIL import Image, ImageTk
    folder = Path(folder)
    meta = json.loads((folder / 'meta.json').read_text())
    files = sorted((folder / 'frames').glob('*.jpg'))
    n, dt = len(files), meta['frame_dt']
    root = tk.Tk()
    root.title('Blue Bot walking comparison - ' + folder.name)
    W, H = Image.open(files[0]).size
    if scale is None:
        scale = min(1.0, (root.winfo_screenwidth() - 40) / W, (root.winfo_screenheight() - 170) / H)
    size = (int(W * scale), int(H * scale))
    st = {'i': 0, 'play': True, 'speed': 1.0, 'stop_at': None, 'job': None, 'img': None}
    lab = tk.Label(root, bg='black')
    lab.pack()
    info = tk.Label(root, font=('Menlo', 12), anchor='w', justify='left')
    info.pack(fill='x')
    slider = tk.Scale(root, from_=0, to=n - 1, orient='horizontal', showvalue=False, length=size[0],
                      command=lambda v: show(int(float(v)), from_slider=True))
    slider.pack(fill='x')
    tk.Label(root, font=('Menlo', 11), fg='#666', text='SPACE pause/play   LEFT/RIGHT step 20 ms   1 2 3 4 = 1x 0.5x 0.25x 0.1x   '
                                                        'B startup replay (0.25x, pause at 2.5 s)   R restart   Q quit').pack(fill='x')

    def show(i, from_slider=False):
        st['i'] = max(0, min(n - 1, i))
        im = Image.open(files[st['i']])
        if scale != 1.0:
            im = im.resize(size, Image.BILINEAR)
        st['img'] = ImageTk.PhotoImage(im)
        lab.configure(image=st['img'])
        if not from_slider:
            slider.set(st['i'])
        info.configure(text=f" t = {st['i'] * dt:6.2f} s   {'PLAYING' if st['play'] else 'PAUSED '}   speed {st['speed']:g}x   "
                            f"frame {st['i'] + 1}/{n}")

    def tick():
        if st['play']:
            nxt = st['i'] + 1
            if st['stop_at'] is not None and nxt * dt > st['stop_at']:
                st['play'], st['stop_at'] = False, None
            elif nxt >= n:
                st['play'] = False
            else:
                show(nxt)
        if not st['play']:
            show(st['i'])
        st['job'] = root.after(max(1, int(1000 * dt / st['speed'])), tick)

    def key(e):
        k = e.keysym.lower()
        if k == 'space':
            if st['i'] >= n - 1:
                st['i'] = 0
            st['play'] = not st['play']
        elif k == 'left':
            st['play'] = False; show(st['i'] - 1)
        elif k == 'right':
            st['play'] = False; show(st['i'] + 1)
        elif k in ('1', '2', '3', '4'):
            st['speed'] = {'1': 1.0, '2': 0.5, '3': 0.25, '4': 0.1}[k]
        elif k == 'b':
            st['speed'], st['stop_at'], st['play'] = 0.25, 2.5, True; show(0)
        elif k == 'r':
            st['play'], st['stop_at'] = True, None; show(0)
        elif k in ('q', 'escape'):
            root.destroy()
    root.bind('<Key>', key)
    show(0)
    tick()
    root.mainloop()


# ---------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seconds', type=float, default=12.0)
    ap.add_argument('--mode', choices=('robot', 'goal'), default='robot', help='robot: floor-trial command; goal: 0.5 m goal task')
    ap.add_argument('--speed', type=float, default=0.025, help='Blue Bot forward command [m/s] (robot mode)')
    ap.add_argument('--target', type=float, default=0.5, help='goal distance [m] (goal mode)')
    ap.add_argument('--case', choices=('nominal', 'randomized', 'backfall'), default='nominal')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--juan-speed', type=float, default=0.2, help="Original Juan's command [m/s] (his own robot)")
    ap.add_argument('--latest', default='auto', help="'auto' or a checkpoint .zip for panel 4")
    ap.add_argument('--out', default=None)
    ap.add_argument('--no-play', action='store_true')
    ap.add_argument('--no-mp4', action='store_true')
    ap.add_argument('--play', default=None, help='replay an existing comparison folder')
    ap.add_argument('--scale', type=float, default=None)
    a = ap.parse_args()
    if a.play:
        return play(a.play, a.scale)

    from blue_bot_rl.v2 import gait_lab as G
    out = Path(a.out) if a.out else OUT_ROOT / f"compare_view_{time.strftime('%Y%m%d_%H%M%S')}"
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f'{out} exists and is not empty (nothing is overwritten)')
    out.mkdir(parents=True, exist_ok=True)
    if a.latest == 'auto':
        lt = latest_checkpoint()
        if lt is None:
            raise SystemExit('no fully written checkpoint found in ' + str(CK_DIR))
        lk, lz, lp, lc = lt
    else:
        lz = Path(a.latest); k_ = re.search(r'(\d+)k', lz.name); lk = int(k_.group(1)) if k_ else -1
        lp, lc = lz.with_name(lz.stem + '_vecnormalize.pkl'), lz.with_name(lz.stem + '_config.json')
    c500 = CK_DIR / 'checkpoint_500k'
    cmd_txt = (f"cmd {a.speed} m/s, 0.01 m/s^2 ramp from t=0 (floor trial)" if a.mode == 'robot' else f"0.5 m goal task, v <= 0.05 m/s")
    common = f"Blue Bot 1.711 kg ({MASS[0]}), {a.case}, seed {a.seed}; {cmd_txt}"
    specs = [
        ('ORIGINAL JUAN (his robot)', None, (120, 200, 255),
         f"Juan's pretrained juan_v7_12b_pushes_best, Juan's own robot + env, cmd {a.juan_speed} m/s",
         "DIFFERENT MORPHOLOGY / MASS / SERVOS - not physics-matched to Blue Bot", True),
        ('GOAL V2', {'kind': 'v2', 'zip': V2_DIR / 'final_model.zip', 'pkl': V2_DIR / 'vecnormalize.pkl', 'cfg_d': G.variant_config({})},
         (120, 230, 140), 'walk_v2_goal2_5m/best_goal_policy, BlueBotGoal3Env, Goal V2 reference', common, False),
        ('JUAN IMITATION 500K', {'kind': 'juan', 'zip': c500.with_suffix('.zip'), 'pkl': CK_DIR / 'checkpoint_500k_vecnormalize.pkl',
                                 'cfg_d': json.loads((CK_DIR / 'checkpoint_500k_config.json').read_text())},
         (255, 190, 90), 'juan_50m_measured checkpoint_500k, BlueBotJuanEnv, Juan reference (9 mm crouch)', common, False),
        (f'JUAN IMITATION LATEST ({lk / 1000:g}M)', {'kind': 'juan', 'zip': lz, 'pkl': lp, 'cfg_d': json.loads(Path(lc).read_text())},
         (240, 120, 220), f'juan_50m_measured {lz.name} (newest fully written), BlueBotJuanEnv, Juan reference', common, False),
    ]
    panels = []
    for title, spec, color, sub, sub2, warn in specs:
        print(f'simulating {title} ...', flush=True)
        env, rec, stop, h0, dt = sim_juan_original(a) if spec is None else sim_bluebot(spec, a)
        p = {'title': title, 'color': color, 'sub': sub, 'sub2': sub2, 'warn': warn, 'env': env, 'rec': rec, 'stop': stop, 'h0': h0, 'dt': dt}
        derive(p)
        h = float(rec['com'][0][2])
        p['look_z'] = h
        p['cam_dist'] = 4.0 * h                   # same framing relative to body size
        panels.append(p)
        print(f"  {len(rec['t'])} steps x {dt * 1000:.0f} ms; distance {100 * p['fwd'][-1]:+.1f} cm; "
              f"pitch {min(rec['pitch']) - p['pitch0']:+.1f}..{max(rec['pitch']) - p['pitch0']:+.1f} deg; stop {stop}", flush=True)
    # Juan (fast, long path, checkered floor): camera follows. Blue Bot (slow): ONE fixed side camera shared by the three
    # panels, framing the whole path of the farthest robot, so distances compare directly against the floor marks.
    juan, bb = panels[0], panels[1:]
    juan['follow'], juan['cam_dist'], juan['marks_m'] = True, 5.0 * juan['look_z'], max(0.5, float(juan['fwd'].max()) + 0.5)
    dmax = max(0.05, max(float(p['fwd'].max()) for p in bb))
    tan_h = math.tan(math.radians(22.5)) * PANEL_W / RENDER_H
    dist = max(1.15, (dmax + 0.45) / (2 * tan_h) * 1.15)
    for p in bb:
        c, s_ = math.cos(p['h0']), math.sin(p['h0'])
        x0 = p['rec']['com'][0]
        p['follow'], p['cam_dist'], p['marks_m'] = False, dist, dmax + 0.3
        p['fixed_lookat'] = [x0[0] + c * dmax / 2, x0[1] + s_ * dmax / 2, 0.24]
    print('rendering ...', flush=True)
    n = render_all(panels, out, a.seconds)
    meta = {'frame_dt': FRAME_DT, 'frames': n, 'args': vars(a), 'latest_checkpoint': str(lz),
            'panels': [{'title': p['title'], 'sub': p['sub'], 'sub2': p['sub2'], 'steps': len(p['rec']['t']), 'dt': p['dt'],
                        'distance_m': float(p['fwd'][-1]), 'stop': p['stop'],
                        'pitch_min_deg': float(min(p['rec']['pitch']) - p['pitch0']), 'pitch_max_deg': float(max(p['rec']['pitch']) - p['pitch0']),
                        'pitch_max_first2s_deg': float(max(np.array(p['rec']['pitch'])[np.array(p['rec']['t']) <= 2.0]) - p['pitch0'])}
                       for p in panels]}
    (out / 'meta.json').write_text(json.dumps(meta, indent=1, default=float))
    if not a.no_mp4:
        encode_mp4(out / 'frames', out / 'compare.mp4', 1.0 / FRAME_DT)
        encode_mp4(out / 'frames', out / 'startup_0.25x.mp4', 0.25 / FRAME_DT, limit=int(round(2.5 / FRAME_DT)))
    print('saved', out)
    if not a.no_play:
        subprocess.run([sys.executable, str(Path(__file__).resolve()), '--play', str(out)] + (['--scale', str(a.scale)] if a.scale else []))


if __name__ == '__main__':
    main()
