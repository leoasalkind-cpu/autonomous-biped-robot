#!/usr/bin/env python3
"""C91 postmortem videos: step 0 (c91_0k) and C91 (c91_200k) on the SAME matched case, one synchronized clock (SIMULATION ONLY).

Per case (results/postmortem_c91/videos/<case>/):
  <case>_motion.mp4   robot FRONT and SIDE views (same cameras for both controllers, each following its own torso), top-down map
                      (intended arc dashed, both actual paths, target heading and each final heading), heading panel (requested
                      target, guard-commanded heading, controller-estimated heading, true heading), rotation rate, feet and torso
                      (contact lanes per foot, slide while planted, torso drift in the hold, 3 mm / 5 mm limits), event markers
  <case>_joints.mp4   all eight joints: rows hip roll / hip pitch / knee / ankle, columns physical LEFT / RIGHT leg; for each
                      controller the final target sent to the servo (dashed) and the simulated joint angle (solid), degrees, one
                      scale per joint for both controllers; the first relevant joint is outlined with its tracking errors
  Both: full speed (50 fps = real time) followed by a QUARTER-SPEED replay around the first meaningful divergence.
  <case>_<role>_trace.csv  per tick, units in the column names; pi_* = what the Pi observes / sends, sim_* = simulator only
  case.json           seed, cell, direction, both outcomes, marks, the timestamp to watch and what changes first
Joints by PHYSICAL side in deploy order (index 0-3 = physical left leg, 4-7 = physical right; the MJCF chain named left_* is the
physical right leg), servo frame (true angle minus the per-servo zero offset). Foot 0 / 1 = the plant's foot order (load_l / load_r).
"""
import csv
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t91_common as C  # noqa: E402
import postmortem_c91 as PM  # noqa: E402

W, H, FPS = 1920, 1080, 50
BG, PANEL, INK, INK2, GRID = (246, 246, 246), (255, 255, 255), (25, 25, 25), (100, 100, 100), (228, 228, 228)
COL = {'s0': (37, 110, 214), 'c91': (232, 104, 30)}
LAB = {'s0': 'step 0 (c91_0k)', 'c91': 'C91 (c91_200k)'}
SHORT = {'s0': 's0', 'c91': 'C91'}
EVC = {'brake': (120, 70, 220), 'touchdown': (0, 150, 150), 'hold': (20, 160, 40), 'stop': (220, 50, 50)}
JL = ('hip roll', 'hip pitch', 'knee', 'ankle')


def font(sz, b=False):
    from PIL import ImageFont
    for p in (('/System/Library/Fonts/Supplemental/Arial Bold.ttf',) if b else ('/System/Library/Fonts/Supplemental/Arial.ttf',)) + ('/System/Library/Fonts/Helvetica.ttc',):
        try:
            return ImageFont.truetype(p, sz)
        except OSError:
            pass
    return ImageFont.load_default()


_F = {}


def f(sz, b=False):
    if (sz, b) not in _F:
        _F[(sz, b)] = font(sz, b)
    return _F[(sz, b)]


def dashed(d, pts, col, w=1, on=7):
    acc = 0.0
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        L = math.hypot(x1 - x0, y1 - y0)
        n = max(1, int(L / 2))
        for k in range(n):
            a, b = k / n, (k + 1) / n
            if int((acc + L * a) / on) % 2 == 0:
                d.line([(x0 + (x1 - x0) * a, y0 + (y1 - y0) * a), (x0 + (x1 - x0) * b, y0 + (y1 - y0) * b)], fill=col, width=w)
        acc += L


class Plot:
    def __init__(self, box, t0, t1, lo, hi, title):
        self.box, self.t0, self.t1, self.lo, self.hi, self.title = box, t0, t1, lo, hi, title
        x0, y0, x1, y1 = box
        self.px = (x0 + 46, y0 + 20, x1 - 8, y1 - 16)

    def X(self, t):
        a, _, b, _ = self.px
        return a + (b - a) * (t - self.t0) / max(self.t1 - self.t0, 1e-9)

    def Y(self, v):
        _, a, _, b = self.px
        return b - (b - a) * (min(max(v, self.lo), self.hi) - self.lo) / max(self.hi - self.lo, 1e-9)

    def axes(self, d):
        x0, y0, x1, y1 = self.box
        d.rectangle(self.box, fill=PANEL)
        d.text((x0 + 6, y0 + 2), self.title, fill=INK, font=f(13, True))
        a, b, c, e = self.px
        span = self.hi - self.lo
        st = next(s for s in (0.5, 1, 2, 2.5, 5, 10, 20, 30, 45, 90) if span / s <= 4.5)
        v = math.ceil(self.lo / st) * st
        while v <= self.hi + 1e-9:
            y = self.Y(v)
            d.line([(a, y), (c, y)], fill=GRID)
            d.text((x0 + 4, y - 7), f'{v:g}', fill=INK2, font=f(11))
            v += st
        ts = next(s for s in (0.1, 0.25, 0.5, 1, 2, 5) if (self.t1 - self.t0) / s <= 12)
        t = math.ceil(self.t0 / ts) * ts
        while t <= self.t1 + 1e-9:
            x = self.X(t)
            d.line([(x, b), (x, e)], fill=GRID)
            d.text((x - 8, e + 1), f'{t:g}', fill=INK2, font=f(10))
            t += ts

    def series(self, d, t, v, col, w=2, dash=False):
        pts = [(self.X(a), self.Y(b)) for a, b in zip(t, v) if self.t0 <= a <= self.t1 and np.isfinite(b)]
        if len(pts) > 1:
            (dashed(d, pts, col, w) if dash else d.line(pts, fill=col, width=w))

    def hline(self, d, v, col, label=None):
        y = self.Y(v)
        dashed(d, [(self.px[0], y), (self.px[2], y)], col, 1, on=5)
        if label:
            d.text((self.px[2] - 90, y - 13), label, fill=col, font=f(10))

    def vline(self, d, t, col, w=1):
        if t is not None and self.t0 <= t <= self.t1:
            x = self.X(t)
            d.line([(x, self.px[1]), (x, self.px[3])], fill=col, width=w)


# ------------------------------------------------------------------------------------------------ data
def series(row, rows, m, A, role):
    t = np.array([r['t'] - m['t_cmd'] for r in rows])
    sg = m['sign']
    i0 = m['i0']
    y0 = rows[i0 - 1]['yaw_true']
    an = rows[i0 - 1]['yaw_true']
    h_cmd = np.array([math.degrees(sg * (r['h_cmd'] - an)) if np.isfinite(r['h_cmd']) else np.nan for r in rows])
    rate = np.array([PM.rate(rows, i, sg) for i in range(len(rows))])
    ld = m['ld']
    slide = np.full((len(rows), 2), np.nan)            # slide of each foot since THIS controller's final touchdown, while planted
    it = m['i_td']
    if it is not None:
        for k in (0, 1):
            ref = rows[it]['feet'][k].copy()
            for i in range(it, len(rows)):
                if not ld[i, k]:
                    break
                slide[i, k] = 1000 * float(np.linalg.norm(rows[i]['feet'][k] - ref))
    drift = np.full(len(rows), np.nan)
    if m['i_h'] is not None:
        for i in range(m['i_h'], len(rows)):
            drift[i] = 1000 * float(np.linalg.norm(rows[i]['xy'] - rows[m['i_h']]['xy']))
    import cmp_sim as CS
    xy0 = rows[i0 - 1]['xy']
    Pth = np.array([CS.to_start_frame(r['xy'], xy0, y0) for r in rows])
    feet = np.array([[CS.to_start_frame(r['feet'][k], xy0, y0) for k in (0, 1)] for r in rows])
    return {'role': role, 't': t, 'h': m['h'], 'hs': m['hs'], 'h_cmd': h_cmd, 'rate': rate, 'tgt': np.degrees([r['target'] for r in rows]),
            'act': np.degrees([r['q_servo'] for r in rows]), 'ld': ld, 'slide': slide, 'drift': drift, 'P': Pth, 'feet': feet,
            'qpos': [r['qpos'] for r in rows], 'm': m, 'row': row, 'rows': rows, 'status': [r['status'] for r in rows]}


def write_csv(path, S, A):
    rows, m = S['rows'], S['m']
    jn = [f"{'left' if k < 4 else 'right'}_{PM.JN[k % 4]}" for k in range(8)]
    ev = {m['i_b']: 'braking start', m['i_td']: 'final touchdown', m['i_h']: 'HOLD_HOME entry'}
    with open(path, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['t_from_command_s', 'pi_status', 'pi_stand_mode', 'pi_heading_est_deg_toward_target', 'pi_guard_heading_cmd_deg',
                    'pi_gyro_x_rad_s', 'pi_gyro_y_rad_s', 'pi_gyro_z_rad_s', 'pi_gravity_x', 'pi_gravity_y', 'pi_gravity_z']
                   + [f'pi_servo_target_deg_{n}' for n in jn] + [f'pi_servo_measured_deg_{n}' for n in jn]
                   + [f'sim_joint_servo_frame_deg_{n}' for n in jn] + [f'sim_track_err_deg_{n}' for n in jn]
                   + ['sim_heading_true_deg_toward_target', 'sim_rotation_rate_true_deg_s', 'sim_torso_x_mm_start_frame', 'sim_torso_y_mm_start_frame',
                      'sim_foot0_x_mm', 'sim_foot0_y_mm', 'sim_foot1_x_mm', 'sim_foot1_y_mm', 'sim_load_foot0_bw', 'sim_load_foot1_bw', 'sim_loaded_thr_bw',
                      'sim_foot0_loaded', 'sim_foot1_loaded', 'sim_slide_since_final_touchdown_foot0_mm', 'sim_slide_since_final_touchdown_foot1_mm',
                      'sim_torso_drift_in_hold_mm', 'sim_tilt_deg', 'sim_body_rate_rad_s', 'event'])
        for i, r in enumerate(rows):
            fmt = lambda v: '' if v is None or not np.isfinite(v) else f'{v:.4f}'
            w.writerow([f"{S['t'][i]:.3f}", r['status'], r['sas_mode'], fmt(S['hs'][i]), fmt(S['h_cmd'][i])]
                       + [fmt(v) for v in r['gyro_pi']] + [fmt(v) for v in r['grav_pi']]
                       + [fmt(math.degrees(v)) for v in r['target']] + [fmt(math.degrees(v)) for v in r['q_pi']]
                       + [fmt(math.degrees(v)) for v in r['q_servo']] + [fmt(math.degrees(a - b)) for a, b in zip(r['target'], r['q_servo'])]
                       + [fmt(S['h'][i]), fmt(S['rate'][i]), fmt(1000 * S['P'][i][0]), fmt(1000 * S['P'][i][1])]
                       + [fmt(1000 * S['feet'][i][k][j]) for k in (0, 1) for j in (0, 1)]
                       + [fmt(r['load_l']), fmt(r['load_r']), fmt(r['loaded_thr']), int(S['ld'][i, 0]), int(S['ld'][i, 1]),
                          fmt(S['slide'][i, 0]), fmt(S['slide'][i, 1]), fmt(S['drift'][i]), fmt(r['tilt']), fmt(r['body_w']),
                          ev.get(i, '') + (f"protective stop: {m['stop_reason']}" if (m['stop_reason'] and i == len(rows) - 1) else '')])


# ------------------------------------------------------------------------------------------------ drawing
def marks_of(S):
    m = S['m']
    return [(m['t_brake'], 'brake'), (m['t_touchdown'], 'touchdown'), (m['t_hold'], 'hold'), (m['t_stop'], 'stop')]


def bg_motion(SS, A, t0, t1, box_x):
    from PIL import Image, ImageDraw
    img = Image.new('RGB', (W - box_x, H - 60), BG)
    d = ImageDraw.Draw(img)
    w = W - box_x
    hmin = min(np.nanmin(S['h'][S['t'] >= t0 - 0.1]) for S in SS) - 3
    hp = Plot((0, 0, w, 300), t0, t1, max(-5, hmin), A + 8, 'HEADING toward the target (deg): true (solid), controller estimate (dotted), guard command (thin); requested = grey')
    rp = Plot((0, 304, w, 470), t0, t1, -10, max(30, max(np.nanmax(S['rate']) for S in SS) + 2), 'ROTATION RATE, true, one-gait-cycle average (deg/s)')
    fp = Plot((0, 474, w, 760), t0, t1, 0, 12, 'FEET AND TORSO: slide of each planted foot since its final touchdown (mm, solid foot 0 / dashed foot 1); torso drift in the hold (dotted)')
    for p in (hp, rp, fp):
        p.axes(d)
    hp.hline(d, A, (150, 150, 150), f'target {A:.0f} deg')
    hp.hline(d, A - 3, (200, 200, 200), '-3 deg')
    hp.hline(d, A + 3, (200, 200, 200), '+3 deg')
    fp.hline(d, 3.0, (200, 60, 60), 'slide limit 3 mm')
    fp.hline(d, 5.0, (200, 120, 60), 'drift limit 5 mm')
    for S in SS:
        c = COL[S['role']]
        hp.series(d, S['t'], S['h'], c, 2)
        hp.series(d, S['t'], S['hs'], c, 1, dash=True)
        hp.series(d, S['t'], S['h_cmd'], tuple(min(255, x + 90) for x in c), 1)
        rp.series(d, S['t'], S['rate'], c, 2)
        fp.series(d, S['t'], S['slide'][:, 0], c, 2)
        fp.series(d, S['t'], S['slide'][:, 1], c, 2, dash=True)
        fp.series(d, S['t'], S['drift'], c, 1, dash=True)
    # contact lanes
    lane_y = 770
    for j, S in enumerate(SS):
        for k in (0, 1):
            y = lane_y + (j * 2 + k) * 18
            d.text((4, y), f"{SHORT[S['role']]} foot {k}", fill=COL[S['role']], font=f(11, True))
            on = None
            for i, (tt, l) in enumerate(zip(S['t'], S['ld'][:, k])):
                if l and on is None:
                    on = tt
                if (not l or i == len(S['t']) - 1) and on is not None:
                    a, b = max(on, t0), min(tt, t1)
                    if b > a:
                        d.rectangle([fp.X(a), y + 2, fp.X(b), y + 13], fill=COL[S['role']])
                    on = None
    d.text((4, lane_y + 74), 'contact lanes: bar = foot loaded (bar start = touchdown, bar end = lift-off)', fill=INK2, font=f(11))
    for S in SS:
        for (tt, k) in marks_of(S):
            for p in (hp, rp, fp):
                p.vline(d, tt, EVC[k], 2 if S['role'] == 'c91' else 1)
    return img, (hp, rp, fp)


def bg_joints(SS, t0, t1, first_joint):
    from PIL import Image, ImageDraw
    img = Image.new('RGB', (W, H - 60), BG)
    d = ImageDraw.Draw(img)
    plots = {}
    cw, ch = (W - 12) // 2, (H - 60 - 120) // 4
    for k in range(8):
        col, rr = (0 if k < 4 else 1), k % 4
        vals = np.concatenate([np.concatenate([S['tgt'][:, k], S['act'][:, k]])[np.r_[S['t'], S['t']] >= t0 - 0.2] for S in SS])
        lo, hi = float(np.nanmin(vals)) - 1.0, float(np.nanmax(vals)) + 1.0
        box = (4 + col * (cw + 4), rr * ch, 4 + col * (cw + 4) + cw, rr * ch + ch - 4)
        p = Plot(box, t0, t1, lo, hi, f"{'LEFT' if k < 4 else 'RIGHT'} leg (physical) - {JL[rr]} (deg): target sent to servo dashed, simulated angle solid")
        p.axes(d)
        for S in SS:
            p.series(d, S['t'], S['tgt'][:, k], COL[S['role']], 1, dash=True)
            p.series(d, S['t'], S['act'][:, k], COL[S['role']], 2)
            for (tt, kk) in marks_of(S):
                p.vline(d, tt, EVC[kk], 1)
        if first_joint and first_joint['index'] == k:
            d.rectangle(box, outline=(220, 40, 40), width=4)
            d.text((box[0] + 52, box[3] - 34), f"FIRST RELEVANT JOINT: target differs {first_joint['target_diff_deg']:.1f} deg; tracking error "
                                               f"s0 {first_joint['track_err_s0_deg']:+.1f} / C91 {first_joint['track_err_c91_deg']:+.1f} deg",
                   fill=(200, 30, 30), font=f(12, True))
        plots[k] = p
    hp = Plot((4, 4 * ch, W - 4, H - 64), t0, t1, -5, 100, 'heading true (deg toward target) with event marks: braking (purple), final touchdown (teal), HOLD_HOME (green), stop (red)')
    hp.axes(d)
    for S in SS:
        hp.series(d, S['t'], S['h'], COL[S['role']], 2)
        for (tt, kk) in marks_of(S):
            hp.vline(d, tt, EVC[kk], 2)
    plots['h'] = hp
    return img, plots


def render_case(case, out):
    import mujoco
    from PIL import Image, ImageDraw
    out.mkdir(parents=True, exist_ok=True)
    A = abs(case['angle_deg'])
    SS, plants = [], {}
    for role in ('s0', 'c91'):
        row, rows, plant = PM.trace(role, case['cell'], case['seed'], case['angle_deg'], keep_qpos=True)
        m = PM.marks(row, rows, case['angle_deg'])
        S = series(row, rows, m, A, role)
        SS.append(S)
        plants[role] = plant
        write_csv(out / f"{out.name}_{role}_trace.csv", S, A)
    for S, role in zip(SS, ('s0', 'c91')):
        assert S['row']['outcome'] == case[f'outcome_{role}'], f"replay outcome {S['row']['outcome']} != recorded {case[f'outcome_{role}']}"
    ends = [S['m']['t_hold_end'] or S['m']['t_stop'] or S['t'][-1] for S in SS]
    t0, t1 = -0.5, min(max(ends) + 0.5, max(S['t'][-1] for S in SS))
    tw = case['watch_t']
    qa, qb = max(t0, tw - 1.0), min(t1, tw + 1.5)
    segs = [('real time (1x)', t0, t1, 1), ('QUARTER SPEED (1/4x) around the first meaningful divergence', qa, qb, 4)]
    # cameras
    rens, dds, cams = {}, {}, {}
    for role, plant in plants.items():
        mm = plant.env.model
        mm.vis.global_.offwidth, mm.vis.global_.offheight = max(mm.vis.global_.offwidth, 470), max(mm.vis.global_.offheight, 300)
        rens[role] = mujoco.Renderer(mm, 300, 470)
        dds[role] = mujoco.MjData(mm)
    yaw0 = SS[0]['rows'][SS[0]['m']['i0'] - 1]['yaw_true']
    for name, az in (('FRONT', 180.0), ('SIDE', -90.0)):
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.azimuth, cam.elevation, cam.distance = math.degrees(yaw0) + az, -10.0, 1.1
        cams[name] = cam
    import cmp_sim as CS
    poly = np.array(CS.arc_polyline(0.30, math.radians(case['angle_deg'])))
    hdr = (f"CASE {out.name}: {case['cell']} cell, seed {case['seed']}, turn_{'left' if case['angle_deg'] > 0 else 'right'}({A:.0f})  |  "
           f"{SHORT['s0']}: {case['outcome_s0'].upper()}   {SHORT['c91']}: {case['outcome_c91'].upper()}  |  watch t = {tw:.2f} s")
    for kind in ('motion', 'joints'):
        fr_dir = out / f'frames_{kind}'
        fr_dir.mkdir(exist_ok=True)
        n = 0
        for label, a, b, slow in segs:
            if kind == 'motion':
                bg, plots = bg_motion(SS, A, a, b, 980)
            else:
                bg, plots = bg_joints(SS, a, b, case.get('first_joint'))
            nf = int(round((b - a) * FPS * slow))
            for fi in range(nf):
                tt = a + fi / (FPS * slow)
                img = Image.new('RGB', (W, H), BG)
                d = ImageDraw.Draw(img)
                d.rectangle([0, 0, W, 58], fill=(25, 25, 25))
                d.text((10, 6), hdr, fill=(255, 255, 255), font=f(17, True))
                d.text((10, 32), f"t = {tt:+6.2f} s from the turn command   {label}   blue = {LAB['s0']}, orange = {LAB['c91']}   [simulation]",
                       fill=(255, 120, 120) if slow > 1 else (220, 220, 220), font=f(14, True if slow > 1 else False))
                if kind == 'motion':
                    for j, S in enumerate(SS):
                        i = min(int(np.searchsorted(S['t'], tt)), len(S['t']) - 1)
                        dd, ren = dds[S['role']], rens[S['role']]
                        dd.qpos[:] = S['qpos'][i]
                        mujoco.mj_kinematics(plants[S['role']].env.model, dd)
                        for k, (name, cam) in enumerate(cams.items()):
                            cam.lookat[:] = [dd.qpos[0], dd.qpos[1], 0.15]
                            ren.update_scene(dd, cam)
                            x, y = j * 490, 60 + k * 305
                            img.paste(Image.fromarray(ren.render()), (x, y))
                            d.rectangle([x, y, x + 300, y + 22], fill=COL[S['role']])
                            d.text((x + 6, y + 3), f"{LAB[S['role']]} - {name} view - {S['status'][i]}", fill=(255, 255, 255), font=f(13, True))
                    # top-down map
                    box = (0, 672, 975, H - 4)
                    d.rectangle(box, fill=PANEL)
                    allp = np.concatenate([S['P'][S['m']['i0']:] for S in SS] + [S['feet'][S['m']['i0']:].reshape(-1, 2) for S in SS])
                    lo, hi = allp.min(0) - 0.05, allp.max(0) + 0.05
                    sc = min((box[2] - box[0] - 20) / (hi[0] - lo[0]), (box[3] - box[1] - 40) / (hi[1] - lo[1]))
                    XY = lambda p: (box[0] + 10 + (p[0] - lo[0]) * sc, box[3] - 10 - (p[1] - lo[1]) * sc)
                    d.text((box[0] + 6, box[1] + 3), 'TOP-DOWN (start frame): intended arc dashed, actual torso paths, target heading (grey arrow), final heading (coloured arrows)',
                           fill=INK, font=f(12, True))
                    inb = [XY(p) for p in poly if lo[0] <= p[0] <= hi[0] and lo[1] <= p[1] <= hi[1]]
                    if len(inb) > 1:
                        dashed(d, inb, (120, 120, 120), 2)
                    end = poly[-1]
                    d.text((box[0] + 6, box[1] + 20), f"zoomed to the actual paths: the intended 30 cm arc ends at ({1000 * end[0]:.0f}, {1000 * end[1]:.0f}) mm, outside this view; "
                           + '; '.join(f"{SHORT[S['role']]} ends at ({1000 * S['P'][-1][0]:.0f}, {1000 * S['P'][-1][1]:.0f}) mm" for S in SS),
                           fill=INK2, font=f(11))
                    ta = math.radians(case['angle_deg'])
                    st = np.array([lo[0] + 0.03, hi[1] - 0.03])
                    d.line([XY(st), XY(st + 0.05 * np.array([math.cos(ta), math.sin(ta)]))], fill=(140, 140, 140), width=3)
                    d.text((XY(st)[0] + 4, XY(st)[1] + 4), 'target heading', fill=(140, 140, 140), font=f(11))
                    for S in SS:
                        i = min(int(np.searchsorted(S['t'], tt)), len(S['t']) - 1)
                        pts = [XY(p) for p in S['P'][S['m']['i0']:i + 1]]
                        if len(pts) > 1:
                            d.line(pts, fill=COL[S['role']], width=2)
                        for k in (0, 1):
                            x, y = XY(S['feet'][i][k])
                            d.ellipse([x - 4, y - 4, x + 4, y + 4], fill=COL[S['role']] if S['ld'][i, k] else PANEL, outline=COL[S['role']])
                        hf = math.radians(S['m']['sign'] * S['h'][i]) if np.isfinite(S['h'][i]) else 0.0
                        p0 = S['P'][i]
                        d.line([XY(p0), XY(p0 + 0.06 * np.array([math.cos(hf), math.sin(hf)]))], fill=COL[S['role']], width=3)
                    img.paste(bg, (980, 60))
                    for p in plots:
                        x = 980 + p.X(tt)
                        d.line([(x, 60 + p.px[1]), (x, 60 + p.px[3])], fill=INK, width=1)
                    yb = 60 + 770
                    x = 980 + plots[2].X(tt)
                    d.line([(x, yb), (x, yb + 72)], fill=INK, width=1)
                else:
                    img.paste(bg, (0, 60))
                    for k, p in plots.items():
                        x = p.X(tt)
                        d.line([(x, 60 + p.px[1]), (x, 60 + p.px[3])], fill=INK, width=1)
                        if k == 'h':
                            continue
                        txt = []
                        for S in SS:
                            i = min(int(np.searchsorted(S['t'], tt)), len(S['t']) - 1)
                            for arr, r in ((S['tgt'], 3), (S['act'], 4)):
                                y = 60 + p.Y(arr[i, k])
                                d.ellipse([x - r, y - r, x + r, y + r], fill=COL[S['role']])
                            txt.append(f"{SHORT[S['role']]} err {S['tgt'][i, k] - S['act'][i, k]:+5.1f}")
                        d.text((p.box[2] - 220, 60 + p.box[1] + 2), '   '.join(txt), fill=INK2, font=f(11))
                if abs(tt - tw) < (0.25 if slow == 1 else 0.1):
                    d.rectangle([0, 58, W - 1, H - 1], outline=(220, 40, 40), width=5)
                img.save(fr_dir / f'{n:05d}.jpg', quality=86)
                n += 1
        mp4 = out / f'{out.name}_{kind}.mp4'
        r = subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(FPS), '-i', str(fr_dir / '%05d.jpg'), '-c:v', 'libx264',
                            '-pix_fmt', 'yuv420p', '-crf', '22', str(mp4)], capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(r.stderr)
        shutil.rmtree(fr_dir)
    (out / 'case.json').write_text(json.dumps({**case, 'marks': {S['role']: {k: S['m'][k] for k in ('t_brake', 't_touchdown', 't_hold', 't_hold_end', 't_stop', 'stop_reason')} for S in SS},
                                               'videos': [f'{out.name}_motion.mp4', f'{out.name}_joints.mp4'], 'csv': [f"{out.name}_{r}_trace.csv" for r in ('s0', 'c91')],
                                               'frames_per_video': n, 'conventions': __doc__.split('Joints by')[1].strip()}, indent=1, default=float))
    return out


def main():
    cases = json.loads((PM.OUT / 'video_cases.json').read_text())
    for c in cases:
        out = PM.OUT / 'videos' / c['name']
        if out.exists() and any(out.glob('*.mp4')):
            print('exists, skipped', out)
            continue
        render_case(c, out)
        print('rendered', out, flush=True)


if __name__ == '__main__':
    main()
