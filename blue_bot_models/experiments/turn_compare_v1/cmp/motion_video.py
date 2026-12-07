#!/usr/bin/env python3
"""Synchronized joint-motion video + CSV traces + review JSON (SIMULATION ONLY). The standard motion-experiment output.

    .venv/bin/python experiments/turn_compare_v1/cmp/motion_video.py --cand A1 --case nominal
    .venv/bin/python experiments/turn_compare_v1/cmp/motion_video.py --cand B-scripted --case difficult
      --cand: A1 | A-scripted | B-scripted | C-scripted | any registered candidate (B1, C1, A2, B2, C2 once selected)
      --case: nominal | difficult (results/motion_cases.json: the SAME seed, start, direction and angle for every candidate)
OUTPUT results/motion_videos/<cand>_<case>/ : <cand>_<case>.mp4, <cand>_<case>_trace.csv, review.json
FRAME (1920 x 1080, 50 fps = real time; the difficult case appends a QUARTER-SPEED replay around the first sign of trouble):
  left   robot FRONT view and SIDE view (cameras fixed to the start heading, following the torso), TOP-DOWN map: intended path
         (dashed; A = turn in place at the start point) and actual torso path on one scale, start soles (outline), soles now (filled)
  right  EIGHT JOINTS: rows hip roll / hip pitch / knee / ankle, columns physical LEFT / RIGHT leg; final target sent to the servo
         (blue) and simulated joint angle in the servo's frame (orange), degrees
         TURN AND TIMING: commanded heading (guard, blue), steering target (arcs, aqua), actual heading (orange), requested angle
         (grey); foot contact lanes (bar = foot loaded: its start = touchdown, its end = foot lift); markers for turn start,
         braking, HOLD_HOME, protective stop and the first sign of trouble. One clock (t = 0 at the turn command) for everything.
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
import cmp_candidates as CC  # noqa: E402
import motion_trace as MT  # noqa: E402

W, H, FPS = 1920, 1080, 50
LW, HEAD = 620, 56
BG, PANEL, INK, INK2, GRIDC, AXISC = (246, 246, 246), (255, 255, 255), (25, 25, 25), (102, 102, 102), (231, 231, 231), (194, 194, 194)
C_TGT, C_ACT, C_STEER, C_REQ = (37, 125, 224), (244, 114, 48), (0, 168, 136), (156, 156, 156)
C_EV = {'turn start': (25, 25, 25), 'braking': (106, 76, 226), 'HOLD_HOME': (10, 172, 35), 'protective stop': (220, 60, 61), 'trouble': (220, 60, 61)}
JLAB = ('hip roll', 'hip pitch', 'knee', 'ankle')


def font(sz, bold=False):
    from PIL import ImageFont
    paths = ('/System/Library/Fonts/Supplemental/Arial Bold.ttf',) if bold else ('/System/Library/Fonts/Supplemental/Arial.ttf',)
    for p in paths + ('/System/Library/Fonts/Helvetica.ttc',):
        try:
            return ImageFont.truetype(p, sz)
        except OSError:
            continue
    return ImageFont.load_default()


F = {}


def f(sz, b=False):
    if (sz, b) not in F:
        F[(sz, b)] = font(sz, b)
    return F[(sz, b)]


def dashed(d, p0, p1, col, w=1, n=None, on=6):
    L = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    n = n or max(2, int(L / on))
    for i in range(0, n, 2):
        a, b = i / n, min(1.0, (i + 1) / n)
        d.line([(p0[0] + (p1[0] - p0[0]) * a, p0[1] + (p1[1] - p0[1]) * a), (p0[0] + (p1[0] - p0[0]) * b, p0[1] + (p1[1] - p0[1]) * b)], fill=col, width=w)


class TimePlot:
    """a time-series panel: static background (axes + full traces) drawn once per time window; cursor drawn per frame."""
    def __init__(self, box, t0, t1, lo, hi, title, unit='deg'):
        self.box, self.t0, self.t1, self.lo, self.hi, self.title, self.unit = box, t0, t1, lo, hi, title, unit
        x0, y0, x1, y1 = box
        self.px = (x0 + 52, y0 + 22, x1 - 10, y1 - 18)

    def X(self, t):
        a, _, b, _ = self.px
        return a + (b - a) * (t - self.t0) / max(self.t1 - self.t0, 1e-9)

    def Y(self, v):
        _, a, _, b = self.px
        return b - (b - a) * (v - self.lo) / max(self.hi - self.lo, 1e-9)

    def axes(self, d, xticks=True):
        x0, y0, x1, y1 = self.box
        d.rectangle(self.box, fill=PANEL)
        d.text((x0 + 8, y0 + 3), self.title, fill=INK, font=f(15, True))
        a, b, c, e = self.px
        span = self.hi - self.lo
        step = next(s for s in (0.5, 1, 2, 5, 10, 20, 30, 45, 90) if span / s <= 4.5)
        v = math.ceil(self.lo / step) * step
        while v <= self.hi + 1e-9:
            y = self.Y(v)
            d.line([(a, y), (c, y)], fill=GRIDC, width=1)
            d.text((x0 + 6, y - 7), f'{v:g}', fill=INK2, font=f(12))
            v += step
        span_t = self.t1 - self.t0
        ts = next(s for s in (0.1, 0.25, 0.5, 1, 2, 5, 10) if span_t / s <= 12)
        t = math.ceil(self.t0 / ts) * ts
        while t <= self.t1 + 1e-9:
            x = self.X(t)
            d.line([(x, b), (x, e)], fill=GRIDC, width=1)
            if xticks:
                d.text((x - 10, e + 2), f'{t:g}', fill=INK2, font=f(11))
            t += ts
        d.line([(a, e), (c, e)], fill=AXISC, width=1)

    def series(self, d, t, v, col, w=2):
        pts = [(self.X(ti), self.Y(vi)) for ti, vi in zip(t, v) if self.t0 <= ti <= self.t1 and np.isfinite(vi)]
        if len(pts) > 1:
            d.line(pts, fill=col, width=w)

    def vline(self, d, t, col, dash=False, w=2):
        if self.t0 <= t <= self.t1:
            x = self.X(t)
            (dashed(d, (x, self.px[1]), (x, self.px[3]), col, w) if dash else d.line([(x, self.px[1]), (x, self.px[3])], fill=col, width=w))


def build_background(D, t0w, t1w, zoom):
    """static right-hand side for one time window: 8 joint panels + heading/timing panel."""
    from PIL import Image, ImageDraw
    im = Image.new('RGB', (W - LW, H - HEAD), BG)
    d = ImageDraw.Draw(im)
    t = D['t']
    plots = {}
    gw, gh = (W - LW) // 2, 165
    sel = (t >= t0w) & (t <= t1w)
    for leg in (0, 1):
        for j in range(4):
            k = 4 * leg + j
            vv = np.concatenate([D['target'][sel, k], D['q'][sel, k]])
            lo, hi = float(np.nanmin(vv)), float(np.nanmax(vv))
            pad = max(1.0, 0.12 * (hi - lo))
            box = (leg * gw + 4, j * gh + 4, (leg + 1) * gw - 4, (j + 1) * gh - 2)
            p = TimePlot(box, t0w, t1w, lo - pad, hi + pad, f"{('LEFT', 'RIGHT')[leg]} {JLAB[j]}  (deg)")
            p.axes(d, xticks=(j == 3))
            for e in D['events']:
                if e['kind'] in ('turn start', 'HOLD_HOME', 'protective stop', 'braking'):
                    p.vline(d, e['t'], C_EV[e['kind']], w=1)
            if D['trouble'] is not None:
                p.vline(d, D['trouble']['t'], C_EV['trouble'], dash=True, w=1)
            p.series(d, t, D['target'][:, k], C_TGT, 2)
            p.series(d, t, D['q'][:, k], C_ACT, 2)
            plots[k] = p
    # heading + timing
    y0 = 4 * gh + 4
    hb = (4, y0, W - LW - 4, y0 + 236)
    hv = np.concatenate([D['h_act'][sel], D['h_cmd'][sel][np.isfinite(D['h_cmd'][sel])], [0.0, D['A']]])
    if np.isfinite(D['h_steer']).any():
        hv = np.concatenate([hv, D['h_steer'][sel][np.isfinite(D['h_steer'][sel])]])
    lo, hi = float(np.min(hv)), float(np.max(hv))
    pad = max(2.0, 0.1 * (hi - lo))
    hp = TimePlot(hb, t0w, t1w, lo - pad, hi + pad, 'TURN AND TIMING   heading change (deg) vs s after the turn command')
    hp.axes(d)
    hp.series(d, [t0w, t1w], [D['A'], D['A']], C_REQ, 1)
    for e in D['events']:
        if e['kind'] in C_EV:
            hp.vline(d, e['t'], C_EV[e['kind']], w=2)
    if D['trouble'] is not None:
        hp.vline(d, D['trouble']['t'], C_EV['trouble'], dash=True, w=2)
    hp.series(d, t, D['h_cmd'], C_TGT, 2)
    if np.isfinite(D['h_steer']).any():
        hp.series(d, t, D['h_steer'], C_STEER, 2)
    hp.series(d, t, D['h_act'], C_ACT, 3)
    # legend
    lx, ly = hb[0] + 30 + int(d.textlength(hp.title, font=f(15, True))), hb[1] + 4
    for lab, col in (('commanded heading (guard)', C_TGT), ('steering target', C_STEER), ('actual heading', C_ACT), ('requested angle', C_REQ)):
        if lab == 'steering target' and not np.isfinite(D['h_steer']).any():
            continue
        d.line([(lx, ly + 8), (lx + 22, ly + 8)], fill=col, width=3)
        d.text((lx + 27, ly), lab, fill=INK, font=f(13))
        lx += 37 + int(d.textlength(lab, font=f(13)))
    # contact lanes
    cb = (hb[0], hb[3] + 4, hb[2], H - HEAD - 4)
    d.rectangle(cb, fill=PANEL)
    ap = TimePlot((cb[0], cb[1], cb[2], cb[3]), t0w, t1w, 0, 1, '')
    for k, (lab, key) in enumerate((('LEFT foot loaded', 'load_l'), ('RIGHT foot loaded', 'load_r'))):
        yy = cb[1] + 10 + 26 * k
        d.text((cb[0] + 6, yy + 1), lab.split()[0], fill=INK2, font=f(12))
        on = D[key] > D['loaded_thr']
        i = 0
        while i < len(t):
            if on[i]:
                j = i
                while j + 1 < len(t) and on[j + 1]:
                    j += 1
                xa, xb = max(ap.X(t[i]), ap.px[0]), min(ap.X(t[j]), ap.px[2])
                if xb > xa:
                    d.rectangle([xa, yy, xb, yy + 16], fill=(120, 120, 120))
                i = j + 1
            else:
                i += 1
    ex = cb[0] + 6
    legend = [('turn start', C_EV['turn start']), ('braking', C_EV['braking']), ('HOLD_HOME', C_EV['HOLD_HOME']),
              ('protective stop', C_EV['protective stop']), ('first sign of trouble (dashed)', C_EV['trouble'])]
    for lab, col in legend:
        d.line([(ex, cb[3] - 14), (ex, cb[3] - 2)], fill=col, width=3)
        d.text((ex + 6, cb[3] - 17), lab, fill=INK, font=f(12))
        ex += 20 + int(d.textlength(lab, font=f(12)))
    d.text((ex + 10, cb[3] - 17), 'grey bar = foot loaded (start = touchdown, end = foot lift)', fill=INK2, font=f(12))
    for e in D['events']:
        if e['kind'] in C_EV:
            ap.vline(d, e['t'], C_EV[e['kind']], w=1)
    return im, plots, hp, ap


def topdown_geometry(D, cand, A):
    pts = [D['P']]
    if cand['kind'] == 'arc':
        pts.append(CS.arc_polyline(cand['radius'], math.radians(A), 60))
    soles = np.concatenate([s.reshape(-1, 2) for s in D['soles_P']], axis=0)
    pts.append(soles)
    allp = np.concatenate(pts, axis=0)
    c = 0.5 * (allp.min(axis=0) + allp.max(axis=0))
    span = float(max(np.ptp(allp[:, 0]), np.ptp(allp[:, 1]))) * 1.15 + 0.02
    return c, max(span, 0.12)


def draw_topdown(img, d, D, cand, A, i, box, geo):
    x0, y0, x1, y1 = box
    d.rectangle(box, fill=PANEL)
    c, span = geo
    sz = min(x1 - x0, y1 - y0 - 24)
    sc = sz / span
    cx, cy = (x0 + x1) / 2, y0 + 24 + sz / 2

    def P(v):
        return (cx - (v[1] - c[1]) * sc, cy - (v[0] - c[0]) * sc)
    g = 0.05
    for gx in np.arange(math.floor((c[0] - span) / g) * g, c[0] + span, g):
        a, b = P((gx, c[1] - span)), P((gx, c[1] + span))
        if y0 + 24 < a[1] < y1:
            d.line([(x0, a[1]), (x1, a[1])], fill=GRIDC)
    for gy in np.arange(math.floor((c[1] - span) / g) * g, c[1] + span, g):
        a = P((c[0], gy))
        if x0 < a[0] < x1:
            d.line([(a[0], y0 + 24), (a[0], y1)], fill=GRIDC)
    if cand['kind'] == 'arc':
        poly = CS.arc_polyline(cand['radius'], math.radians(A), 60)
        for k in range(0, len(poly) - 1, 2):
            d.line([P(poly[k]), P(poly[k + 1])], fill=INK2, width=2)
        e = P(CS.arc_point(cand['radius'], math.radians(A)))
        d.ellipse([e[0] - 6, e[1] - 6, e[0] + 6, e[1] + 6], outline=INK2, width=2)
    i0 = D['i0']
    for leg in (0, 1):
        d.polygon([P(q) for q in D['soles_P'][i0][leg]], outline=C_REQ, width=2)
    for leg in (0, 1):
        d.polygon([P(q) for q in D['soles_P'][i][leg]], fill=(253, 205, 172), outline=C_ACT, width=1)
    if i > i0:
        d.line([P(p) for p in D['P'][i0:i + 1]], fill=C_ACT, width=2)
    o = P((0, 0))
    d.line([(o[0] - 7, o[1]), (o[0] + 7, o[1])], fill=INK, width=2)
    d.line([(o[0], o[1] - 7), (o[0], o[1] + 7)], fill=INK, width=2)
    L = 0.25 * span
    for ang, col, dsh in ((math.radians(A), INK2, True), (math.radians(D['h_act'][i]), C_ACT, False)):
        p0 = D['P'][i] if not dsh else D['P'][i0]
        p1 = (p0[0] + L * math.cos(ang), p0[1] + L * math.sin(ang))
        (dashed(d, P(p0), P(p1), col, 2) if dsh else d.line([P(p0), P(p1)], fill=col, width=3))
    d.text((x0 + 8, y0 + 4), 'TOP-DOWN  (start heading up, grid 50 mm, one scale)', fill=INK, font=f(15, True))
    note = 'dashed: intended arc / ring: endpoint' if cand['kind'] == 'arc' else 'intended: turn in place at + (start)'
    d.text((x0 + 8, y1 - 20), f'{note}; orange: torso path, soles now; grey: start soles; dashed arrow: requested heading',
           fill=INK2, font=f(11))


def load(cand, case):
    row, rows, plant = MT.trace(cand, case['cell'], case['seed'], case['angle_deg'], post_hold_s=2.5)
    A = MT.analyse(row, rows)
    t0 = A['t0_abs']
    i0 = A['i0']
    y0 = rows[i0]['yaw']
    xy0 = np.array([rows[i0]['x'], rows[i0]['y']])
    D = {'t': np.array([r['t'] - t0 for r in rows]), 'target': np.array([r['target'] for r in rows]), 'q': np.array([r['q_servo'] for r in rows]),
         'h_act': np.degrees([r['yaw'] - y0 for r in rows]), 'h_cmd': np.degrees([r['h_cmd'] - y0 for r in rows]),
         'h_steer': np.degrees([r['h_steer_rel'] for r in rows]), 'load_l': np.array([r['load_l'] for r in rows]),
         'load_r': np.array([r['load_r'] for r in rows]), 'loaded_thr': np.array([r['loaded_thr'] for r in rows]),
         'P': np.array([CS.to_start_frame(np.array([r['x'], r['y']]), xy0, y0) for r in rows]),
         'soles_P': [np.array([CS.to_start_frame(s, xy0, y0) for s in r['soles']]) for r in rows],
         'qpos': np.array([r['qpos'] for r in rows]), 'status': [r['status'] for r in rows], 'sub': [r['sub'] for r in rows],
         'events': A['events'], 'trouble': A['first_trouble'], 'i0': i0, 'A': case['angle_deg'], 'yaw0': y0, 'xy0': xy0}
    return row, rows, plant, A, D


def render_video(cand, case, case_name, out_dir):
    import mujoco
    from PIL import Image, ImageDraw
    row, rows, plant, A, D = load(cand, case)
    t = D['t']
    i_end_ev = A['i_hold'] if A['i_hold'] is not None else len(rows) - 1
    i_last = min(len(rows) - 1, i_end_ev + int((2.0 if A['i_hold'] is not None else 1.0) * FPS))
    i_first = max(0, D['i0'] - int(0.5 * FPS))
    m = plant.env.model
    m.vis.global_.offwidth, m.vis.global_.offheight = max(m.vis.global_.offwidth, LW), max(m.vis.global_.offheight, 340)
    ren = mujoco.Renderer(m, 340, LW)
    dd = mujoco.MjData(m)
    cams = {}
    for name, az in (('FRONT', 180.0), ('SIDE (robot\'s left)', -90.0)):
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.azimuth, cam.elevation, cam.distance = math.degrees(D['yaw0']) + az, -10.0, 1.05
        cams[name] = cam
    geo = topdown_geometry(D, cand, case['angle_deg'])
    bg_rt = build_background(D, t[i_first], t[i_last], False)
    segs = [('rt', [(i, 0.0) for i in range(i_first, i_last + 1)], bg_rt, '1x  real time')]
    tr = D['trouble']
    if case_name == 'difficult' and tr is not None:
        ta, tb = tr['t'] - 1.0, min(tr['t'] + 1.5, t[i_last])
        ia, ib = int(np.searchsorted(t, ta)), int(np.searchsorted(t, tb))
        sub = [(i, k / 4.0) for i in range(ia, ib) for k in range(4)]
        segs.append(('qs', sub, build_background(D, t[ia], t[ib], True),
                     f"QUARTER-SPEED replay: first sign of trouble at t = {tr['t']:.2f} s ({tr['signal']}{', ' + tr['where'] if tr['where'] else ''})"))
    frames_dir = out_dir / 'frames'
    frames_dir.mkdir(parents=True, exist_ok=True)
    look = None
    n = 0
    for kind, ticks, (bg, plots, hp, ap), speed in segs:
        look = None
        for (i, fr) in ticks:
            j = min(i + 1, len(rows) - 1)
            qp = (1 - fr) * D['qpos'][i] + fr * D['qpos'][j]
            qp[3:7] /= np.linalg.norm(qp[3:7])
            tt = (1 - fr) * t[i] + fr * t[j]
            dd.qpos[:] = qp
            mujoco.mj_kinematics(m, dd)
            tor = dd.qpos[0:3].copy()
            look = tor.copy() if look is None else look + 0.08 * (tor - look)
            img = Image.new('RGB', (W, H), BG)
            dr = ImageDraw.Draw(img)
            for k, (name, cam) in enumerate(cams.items()):
                cam.lookat[:] = [look[0], look[1], 0.15]
                ren.update_scene(dd, cam)
                img.paste(Image.fromarray(ren.render()), (0, HEAD + k * 340))
                dr.rectangle([0, HEAD + k * 340, 230, HEAD + k * 340 + 24], fill=(0, 0, 0))
                dr.text((8, HEAD + k * 340 + 4), name + ' view', fill=(255, 255, 255), font=f(15, True))
            draw_topdown(img, dr, D, cand, case['angle_deg'], i, (0, HEAD + 680, LW - 2, H - 2), geo)
            img.paste(bg, (LW, HEAD))
            for k, p in plots.items():
                x = LW + p.X(tt)
                dr.line([(x, HEAD + p.px[1]), (x, HEAD + p.px[3])], fill=INK, width=1)
                for arr, col in ((D['target'], C_TGT), (D['q'], C_ACT)):
                    v = (1 - fr) * arr[i, k] + fr * arr[j, k]
                    y = HEAD + p.Y(v)
                    dr.ellipse([x - 4, y - 4, x + 4, y + 4], fill=col)
                dr.text((LW + p.box[2] - 170, HEAD + p.box[1] + 3), f"tgt {D['target'][i, k]:6.1f}  act {D['q'][i, k]:6.1f}", fill=INK2, font=f(12))
            for p in (hp, ap):
                x = LW + p.X(tt)
                dr.line([(x, HEAD + p.px[1]), (x, HEAD + p.px[3])], fill=INK, width=2)
            yv = HEAD + hp.Y(D['h_act'][i])
            dr.ellipse([LW + hp.X(tt) - 5, yv - 5, LW + hp.X(tt) + 5, yv + 5], fill=C_ACT)
            # header
            st = D['status'][i]
            dr.rectangle([0, 0, W, HEAD], fill=(25, 25, 25))
            dr.text((12, 6), f"{cand['label']}", fill=(255, 255, 255), font=f(20, True))
            dr.text((12, 31), case['label'] + '   [simulation; joint angles and heading are simulator truth]', fill=(200, 200, 200), font=f(14))
            sc = {'hold_home': (140, 230, 140), 'turning': (255, 210, 90), 'settling': (150, 210, 255)}.get(st, (255, 120, 120))
            dr.text((980, 6), f"status {st.upper()}" + (f" ({D['sub'][i]})" if D['sub'][i] and st != 'hold_home' else ''), fill=sc, font=f(20, True))
            dr.text((980, 31), f't = {tt:+6.2f} s from the turn command', fill=(230, 230, 230), font=f(15))
            spc = (255, 90, 90) if kind == 'qs' else (230, 230, 230)
            dr.text((1330, 8 if kind == 'qs' else 18), speed if kind == 'rt' else 'QUARTER SPEED (1/4x)', fill=spc, font=f(20, True))
            if kind == 'qs':
                dr.text((1330, 36), speed.split(': ', 1)[1], fill=(255, 170, 170), font=f(12))
            if D['trouble'] is not None and abs(tt - D['trouble']['t']) < (0.3 if kind == 'rt' else 0.15):
                dr.rectangle([LW, HEAD, W - 1, H - 1], outline=C_EV['trouble'], width=4)
            img.save(frames_dir / f'{n:05d}.jpg', quality=88)
            n += 1
    mp4 = out_dir / f"{out_dir.name}.mp4"
    r = subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(FPS), '-i', str(frames_dir / '%05d.jpg'), '-c:v', 'libx264',
                        '-pix_fmt', 'yuv420p', '-crf', '22', str(mp4)], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(r.stderr)
    shutil.rmtree(frames_dir)
    return row, rows, A, mp4, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cand', required=True)
    ap.add_argument('--case', required=True, choices=['nominal', 'difficult'])
    ap.add_argument('--out-root', default=str(CS.EXP / 'results' / 'motion_videos'))
    a = ap.parse_args()
    cases = json.loads((CS.EXP / 'results' / 'motion_cases.json').read_text())
    case = cases[a.case]
    cand = CC.get(a.cand)
    out = Path(a.out_root) / f'{a.cand}_{a.case}'
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f'{out} exists and is not empty')
    out.mkdir(parents=True, exist_ok=True)
    row, rows, A, mp4, n = render_video(cand, case, a.case, out)
    MT.write_csv(out / f'{out.name}_trace.csv', row, rows, A)
    keep = ('cand', 'cell', 'seed', 'angle_deg', 'unsafe', 'unsafe_reason', 'completed', 'turn_s', 'heading_err_deg', 'overshoot_deg', 'max_dist_mm',
            'final_disp_mm', 'arc_dev_max_mm', 'end_err_mm', 'hold_drift_mm', 'hold_yaw_drift_deg', 'hold_foot_slide_mm')
    rev = {'candidate': cand, 'case': a.case, 'case_def': {k: v for k, v in case.items() if k not in ('why',)},
           'outcome': {k: row.get(k) for k in keep}, 'failed': A['failed'], 'first_trouble': A['first_trouble'],
           ('trouble_order' if A['failed'] else 'watch_items_sustained_0p2s_no_failure'): A['trouble'], 'cascade_start_t': A['cascade_start_t'],
           'events': [e for e in A['events'] if e['kind'] != 'phase'], 'video': mp4.name, 'csv': f'{out.name}_trace.csv',
           'frames': n, 'seconds': n / FPS,
           'conventions': 'times in s after the turn command; joints by PHYSICAL side (deploy order; the MJCF chain named left_* is the physical '
                          'right leg); joint angle in the servo frame = true angle minus the per-servo zero offset; heading = true yaw'}
    (out / 'review.json').write_text(json.dumps(rev, indent=1, default=float))
    ft = A['first_trouble']
    print('video ->', mp4, f'({n / FPS:.1f} s)', 'outcome', row['unsafe_reason'] or 'HOLD_HOME',
          'first trouble', (round(ft['t'], 2), ft['signal'], ft['where']) if ft else None)


if __name__ == '__main__':
    main()
