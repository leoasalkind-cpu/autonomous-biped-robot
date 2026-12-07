"""Plots and videos for the brake confirmation (SIMULATION ONLY; reads results/brake_confirm/rows.json).
  paths_equal_scale.png  +-90: median paths (top) and every run per version, braking dots coloured by why braking fired
  time_space.png         +-90: where the time goes (command -> braking -> arc settled -> wait / correction -> HOLD_HOME -> scan-ready)
  videos/<case>/         BOTH (orange) vs BOTH_X (blue): helps / hurts cases picked by the frozen rule
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import brake_confirm as B  # noqa: E402
import lead_odo_plots as LPL  # noqa: E402
import postmortem_video as V  # noqa: E402
import radius_probe as RP  # noqa: E402

f, dashed, INK, INK2 = V.f, V.dashed, V.INK, V.INK2
VERS = ('BASE', 'BOTH', 'BOTH_X')
COL = {'BASE': (232, 104, 30), 'BOTH': (106, 76, 226), 'BOTH_X': (37, 125, 224)}
BRC = {'heading': (120, 70, 220), 'backstop': (220, 40, 40), 'timeout': (0, 0, 0)}


def rows(A=90.0):
    return [r for r in json.loads((B.OUT / 'rows.json').read_text()) if 'error' not in r and r.get('standable') and abs(r['angle_deg']) == A]


def lab(v, x):
    return {'BASE': 'BASE (lead 80 mm, raw odometry, backstop +0.15 m)', 'BOTH': 'BOTH as tested (backstop +0.15 m)',
            'BOTH_X': f'BOTH_X (backstop +{x:.2f} m)'}[v]


def paths_plot(rr, x, fn):
    from PIL import Image, ImageDraw
    lo, hi = np.array([-40.0, -60.0]), np.array([480.0, 480.0])
    pw = 560
    sc = (pw - 70) / max(hi - lo)
    ph = int((hi[1] - lo[1]) * sc) + 80
    W, H = 40 + 2 * (pw + 10), 110 + (1 + len(VERS)) * ph
    img = Image.new('RGB', (W, H), (255, 255, 255))
    d0 = ImageDraw.Draw(img)
    d0.text((14, 8), 'Torso paths at +-90 deg, 30 cm arc, gait-cycle smoothed, start frame, EQUAL SCALE (mm); right turns mirrored. '
            'Black dashed = requested circle, open square = (300, 300).', fill=INK, font=f(14, True))
    d0.text((14, 30), 'Top: median path to braking per version; dot = median braking point, filled square = median HOLD_HOME position.', fill=INK2, font=f(13))
    d0.text((14, 50), 'Rows: every run (grey; red = protective stop). Braking start coloured by WHY it fired: purple = heading reached, red = distance backstop.',
            fill=INK2, font=f(13))
    d0.text((14, 70), 'Fresh T91_DEV offset 310, identical seeds for all three versions; c91_0k, same correction and protective limits.', fill=INK2, font=f(13))

    def panel(X0, Y0, title, sub, draw):
        sub_img = Image.new('RGB', (pw + 1, ph - 7), (255, 255, 255))
        d = ImageDraw.Draw(sub_img)
        XY = lambda p: (40 + (p[0] - lo[0]) * sc, ph - 30 - (p[1] - lo[1]) * sc)
        for g in range(-100, 600, 100):
            if lo[0] <= g <= hi[0]:
                d.line([XY((g, lo[1])), XY((g, hi[1]))], fill=(240, 240, 240))
                d.text((XY((g, lo[1]))[0] - 10, XY((g, lo[1]))[1] + 2), f'{g}', fill=(130, 130, 130), font=f(10))
            if lo[1] <= g <= hi[1]:
                d.line([XY((lo[0], g)), XY((hi[0], g))], fill=(240, 240, 240))
                d.text((6, XY((lo[0], g))[1] - 6), f'{g}', fill=(130, 130, 130), font=f(10))
        draw(d, XY)
        a = [(300 * math.sin(t), 300 * (1 - math.cos(t))) for t in np.linspace(0, math.pi / 2, 60)]
        d.line([XY(p) for p in a], fill=(255, 255, 255), width=6)
        dashed(d, [XY(p) for p in a], (0, 0, 0), 3)
        cx, cy = XY((300, 300))
        d.rectangle([cx - 4, cy - 4, cx + 4, cy + 4], outline=(0, 0, 0), width=2)
        d.rectangle([1, 1, pw - 1, 40], fill=(255, 255, 255))
        d.text((8, 4), title, fill=INK, font=f(14, True))
        d.text((8, 22), sub, fill=INK2, font=f(11))
        d.rectangle([0, 0, pw, ph - 8], outline=(200, 200, 200))
        img.paste(sub_img, (X0, Y0))

    for j, dr in enumerate(('left', 'right')):
        def draw(d, XY, dr=dr):
            ly = 48
            for v in VERS:
                sel = [r for r in rr if r['version'] == v and r['direction'] == dr]
                mw = LPL.median_walk(sel)
                if mw is not None:
                    d.line([XY(q) for q in mw], fill=(255, 255, 255), width=7)
                    d.line([XY(q) for q in mw], fill=COL[v], width=4)
                bk = [r['path']['marks']['brake']['xy_mm'] for r in sel if r['path']['marks'].get('brake')]
                ho = [r['path']['marks']['hold']['xy_mm'] for r in sel if r['path']['marks'].get('hold')]
                if bk:
                    cx, cy = XY(np.median(np.array(bk), 0))
                    d.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], fill=COL[v], outline=(0, 0, 0))
                if ho:
                    cx, cy = XY(np.median(np.array(ho), 0))
                    d.rectangle([cx - 5, cy - 5, cx + 5, cy + 5], fill=COL[v], outline=(0, 0, 0))
                S = B.summ(sel)
                d.line([(pw - 270, ly + 7), (pw - 242, ly + 7)], fill=COL[v], width=4)
                d.text((pw - 236, ly), f"{v}: {S['success']}/{S['scored']} ok, {S['stops']} stops", fill=INK, font=f(11, True))
                ly += 15
        panel(20 + j * (pw + 10), 100, f'turn_{dr}(90): median paths', 'dot = median braking point; square = median HOLD_HOME', draw)
    for i, v in enumerate(VERS):
        for j, dr in enumerate(('left', 'right')):
            sel = [r for r in rr if r['version'] == v and r['direction'] == dr]
            S = B.summ(sel)

            def draw(d, XY, sel=sel, v=v):
                for r in sel:
                    p = np.array(r['path']['path_smoothed_every5_mm'])
                    if len(p) > 1:
                        d.line([XY(q) for q in p], fill=(220, 60, 60) if r['outcome'] == 'stop' else (185, 185, 185), width=1)
                for r in sel:
                    b = r['path']['marks'].get('brake')
                    if b:
                        cx, cy = XY(b['xy_mm'])
                        c = BRC.get(r.get('brake_reason'), (0, 0, 0))
                        d.ellipse([cx - 2.5, cy - 2.5, cx + 2.5, cy + 2.5], fill=c)
                mw = LPL.median_walk(sel)
                if mw is not None:
                    d.line([XY(q) for q in mw], fill=(255, 255, 255), width=7)
                    d.line([XY(q) for q in mw], fill=COL[v], width=4)
                d.rectangle([1, 1, 6, ph - 9], fill=COL[v])
            br = S['brake_reason']
            panel(20 + j * (pw + 10), 100 + (i + 1) * ph, f'{lab(v, x)}   turn_{dr}(90)',
                  f"ok {S['success']}/{S['scored']}, stops {S['stops']}; braking: heading {br['heading']}, backstop {br['backstop']}, none {br['none']}; "
                  f"endpoint {S['endpoint_err_mm_median']:.0f} mm", draw)
    img.save(fn)


def time_plot(rr, x, fn):
    """stacked medians of the phases for successful turns, per version and direction."""
    from PIL import Image, ImageDraw
    W, H = 1200, 470
    img = Image.new('RGB', (W, H), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.text((14, 8), 'Where the time goes, +-90 deg, successful turns: median time from the command to each event (s)', fill=INK, font=f(15, True))
    d.text((14, 30), 'Segments: walking (command -> braking), stopping (-> arc settled), wait + correction (-> HOLD_HOME), qualifying 5 s still hold '
           '(-> scan-ready). Text: median pivots per successful turn.', fill=INK2, font=f(12))
    segc = [(37, 125, 224), (120, 70, 220), (210, 0, 160), (150, 150, 150)]
    names = ['walking', 'stopping', 'wait + correction', '5 s hold']
    x0, x1 = 230, W - 40
    tmax = 22.0
    X = lambda t: x0 + (x1 - x0) * t / tmax
    y = 70
    for v in VERS:
        for dr in ('left', 'right'):
            sel = [r for r in rr if r['version'] == v and r['direction'] == dr and r['outcome'] == 'success']
            ev = [np.median([r[k] for r in sel if r.get(k) is not None]) for k in ('t_brake', 't_arc_settled', 't_hold', 'scan_ready_s')]
            prev = 0.0
            for k, t in enumerate(ev):
                d.rectangle([X(prev), y, X(t), y + 26], fill=segc[k])
                if t - prev > 1.2:
                    d.text((X(prev) + 4, y + 6), f'{t - prev:.1f}', fill=(255, 255, 255), font=f(12, True))
                prev = t
            pv = np.mean([r.get('n_pivots', 0) for r in sel])
            d.text((14, y + 5), f'{v} {dr}  (n={len(sel)})', fill=COL[v], font=f(13, True))
            d.text((X(prev) + 6, y + 6), f'{prev:.1f} s, {pv:.2f} pivots', fill=INK, font=f(12))
            y += 36
        y += 8
    for t in range(0, int(tmax) + 1, 2):
        d.line([(X(t), y), (X(t), y + 5)], fill=INK2)
        d.text((X(t) - 5, y + 6), f'{t}', fill=INK2, font=f(11))
    lx = x0
    for c, nm in zip(segc, names):
        d.rectangle([lx, y + 28, lx + 16, y + 40], fill=c)
        d.text((lx + 22, y + 27), nm, fill=INK, font=f(12))
        lx += 190
    img.save(fn)


def plot():
    x = json.loads(B.SCREEN.read_text())['chosen_extra_m']
    rr = rows()
    paths_plot(rr, x, B.OUT / 'paths_equal_scale.png')
    time_plot(rr, x, B.OUT / 'time_space.png')
    print('wrote', B.OUT / 'paths_equal_scale.png', B.OUT / 'time_space.png')


# ------------------------------------------------------------------------------------------------------------ videos
def matched():
    by = {}
    for r in rows():
        if r['version'] in ('BOTH', 'BOTH_X'):
            by.setdefault(RP.key(r), {})[r['version']] = r
    return [(k, d) for k, d in sorted(by.items()) if len(d) == 2]


def pick_helps():
    gains = [(k, d) for k, d in matched() if d['BOTH']['outcome'] != 'success' and d['BOTH_X']['outcome'] == 'success']
    if not gains:
        return None
    pref = [(k, d) for k, d in gains if d['BOTH'].get('brake_reason') == 'backstop' and d['BOTH_X'].get('brake_reason') == 'heading']
    pool = pref or gains
    mt = float(np.median([d['BOTH_X']['scan_ready_s'] for _, d in pool]))
    k, d = min(pool, key=lambda kd: (round(abs(kd[1]['BOTH_X']['scan_ready_s'] - mt), 9), kd[0][1]))
    return {'name': 'helps', 'cell': k[0], 'seed': k[1], 'angle_deg': k[2], 'pool_gains': len(gains), 'pool_backstop_to_heading': len(pref),
            'median_scan_ready_s': mt, 'outcomes': {v: d[v]['outcome'] for v in d}, 'brake_reasons': {v: d[v].get('brake_reason') for v in d}}


def pick_hurts():
    import lead_odo_videos as LV
    losses = [(k, d) for k, d in matched() if d['BOTH']['outcome'] == 'success' and d['BOTH_X']['outcome'] != 'success']
    if not losses:
        return None
    cats = {}
    for k, d in losses:
        cats.setdefault(LV.category(d['BOTH_X']), []).append((k, d))
    cat = max(cats, key=lambda c: (len(cats[c]), c))
    items = [(k, d) for k, d in cats[cat] if LV.fail_time(d['BOTH_X']) is not None]
    mt = float(np.median([LV.fail_time(d['BOTH_X']) for _, d in items]))
    k, d = min(items, key=lambda kd: (round(abs(LV.fail_time(kd[1]['BOTH_X']) - mt), 9), kd[0][1]))
    return {'name': 'hurts', 'cell': k[0], 'seed': k[1], 'angle_deg': k[2], 'pool_losses': len(losses), 'categories': {c: len(v) for c, v in cats.items()},
            'category': cat, 'category_median_time_s': mt, 'outcomes': {v: d[v]['outcome'] for v in d}, 'brake_reasons': {v: d[v].get('brake_reason') for v in d}}


def videos():
    import lead_odo_videos as LV
    LV.ROLES = ('BOTH', 'BOTH_X')
    x = json.loads(B.SCREEN.read_text())['chosen_extra_m']
    LV.COL = {'BOTH': (232, 104, 30), 'BOTH_X': (37, 125, 224)}
    LV.CNAME = {'BOTH': 'orange', 'BOTH_X': 'blue'}
    LV.LAB = {'BOTH': 'BOTH as tested (backstop +0.15 m)', 'BOTH_X': f'BOTH_X (backstop +{x:.2f} m)'}
    LV.EVC['scan'] = (0, 140, 60)
    LV.LET['scan'] = 'S'
    orig_marks = LV.marks_of

    def marks_of(S):
        m = S['m']
        return orig_marks(S) + [(m['t_hold_end'] if S['row']['outcome'] == 'success' else None, 'scan')]
    LV.marks_of = marks_of

    def first_brake(SS):
        c = [(S['m']['t_brake'], S['role']) for S in SS if S['m'].get('t_brake') is not None]
        if not c:
            return None, None, None, None
        t, who = min(c)
        return float(t), f'{who} starts braking first', None, None
    LV.first_divergence = first_brake
    LV.QLAB, LV.QHDR = 'the first braking start', 'first braking'
    B.LP.install_cal()
    res = []
    for c in (pick_helps(), pick_hurts()):
        if c is None:
            continue
        info = LV.render_case(c, B.OUT / 'videos' / c['name'])
        res.append({k: v for k, v in info.items() if k != 'conventions'})
        print('rendered', c['name'], c['cell'], c['seed'], c['angle_deg'], {k: v['outcome'] for k, v in info['versions'].items()}, flush=True)
    (B.OUT / 'video_cases.json').write_text(json.dumps(res, indent=1, default=float))
