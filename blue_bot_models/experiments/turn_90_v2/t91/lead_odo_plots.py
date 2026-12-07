"""Plots for the lead / odometry probe (SIMULATION ONLY; reads results/lead_odo_probe/rows.json, runs nothing).
  measure_baseline.png   step 1, BASE only: commanded vs measured heading, odometry vs actual distance, odometry bias vs distance walked
  paths_equal_scale.png  steps 2-4: smoothed torso paths of BASE / LEAD / CAL / BOTH on equal-scale axes, with median paths, first
                         sustained departure and braking marked
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lead_odo_probe as LP  # noqa: E402
import postmortem_video as V  # noqa: E402

f, Plot, dashed = V.f, V.Plot, V.dashed
INK, INK2 = V.INK, V.INK2
COL = {'BASE': (232, 104, 30), 'LEAD': (37, 125, 224), 'CAL': (0, 150, 120), 'BOTH': (106, 76, 226)}
LAB = {'BASE': 'BASE (lead 80 mm, raw odometry)', 'LEAD': 'LEAD (lead 30 mm)', 'CAL': 'CAL (calibrated odometry)', 'BOTH': 'BOTH (30 mm + calibrated)'}
C_DEP, C_BRK = (200, 0, 0), (120, 70, 220)
TG = np.round(np.arange(0.0, 10.01, 0.1), 2)


def rows():
    return [r for r in json.loads((LP.OUT / 'rows.json').read_text()) if 'error' not in r and r.get('standable') and r.get('odo')]


def grid(rr, key, walking_only=True):
    """per-turn series on the 0.1 s grid (NaN where the turn is no longer walking)."""
    M = np.full((len(rr), len(TG)), np.nan)
    for i, r in enumerate(rr):
        ts = r['odo']['ts']
        for t, v, w in zip(ts['t'], ts[key], ts['walking']):
            j = int(round(t / 0.1))
            if 0 <= j < len(TG) and v is not None and (w or not walking_only):
                M[i, j] = v
    return M


def nanmed(M, q=50, min_n=20):
    out = np.full(M.shape[1], np.nan)
    for j in range(M.shape[1]):
        c = M[:, j][np.isfinite(M[:, j])]
        if len(c) >= min_n:
            out[j] = np.percentile(c, q)
    return out


def band(d, p, x, lo, hi, col):
    from PIL import Image, ImageDraw
    pts = [(p.X(a), p.Y(b)) for a, b in zip(x, hi) if np.isfinite(b)] + [(p.X(a), p.Y(b)) for a, b in reversed(list(zip(x, lo))) if np.isfinite(b)]
    if len(pts) > 2:
        d.polygon(pts, fill=tuple(int(255 - 0.22 * (255 - c)) for c in col))


def measure_plot(rr, cal, fn):
    from PIL import Image, ImageDraw
    Wd, Hd = 1640, 1250
    img = Image.new('RGB', (Wd, Hd), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.text((16, 10), 'Step 1, BASE only (c91_0k, 30 cm, lead 80 mm, raw odometry): before anything is changed.  Comparison block T91_DEV offset 900, '
           'medians over turns still walking.', fill=INK, font=f(16, True))
    d.text((16, 34), 'Red line = median first sustained departure from the intended arc (> 20 mm for >= 0.5 s); purple = median braking start. '
           'Later times include only turns that have not braked yet.', fill=INK2, font=f(13))
    a, b = cal['a'], cal['b']
    for j, dr in enumerate(('left', 'right')):
        sel = [r for r in rr if r['direction'] == dr]
        S = LP.summ(sel)
        t_on, t_b = S['onset_t_median_s'], S['t_brake_median_s']
        x0 = 16 + j * 812
        w = 800
        # heading
        hp = Plot((x0, 64, x0 + w, 404), 0.0, 10.0, -5, 100, f'turn_{dr}(90): HEADING toward the target (deg) vs time from the command (s)')
        hp.axes(d)
        H = {k: grid(sel, k) for k in ('h_tgt', 'h_meas')}
        Sa = grid(sel, 's_act_mm')
        ideal = np.minimum(90.0, np.degrees(Sa / 1000 / LP.R))
        band(d, hp, TG, nanmed(H['h_meas'], 25), nanmed(H['h_meas'], 75), (25, 25, 25))
        hp.series(d, TG, nanmed(ideal), (0, 140, 60), 3)
        hp.series(d, TG, nanmed(H['h_tgt']), (232, 104, 30), 3, dash=True)
        hp.series(d, TG, nanmed(H['h_meas']), (25, 25, 25), 3)
        for tt, c in ((t_on, C_DEP), (t_b, C_BRK)):
            hp.vline(d, tt, c, 2)
        ly = 300
        for lab, c, dash in (('commanded heading (walker target: plan + learned offset + overdrive)', (232, 104, 30), True),
                             ('measured body heading (true), band 25-75 %', (25, 25, 25), False),
                             ('heading the arc prescribes for the distance actually walked (s_act / R)', (0, 140, 60), False)):
            (dashed(d, [(x0 + 330, ly + 7), (x0 + 360, ly + 7)], c, 3) if dash else d.line([(x0 + 330, ly + 7), (x0 + 360, ly + 7)], fill=c, width=3))
            d.text((x0 + 366, ly), lab, fill=INK2, font=f(11))
            ly += 15
        o = S['odo']['onset']
        d.text((x0 + 330, ly + 4), f"at departure (t {o['t_s']:.1f} s): commanded {o['h_tgt_deg']:.1f}, measured {o['h_meas_deg']:.1f}, arc {o['ideal_for_dist_deg']:.1f} deg",
               fill=C_DEP, font=f(11, True))
        # distance
        dp = Plot((x0, 414, x0 + w, 794), 0.0, 10.0, 0, 60, 'DISTANCE (cm) vs time (s): Pi odometry vs actually walked')
        dp.axes(d)
        O_ = grid(sel, 'odo_mm') / 10
        A_ = Sa / 10
        Ar = grid(sel, 's_arc_mm') / 10
        band(d, dp, TG, nanmed(A_, 25), nanmed(A_, 75), (25, 25, 25))
        dp.series(d, TG, nanmed(Ar), (0, 140, 60), 2)
        dp.series(d, TG, nanmed(np.maximum(0.0, a * O_ + 100 * b)), (106, 76, 226), 2, dash=True)
        dp.series(d, TG, nanmed(O_), (232, 104, 30), 3, dash=True)
        dp.series(d, TG, nanmed(A_), (25, 25, 25), 3)
        dp.hline(d, 100 * LP.R * math.pi / 2, (120, 120, 120), 'arc length 47.1')
        for tt, c in ((t_on, C_DEP), (t_b, C_BRK)):
            dp.vline(d, tt, c, 2)
        ly = 446
        for lab, c, dash in (('Pi odometry s (what the heading plan uses)', (232, 104, 30), True),
                             ('actual: path length of the gait-smoothed torso path, band 25-75 %', (25, 25, 25), False),
                             ('progress along the intended circle (R x angle about its centre)', (0, 140, 60), False),
                             (f'calibrated s_cal = {a:.3f} s + {1000 * b:.0f} mm (fitted on offset 880; CAL / BOTH)', (106, 76, 226), True)):
            (dashed(d, [(dp.px[0] + 10, ly + 7), (dp.px[0] + 40, ly + 7)], c, 3) if dash else d.line([(dp.px[0] + 10, ly + 7), (dp.px[0] + 40, ly + 7)], fill=c, width=3))
            d.text((dp.px[0] + 46, ly), lab, fill=INK2, font=f(11))
            ly += 15
        # bias vs distance actually walked
        bp = Plot((x0, 804, x0 + w, 1184), 0.0, 55.0, -10, 15, 'ODOMETRY BIAS s - s_act (cm) vs the Pi odometry s (cm): median, band 25-75 %')
        bp.axes(d)
        xs = np.arange(0, 55.1, 1.0)
        pairs = [(p[0] * 100, (p[0] - p[1]) * 100) for r in sel for p in r['odo']['fit_pairs']]
        P = np.array(pairs)
        q = {k: np.full(len(xs), np.nan) for k in (25, 50, 75)}
        for i, x in enumerate(xs):
            c = P[np.abs(P[:, 0] - x) <= 0.5, 1]
            if len(c) >= 20:
                for k in q:
                    q[k][i] = np.percentile(c, k)
        band(d, bp, xs, q[25], q[75], (232, 104, 30))
        bp.hline(d, 0.0, (120, 120, 120))
        bp.series(d, xs, q[50], (232, 104, 30), 3)
        cal_line = [(1 - a) * s_ - 100 * b for s_ in xs]                 # s - s_cal: the bias the frozen calibration assumes
        bp.series(d, xs, cal_line, (106, 76, 226), 2, dash=True)
        for mk, c, lab in (('onset', C_DEP, 'departure'), ('brake', C_BRK, 'braking')):
            mo = S['odo'][mk]
            x = mo['odo_mm'] / 10
            bp.vline(d, x, c, 2)
            txt = f"{lab} (median per turn): s {x:.1f} cm, s_act {mo['s_act_mm'] / 10:.1f} cm, bias {mo['bias_mm'] / 10:+.1f} cm ({100 * mo['bias_frac']:+.0f} %)"
            tw = d.textlength(txt, font=f(12, True))
            d.text((bp.X(x) + 4 if mk == 'onset' else bp.X(x) - 4 - tw, bp.px[1] + (4 if mk == 'onset' else 22)), txt, fill=c, font=f(12, True))
        d.text((bp.px[0] + 8, bp.px[3] - 36), 'below 0: the Pi thinks it has walked LESS than it has (plan turns later); above 0: MORE (plan turns earlier).',
               fill=INK2, font=f(11))
        d.text((bp.px[0] + 8, bp.px[3] - 20), 'purple dashed: the bias the frozen linear calibration assumes, s - (a s + b).', fill=INK2, font=f(11))
    d.text((16, Hd - 46), 'Decomposition at the departure (medians): the heading plan h_plan = (s + 80 mm) / R is ahead of the arc heading s_act / R by the 80 mm lead (+15.3 deg) '
           'plus the odometry error ((s - s_act) / R);', fill=INK, font=f(13))
    d.text((16, Hd - 26), 'at the departure the odometry error is NEGATIVE (the robot has walked further than the Pi thinks), so the early inside cut is the lead; '
           'the overestimate starts after ~20 cm of odometry and reaches ~+20 % by braking.', fill=INK, font=f(13))
    img.save(fn)


def median_walk(sel):
    walks, deps = [], []
    for r in sel:
        b = r['path']['marks'].get('brake')
        p = np.array(r['path']['path_smoothed_every5_mm'])
        if b is None or len(p) < 4:
            continue
        nb = min(len(p), int(round(b['t_s'] / 0.1)) + 1)
        if nb < 4:
            continue
        u = np.linspace(0, 1, nb)
        walks.append(np.c_[np.interp(np.linspace(0, 1, 60), u, p[:nb, 0]), np.interp(np.linspace(0, 1, 60), u, p[:nb, 1])])
    return np.median(np.array(walks), 0) if walks else None


def mark_xy(r, t):
    p = np.array(r['path']['path_smoothed_every5_mm'])
    j = min(len(p) - 1, max(0, int(round((t + 0.02) / 0.1))))
    return p[j]


def paths_plot(rr, fn):
    from PIL import Image, ImageDraw
    vers = list(LP.VERS)
    pts = np.concatenate([np.array(r['path']['path_smoothed_every5_mm']) for r in rr if len(r['path']['path_smoothed_every5_mm'])])
    lo = np.array([-40.0, -60.0])
    hi = np.array([max(360.0, float(np.percentile(pts[:, 0], 99.5)) + 20), max(400.0, float(np.percentile(pts[:, 1], 99.5)) + 20)])
    pw = 560
    sc = (pw - 70) / max(hi - lo)
    ph = int((hi[1] - lo[1]) * sc) + 80
    W = 40 + 2 * (pw + 10)
    H = 110 + (1 + len(vers)) * ph
    img = Image.new('RGB', (W, H), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.text((14, 8), 'Torso paths at +-90 deg on the 30 cm arc, gait-cycle smoothed, start frame, EQUAL SCALE (mm); right turns mirrored. '
           'Black dashed = requested circle.', fill=INK, font=f(14, True))
    d.text((14, 30), 'Top row: median path to braking for each version (dots: red = median first sustained departure, purple = median braking start, '
           'square = median HOLD_HOME position).', fill=INK2, font=f(13))
    d.text((14, 50), 'Rows below: every run (grey; red = ended in a protective stop), its departure (red dot) and braking (purple dot). '
           'Same seeds (T91_DEV offset 900) for all four versions.', fill=INK2, font=f(13))
    d.text((14, 70), 'All four: c91_0k + the same braking, step in place, correction and limits; only the heading lead and the distance '
           'estimate in the heading plan differ.', fill=INK2, font=f(13))

    def panel(x0, y0, title, sub):
        XY = lambda p: (x0 + 40 + (p[0] - lo[0]) * sc, y0 + ph - 30 - (p[1] - lo[1]) * sc)
        d.rectangle([x0, y0, x0 + pw, y0 + ph - 8], outline=(200, 200, 200))
        heads.update(title=title, sub=sub)
        for g in range(-100, 700, 100):
            if lo[0] <= g <= hi[0]:
                d.line([XY((g, lo[1])), XY((g, hi[1]))], fill=(240, 240, 240))
                d.text((XY((g, lo[1]))[0] - 10, XY((g, lo[1]))[1] + 2), f'{g}', fill=(130, 130, 130), font=f(10))
            if lo[1] <= g <= hi[1]:
                d.line([XY((lo[0], g)), XY((hi[0], g))], fill=(240, 240, 240))
                d.text((x0 + 6, XY((lo[0], g))[1] - 6), f'{g}', fill=(130, 130, 130), font=f(10))
        return XY

    heads = {}

    def head():
        d.rectangle([1, 1, pw - 1, 40], fill=(255, 255, 255))
        d.text((8, 4), heads['title'], fill=INK, font=f(14, True))
        d.text((8, 22), heads['sub'], fill=INK2, font=f(12))

    def arc(XY):
        a = [(300 * math.sin(t), 300 * (1 - math.cos(t))) for t in np.linspace(0, math.pi / 2, 60)]
        d.line([XY(p) for p in a], fill=(255, 255, 255), width=6)
        dashed(d, [XY(p) for p in a], (0, 0, 0), 3)
        x, y = XY((300, 300))
        d.rectangle([x - 4, y - 4, x + 4, y + 4], outline=(0, 0, 0), width=2)

    for j, dr in enumerate(('left', 'right')):
        X0, Y0 = 20 + j * (pw + 10), 100
        sub = Image.new('RGB', (pw + 1, ph - 7), (255, 255, 255))
        d = ImageDraw.Draw(sub)
        x0, y0 = 0, 0
        XY = panel(x0, y0, f'turn_{dr}(90): median paths, all four versions', 'open square = the requested endpoint (300, 300) mm')
        ly = y0 + 44
        for v in vers:
            sel = [r for r in rr if r['version'] == v and r['direction'] == dr]
            mw = median_walk(sel)
            if mw is None:
                continue
            d.line([XY(q) for q in mw], fill=(255, 255, 255), width=7)
            d.line([XY(q) for q in mw], fill=COL[v], width=4)
            S = LP.summ(sel)
            ons = [mark_xy(r, r['path']['onset']['t_s']) for r in sel if r['path'].get('onset')]
            brk = [r['path']['marks']['brake']['xy_mm'] for r in sel if r['path']['marks'].get('brake')]
            hol = [r['path']['marks']['hold']['xy_mm'] for r in sel if r['path']['marks'].get('hold')]
            for P, c, sq in ((ons, C_DEP, False), (brk, C_BRK, False), (hol, COL[v], True)):
                if P:
                    x, y = XY(np.median(np.array(P), 0))
                    (d.rectangle if sq else d.ellipse)([x - 5, y - 5, x + 5, y + 5], fill=c, outline=COL[v] if not sq else (0, 0, 0), width=2)
            d.line([(x0 + pw - 250, ly + 7), (x0 + pw - 222, ly + 7)], fill=COL[v], width=4)
            d.text((x0 + pw - 216, ly), f"{v}: {S['success']}/{S['scored']} ok, {S['stops']} stops", fill=INK, font=f(11, True))
            ly += 15
        arc(XY)
        head()
        img.paste(sub, (X0, Y0))
    for i, v in enumerate(vers):
        for j, dr in enumerate(('left', 'right')):
            X0, Y0 = 20 + j * (pw + 10), 100 + (i + 1) * ph
            sub = Image.new('RGB', (pw + 1, ph - 7), (255, 255, 255))
            d = ImageDraw.Draw(sub)
            x0, y0 = 0, 0
            sel = [r for r in rr if r['version'] == v and r['direction'] == dr]
            S = LP.summ(sel)
            XY = panel(x0, y0, f"{LAB[v]}   turn_{dr}(90)",
                       f"success {S['success']}/{S['scored']}, stops {S['stops']}; path error {S['dev_rms_mm_median']:.0f} mm RMS; arc covered at braking "
                       f"{100 * S['progress_at_brake_median']:.0f} %; endpoint error {S['endpoint_err_mm_median']:.0f} mm")
            d.rectangle([x0 + 1, y0 + 1, x0 + 6, y0 + ph - 9], fill=COL[v])
            for r in sel:
                p = np.array(r['path']['path_smoothed_every5_mm'])
                if len(p) > 1:
                    d.line([XY(q) for q in p], fill=(220, 60, 60) if r['outcome'] == 'stop' else (180, 180, 180), width=1)
            for r in sel:
                if r['path'].get('onset'):
                    x, y = XY(mark_xy(r, r['path']['onset']['t_s']))
                    d.ellipse([x - 2, y - 2, x + 2, y + 2], fill=C_DEP)
                b = r['path']['marks'].get('brake')
                if b:
                    x, y = XY(b['xy_mm'])
                    d.ellipse([x - 2, y - 2, x + 2, y + 2], fill=C_BRK)
            mw = median_walk(sel)
            if mw is not None:
                d.line([XY(q) for q in mw], fill=(255, 255, 255), width=7)
                d.line([XY(q) for q in mw], fill=COL[v], width=4)
            arc(XY)
            head()
            d.rectangle([0, 0, pw, ph - 8], outline=(200, 200, 200))
            d.rectangle([1, 1, 6, ph - 9], fill=COL[v])
            img.paste(sub, (X0, Y0))
    img.save(fn)


def main():
    rr = rows()
    cal = json.loads(LP.CAL.read_text())
    measure_plot([r for r in rr if r['version'] == 'BASE'], cal, LP.OUT / 'measure_baseline.png')
    paths_plot(rr, LP.OUT / 'paths_equal_scale.png')
    print('wrote', LP.OUT / 'measure_baseline.png', LP.OUT / 'paths_equal_scale.png')


if __name__ == '__main__':
    main()
