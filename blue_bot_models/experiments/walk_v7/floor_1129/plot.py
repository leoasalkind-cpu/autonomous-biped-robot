"""One synchronized plot (PIL): robot run A, robot run B, matched-start sim, sim ensemble p05..p95. t = 0 at the first walking tick.
-> results/floor_1129_sync.png, results/aligned_*.csv"""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze as A  # noqa: E402
import phys as P  # noqa: E402

T0, T1 = 0.0, 0.8
CA, CB, CS = (37, 99, 235), (232, 89, 12), (15, 138, 106)       # robot A, robot B, matched sim (validated palette)
BAND = (222, 222, 222)
INK, MUTED, GRID = (30, 30, 30), (95, 95, 95), (236, 236, 236)
SWING_L, SWING_R = (232, 240, 250), (250, 243, 228)
W = 2400
sc = W / 1200


def font(s):
    try:
        return ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', int(s * sc))
    except OSError:
        return ImageFont.load_default()


F_T, F_K, F_H, F_S = font(13), font(10.5), font(18), font(11.5)


def ticks(lo, hi, n=4):
    raw = max(hi - lo, 1e-9) / n
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    v, out = math.ceil(lo / step) * step, []
    while v <= hi + 1e-9:
        out.append(round(v, 10))
        v += step
    return out


def dashed(dr, pts, col, w, on=9, off=6):
    acc, draw = 0.0, True
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        seg = math.hypot(x1 - x0, y1 - y0)
        pos = 0.0
        while pos < seg - 1e-9:
            step = min((on if draw else off) - acc, seg - pos)
            if draw:
                a, b = pos / max(seg, 1e-9), (pos + step) / max(seg, 1e-9)
                dr.line([(x0 + a * (x1 - x0), y0 + a * (y1 - y0)), (x0 + b * (x1 - x0), y0 + b * (y1 - y0))], fill=col, width=w)
            pos += step
            acc += step
            if acc >= (on if draw else off) - 1e-9:
                acc, draw = 0.0, not draw


class Panel:
    def __init__(self, dr, box, title, lo, hi):
        self.dr, (self.x0, self.y0, self.x1, self.y1), self.lo, self.hi = dr, box, lo, hi
        self.title = title

    def X(self, t):
        return self.x0 + (t - T0) / (T1 - T0) * (self.x1 - self.x0)

    def Y(self, v):
        return self.y1 - (v - self.lo) / (self.hi - self.lo) * (self.y1 - self.y0)

    def frame(self, shade, vlines):
        dr = self.dr
        for (a, b), col in shade:
            dr.rectangle([self.X(a), self.y0, self.X(b), self.y1], fill=col)
        for v in ticks(self.lo, self.hi):
            dr.line([(self.x0, self.Y(v)), (self.x1, self.Y(v))], fill=GRID, width=1)
            dr.text((self.x0 - 5 * sc, self.Y(v)), f'{v:g}', fill=MUTED, font=F_K, anchor='rm')
        for v in ticks(T0, T1, 8):
            dr.text((self.X(v), self.y1 + 3 * sc), f'{v:g}', fill=MUTED, font=F_K, anchor='ma')
        if self.lo < 0 < self.hi:
            dr.line([(self.x0, self.Y(0)), (self.x1, self.Y(0))], fill=(200, 200, 200), width=1)
        for t, col, style in vlines:
            pts = [(self.X(t), self.y0), (self.X(t), self.y1)]
            (dashed(self.dr, pts, col, int(1.3 * sc), 6, 5) if style == 'dash' else dr.line(pts, fill=col, width=int(1.3 * sc)))
        dr.line([(self.x0, self.y0), (self.x0, self.y1), (self.x1, self.y1)], fill=(150, 150, 150), width=1)
        dr.text((self.x0, self.y0 - 5 * sc), self.title, fill=INK, font=F_T, anchor='ls')

    def clip(self, t, v):
        k = (t >= T0 - 1e-9) & (t <= T1 + 1e-9) & np.isfinite(v)
        return [(self.X(a), self.Y(min(max(b, self.lo), self.hi))) for a, b in zip(t[k], v[k])]

    def band(self, t, lo, hi):
        k = (t >= T0) & (t <= T1) & np.isfinite(lo) & np.isfinite(hi)
        poly = [(self.X(a), self.Y(min(max(b, self.lo), self.hi))) for a, b in zip(t[k], hi[k])]
        poly += [(self.X(a), self.Y(min(max(b, self.lo), self.hi))) for a, b in zip(t[k][::-1], lo[k][::-1])]
        if len(poly) > 2:
            self.dr.polygon(poly, fill=BAND)

    def line(self, t, v, col, w=1.7, dash=False):
        pts = self.clip(np.asarray(t, float), np.asarray(v, float))
        if len(pts) > 1:
            (dashed(self.dr, pts, col, max(1, int(w * sc))) if dash else self.dr.line(pts, fill=col, width=max(1, int(w * sc)), joint='curve'))

    def steps(self, t, v, col, w=1.3):
        t, v = np.asarray(t, float), np.asarray(v, float)
        tt = np.repeat(t, 2)[1:]
        vv = np.repeat(v, 2)[:-1]
        self.line(np.append(tt, t[-1] + 0.02), np.append(vv, v[-1]), col, w, dash=True)

    def dots(self, t, v, col, r=2.6, hollow=False):
        for x, y in self.clip(np.asarray(t, float), np.asarray(v, float)):
            rr = r * sc
            self.dr.ellipse([x - rr, y - rr, x + rr, y + rr], fill=None if hollow else col, outline=col, width=max(1, int(sc)))


def rng(*arrs, pad=0.08, lo=None, hi=None):
    v = np.concatenate([np.asarray(a, float)[np.isfinite(np.asarray(a, float))] for a in arrs if len(a)])
    a, b = float(v.min()), float(v.max())
    p = pad * max(b - a, 1e-3)
    return (a - p if lo is None else min(lo, a - p)), (b + p if hi is None else max(hi, b + p))


def ens_band(ens, grid, fn):
    vals = np.array([fn(o, grid) for o in ens])
    with np.errstate(all='ignore'):
        return np.nanpercentile(vals, 5, axis=0), np.nanpercentile(vals, 95, axis=0)


def swings(o):
    t = np.asarray(o['tick']['t']) + 0.02
    out = []
    for key, col in (('load_l', SWING_L), ('load_r', SWING_R)):
        air = np.asarray(o['tick'][key]) < 0.02
        i = 0
        while i < len(air):
            if air[i]:
                j = i
                while j + 1 < len(air) and air[j + 1]:
                    j += 1
                out.append(((t[i] - 0.02, t[j]), col, key))
                i = j + 1
            else:
                i += 1
    return [s for s in out if s[0][0] < T1]


def main():
    res, runs, S = A.compute()
    ens, mA = S['ensemble'], S['matched'][runs[0]['name']]
    g = np.round(np.arange(0, T1 + 1e-9, 0.005), 4)
    on = {k: res['signals'][k]['onset_s'] for k in ('gyro_z', 'gyro_y', 'pitch', 'cmd_R_knee', 'cmd_L_hip_roll')}
    stops = [(r['meta']['fault_t'], r['meta']['fault_imu_t'], r['meta']['fault_imu_pitch_deg'], r['meta']['fault_imu_roll_deg']) for r in runs]
    vlines = [(on['gyro_z'], INK, 'solid'), (on['gyro_y'], INK, 'dash'), (stops[0][0], CA, 'dash'), (stops[1][0], CB, 'dash')]
    sw = swings(mA)
    shade = [(s[0], s[1]) for s in sw]

    H = int(1490 * sc)
    im = Image.new('RGB', (W, H), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    ml, mr = 62 * sc, 18 * sc
    cols = lambda c0, span: (ml + c0 / 12 * (W - ml - mr) + (0 if c0 == 0 else 34 * sc), ml + (c0 + span) / 12 * (W - ml - mr) - 6 * sc)
    rows_y = [(150, 410), (465, 640), (695, 905), (960, 1170), (1225, 1390)]
    R_ = lambda i: (rows_y[i][0] * sc, rows_y[i][1] * sc)

    # header
    dr.text((ml, 22 * sc), 'Goal V2, 29 Nov floor trials vs 1.806 kg simulator, Pi profile (0 -> 0.025 m/s at 0.010 m/s^2). t = 0 at the first walking tick.',
            fill=INK, font=F_H)
    lg = [(CA, 'robot run A 18:13:41'), (CB, 'robot run B 18:26:07'), (CS, 'sim, matched start (nominal physics, start pitch/roll/joints = run A)'),
          (BAND, 'sim ensemble p05-p95 (96 randomized episodes)')]
    x = ml
    for col, txt in lg:
        dr.rectangle([x, 56 * sc, x + 22 * sc, 66 * sc], fill=col)
        dr.text((x + 28 * sc, 61 * sc), txt, fill=INK, font=F_S, anchor='lm')
        x += (dr.textlength(txt, font=F_S) + 60 * sc)
    dr.text((ml, 82 * sc), 'Joints: dashed = commanded target (stepped at the 50 Hz tick), solid = measured. Robot dots = the actual individual position reads '
            '(each joint ~17 Hz, round-robin). Sim solid = true joint angle.', fill=MUTED, font=F_S)
    x = ml
    for col, txt in ((SWING_L, 'sim (matched): left foot in the air'), (SWING_R, 'sim (matched): right foot in the air')):
        dr.rectangle([x, 101 * sc, x + 22 * sc, 113 * sc], fill=col, outline=(200, 200, 200))
        dr.text((x + 28 * sc, 107 * sc), txt, fill=INK, font=F_S, anchor='lm')
        x += dr.textlength(txt, font=F_S) + 60 * sc
    dr.line([(x, 107 * sc), (x + 22 * sc, 107 * sc)], fill=INK, width=int(1.5 * sc))
    dr.text((x + 28 * sc, 107 * sc), f"first repeatable divergence {on['gyro_z']:.2f} s (yaw rate)", fill=INK, font=F_S, anchor='lm')
    x += dr.textlength(f"first repeatable divergence {on['gyro_z']:.2f} s (yaw rate)", font=F_S) + 60 * sc
    dashed(dr, [(x, 107 * sc), (x + 22 * sc, 107 * sc)], INK, int(1.5 * sc), 5, 4)
    dr.text((x + 28 * sc, 107 * sc), f"pitch rate leaves sim range {on['gyro_y']:.2f} s", fill=INK, font=F_S, anchor='lm')
    x += dr.textlength(f"pitch rate leaves sim range {on['gyro_y']:.2f} s", font=F_S) + 60 * sc
    dashed(dr, [(x, 107 * sc), (x + 22 * sc, 107 * sc)], CA, int(1.5 * sc), 5, 4)
    dashed(dr, [(x + 26 * sc, 107 * sc), (x + 48 * sc, 107 * sc)], CB, int(1.5 * sc), 5, 4)
    dr.text((x + 54 * sc, 107 * sc), 'tilt stops A / B', fill=INK, font=F_S, anchor='lm')

    # ---- attitude
    for ci, key, title, fine_key in ((0, 'pitch', 'torso pitch [deg] (+ nose forward), IMU gravity; tilt stop at 15 deg', 'pitch'),
                                     (6, 'roll', 'torso roll [deg] (+ right side down)', 'roll')):
        x0, x1 = cols(ci, 6)
        y0, y1 = R_(0)
        start = runs[0]['meta'][f'start_{key}_deg']
        lo_b, hi_b = ens_band(ens, g, lambda o, gg: A.sim_at(o, gg, fine_key) - o['fine'][fine_key][0] + start)
        ph = [(r['imu']['t'], r['imu'][key]) for r in runs]
        ms = A.sim_at(mA, g, fine_key)
        lo, hi = rng(ms, *[p[1][(p[0] >= 0)] for p in ph], hi=16 if key == 'pitch' else None)
        if key == 'pitch':
            lo, hi = -1, 17
        else:
            lo, hi = -7.5, 6
        p = Panel(dr, (x0, y0, x1, y1), title + ('' if key == 'roll' else ''), lo, hi)
        p.frame(shade, vlines)
        p.band(g, lo_b, hi_b)
        if key == 'pitch':
            dashed(dr, [(p.x0, p.Y(15)), (p.x1, p.Y(15))], (190, 60, 60), int(1.2 * sc), 4, 4)
            dr.text((p.X(0.02), p.Y(15) - 3 * sc), 'floor tilt limit 15 deg', fill=(190, 60, 60), font=F_K, anchor='lb')
        p.line(g, ms, CS, 2.0)
        for (t, v), col in zip(ph, (CA, CB)):
            p.line(t, v, col, 1.9)
        for (ft, fit, fpch, frl), col in zip(stops, (CA, CB)):
            v = fpch if key == 'pitch' else frl
            dr.line([(p.X(fit) - 6 * sc, p.Y(v) - 6 * sc), (p.X(fit) + 6 * sc, p.Y(v) + 6 * sc)], fill=col, width=int(2 * sc))
            dr.line([(p.X(fit) - 6 * sc, p.Y(v) + 6 * sc), (p.X(fit) + 6 * sc, p.Y(v) - 6 * sc)], fill=col, width=int(2 * sc))
        if key == 'pitch':
            for s in sw:
                dr.text((p.X(0.5 * (s[0][0] + s[0][1])), p.y0 + 4 * sc), 'sim L swing' if s[2] == 'load_l' else 'sim R swing', fill=MUTED, font=F_K, anchor='ma')
            dr.text((p.X(stops[0][1]) - 8 * sc, p.Y(stops[0][2]) + 2 * sc), f"stop A {stops[0][0]:.3f} s\ntilt 15.12, IMU age {runs[0]['meta']['fault_imu_age_ms']} ms",
                    fill=CA, font=F_K, anchor='ra')
            dr.text((p.X(stops[1][1]) + 8 * sc, p.Y(stops[1][2]) + 18 * sc), f"stop B {stops[1][0]:.3f} s\ntilt 15.14, IMU age {runs[1]['meta']['fault_imu_age_ms']} ms",
                    fill=CB, font=F_K, anchor='la')
            dr.text((p.X(on['gyro_z']) + 4 * sc, p.Y(13.5)), f"{on['gyro_z']:.2f} s: robot yaw rate\n3-5x the sim; commands\nstill match, joints track",
                    fill=INK, font=F_K, anchor='la')
            dr.text((p.X(on['gyro_y']) + 4 * sc, p.Y(3.0)), f"{on['gyro_y']:.2f} s: sim arrests the pitch\nas its left foot takes the\nweight; the robot does not",
                    fill=INK, font=F_K, anchor='la')

    # ---- gyro
    for ci, comp, title in ((0, 0, 'roll rate gyro x [rad/s]'), (4, 1, 'pitch rate gyro y [rad/s] (+ nose down)'), (8, 2, 'yaw rate gyro z [rad/s] (+ CCW from above)')):
        x0, x1 = cols(ci, 4)
        y0, y1 = R_(1)
        lo_b, hi_b = ens_band(ens, g, lambda o, gg: A.sim_at(o, gg, 'gyro', comp))
        ms = A.sim_at(mA, g, 'gyro', comp)
        p = Panel(dr, (x0, y0, x1, y1), title, -2.5, 2.5)
        p.frame(shade, vlines)
        p.band(g, lo_b, hi_b)
        p.line(g, ms, CS, 1.8)
        for r, col in zip(runs, (CA, CB)):
            p.line(r['imu']['t'], r['imu']['gyro'][:, comp], col, 1.7)

    # ---- joints
    tg = np.round(np.arange(0, T1 + 1e-9, 0.02), 3)
    for j in range(8):
        x0, x1 = cols(3 * (j % 4), 3)
        y0, y1 = R_(2 + j // 4)
        lo_b, hi_b = ens_band(ens, tg, lambda o, gg: A.sim_cmd_at(o, gg, j))
        mc = A.sim_cmd_at(mA, tg, j)
        mq = A.sim_at(mA, g, 'q', j)
        allv = [mc, mq] + [r['ticks']['q_cmd'][:, j] for r in runs] + [r['reads'][P.JOINTS[j]][:, 1] for r in runs]
        lo, hi = rng(*allv, pad=0.12)
        p = Panel(dr, (x0, y0, x1, y1), f'{P.JOINTS[j]} [deg]', lo, hi)
        p.frame(shade, vlines)
        p.band(tg, lo_b, hi_b)
        p.steps(tg, mc, CS, 1.4)
        p.line(g, mq, CS, 1.6)
        for r, col in zip(runs, (CA, CB)):
            p.steps(r['ticks']['t'], r['ticks']['q_cmd'][:, j], col, 1.4)
            rd = r['reads'][P.JOINTS[j]]
            k = rd[:, 0] >= -0.07
            p.line(rd[k, 0], rd[k, 1], col, 1.4)
            p.dots(rd[k, 0], rd[k, 1], col, 2.4)

    # ---- freshness and voltage
    x0, x1 = cols(0, 6)
    y0, y1 = R_(4)
    p = Panel(dr, (x0, y0, x1, y1), 'IMU age at each policy tick [ms] (stale limit 50 ms) and newest joint feedback age (max of 8 joints, thin)', 0, 65)
    p.frame(shade, vlines)
    dashed(dr, [(p.x0, p.Y(50)), (p.x1, p.Y(50))], (190, 60, 60), int(1.2 * sc), 4, 4)
    for r, col in zip(runs, (CA, CB)):
        T = r['ticks']
        p.line(T['t'], T['imu_age_ms'], col, 1.8)
        p.dots(T['t'], T['imu_age_ms'], col, 2.2)
        p.line(T['t'], 1000 * (T['cmd_stamp'][:, None] - T['meas_t']).max(1), col, 0.9)
        nok = [b for b in r['meta']['imu_non_ok'] if 0 <= b[0] <= T1]
        for b in nok:
            dr.text((p.X(b[0]), p.Y(40)), f'IMU {b[1]} (held)', fill=col, font=F_K, anchor='ma')
    x0, x1 = cols(6, 6)
    p = Panel(dr, (x0, y0, x1, y1), 'servo input voltage [V]: status reads (1 servo per 0.2 s); open = pre-walk precheck range', 11.2, 11.7)
    p.frame(shade, vlines)
    for r, col, dx, dy in zip(runs, (CA, CB), (0, 0.008), (-7, 7)):
        d = json.loads((P.ROOT / P.RUNS[r['name']] / 'timeline.csv').with_name('policy_log.json').read_text())
        pre = [v[1] for v in d['precheck']['temps_vin'].values()]
        p.dots([0.005 + dx] * len(pre), pre, col, 2.4, hollow=True)
        rows = list(csv.reader(open(P.ROOT / P.RUNS[r['name']] / 'timeline.csv')))
        last = {}
        for row in rows[1:]:
            if row[1] == 'cached_servo_V':
                t, jn, v = float(row[0]), row[2], float(row[3])
                if t > 0 and last.get(jn) != v:
                    p.dots([t], [v], col, 3.4)
                    dr.text((p.X(t) + (6 if t < 0.55 else -8) * sc, p.Y(v) + dy * sc), f"{'A' if col == CA else 'B'}: {jn} {v:.2f} V at {t:.2f} s", fill=col, font=F_K, anchor='lm' if t < 0.55 else 'rm')
                last[jn] = v
    foot = ['Sim: V06-B3-A training environment chain with the Goal V2 policy driven on the inner env; v7_shell mass 1.806 kg; robot start (servos hold home 1.0 s, gait phase 0).',
            "Matched start: nominal physics, floor tilted 1.40 deg so the simulated IMU starts at the robot's 1.84 / -0.49 deg; joints placed at the measured start angles before the settle.",
            'Robot IMU = every accepted 100 Hz BNO055 sample, rotated to the robot frame with a rotation fitted to the logged robot-frame gravity (<= 0.6 deg). Divergence = both runs outside the sim p05-p95 band, same side, >= 40 ms.']
    for i, ln in enumerate(foot):
        dr.text((ml, H - (62 - 18 * i) * sc), ln, fill=MUTED, font=F_K)
    out = HERE / 'results' / 'floor_1129_sync.png'
    im.save(out)
    # aligned CSV per run (ticks) + reads
    for r in runs:
        tag = r['name'].split()[1]
        T = r['ticks']
        with open(HERE / 'results' / f'aligned_ticks_run{tag}.csv', 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['t_s', 'imu_t_s', 'imu_age_ms', 'pitch_deg', 'roll_deg', 'gyro_x', 'gyro_y', 'gyro_z', 'cmd_mps', 'phase']
                       + [f'cmd_{n}' for n in P.JOINTS] + [f'sim_matched_cmd_{n}' for n in P.JOINTS])
            for k in range(len(T['t'])):
                sm = [float(A.sim_cmd_at(S['matched'][r['name']], np.array([T['t'][k]]), j)[0]) for j in range(8)]
                w.writerow([f"{T['t'][k]:.4f}", f"{T['imu_t'][k]:.4f}", f"{T['imu_age_ms'][k]:.1f}", f"{T['pitch'][k]:.3f}", f"{T['roll'][k]:.3f}"]
                           + [f'{x:.4f}' for x in T['gyro'][k]] + [f"{T['cmd_mps'][k]:.4f}", f"{T['phase'][k]:.3f}"]
                           + [f'{x:.2f}' for x in T['q_cmd'][k]] + [f'{x:.2f}' for x in sm])
        with open(HERE / 'results' / f'aligned_reads_run{tag}.csv', 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['joint', 't_read_s', 'measured_deg', 'last_cmd_deg', 'sim_matched_true_deg_at_t', 'sim_matched_last_cmd_deg'])
            for j, n in enumerate(P.JOINTS):
                for t, q in r['reads'][n]:
                    w.writerow([n, f'{t:.4f}', f'{q:.2f}', f"{float(A.phys_cmd_at(T, np.array([t]), j)[0]):.2f}",
                                f"{float(A.sim_at(S['matched'][r['name']], np.array([t]), 'q', j)[0]):.2f}",
                                f"{float(A.sim_cmd_at(S['matched'][r['name']], np.array([t]), j)[0]):.2f}"])
    summ = {'onsets_s': {k: v['onset_s'] for k, v in res['signals'].items()}, 'sides': {k: v['side'] for k, v in res['signals'].items()},
            'track_first_outside_per_run': {k: v['per_run_first'] for k, v in res['signals'].items() if 'per_run_first' in v},
            'meta': res['meta'], 'matched': res['matched_info'], 'ensemble': res['ensemble_info'], 'sim_swings_matched': [(s[0], s[2]) for s in sw]}
    (HERE / 'results' / 'summary.json').write_text(json.dumps(summ, indent=1, default=float) + '\n')
    print(out)


if __name__ == '__main__':
    main()
