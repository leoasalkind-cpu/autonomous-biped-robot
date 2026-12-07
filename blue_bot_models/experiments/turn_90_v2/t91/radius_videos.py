"""20 cm vs 30 cm videos (SIMULATION ONLY): R30 (orange, reference) vs R20 (blue), same c91_0k weights, same braking / wait / multi-step
correction, one synchronized clock.
Cases: helped_90 (grip_high 700003806, turn_right(90); the corr_probe case, T91_DEV offset 800 already booked) and the representative
fresh case picked by the frozen rule in results/radius_probe/comparison_rule.json.
Per case (results/radius_probe/videos/<case>/): <case>_motion.mp4 (front + side views, equal-scale top-down map with BOTH requested
circles, raw and gait-cycle-smoothed torso paths, feet, marks B braking / D final touchdown / T trigger / H HOLD_HOME; heading true vs
Pi estimate; deviation of the smoothed path from each run's own circle; foot contact lanes; event lane with every pivot P<n>),
<case>_joints.mp4 (all eight joints, target dashed vs measured solid), <case>_{R30,R20}_trace.csv, case.json.
Full speed, then QUARTER SPEED from 1 s before to 1.5 s after the first clear divergence between the radii (true heading > 2 deg apart
or smoothed torso > 20 mm apart).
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
import radius_probe as RP  # noqa: E402
import postmortem_video as V  # noqa: E402

W, H, FPS = V.W, V.H, V.FPS
BG, PANEL, INK, INK2 = V.BG, V.PANEL, V.INK, V.INK2
f, Plot, dashed = V.f, V.Plot, V.dashed
ROLES = ('R30', 'R20')
COL = {'R30': (232, 104, 30), 'R20': (37, 110, 214)}
LAB = {'R30': '30 cm (reference)', 'R20': '20 cm (same weights)'}
EVC = {'brake': (120, 70, 220), 'touchdown': (0, 150, 150), 'hold': (60, 60, 60), 'stop': (220, 50, 50), 'trigger': (210, 0, 160), 'diverge': (200, 0, 0)}
LET = {'brake': 'B', 'touchdown': 'D', 'trigger': 'T', 'hold': 'H'}


def trace(ver, cell, seed, A):
    o, row, rows, plant, m, info = RP.run(ver, cell, seed, A, keep=True)
    base = rows[0]['t'] - 0.02 - m['t_cmd']
    m['pivots'] = [(base + t, n) for t, s, n in info.get('sub_log', []) if s == 'pivot']
    m['sub_log'] = [(base + t, s, n) for t, s, n in info.get('sub_log', [])]
    m['t_arc_settled'] = o.get('t_arc_settled')
    S = V.series(row, rows, m, abs(A), ver)
    k = RP.SMOOTH
    P = S['P']
    S['Ps'] = np.array([P[max(0, i - k // 2):i + k // 2 + 1].mean(0) for i in range(len(P))])
    R = RP.VERS[ver][0]
    sg = m['sign']
    c = np.array([0.0, sg * R])
    S['dev'] = 1000 * (np.linalg.norm(S['Ps'] - c, axis=1) - R)
    S['dev'][:m['i0']] = np.nan
    S['R'], S['o'] = R, o
    return S, plant


def marks_of(S):
    m = S['m']
    return [(m['t_brake'], 'brake'), (m['t_touchdown'], 'touchdown'), (m['t_trigger'], 'trigger'), (m['t_hold'], 'hold'), (m['t_stop'], 'stop')]


def first_divergence(SS):
    a, b = SS
    t = a['t']
    for i in range(a['m']['i0'], min(len(a['t']), len(b['t']))):
        if abs(a['h'][i] - b['h'][i]) > 2.0 or 1000 * np.linalg.norm(a['Ps'][i] - b['Ps'][i]) > 20.0:
            return float(t[i]), ('heading' if abs(a['h'][i] - b['h'][i]) > 2.0 else 'position'), float(a['h'][i] - b['h'][i]), float(1000 * np.linalg.norm(a['Ps'][i] - b['Ps'][i]))
    return None, None, None, None


def phase_at(S, t):
    m = S['m']
    if t < 0:
        return 'hold_home (before command)'
    if m['t_brake'] is None or t < m['t_brake']:
        return 'walking arc'
    if m['t_arc_settled'] is None or t < m['t_arc_settled']:
        return 'stopping'
    if m['t_trigger'] is None or t < m['t_trigger']:
        return 'wait' if (m['t_hold'] is None or t < m['t_hold']) else 'hold_home'
    cur = 'pivot'
    for ts, s, n in m['sub_log']:
        if ts <= t:
            cur = f'correction {s} {n}' if n is not None else 'hold_home'
    return cur


def write_csv(path, S, A, t_div):
    V.write_csv(path, S, A)
    m = S['m']
    with open(path) as fh:
        R = list(csv.reader(fh))
    ev = {}
    tr = lambda t: int(np.argmin(np.abs(S['t'] - t)))
    for k, lab in (('t_brake', 'braking start'), ('t_touchdown', 'final touchdown'), ('t_trigger', 'correction trigger'), ('t_hold', 'HOLD_HOME')):
        if m.get(k) is not None:
            ev.setdefault(tr(m[k]), []).append(lab)
    for t, n in m['pivots']:
        ev.setdefault(tr(t), []).append(f'physical pivot {n} start')
    if t_div is not None:
        ev.setdefault(tr(t_div), []).append('first clear divergence between 20 and 30 cm')
    R[0] += ['sim_torso_smoothed_x_mm_start_frame', 'sim_torso_smoothed_y_mm_start_frame', f"sim_dev_from_own_{int(S['R'] * 100)}cm_circle_mm", 'pi_phase', 'event_radius_probe']
    for i in range(1, len(R)):
        j = i - 1
        R[i] += [f"{1000 * S['Ps'][j][0]:.2f}", f"{1000 * S['Ps'][j][1]:.2f}", '' if not np.isfinite(S['dev'][j]) else f"{S['dev'][j]:.2f}",
                 phase_at(S, S['t'][j]), '; '.join(ev.get(j, []))]
    with open(path, 'w', newline='') as fh:
        csv.writer(fh).writerows(R)


def event_lane(d, p, SS):
    for j, S in enumerate(SS):
        y = p.px[1] + 2 + 14 * j
        c = COL[S['role']]
        for tt, k in marks_of(S):
            if k in LET and tt is not None and p.t0 <= tt <= p.t1:
                d.text((p.X(tt) - 3, y - 1), LET[k], fill=EVC[k], font=f(11, True))
        for t, n in S['m']['pivots']:
            if p.t0 <= t <= p.t1:
                x = p.X(t)
                d.rectangle([x - 1, y, x + 1, y + 10], fill=c)
                d.text((x + 3, y - 1), f'P{n}', fill=c, font=f(10, True))


def bg_motion(SS, A, t0, t1, box_x, t_div):
    from PIL import Image, ImageDraw
    img = Image.new('RGB', (W - box_x, H - 60), BG)
    d = ImageDraw.Draw(img)
    w = W - box_x
    hp = Plot((0, 0, w, 290), t0, t1, -5, A + 10, 'HEADING toward the target (deg): true solid, Pi estimate dotted; +-3 deg band')
    dvals = np.concatenate([S['dev'][(S['t'] >= t0) & (S['t'] <= t1)] for S in SS])
    dvals = dvals[np.isfinite(dvals)]
    lo = min(-30.0, float(dvals.min()) - 5) if len(dvals) else -100
    hi = max(30.0, float(dvals.max()) + 5) if len(dvals) else 100
    dp = Plot((0, 294, w, 560), t0, t1, lo, hi, 'SMOOTHED TORSO distance from ITS OWN requested circle (mm; negative = inside the arc); +-20 mm divergence band')
    for p in (hp, dp):
        p.axes(d)
    for v in (A - 3, A, A + 3):
        hp.hline(d, v, (150, 150, 150) if v == A else (200, 200, 200))
    for v in (-20, 0, 20):
        dp.hline(d, v, (150, 150, 150) if v == 0 else (220, 150, 150))
    for S in SS:
        c = COL[S['role']]
        hp.series(d, S['t'], S['h'], c, 2)
        hp.series(d, S['t'], S['hs'], c, 1, dash=True)
        dp.series(d, S['t'], S['dev'], c, 2)
    for S in SS:
        for tt, k in marks_of(S):
            for p in (hp, dp):
                p.vline(d, tt, EVC[k], 1)
    for p in (hp, dp):
        p.vline(d, t_div, EVC['diverge'], 3)
    lane_y = 570
    for j, S in enumerate(SS):
        for k in (0, 1):
            y = lane_y + (j * 2 + k) * 18
            d.text((2, y), f"{S['role']} f{k}", fill=COL[S['role']], font=f(10, True))
            on = None
            for i, (tt, l) in enumerate(zip(S['t'], S['ld'][:, k])):
                if l and on is None:
                    on = tt
                if (not l or i == len(S['t']) - 1) and on is not None:
                    a, b = max(on, t0), min(tt, t1)
                    if b > a:
                        d.rectangle([dp.X(a), y + 2, dp.X(b), y + 13], fill=COL[S['role']])
                    on = None
    ev = Plot((0, lane_y + 80, w, lane_y + 116), t0, t1, 0, 1, '')
    d.rectangle(ev.box, fill=PANEL)
    event_lane(d, ev, SS)
    d.text((4, lane_y + 150), 'contact lanes: bar = foot loaded (bar start = touchdown).  Events: B braking, D final touchdown, T correction trigger, P<n> physical pivot, '
           'H HOLD_HOME.', fill=INK2, font=f(11))
    d.text((4, lane_y + 166), 'Lines: braking purple, final touchdown teal, trigger magenta, HOLD_HOME grey, stop red; thick red = first clear divergence between radii.',
           fill=INK2, font=f(11))
    return img, (hp, dp, ev)


def bg_joints(SS, t0, t1, A, t_div):
    from PIL import Image, ImageDraw
    img = Image.new('RGB', (W, H - 60), BG)
    d = ImageDraw.Draw(img)
    plots = {}
    cw, ch = (W - 12) // 2, (H - 60 - 150) // 4
    for k in range(8):
        col, rr = (0 if k < 4 else 1), k % 4
        vals = np.concatenate([np.concatenate([S['tgt'][:, k], S['act'][:, k]])[np.r_[S['t'], S['t']] >= t0 - 0.2] for S in SS])
        lo, hi = float(np.nanmin(vals)) - 1.0, float(np.nanmax(vals)) + 1.0
        box = (4 + col * (cw + 4), rr * ch, 4 + col * (cw + 4) + cw, rr * ch + ch - 4)
        p = Plot(box, t0, t1, lo, hi, f"{'LEFT' if k < 4 else 'RIGHT'} leg (physical) - {V.JL[rr]} (deg): target sent to servo dashed, measured solid")
        p.axes(d)
        for S in SS:
            p.series(d, S['t'], S['tgt'][:, k], COL[S['role']], 1, dash=True)
            p.series(d, S['t'], S['act'][:, k], COL[S['role']], 2)
            for tt, kk in marks_of(S):
                p.vline(d, tt, EVC[kk], 1)
        p.vline(d, t_div, EVC['diverge'], 2)
        plots[k] = p
    hp = Plot((4, 4 * ch, W - 4, H - 64), t0, t1, -5, A + 10, 'heading (deg toward target): true solid, Pi estimate dotted; event lanes B / D / T / P<n> / H; thick red = first clear divergence')
    hp.axes(d)
    for S in SS:
        hp.series(d, S['t'], S['h'], COL[S['role']], 2)
        hp.series(d, S['t'], S['hs'], COL[S['role']], 1, dash=True)
    hp.vline(d, t_div, EVC['diverge'], 3)
    event_lane(d, Plot((4, 4 * ch + 14, W - 4, 4 * ch + 50), t0, t1, 0, 1, ''), SS)
    plots['h'] = hp
    return img, plots


def render_case(case, out):
    import mujoco
    from PIL import Image, ImageDraw
    out.mkdir(parents=True, exist_ok=True)
    A = abs(case['angle_deg'])
    SS, plants = [], {}
    for role in ROLES:
        S, plant = trace(role, case['cell'], case['seed'], case['angle_deg'])
        SS.append(S)
        plants[role] = plant
    t_div, why, dh, dxy = first_divergence(SS)
    for S in SS:
        write_csv(out / f"{out.name}_{S['role']}_trace.csv", S, A, t_div)
    ends = [S['m']['t_hold_end'] or S['m']['t_stop'] or S['t'][-1] for S in SS]
    t0, t1 = -0.5, min(max(ends) + 0.5, max(S['t'][-1] for S in SS))
    tw = t_div if t_div is not None else 1.0
    qa, qb = max(t0, tw - 1.0), min(t1, tw + 1.5)
    segs = [('real time (1x)', t0, t1, 1), (f'QUARTER SPEED (1/4x) around the first clear divergence (t = {tw:.2f} s, {why})', qa, qb, 4)]
    rens, dds, cams = {}, {}, {}
    for role, plant in plants.items():
        mm = plant.env.model
        mm.vis.global_.offwidth, mm.vis.global_.offheight = max(mm.vis.global_.offwidth, 480), max(mm.vis.global_.offheight, 300)
        rens[role] = mujoco.Renderer(mm, 300, 480)
        dds[role] = mujoco.MjData(mm)
    yaw0 = SS[0]['rows'][SS[0]['m']['i0'] - 1]['yaw_true']
    for name, az in (('FRONT', 180.0), ('SIDE', -90.0)):
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.azimuth, cam.elevation, cam.distance = math.degrees(yaw0) + az, -10.0, 1.1
        cams[name] = cam
    sg = SS[0]['m']['sign']
    circles = {S['role']: [(S['R'] * math.sin(a), sg * S['R'] * (1 - math.cos(a))) for a in np.linspace(0, math.pi / 2, 80)] for S in SS}
    hdr = (f"CASE {out.name}: {case['cell']}, seed {case['seed']}, turn_{'left' if case['angle_deg'] > 0 else 'right'}({A:.0f})  |  "
           + '   '.join(f"{S['role']}: {S['row']['outcome'].upper()}" + (f" {S['o']['final_true_err_deg']:+.1f} deg" if S['o'].get('final_true_err_deg') is not None else '')
                        for S in SS) + f"  |  first divergence t = {tw:.2f} s")
    for kind in ('motion', 'joints'):
        fr_dir = out / f'frames_{kind}'
        fr_dir.mkdir(exist_ok=True)
        n = 0
        for label, a, b, slow in segs:
            bg, plots = bg_motion(SS, A, a, b, 980, t_div) if kind == 'motion' else bg_joints(SS, a, b, A, t_div)
            nf = int(round((b - a) * FPS * slow))
            for fi in range(nf):
                tt = a + fi / (FPS * slow)
                img = Image.new('RGB', (W, H), BG)
                d = ImageDraw.Draw(img)
                d.rectangle([0, 0, W, 58], fill=(25, 25, 25))
                d.text((10, 6), hdr, fill=(255, 255, 255), font=f(16, True))
                d.text((10, 32), f"t = {tt:+6.2f} s from the turn command   {label}   orange = 30 cm, blue = 20 cm (same weights)   [simulation]",
                       fill=(255, 120, 120) if slow > 1 else (220, 220, 220), font=f(14, slow > 1))
                if kind == 'motion':
                    for j, S in enumerate(SS):
                        i = min(int(np.searchsorted(S['t'], tt)), len(S['t']) - 1)
                        dd, ren = dds[S['role']], rens[S['role']]
                        dd.qpos[:] = S['qpos'][i]
                        mujoco.mj_kinematics(plants[S['role']].env.model, dd)
                        for k, (name, cam) in enumerate(cams.items()):
                            cam.lookat[:] = [dd.qpos[0], dd.qpos[1], 0.15]
                            ren.update_scene(dd, cam)
                            x, y = j * 488, 60 + k * 302
                            img.paste(Image.fromarray(ren.render()), (x, y))
                            d.rectangle([x, y, x + 480, y + 22], fill=COL[S['role']])
                            d.text((x + 5, y + 3), f"{LAB[S['role']]} - {name} - {phase_at(S, tt)}", fill=(255, 255, 255), font=f(12, True))
                    box = (0, 666, 975, H - 4)
                    d.rectangle(box, fill=PANEL)
                    allp = np.concatenate([S['P'][S['m']['i0']:] for S in SS] + [S['feet'][S['m']['i0']:].reshape(-1, 2) for S in SS] + [np.array(c) for c in circles.values()])
                    lo, hi = allp.min(0) - 0.03, allp.max(0) + 0.03
                    sc = min((box[2] - box[0] - 20) / (hi[0] - lo[0]), (box[3] - box[1] - 40) / (hi[1] - lo[1]))
                    XY = lambda p: (box[0] + 10 + (p[0] - lo[0]) * sc, box[3] - 10 - (p[1] - lo[1]) * sc)
                    d.text((box[0] + 6, box[1] + 3), 'TOP-DOWN, EQUAL SCALE (start frame): requested circles dashed; torso raw (thin) and gait-smoothed (thick); feet (filled = loaded)',
                           fill=INK, font=f(12, True))
                    d.text((box[0] + 6, box[1] + 19), 'marks on the smoothed path: B braking, D final touchdown, T trigger, H HOLD_HOME;  grid 100 mm', fill=INK2, font=f(11))
                    for g in np.arange(-1.0, 1.01, 0.1):
                        if lo[0] <= g <= hi[0]:
                            d.line([XY((g, lo[1])), XY((g, hi[1]))], fill=(240, 240, 240))
                        if lo[1] <= g <= hi[1]:
                            d.line([XY((lo[0], g)), XY((hi[0], g))], fill=(240, 240, 240))
                    for S in SS:
                        dashed(d, [XY(p) for p in circles[S['role']]], COL[S['role']], 2)
                    for S in SS:
                        i = min(int(np.searchsorted(S['t'], tt)), len(S['t']) - 1)
                        i0 = S['m']['i0']
                        raw = [XY(p) for p in S['P'][i0:i + 1]]
                        sm = [XY(p) for p in S['Ps'][i0:i + 1]]
                        light = tuple(min(255, x + 110) for x in COL[S['role']])
                        if len(raw) > 1:
                            d.line(raw, fill=light, width=1)
                            d.line(sm, fill=COL[S['role']], width=3)
                        for tm, k in marks_of(S):
                            if k in LET and tm is not None and tm <= tt:
                                ii = int(np.argmin(np.abs(S['t'] - tm)))
                                x, y = XY(S['Ps'][ii])
                                d.ellipse([x - 4, y - 4, x + 4, y + 4], fill=EVC[k])
                                d.text((x + 5, y - 7), LET[k], fill=EVC[k], font=f(11, True))
                        for k in (0, 1):
                            x, y = XY(S['feet'][i][k])
                            d.ellipse([x - 4, y - 4, x + 4, y + 4], fill=COL[S['role']] if S['ld'][i, k] else PANEL, outline=COL[S['role']])
                        hf = math.radians(S['m']['sign'] * S['h'][i]) if np.isfinite(S['h'][i]) else 0.0
                        d.line([XY(S['P'][i]), XY(S['P'][i] + 0.05 * np.array([math.cos(hf), math.sin(hf)]))], fill=COL[S['role']], width=3)
                    img.paste(bg, (980, 60))
                    for p in plots:
                        x = 980 + p.X(tt)
                        d.line([(x, 60 + p.px[1]), (x, 60 + p.px[3])], fill=INK, width=1)
                    x = 980 + plots[1].X(tt)
                    d.line([(x, 60 + 570), (x, 60 + 645)], fill=INK, width=1)
                    for j, S in enumerate(SS):
                        i = min(int(np.searchsorted(S['t'], tt)), len(S['t']) - 1)
                        dv = S['dev'][i]
                        d.text((980 + plots[1].px[0] + 6, 60 + plots[1].px[1] + 2 + 14 * j),
                               f"{S['role']}: {'' if not np.isfinite(dv) else f'{dv:+6.1f} mm from its circle'}   heading true {S['h'][i]:5.1f}  est {S['hs'][i]:5.1f} deg",
                               fill=COL[S['role']], font=f(11, True))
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
                                d.ellipse([x - r, 60 + p.Y(arr[i, k]) - r, x + r, 60 + p.Y(arr[i, k]) + r], fill=COL[S['role']])
                            txt.append(f"{S['role']} err {S['tgt'][i, k] - S['act'][i, k]:+5.1f}")
                        d.text((p.box[2] - 220, 60 + p.box[1] + 2), '   '.join(txt), fill=INK2, font=f(11))
                if abs(tt - tw) < (0.25 if slow == 1 else 0.1):
                    d.rectangle([0, 58, W - 1, H - 1], outline=EVC['diverge'], width=5)
                img.save(fr_dir / f'{n:05d}.jpg', quality=86)
                n += 1
        mp4 = out / f'{out.name}_{kind}.mp4'
        r = subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(FPS), '-i', str(fr_dir / '%05d.jpg'), '-c:v', 'libx264',
                            '-pix_fmt', 'yuv420p', '-crf', '22', str(mp4)], capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(r.stderr)
        shutil.rmtree(fr_dir)
    summ = {S['role']: {'outcome': S['row']['outcome'], 'stop_phase': S['o'].get('stop_phase'), 'final_true_err_deg': S['o'].get('final_true_err_deg'),
                        'n_pivots': len(S['m']['pivots']), **{k: S['m'][k] for k in ('t_brake', 't_touchdown', 't_trigger', 't_hold', 't_hold_end', 't_stop')},
                        'path': {k: v for k, v in S['o']['path'].items() if k not in ('path_smoothed_every5_mm', 'dev_every5_mm')}} for S in SS}
    info = {**case, 'first_divergence': {'t_s': t_div, 'by': why, 'heading_diff_deg_R30_minus_R20': dh, 'torso_smoothed_diff_mm': dxy},
            'versions': summ, 'videos': [f'{out.name}_motion.mp4', f'{out.name}_joints.mp4'], 'csv': [f'{out.name}_{r}_trace.csv' for r in ROLES],
            'conventions': V.__doc__.split('Joints by')[1].strip()}
    (out / 'case.json').write_text(json.dumps(info, indent=1, default=float))
    return info


def pick_representative():
    rows = [r for r in json.loads((RP.OUT / 'rows.json').read_text()) if 'error' not in r and r.get('standable')]
    by = {}
    for r in rows:
        if r['version'] in ROLES:
            by.setdefault(RP.key(r), {})[r['version']] = r
    pairs = [(k, d) for k, d in by.items() if len(d) == 2 and all(x['outcome'] != 'stop' and x['path'].get('onset') for x in d.values())]
    feats = np.array([[d['R30']['path']['dev_rms_mm'], d['R20']['path']['dev_rms_mm'], d['R30']['path']['onset']['progress'], d['R20']['path']['onset']['progress']]
                      for _, d in pairs])
    medv = np.median(feats, 0)
    iqr = np.maximum(np.percentile(feats, 75, 0) - np.percentile(feats, 25, 0), 1e-9)
    dist = np.sqrt((((feats - medv) / iqr) ** 2).sum(1))
    i = min(range(len(pairs)), key=lambda j: (round(float(dist[j]), 9), pairs[j][0][1]))
    k, d = pairs[i]
    return {'name': 'representative', 'cell': k[0], 'seed': k[1], 'angle_deg': k[2], 'pool': len(pairs), 'distance_to_median': float(dist[i]),
            'medians': {'R30_rms_mm': medv[0], 'R20_rms_mm': medv[1], 'R30_onset_progress': medv[2], 'R20_onset_progress': medv[3]},
            'this_case': feats[i].tolist(), 'outcomes': {v: d[v]['outcome'] for v in ROLES}}


def main():
    cases = [dict(name='helped_90', cell='grip_high', seed=700003806, angle_deg=-90.0), pick_representative()]
    res = []
    for c in cases:
        info = render_case(c, RP.OUT / 'videos' / c['name'])
        res.append({k: v for k, v in info.items() if k != 'conventions'})
        print('rendered', c['name'], info['first_divergence'], {k: v['outcome'] for k, v in info['versions'].items()}, flush=True)
    (RP.OUT / 'video_cases.json').write_text(json.dumps(res, indent=1, default=float))


if __name__ == '__main__':
    main()
