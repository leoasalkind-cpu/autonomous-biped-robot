"""Lead / odometry probe videos (SIMULATION ONLY): BASE (orange, lead 80 mm, raw odometry) vs the change the frozen rule picked
(results/lead_odo_probe/decision_rule.json "videos"), same c91_0k weights, braking, step in place, correction and limits, one clock.
Cases (picked by the frozen rule from results/lead_odo_probe/rows.json): representative (matched turn closest to the medians) and failure
(BASE succeeded, the change did not; its most common failure category, closest to the category's median failure time).
Per case (results/lead_odo_probe/videos/<case>/): <case>_motion.mp4 (front + side views; equal-scale top-down map with the requested
30 cm circle, raw and gait-cycle-smoothed torso paths, feet, marks O first sustained departure / B braking / D final touchdown /
T trigger / H HOLD_HOME; heading true vs Pi estimate vs commanded; Pi odometry vs distance actually walked; distance from the circle;
foot contact lanes; event lane with every pivot P<n>), <case>_joints.mp4 (all eight joints, target dashed vs measured solid),
<case>_<VER>_trace.csv, case.json.
Full speed, then QUARTER SPEED from 1 s before to 1.5 s after the earlier of the two runs' first sustained departure from the arc.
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
import lead_odo_probe as LP  # noqa: E402
import radius_probe as RP  # noqa: E402
import postmortem_video as V  # noqa: E402

W, H, FPS = V.W, V.H, V.FPS
BG, PANEL, INK, INK2 = V.BG, V.PANEL, V.INK, V.INK2
f, Plot, dashed = V.f, V.Plot, V.dashed
ROLES = ('BASE', 'BOTH')
COL = {'BASE': (232, 104, 30), 'LEAD': (37, 125, 224), 'CAL': (0, 150, 120), 'BOTH': (106, 76, 226)}
LAB = {'BASE': 'BASE lead 80 mm, raw odometry', 'LEAD': 'LEAD lead 30 mm', 'CAL': 'CAL calibrated odometry', 'BOTH': 'BOTH lead 30 mm + calibrated'}
EVC = {'brake': (120, 70, 220), 'touchdown': (0, 150, 150), 'hold': (60, 60, 60), 'stop': (220, 50, 50), 'trigger': (210, 0, 160), 'diverge': (200, 0, 0),
       'depart': (200, 0, 0)}
QLAB, QHDR = 'the first sustained departure', 'first departure'
CNAME = {'BASE': 'orange', 'LEAD': 'blue', 'CAL': 'green', 'BOTH': 'violet'}
LET = {'depart': 'O', 'brake': 'B', 'touchdown': 'D', 'trigger': 'T', 'hold': 'H'}


def trace(ver, cell, seed, A):
    o, row, rows, plant, m, info = LP.run(ver, cell, seed, A, keep=True)
    base = rows[0]['t'] - 0.02 - m['t_cmd']
    m['pivots'] = [(base + t, n) for t, s, n in info.get('sub_log', []) if s == 'pivot']
    m['sub_log'] = [(base + t, s, n) for t, s, n in info.get('sub_log', [])]
    m['t_arc_settled'] = o.get('t_arc_settled')
    S = V.series(row, rows, m, abs(A), ver)
    k = RP.SMOOTH
    P = S['P']
    S['Ps'] = np.array([P[max(0, i - k // 2):i + k // 2 + 1].mean(0) for i in range(len(P))])
    R = LP.R
    sg = m['sign']
    c = np.array([0.0, sg * R])
    S['dev'] = 1000 * (np.linalg.norm(S['Ps'] - c, axis=1) - R)
    S['dev'][:m['i0']] = np.nan
    S['R'], S['o'] = R, o
    i0 = m['i0']
    lead, use_cal = LP.VERS[ver]
    odo = np.array([r['odo'] for r in rows])
    odo[:i0] = 0.0
    a, b = LP.load_cal() if use_cal else (1.0, 0.0)
    s_plan = np.maximum(0.0, a * odo + b) if use_cal else odo
    hp = np.zeros(len(rows))
    hp[1:] = np.minimum(abs(A), np.degrees((s_plan[:-1] + lead) / R))
    ht = np.array([sg * math.degrees(r['h_steer_rel']) if np.isfinite(r['h_steer_rel']) else np.nan for r in rows])
    for j in range(1, len(rows)):
        if rows[j - 1]['sas_mode'] == 'walking' and hp[j] >= abs(A) - 1e-6 and np.isfinite(ht[j]):
            ht[j] += LP.OVER_DEG
    ht[:i0] = np.nan
    S['h_tgt'] = ht
    S['odo_cm'] = 100 * odo
    S['splan_cm'] = 100 * s_plan
    sa = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(S['Ps'][i0 - 1:], axis=0), axis=1))]
    S['sact_cm'] = np.r_[np.zeros(i0 - 1), 100 * sa]
    on = o['path'].get('onset')
    m['t_depart'] = None if on is None else on['t_s']
    return S, plant


def marks_of(S):
    m = S['m']
    return [(m.get('t_depart'), 'depart'), (m['t_brake'], 'brake'), (m['t_touchdown'], 'touchdown'), (m['t_trigger'], 'trigger'), (m['t_hold'], 'hold'),
            (m['t_stop'], 'stop')]


def first_divergence(SS):
    """earlier of the two runs' first sustained departure from the intended arc (> 20 mm for >= 0.5 s)."""
    c = [(S['m']['t_depart'], S['role']) for S in SS if S['m'].get('t_depart') is not None]
    if not c:
        return None, None, None, None
    t, who = min(c)
    return float(t), f'{who} departs from the arc', None, None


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
    if m.get('t_depart') is not None:
        ev.setdefault(tr(m['t_depart']), []).append('first sustained departure from the arc (this run)')
    if t_div is not None:
        ev.setdefault(tr(t_div), []).append('quarter-speed window centre (earlier departure of the two runs)')
    R[0] += ['sim_torso_smoothed_x_mm_start_frame', 'sim_torso_smoothed_y_mm_start_frame', 'sim_dev_from_30cm_circle_mm', 'sim_distance_walked_smoothed_mm',
             'pi_odometry_mm', 'pi_distance_used_by_heading_plan_mm', 'pi_commanded_heading_deg', 'pi_phase', 'event_lead_odo_probe']
    for i in range(1, len(R)):
        j = i - 1
        R[i] += [f"{1000 * S['Ps'][j][0]:.2f}", f"{1000 * S['Ps'][j][1]:.2f}", '' if not np.isfinite(S['dev'][j]) else f"{S['dev'][j]:.2f}",
                 f"{10 * S['sact_cm'][j]:.2f}", f"{10 * S['odo_cm'][j]:.2f}", f"{10 * S['splan_cm'][j]:.2f}",
                 '' if not np.isfinite(S['h_tgt'][j]) else f"{S['h_tgt'][j]:.3f}", phase_at(S, S['t'][j]), '; '.join(ev.get(j, []))]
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
    hp = Plot((0, 0, w, 200), t0, t1, -5, A + 10, 'HEADING (deg): true solid, Pi estimate dotted, COMMANDED (walker target) thin dashed')
    sp = Plot((0, 204, w, 384), t0, t1, 0, 60, 'DISTANCE (cm): actually walked (smoothed path) solid, Pi odometry dotted, used by the plan thin')
    dvals = np.concatenate([S['dev'][(S['t'] >= t0) & (S['t'] <= t1)] for S in SS])
    dvals = dvals[np.isfinite(dvals)]
    lo = min(-30.0, float(dvals.min()) - 5) if len(dvals) else -100
    hi = max(30.0, float(dvals.max()) + 5) if len(dvals) else 100
    dp = Plot((0, 388, w, 560), t0, t1, lo, hi, 'SMOOTHED TORSO distance from the 30 cm circle (mm; negative = inside); +-20 mm departure band')
    for p in (hp, sp, dp):
        p.axes(d)
    for v in (A - 3, A, A + 3):
        hp.hline(d, v, (150, 150, 150) if v == A else (200, 200, 200))
    for v in (-20, 0, 20):
        dp.hline(d, v, (150, 150, 150) if v == 0 else (220, 150, 150))
    for S in SS:
        c = COL[S['role']]
        hp.series(d, S['t'], S['h'], c, 2)
        hp.series(d, S['t'], S['hs'], c, 1, dash=True)
        dashed(d, [(hp.X(a_), hp.Y(b_)) for a_, b_ in zip(S['t'], S['h_tgt']) if t0 <= a_ <= t1 and np.isfinite(b_)], c, 1, on=4)
        sp.series(d, S['t'], S['sact_cm'], c, 2)
        sp.series(d, S['t'], S['odo_cm'], c, 2, dash=True)
        if LP.VERS[S['role']][1]:
            sp.series(d, S['t'], S['splan_cm'], c, 1)
        dp.series(d, S['t'], S['dev'], c, 2)
    sp.hline(d, 100 * LP.R * math.pi / 2, (150, 150, 150), 'arc 47.1 cm')
    for S in SS:
        for tt, k in marks_of(S):
            for p in (hp, sp, dp):
                p.vline(d, tt, EVC[k], 2 if k in ('depart', 'brake') else 1)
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
    d.text((4, lane_y + 150), 'contact lanes: bar = foot loaded (bar start = touchdown).  Events: O first sustained departure from the arc, B braking, D final touchdown,',
           fill=INK2, font=f(11))
    d.text((4, lane_y + 166), 'T correction trigger, P<n> physical pivot, H HOLD_HOME.  Lines: departure red, braking purple (thick); touchdown teal, trigger magenta, HOLD_HOME grey.',
           fill=INK2, font=f(11))
    return img, (hp, sp, dp, ev)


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
        plots[k] = p
    hp = Plot((4, 4 * ch, W - 4, H - 64), t0, t1, -5, A + 10, 'heading (deg toward target): true solid, Pi estimate dotted, commanded thin dashed; events O departure / B braking / D / T / P<n> / H')
    hp.axes(d)
    for S in SS:
        hp.series(d, S['t'], S['h'], COL[S['role']], 2)
        hp.series(d, S['t'], S['hs'], COL[S['role']], 1, dash=True)
        dashed(d, [(hp.X(a_), hp.Y(b_)) for a_, b_ in zip(S['t'], S['h_tgt']) if t0 <= a_ <= t1 and np.isfinite(b_)], COL[S['role']], 1, on=4)
        for tt, kk in marks_of(S):
            hp.vline(d, tt, EVC[kk], 2 if kk in ('depart', 'brake') else 1)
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
    segs = [('real time (1x)', t0, t1, 1), (f'QUARTER SPEED (1/4x) around {QLAB} (t = {tw:.2f} s, {why})', qa, qb, 4)]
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
                        for S in SS) + f"  |  {QHDR} t = {tw:.2f} s")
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
                d.text((10, 32), f"t = {tt:+6.2f} s from the turn command   {label}   {CNAME.get(SS[0]['role'], '')} = {SS[0]['role']}, {CNAME.get(SS[1]['role'], '')} = {SS[1]['role']} (same weights)   [simulation]",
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
                    d.text((box[0] + 6, box[1] + 3), 'TOP-DOWN, EQUAL SCALE (start frame): requested 30 cm circle dashed; torso raw (thin) and gait-smoothed (thick); feet (filled = loaded)',
                           fill=INK, font=f(12, True))
                    d.text((box[0] + 6, box[1] + 19), 'marks on the smoothed path: O departure, B braking, D final touchdown, T trigger, H HOLD_HOME;  grid 100 mm', fill=INK2, font=f(11))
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
                    x = 980 + plots[2].X(tt)
                    d.line([(x, 60 + 570), (x, 60 + 645)], fill=INK, width=1)
                    for j, S in enumerate(SS):
                        i = min(int(np.searchsorted(S['t'], tt)), len(S['t']) - 1)
                        dv = S['dev'][i]
                        d.text((980 + plots[2].px[0] + 6, 60 + plots[2].px[1] + 2 + 14 * j),
                               f"{S['role']}: {'' if not np.isfinite(dv) else f'{dv:+6.1f} mm from the circle'}   heading true {S['h'][i]:5.1f}  cmd {S['h_tgt'][i]:5.1f} deg",
                               fill=COL[S['role']], font=f(11, True))
                        d.text((980 + plots[1].px[0] + 6, 60 + plots[1].px[1] + 2 + 14 * j),
                               f"{S['role']}: walked {S['sact_cm'][i]:5.1f} cm   odometry {S['odo_cm'][i]:5.1f} cm   plan uses {S['splan_cm'][i]:5.1f} cm",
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
    info = {**case, 'first_sustained_departure': {'t_s': t_div, 'by': why, 'per_version': {S['role']: S['m'].get('t_depart') for S in SS}},
            'versions': summ, 'videos': [f'{out.name}_motion.mp4', f'{out.name}_joints.mp4'], 'csv': [f'{out.name}_{r}_trace.csv' for r in ROLES],
            'conventions': V.__doc__.split('Joints by')[1].strip()}
    (out / 'case.json').write_text(json.dumps(info, indent=1, default=float))
    return info


def matched(x):
    rows = [r for r in json.loads((LP.OUT / 'rows.json').read_text()) if 'error' not in r and r.get('standable')]
    by = {}
    for r in rows:
        if r['version'] in ('BASE', x):
            by.setdefault(RP.key(r), {})[r['version']] = r
    return [(k, d) for k, d in sorted(by.items()) if len(d) == 2]


def pick_representative(x):
    pairs = [(k, d) for k, d in matched(x) if all(v['outcome'] != 'stop' and v['path'].get('onset') and v['path']['marks'].get('brake') for v in d.values())]
    feats = np.array([[d['BASE']['path']['dev_rms_mm'], d[x]['path']['dev_rms_mm'], d['BASE']['path']['marks']['brake']['progress'],
                       d[x]['path']['marks']['brake']['progress']] for _, d in pairs])
    medv = np.median(feats, 0)
    iqr = np.maximum(np.percentile(feats, 75, 0) - np.percentile(feats, 25, 0), 1e-9)
    dist = np.sqrt((((feats - medv) / iqr) ** 2).sum(1))
    i = min(range(len(pairs)), key=lambda j: (round(float(dist[j]), 9), pairs[j][0][1]))
    k, d = pairs[i]
    return {'name': 'representative', 'cell': k[0], 'seed': k[1], 'angle_deg': k[2], 'pool': len(pairs), 'distance_to_median': float(dist[i]),
            'medians': {'BASE_rms_mm': medv[0], f'{x}_rms_mm': medv[1], 'BASE_coverage_at_brake': medv[2], f'{x}_coverage_at_brake': medv[3]},
            'this_case': feats[i].tolist(), 'outcomes': {v: d[v]['outcome'] for v in ('BASE', x)}}


def category(r):
    if r['outcome'] == 'stop':
        return f"stop while {r.get('stop_phase')} ({r.get('unsafe_reason')})"
    return r['outcome']


def fail_time(r):
    if r['outcome'] == 'stop':
        return r.get('t_stop')
    return r.get('t_hold') if r.get('t_hold') is not None else r.get('turn_s')


def pick_failure(x):
    pool = [(k, d) for k, d in matched(x) if d['BASE']['outcome'] == 'success' and d[x]['outcome'] != 'success']
    rule = 'BASE succeeded, change did not'
    if not pool:
        pool = [(k, d) for k, d in matched(x) if d[x]['outcome'] != 'success']
        rule = 'any failure of the change'
    cats = {}
    for k, d in pool:
        cats.setdefault(category(d[x]), []).append((k, d))
    cat = max(cats, key=lambda c: (len(cats[c]), c))
    items = [(k, d) for k, d in cats[cat] if fail_time(d[x]) is not None]
    mt = float(np.median([fail_time(d[x]) for _, d in items]))
    k, d = min(items, key=lambda kd: (round(abs(fail_time(kd[1][x]) - mt), 9), kd[0][1]))
    return {'name': 'failure', 'cell': k[0], 'seed': k[1], 'angle_deg': k[2], 'pool_rule': rule, 'pool': len(pool),
            'categories': {c: len(v) for c, v in sorted(cats.items(), key=lambda kv: -len(kv[1]))}, 'category': cat, 'category_median_time_s': mt,
            'this_time_s': fail_time(d[x]), 'outcomes': {v: d[v]['outcome'] for v in ('BASE', x)}}


def main():
    global ROLES
    rule = json.loads((LP.OUT / 'summary.json').read_text())['rule']
    x = rule['video_pair'][1]
    ROLES = ('BASE', x)
    cases = [pick_representative(x), pick_failure(x)]
    res = []
    for c in cases:
        info = render_case(c, LP.OUT / 'videos' / c['name'])
        res.append({k: v for k, v in info.items() if k != 'conventions'})
        print('rendered', c['name'], c['cell'], c['seed'], c['angle_deg'], info['first_sustained_departure'], {k: v['outcome'] for k, v in info['versions'].items()}, flush=True)
    (LP.OUT / 'video_cases.json').write_text(json.dumps(res, indent=1, default=float))


if __name__ == '__main__':
    main()
