"""Three-way corrective-pivot videos (SIMULATION ONLY): wait only (blue) / multi-step correction (orange) / one-step correction (green)
on the SAME matched episode, one synchronized clock; the three are identical up to the trigger.
Cases (the ones shown in results/corr_probe, replayed; T91_DEV offset 800 is already booked, nothing new is drawn from the ledger):
  helped_90  grip_high 700003806, turn_right(90)   (results/corr_probe 'helped')
  hurt_45    grip_high 700003800, turn_left(45)    (results/corr_probe 'hurt')
Per case (results/corr_onestep/videos/<case>/): <case>_motion.mp4 (robots front + side, top-down map with feet, heading estimated vs true,
rotation rate, foot slide since final touchdown, contact lanes, event lane: trigger T, each physical pivot P1..Pn, each correction
touchdown v), <case>_joints.mp4 (all eight joints, target dashed vs measured solid, pivots marked on every joint), per-version CSVs,
case.json. Full speed, then QUARTER SPEED from 0.5 s before the trigger through the first pivot's foot return.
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
import corr_onestep as O  # noqa: E402  (installs the step-logging composite)
import corr_probe as CP  # noqa: E402
import postmortem_c91 as PM  # noqa: E402
import postmortem_video as V  # noqa: E402

W, H, FPS = V.W, V.H, V.FPS
BG, PANEL, INK, INK2 = V.BG, V.PANEL, V.INK, V.INK2
f, Plot, dashed = V.f, V.Plot, V.dashed
ROLES = ('wait', 'multi', 'one')
COL = {'wait': (37, 110, 214), 'multi': (232, 104, 30), 'one': (0, 150, 80)}
LAB = {'wait': 'WAIT only', 'multi': 'MULTI-step correction', 'one': 'ONE-step correction'}
EVC = {'brake': (120, 70, 220), 'touchdown': (0, 150, 150), 'hold': (60, 60, 60), 'stop': (220, 50, 50), 'trigger': (210, 0, 160)}
CASES = [dict(name='helped_90', cell='grip_high', seed=700003806, angle_deg=-90.0),
         dict(name='hurt_45', cell='grip_high', seed=700003800, angle_deg=45.0)]


def trace(ver, cell, seed, A):
    import stop_probe as SP
    CP.install()
    CP.LAST.clear()
    row, rows, plant = SP.trace(CP.spec(O.MODE[ver]), cell, seed, A, keep_qpos=True)
    info = dict(CP.LAST.get('info', {}))
    m = PM.marks(row, rows, A)
    base = rows[0]['t'] - 0.02 - m['t_cmd']
    rel = lambda k: None if info.get(k) is None else base + info[k]
    m['t_trigger'] = rel('t_trigger') if info.get('triggered') else None
    m['t_decision'], m['t_arc_settled'] = rel('t_decision'), rel('t_arc_settled')
    m['sub_log'] = [(base + t, s, n) for t, s, n in info.get('sub_log', [])]
    m['pivots'] = [(t, n) for t, s, n in m['sub_log'] if s == 'pivot']
    tt = m['t_trigger']
    m['corr_td'] = [] if tt is None else [(rows[i]['t'] - m['t_cmd'], k) for i, k in m['td'] if rows[i]['t'] - m['t_cmd'] >= tt]
    m['info'] = {k: info.get(k) for k in ('request_deg', 'err_sensed_at_decision', 'outside_band', 'pivot_max_steps')}
    S = V.series(row, rows, m, abs(A), ver)
    return S, plant


def marks_of(S):
    m = S['m']
    return [(m['t_brake'], 'brake'), (m['t_touchdown'], 'touchdown'), (m['t_hold'], 'hold'), (m['t_stop'], 'stop'), (m['t_trigger'], 'trigger')]


def phase_at(m, t):
    if m['t_arc_settled'] is None or t < m['t_arc_settled']:
        return 'arc', ''
    if m['t_trigger'] is None:
        return ('wait' if m['t_decision'] is None or t < m['t_decision'] else 'hold_home'), ''
    if t < m['t_trigger']:
        return 'wait', ''
    cur = ('pivot_start', '')
    for ts, s, n in m['sub_log']:
        if ts <= t:
            cur = (s, n)
    return cur


def write_csv(path, S, A):
    V.write_csv(path, S, A)
    m = S['m']
    with open(path) as fh:
        R = list(csv.reader(fh))
    ev = {}
    tr = lambda t: int(np.argmin(np.abs(S['t'] - t)))
    if m['t_trigger'] is not None:
        ev.setdefault(tr(m['t_trigger']), []).append(f"correction trigger (request {m['info']['request_deg']:+.2f} deg toward command)")
    for t, n in m['pivots']:
        ev.setdefault(tr(t), []).append(f'physical pivot {n} start')
    for t, k in m['corr_td']:
        ev.setdefault(tr(t), []).append(f'correction touchdown foot {k}')
    R[0] += ['pi_correction_phase', 'pi_correction_step', 'event_correction']
    for i in range(1, len(R)):
        ph, n = phase_at(m, S['t'][i - 1])
        R[i] += [ph, '' if n in ('', None) else n, '; '.join(ev.get(i - 1, []))]
    with open(path, 'w', newline='') as fh:
        csv.writer(fh).writerows(R)


def glyphs(d, p, SS, dy=0):
    """event lane inside a plot's top band: per version one row of T (trigger), P<n> (pivot start), v (correction touchdown)."""
    for j, S in enumerate(SS):
        y = p.px[1] + 2 + 13 * j + dy
        c = COL[S['role']]
        m = S['m']
        if m['t_trigger'] is not None and p.t0 <= m['t_trigger'] <= p.t1:
            d.text((p.X(m['t_trigger']) - 3, y - 1), 'T', fill=EVC['trigger'], font=f(11, True))
        for t, n in m['pivots']:
            if p.t0 <= t <= p.t1:
                x = p.X(t)
                d.rectangle([x - 1, y, x + 1, y + 10], fill=c)
                d.text((x + 3, y - 1), f'P{n}', fill=c, font=f(10, True))
        for t, k in m['corr_td']:
            if p.t0 <= t <= p.t1:
                x = p.X(t)
                d.polygon([(x - 3, y + 2), (x + 3, y + 2), (x, y + 9)], fill=c)


def bg_motion(SS, A, t0, t1, box_x):
    from PIL import Image, ImageDraw
    img = Image.new('RGB', (W - box_x, H - 60), BG)
    d = ImageDraw.Draw(img)
    w = W - box_x
    hmin = min(np.nanmin(S['h'][S['t'] >= t0 - 0.1]) for S in SS) - 3
    hp = Plot((0, 0, w, 300), t0, t1, max(-5, hmin), A + 8, 'HEADING toward the target (deg): true (solid), Pi estimate (dotted); +-3 deg band; T / P<n> / v = trigger / pivot / touchdown')
    rp = Plot((0, 304, w, 450), t0, t1, -10, max(30, max(np.nanmax(S['rate']) for S in SS) + 2), 'ROTATION RATE, true, one-gait-cycle average (deg/s)')
    fp = Plot((0, 454, w, 740), t0, t1, 0, 12, 'FEET: slide of each planted foot since its FINAL touchdown (mm, solid foot 0 / dashed foot 1); torso drift in the hold (dotted)')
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
        rp.series(d, S['t'], S['rate'], c, 2)
        fp.series(d, S['t'], S['slide'][:, 0], c, 2)
        fp.series(d, S['t'], S['slide'][:, 1], c, 2, dash=True)
        fp.series(d, S['t'], S['drift'], c, 1, dash=True)
    for S in SS:
        for (tt, k) in marks_of(S):
            for p in (hp, rp, fp):
                p.vline(d, tt, EVC[k], 2 if k == 'trigger' else 1)
    glyphs(d, hp, SS, dy=14)
    lane_y = 748
    for j, S in enumerate(SS):
        for k in (0, 1):
            y = lane_y + (j * 2 + k) * 17
            d.text((2, y), f"{S['role']} f{k}", fill=COL[S['role']], font=f(10, True))
            on = None
            for i, (tt, l) in enumerate(zip(S['t'], S['ld'][:, k])):
                if l and on is None:
                    on = tt
                if (not l or i == len(S['t']) - 1) and on is not None:
                    a, b = max(on, t0), min(tt, t1)
                    if b > a:
                        d.rectangle([fp.X(a), y + 2, fp.X(b), y + 12], fill=COL[S['role']])
                    on = None
    ev = Plot((0, lane_y + 104, w, lane_y + 160), t0, t1, 0, 1, '')
    d.rectangle(ev.box, fill=PANEL)
    glyphs(d, ev, SS)
    d.text((4, ev.box[1] + 2), 'events', fill=INK, font=f(11, True))
    d.text((4, lane_y + 164), 'contact lanes: bar = foot loaded (start = touchdown).  Lines: braking purple, final touchdown teal, trigger magenta (thick), '
           'HOLD_HOME dark grey, stop red', fill=INK2, font=f(11))
    return img, (hp, rp, fp, ev)


def bg_joints(SS, t0, t1, A):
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
        p = Plot(box, t0, t1, lo, hi, f"{'LEFT' if k < 4 else 'RIGHT'} leg (physical) - {V.JL[rr]} (deg): target sent to servo dashed, measured solid; triangles = pivot starts")
        p.axes(d)
        for S in SS:
            p.series(d, S['t'], S['tgt'][:, k], COL[S['role']], 1, dash=True)
            p.series(d, S['t'], S['act'][:, k], COL[S['role']], 2)
            for (tt, kk) in marks_of(S):
                p.vline(d, tt, EVC[kk], 2 if kk == 'trigger' else 1)
            for t, n in S['m']['pivots']:
                if p.t0 <= t <= p.t1:
                    x = p.X(t)
                    d.polygon([(x - 4, p.px[1]), (x + 4, p.px[1]), (x, p.px[1] + 7)], fill=COL[S['role']])
        plots[k] = p
    hp = Plot((4, 4 * ch, W - 4, H - 64), t0, t1, A - 10, A + 8, 'heading (deg toward target): true solid, Pi estimate dotted, +-3 deg band; lanes: T trigger, P<n> physical pivot, v correction touchdown.  '
             'Orange (multi) is exactly under green (one) until P2')
    hp.axes(d)
    for v in (A - 3, A, A + 3):
        hp.hline(d, v, (150, 150, 150) if v == A else (200, 200, 200))
    for S in SS:
        hp.series(d, S['t'], S['h'], COL[S['role']], 2)
        hp.series(d, S['t'], S['hs'], COL[S['role']], 1, dash=True)
        for (tt, kk) in marks_of(S):
            hp.vline(d, tt, EVC[kk], 2 if kk == 'trigger' else 1)
    glyphs(d, hp, SS, dy=14)
    plots['h'] = hp
    return img, plots


def render_case(case, out):
    import mujoco
    from PIL import Image, ImageDraw
    import cmp_sim as CS
    out.mkdir(parents=True, exist_ok=True)
    A = abs(case['angle_deg'])
    SS, plants = [], {}
    for role in ROLES:
        S, plant = trace(role, case['cell'], case['seed'], case['angle_deg'])
        if role == 'one':
            assert len(S['m']['pivots']) <= 1 and S['m']['info']['pivot_max_steps'] in (1, None), 'one-step version ran more than one pivot'
        SS.append(S)
        plants[role] = plant
        write_csv(out / f"{out.name}_{role}_trace.csv", S, A)
    case = {**case, 'outcomes': {S['role']: S['row']['outcome'] for S in SS}}
    tw = next(S['m']['t_trigger'] for S in SS if S['m']['t_trigger'] is not None)
    case['watch_t'] = tw
    ends = [S['m']['t_hold_end'] or S['m']['t_stop'] or S['t'][-1] for S in SS]
    t0, t1 = -0.5, min(max(ends) + 0.5, max(S['t'][-1] for S in SS))
    qa, qb = max(t0, tw - 0.5), min(t1, tw + 2.6)
    segs = [('real time (1x)', t0, t1, 1), ('QUARTER SPEED (1/4x): trigger and first physical pivot with its foot return', qa, qb, 4)]
    rens, dds, cams = {}, {}, {}
    for role, plant in plants.items():
        mm = plant.env.model
        mm.vis.global_.offwidth, mm.vis.global_.offheight = max(mm.vis.global_.offwidth, 320), max(mm.vis.global_.offheight, 300)
        rens[role] = mujoco.Renderer(mm, 300, 320)
        dds[role] = mujoco.MjData(mm)
    yaw0 = SS[0]['rows'][SS[0]['m']['i0'] - 1]['yaw_true']
    for name, az in (('FRONT', 180.0), ('SIDE', -90.0)):
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.azimuth, cam.elevation, cam.distance = math.degrees(yaw0) + az, -10.0, 1.0
        cams[name] = cam
    poly = np.array(CS.arc_polyline(0.30, math.radians(case['angle_deg'])))
    hdr = (f"CASE {out.name}: {case['cell']}, seed {case['seed']}, turn_{'left' if case['angle_deg'] > 0 else 'right'}({A:.0f})  |  "
           + '   '.join(f"{S['role']}: {S['row']['outcome'].upper()} ({len(S['m']['pivots'])} pivots)" for S in SS) + f"  |  trigger t = {tw:.2f} s")
    for kind in ('motion', 'joints'):
        fr_dir = out / f'frames_{kind}'
        fr_dir.mkdir(exist_ok=True)
        n = 0
        for label, a, b, slow in segs:
            bg, plots = bg_motion(SS, A, a, b, 980) if kind == 'motion' else bg_joints(SS, a, b, A)
            nf = int(round((b - a) * FPS * slow))
            for fi in range(nf):
                tt = a + fi / (FPS * slow)
                img = Image.new('RGB', (W, H), BG)
                d = ImageDraw.Draw(img)
                d.rectangle([0, 0, W, 58], fill=(25, 25, 25))
                d.text((10, 6), hdr, fill=(255, 255, 255), font=f(16, True))
                d.text((10, 32), f"t = {tt:+6.2f} s from the turn command   {label}   blue = wait only, orange = multi-step, green = one-step   [simulation]",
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
                            x, y = j * 326, 60 + k * 305
                            img.paste(Image.fromarray(ren.render()), (x, y))
                            ph, pn = phase_at(S['m'], tt)
                            d.rectangle([x, y, x + 320, y + 22], fill=COL[S['role']])
                            d.text((x + 5, y + 3), f"{LAB[S['role']]} - {name} - {ph}{'' if pn in ('', None) else ' ' + str(pn)}", fill=(255, 255, 255), font=f(12, True))
                    box = (0, 672, 975, H - 4)
                    d.rectangle(box, fill=PANEL)
                    allp = np.concatenate([S['P'][S['m']['i0']:] for S in SS] + [S['feet'][S['m']['i0']:].reshape(-1, 2) for S in SS])
                    lo, hi = allp.min(0) - 0.05, allp.max(0) + 0.05
                    sc = min((box[2] - box[0] - 20) / (hi[0] - lo[0]), (box[3] - box[1] - 40) / (hi[1] - lo[1]))
                    XY = lambda p: (box[0] + 10 + (p[0] - lo[0]) * sc, box[3] - 10 - (p[1] - lo[1]) * sc)
                    d.text((box[0] + 6, box[1] + 3), 'TOP-DOWN (start frame): intended arc dashed, torso paths, feet (filled = loaded), target heading grey, current headings coloured',
                           fill=INK, font=f(12, True))
                    inb = [XY(p) for p in poly if lo[0] <= p[0] <= hi[0] and lo[1] <= p[1] <= hi[1]]
                    if len(inb) > 1:
                        dashed(d, inb, (120, 120, 120), 2)
                    ta = math.radians(case['angle_deg'])
                    st = np.array([lo[0] + 0.03, hi[1] - 0.03])
                    d.line([XY(st), XY(st + 0.05 * np.array([math.cos(ta), math.sin(ta)]))], fill=(140, 140, 140), width=3)
                    for S in SS:
                        i = min(int(np.searchsorted(S['t'], tt)), len(S['t']) - 1)
                        pts = [XY(p) for p in S['P'][S['m']['i0']:i + 1]]
                        if len(pts) > 1:
                            d.line(pts, fill=COL[S['role']], width=2)
                        for k in (0, 1):
                            x, y = XY(S['feet'][i][k])
                            d.ellipse([x - 4, y - 4, x + 4, y + 4], fill=COL[S['role']] if S['ld'][i, k] else PANEL, outline=COL[S['role']])
                        hf = math.radians(S['m']['sign'] * S['h'][i]) if np.isfinite(S['h'][i]) else 0.0
                        d.line([XY(S['P'][i]), XY(S['P'][i] + 0.06 * np.array([math.cos(hf), math.sin(hf)]))], fill=COL[S['role']], width=3)
                    img.paste(bg, (980, 60))
                    for p in plots:
                        x = 980 + p.X(tt)
                        d.line([(x, 60 + p.px[1]), (x, 60 + p.px[3])], fill=INK, width=1)
                    x = 980 + plots[2].X(tt)
                    d.line([(x, 60 + 748), (x, 60 + 850)], fill=INK, width=1)
                    hp = plots[0]
                    for j, S in enumerate(SS):
                        i = min(int(np.searchsorted(S['t'], tt)), len(S['t']) - 1)
                        d.text((980 + hp.px[2] - 330, 60 + hp.px[3] - 50 + 14 * j),
                               f"{S['role']:>5}: est {S['hs'][i] - A:+5.2f}  true {S['h'][i] - A:+5.2f} deg from target", fill=COL[S['role']], font=f(11, True))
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
                        d.text((p.box[2] - 300, 60 + p.box[1] + 2), '   '.join(txt), fill=INK2, font=f(11))
                if abs(tt - tw) < (0.25 if slow == 1 else 0.1):
                    d.rectangle([0, 58, W - 1, H - 1], outline=EVC['trigger'], width=5)
                img.save(fr_dir / f'{n:05d}.jpg', quality=86)
                n += 1
        mp4 = out / f'{out.name}_{kind}.mp4'
        r = subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(FPS), '-i', str(fr_dir / '%05d.jpg'), '-c:v', 'libx264',
                            '-pix_fmt', 'yuv420p', '-crf', '22', str(mp4)], capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(r.stderr)
        shutil.rmtree(fr_dir)
    summ = {}
    for S in SS:
        m = S['m']
        summ[S['role']] = {'outcome': S['row']['outcome'], 'stop_reason': m['stop_reason'], 'n_pivots': len(m['pivots']),
                           'pivot_starts_s': [t for t, _ in m['pivots']], 'correction_touchdowns_s': [t for t, _ in m['corr_td']],
                           't_trigger': m['t_trigger'], 't_hold': m['t_hold'], 't_hold_end': m['t_hold_end'], 't_stop': m['t_stop'],
                           'final_true_err_deg': None if m['i_h'] is None else float(m['h'][m['i_h']] - A),
                           'final_est_err_deg': None if m['i_h'] is None else float(m['hs'][m['i_h']] - A), **m['info']}
    (out / 'case.json').write_text(json.dumps({**case, 'versions': summ, 'videos': [f'{out.name}_motion.mp4', f'{out.name}_joints.mp4'],
                                               'csv': [f'{out.name}_{r}_trace.csv' for r in ROLES],
                                               'conventions': V.__doc__.split('Joints by')[1].strip()}, indent=1, default=float))
    return case, summ


def main():
    res = []
    for c in CASES:
        out = O.OUT / 'videos' / c['name']
        case, summ = render_case(c, out)
        res.append({'name': c['name'], **{k: case[k] for k in ('cell', 'seed', 'angle_deg', 'watch_t', 'outcomes')}, 'versions': summ})
        print('rendered', out, case['outcomes'], flush=True)
    (O.OUT / 'video_cases.json').write_text(json.dumps(res, indent=1, default=float))


if __name__ == '__main__':
    main()
