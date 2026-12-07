#!/usr/bin/env python3
"""V17 stop-and-hold clips (from the V15 review renderer): matched episodes, side | front | feet close-up with live sole slide (mm) and 0.5 s
torso speed (mm/s) against their pass limits, STOP / STANDING markers. Walkers: mode 'parent' (v1 scripted stop), 'learner' (V15), 'hybrid' (V17).
Each re-simulated episode is checked against the evaluation row it reproduces (w['expect'])."""
import json
import math
import multiprocessing as mp
import subprocess
import sys
from pathlib import Path

import numpy as np

PKG = Path('/Users/leosalkind/BlueBot-turning-20261127/BlueBot_models_20261123')
S15 = PKG / 'experiments/stop_and_stand_v15/s15'
for p in (S15, PKG / 'experiments/walk_v11/v11', PKG / 'experiments/walk_v9/v9', PKG / 'experiments/night_v17/n17'):
    sys.path.insert(0, str(p))
ROOT = PKG / 'experiments/stop_and_stand_v15/runs/s15_20261204'
SLIDE_LIM_MM, SPEED_LIM_MMPS = 5.0, 10.0
FOOTN = ('left', 'right')                      # foot index 0 = physical LEFT (MJCF names mirrored)

CLIPS = [  # walker, clip tag, seed, placement, grip  (all FINAL held-out seeds, outcomes from gallery/rows.json)
    ('v15_v13_straight', 'left_swing_stop', 18600006, 'v7_cad', 'normal'),
    ('v15_v13_straight', 'right_swing_stop', 18600016, 'v7_cad', 'normal'),
    ('v15_v13_straight', 'failed_hold', 18600010, 'v7_cad', 'low'),
    ('v15_v14_clearance', 'left_swing_stop', 18600006, 'v7_cad', 'normal'),
    ('v15_v14_clearance', 'right_swing_stop', 18600020, 'v7_cad', 'low'),
    ('v15_v14_clearance', 'failed_hold', 18600014, 'v7_cad', 'normal'),
]


def logged(rows, name, seed, pl, grip):
    return next(r for r in rows if r['name'] == name and r['set'] == 'stop' and r['seed'] == seed and r['placement'] == pl and r['grip'] == grip)


def simulate(task):
    """Runs eval15.run with capture, plus a per-tick probe of the frozen hold measurements (same code paths the success rules use)."""
    import eval15 as E15
    if task['mode'] == 'hybrid':
        import common17 as C17
        import eval17 as E17
        env = E17._stop_env(task.get('arm'), task['cfg17'])
        tag = 'S17:' + str(task.get('arm'))
        E15._W[(task['parent_stem'], 'learner', tag)] = (env, C17.cfg15())
        task = {**task, 'mode': 'learner', 'cfg': tag}
    else:
        env, _ = E15._env(task['parent_stem'], task['mode'], task['cfg'])
    probe = []
    orig = type(env).step

    def step(a):
        out = orig(env, a)
        e = env.env
        rec = {'t': float(e.episode.t), 'standing': bool(env.standing)}
        if env.standing and getattr(env, '_hold0', None) is not None:
            d = np.linalg.norm(env._sole_xy15() - env._hold0['soles'], axis=1) * 1000.0
            H = env.m15['hold']
            vw = H.get('_v', [])
            n = int(round(0.5 / e.dt))
            rec.update({'slide_mm': [float(d[0]), float(d[1])], 'speed_avg_mmps': 1000.0 * float(np.mean(vw[-n:])) if len(vw) >= n else None,
                        'speed_inst_mmps': 1000.0 * float(vw[-1]) if vw else None, 'hold_soles': env._hold0['soles'].tolist(),
                        'sole_xy': env._sole_xy15().tolist()})
        probe.append(rec)
        return out
    env.step = step
    try:
        r = E15.run({**task, 'capture': True})
    finally:
        del env.step
    r['probe'] = probe
    return r


def sole_ids(m):
    import mujoco
    out = []
    for f in ('right_foot', 'left_foot'):                    # MJCF right_foot = physical LEFT (foot index 0)
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f)
        out.append(next(g for g in range(m.ngeom) if m.geom_bodyid[g] == b and 'sole' in m.geom(g).name))
    return out


def feet_view(views, qpos, h, soles, hold_soles):
    import mujoco
    v = views
    v.d.qpos[:] = qpos
    mujoco.mj_forward(v.m, v.d)
    c = v.cam
    mid = v.d.geom_xpos[soles].mean(axis=0)
    c.lookat[:] = [mid[0], mid[1], 0.015]
    c.distance, c.elevation, c.azimuth = 0.42, -32.0, math.degrees(h) + 135.0      # oblique front-side, low: sole edges and floor visible
    v.r.update_scene(v.d, camera=c)
    sc = v.r.scene
    if hold_soles is not None:                               # hold-start sole centres (blue = left, orange = right) + 5 mm limit rings
        import v9_video as V9V
        for f, xy in enumerate(hold_soles):
            col = V9V.FOOT_RGBA[f].copy()
            v._add(sc, mujoco.mjtGeom.mjGEOM_SPHERE, [0.0025, 0, 0], [xy[0], xy[1], 0.0025], col)
            ring = col.copy()
            ring[3] = 0.35
            v._add(sc, mujoco.mjtGeom.mjGEOM_CYLINDER, [SLIDE_LIM_MM / 1000.0, 0.0004, 0], [xy[0], xy[1], 0.0004], ring)
    return v.r.render().copy()


def _font(sz, bold=False):
    from PIL import ImageFont
    try:
        return ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Bold.ttf' if bold else '/System/Library/Fonts/Supplemental/Arial.ttf', sz)
    except OSError:
        return ImageFont.load_default()


def gauge(dr, x, y, w, val, lim, vmax, label, unit, peak):
    """horizontal bar: green below the limit, red above; limit tick; running max tick."""
    dr.rectangle([x, y, x + w, y + 12], fill=(235, 235, 235), outline=(120, 120, 120))
    if val is not None:
        f = min(1.0, val / vmax)
        dr.rectangle([x, y, x + int(w * f), y + 12], fill=(22, 163, 74) if val <= lim else (220, 38, 38))
    lx = x + int(w * lim / vmax)
    dr.line([lx, y - 3, lx, y + 15], fill=(0, 0, 0), width=2)
    if peak is not None:
        px = x + int(w * min(1.0, peak / vmax))
        dr.line([px, y - 2, px, y + 14], fill=(147, 51, 234), width=2)
    txt = f"{label} {'-' if val is None else f'{val:.1f}'} {unit} | limit {lim:g} | max {'-' if peak is None else f'{peak:.1f}'}"
    col = (20, 20, 20) if val is None or (peak or 0) <= lim else (185, 28, 28)
    dr.text((x, y + 15), txt, fill=col, font=_font(11))


def timeline(w, h, t, tmax, req, stand, end_t, fail_txt):
    from PIL import Image, ImageDraw
    im = Image.new('RGB', (w, h), (250, 250, 250))
    dr = ImageDraw.Draw(im)
    x0, x1, y = 10, w - 10, 12
    X = lambda s: x0 + (x1 - x0) * min(1.0, max(0.0, s / tmax))  # noqa: E731
    dr.rectangle([x0, y, x1, y + 8], fill=(225, 225, 225))
    if stand is not None:
        dr.rectangle([X(stand), y, X(end_t), y + 8], fill=(187, 247, 208))
    dr.rectangle([x0, y, X(min(t, end_t)), y + 8], outline=None, fill=None)
    if req is not None:
        dr.line([X(req), y - 6, X(req), y + 14], fill=(200, 20, 20), width=3)
        dr.text((X(req) + 3, y + 12), f'STOP cmd {req:.2f} s', fill=(185, 28, 28), font=_font(11, True))
    if stand is not None:
        dr.line([X(stand), y - 6, X(stand), y + 14], fill=(21, 128, 61), width=3)
        dr.text((X(stand) + 3, y - 12), f'standing {stand:.2f} s', fill=(21, 128, 61), font=_font(11, True))
    dr.polygon([(X(t) - 5, y - 6), (X(t) + 5, y - 6), (X(t), y + 1)], fill=(20, 20, 20))
    if fail_txt and t >= end_t - 0.5:
        dr.text((x0, y + 26), fail_txt, fill=(185, 28, 28) if 'FAIL' in fail_txt else (21, 128, 61), font=_font(12, True))
    return np.asarray(im)


def job(j):
    import v9_video as V9V
    import v11_video as VV
    import common15 as C15
    from env_s15 import V15Env
    from PIL import Image, ImageDraw
    V9V.VW, V9V.VH = 400, 300
    out = Path(j['out'])
    runs = {}
    check = []
    for w in j['walkers']:
        r = simulate({**j['episode'], **w})
        L = w.get('expect') or r
        same = {k: (L[k], r[k]) for k in ('success', 'req_t', 'standing_t', 'extra_steps', 'protective_stop')}
        ok = all((a == b) if not isinstance(a, float) else abs(a - b) < 1e-6 for a, b in same.values()) and \
            abs((L['hold'].get('slide_m') or 0) - (r['hold'].get('slide_m') or 0)) < 1e-6
        check.append({'walker': w['label'], 'reproduces_logged_row': bool(ok), 'logged_vs_rerun': same})
        if r.get('protective_stop'):
            r['stop_end_t'] = r['capture']['t'][-1]
        runs[w['label']] = r
    cfg = C15.load_config(str(ROOT / 'config_used.json'))
    env = V15Env(C15.cfg_d_for(cfg, j['walkers'][0]['parent_stem']), mode='parent')
    views = V9V.Views(env.env.model)
    soles = sole_ids(env.env.model)
    labels = [w['label'] for w in j['walkers']]
    tmax = max(runs[l]['capture']['t'][-1] for l in labels)
    times = np.arange(0.0, tmax + 1e-9, 1 / 30.0)
    fd = out / f"frames_{j['name']}"
    fd.mkdir(parents=True, exist_ok=True)
    per = {}
    for l in labels:
        r = runs[l]
        P = r['probe']
        pt = np.array([p['t'] for p in P])
        res_fail = [k for k, v in (r.get('checks') or {}).items() if not v]
        end_t = r['capture']['t'][-1]
        per[l] = {'pt': pt, 'P': P, 'end': end_t, 'hold_soles': next((q['hold_soles'] for q in P if q.get('hold_soles')), None),
                  'res': ('HOLD PASSED (all v1 success rules)' if r['success'] else 'FAILED: ' + (r.get('protective_stop') or ', '.join(res_fail) or 'ended'))}
    for fi, t in enumerate(times):
        blocks = []
        for i, l in enumerate(labels):
            r, Q = runs[l], per[l]
            te = min(t, Q['end'])
            k = int(np.clip(np.searchsorted(Q['pt'], te + 1e-9, side='right') - 1, 0, len(Q['P']) - 1))
            p = Q['P'][k]
            cap = r['capture']
            ci = int(np.clip(np.searchsorted(np.asarray(cap['t']), te, side='right') - 1, 0, len(cap['t']) - 1))
            h = float(r['trace9'][0]['yaw'])
            side = VV._frame(views, r, te, 'side')
            front = VV._frame(views, r, te, 'front')
            feet = feet_view(views, np.asarray(cap['qpos'][ci]), h, soles, None)
            rq, st = r.get('req_t'), r.get('standing_t')
            lines = [(f"{l}", (20, 20, 20)), (f"t {te:5.2f} s", (20, 20, 20))]
            if rq is not None and te >= rq:
                lines.append((f"Stop_and_Stand() at {rq:.2f} s ({r['swing_at_req']})", (185, 28, 28)))
            if st is not None and te >= st:
                lines.append((f"STANDING since {st:.2f} s (settle {st - rq:.2f} s)", (21, 128, 61)))
            if r.get('protective_stop') and te >= Q['end'] - 0.05:
                lines.append((f"PROTECTIVE STOP: {r['protective_stop']}", (185, 28, 28)))
            side = V9V.text(side, lines, size=11)
            imgs = [np.array(x, dtype=np.uint8, copy=True) for x in (side, front)]
            if rq is not None and rq <= te < rq + 0.7:
                for im in imgs:
                    im[6:34, im.shape[1] - 96:im.shape[1] - 6] = (200, 20, 20)
                    pil = Image.fromarray(im)
                    ImageDraw.Draw(pil).text((im.shape[1] - 88, 10), 'STOP', fill=(255, 255, 255), font=_font(20, True))
                    im[:] = np.asarray(pil)
            if st is not None and st <= te < st + 0.7:
                for im in imgs:
                    im[6:34, im.shape[1] - 140:im.shape[1] - 6] = (21, 128, 61)
                    pil = Image.fromarray(im)
                    ImageDraw.Draw(pil).text((im.shape[1] - 132, 10), 'STANDING', fill=(255, 255, 255), font=_font(20, True))
                    im[:] = np.asarray(pil)
            # feet panel: close-up (cropped) + metrics strip below it (nothing drawn over the feet)
            fimg = Image.fromarray(np.array(feet, dtype=np.uint8, copy=True)).crop((0, 30, 400, 190))
            fp = Image.new('RGB', (400, 300), (255, 255, 255))
            fp.paste(fimg, (0, 22))
            dr = ImageDraw.Draw(fp)
            if p['standing'] and 'slide_mm' in p:
                hold_t = te - st
                upto = [q for q in Q['P'][:k + 1] if 'slide_mm' in q]
                pk_s = [max(q['slide_mm'][f] for q in upto) for f in (0, 1)]
                sp = [q['speed_avg_mmps'] for q in upto if q.get('speed_avg_mmps') is not None]
                pk_v = max(sp) if sp else None
                dr.text((5, 4), f'FEET CLOSE-UP   hold {hold_t:4.1f} s', fill=(20, 20, 20), font=_font(13, True))
                for f in (0, 1):
                    gauge(dr, 6, 190 + 34 * f, 150, p['slide_mm'][f], SLIDE_LIM_MM, 12.0, f'{FOOTN[f][0].upper()} sole slide', 'mm', pk_s[f])
                gauge(dr, 6, 258, 150, p.get('speed_avg_mmps'), SPEED_LIM_MMPS, 40.0, 'torso speed', 'mm/s', pk_v)
                # top-down sole displacement since hold start (mm), 5 mm limit circle
                cx, cy, R = 345, 245, 48
                dr.rectangle([cx - R - 4, cy - R - 4, cx + R + 4, cy + R + 4], outline=(160, 160, 160))
                sc = R / 10.0
                dr.ellipse([cx - 5 * sc, cy - 5 * sc, cx + 5 * sc, cy + 5 * sc], outline=(0, 0, 0), width=2)
                dr.line([cx - 3, cy, cx + 3, cy], fill=(90, 90, 90)); dr.line([cx, cy - 3, cx, cy + 3], fill=(90, 90, 90))
                hsx = np.asarray(Q['hold_soles'])
                for f, col in ((0, (37, 99, 235)), (1, (234, 88, 12))):
                    pts = []
                    for q in Q['P'][:k + 1]:
                        if 'sole_xy' in q:
                            d = (np.asarray(q['sole_xy'][f]) - hsx[f]) * 1000.0
                            fwd = d[0] * math.cos(h) + d[1] * math.sin(h)
                            lat = -d[0] * math.sin(h) + d[1] * math.cos(h)
                            pts.append((cx + max(-R, min(R, fwd * sc)), cy - max(-R, min(R, lat * sc))))
                    if len(pts) > 1:
                        dr.line(pts, fill=col, width=2)
                    if pts:
                        x, y = pts[-1]
                        dr.ellipse([x - 3, y - 3, x + 3, y + 3], fill=col)
                dr.text((cx - R - 2, cy - R - 18), 'sole drift, top view', fill=(60, 60, 60), font=_font(10))
                dr.text((cx - R, cy + R + 5), 'L blue R orange, ring 5mm', fill=(60, 60, 60), font=_font(9))
            else:
                dr.text((5, 4), 'FEET CLOSE-UP   (hold metrics start at STANDING)', fill=(90, 90, 90), font=_font(13, True))
            row = np.concatenate([imgs[0], imgs[1], np.asarray(fp)], axis=1)
            tl = timeline(row.shape[1], 62, te, tmax, rq, st, Q['end'], Q['res'])
            blocks.append(np.concatenate([row, tl], axis=0))
            blocks.append(np.full((4, row.shape[1], 3), 40, np.uint8))
        grid = np.concatenate(blocks[:-1], axis=0)
        grid = grid[:grid.shape[0] - grid.shape[0] % 2, :grid.shape[1] - grid.shape[1] % 2]
        Image.fromarray(grid.astype(np.uint8)).save(fd / f'f{fi:05d}.png')
    mp4 = out / f"{j['name']}.mp4"
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', '30', '-i', str(fd / 'f%05d.png'), '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '22',
                    '-movflags', '+faststart', str(mp4)], check=True)
    for q in fd.glob('*.png'):
        q.unlink()
    fd.rmdir()
    # per-tick overlay data
    import csv
    with open(out / f"{j['name']}_hold_trace.csv", 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['policy', 't_s', 't_minus_stop_s', 'standing', 'slide_left_mm', 'slide_right_mm', 'torso_speed_0p5s_avg_mmps', 'torso_speed_inst_mmps'])
        for l in labels:
            rq = runs[l].get('req_t')
            for p in per[l]['P']:
                s = p.get('slide_mm') or ['', '']
                wr.writerow([l, round(p['t'], 2), '' if rq is None else round(p['t'] - rq, 2), int(p['standing']), *(x if x == '' else round(x, 3) for x in s),
                             '' if p.get('speed_avg_mmps') is None else round(p['speed_avg_mmps'], 3),
                             '' if p.get('speed_inst_mmps') is None else round(p['speed_inst_mmps'], 3)])
    meta = {'clip': j['name'], 'walker_run': j['run'], 'episode': {k: j['episode'][k] for k in ('seed', 'placement', 'grip', 'mu', 'stop')},
            'rows': [{'row': ('top' if i == 0 else 'bottom'), 'label': l, 'checkpoint_zip': w['zip'].replace(str(PKG) + '/', ''),
                      **{k: runs[l].get(k) for k in ('success', 'swing_at_req', 'req_t', 'standing_t', 'settle_s', 'stop_dist_m', 'extra_steps', 'peak_pitch_deg',
                                                     'peak_roll_deg', 'protective_stop', 'checks')},
                      'hold': {k: v for k, v in (runs[l].get('hold') or {}).items() if not k.startswith('_')}}
                     for i, (l, w) in enumerate(zip(labels, j['walkers']))],
            'reproduction_check': check}
    (out / f"{j['name']}.json").write_text(json.dumps(meta, indent=1, default=float) + '\n')
    return j['name'], all(c['reproduces_logged_row'] for c in check)


def main():
    import eval15 as E15
    import common15 as C15
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    rep = json.loads((ROOT / 'gallery' / 'report.json').read_text())['results']
    cfg = C15.load_config(ROOT / 'config_used.json')
    only = sys.argv[2:]   # optional clip names (quick test)
    jobs = []
    for run, tag, seed, pl, grip in CLIPS:
        name = f'{run}__{tag}__seed{seed}_{pl}_{grip}'
        if only and name not in only:
            continue
        W = []
        for kind in ('BASELINE', 'FINAL'):
            m = rep[f'{run}|{kind}']['meta']
            W.append({'name': f'{run}|{kind}', 'zip': m['zip'], 'parent_stem': m['parent_stem'], 'mode': m['mode'], 'run': run, 'kind': m['kind'],
                      'label': ('v1 scripted stop on parent ' + Path(m['zip']).stem) if kind == 'BASELINE' else f"{run} final {m['checkpoint']}"})
        ep = {'seed': seed, 'placement': pl, 'grip': grip, 'mu': E15.grip_mu(cfg, grip, seed),
              'stop': {'t_stop': E15.t_stop_for(cfg, seed, cfg['eval']['final']['t_stop_s']), 'hold': float(cfg['eval']['final']['hold_s'])},
              'set': 'review', 'cfg': str(ROOT / 'config_used.json')}
        jobs.append({'name': name, 'run': run, 'out': str(out), 'walkers': W, 'episode': ep})
    with mp.get_context('spawn').Pool(int(__import__('os').environ.get('NW', '2'))) as P:
        for n, ok in P.imap_unordered(job, jobs):
            print(f'{n}: rendered, reproduces logged results: {ok}', flush=True)


if __name__ == '__main__':
    main()
