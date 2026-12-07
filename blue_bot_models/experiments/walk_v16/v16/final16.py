#!/usr/bin/env python3
"""V16 comparison gallery (SIMULATION ONLY).

    .venv/bin/python experiments/walk_v16/v16/final16.py --run <RUN_ID> [--workers 9] [--quick]

Policies: both UNCHANGED V14 parents (measured with the V16 ankle-lift definition) + per lane its DEV-best checkpoint and, if different, its final checkpoint.
Fresh matched held-out episodes (FINAL seeds, never used for any choice): NOMINAL = unsupported 15 s walks (seeds x 2 cover placements x low / normal grips) and
ROBUST = the same walks with one matched pitch kick (V14 sizes: M1 / M2 forward at 4 gait phases, M1 backward at 2 phases; seeds x 2 placements, normal grip),
reported separately. Every attempted episode counts. Outputs <run>/gallery/: index.html, report.json, rows.json, plots/, videos/."""
import argparse
import html
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common16 as C16  # noqa: E402
import eval16 as E16  # noqa: E402
import final14 as F14  # noqa: E402

FAM = {'B': 'from V14 Lane B clearance checkpoint_13000k', 'A': 'from V14 Lane A straight checkpoint_5000k'}


def select(root, cfg, lanes):
    sel = {}
    for k in C16.PARENTS:
        sel[f'PARENT_{k}'] = {'zip': str(C16.parent_stem(cfg, k)) + '.zip', 'who': k, 'family': k, 'kind': 'parent', 'target_m': None, 'steps': 0,
                              'label': f"{cfg['parents'][k]['label']} (unchanged parent)", 'short': f"parent {cfg['parents'][k]['short']}"}
    for n in lanes:
        d = root / n
        L = cfg['lanes'][n]
        st = json.loads((d / 'v16_state.json').read_text()) if (d / 'v16_state.json').exists() else {}
        dn = json.loads((d / 'DONE.json').read_text()) if (d / 'DONE.json').exists() else {}
        best = st.get('best')
        H = L['target_m']
        cm = f'{int(round(100 * H))} cm'
        if best:
            sel[f'BEST_{n}'] = {'zip': str(d / 'checkpoints' / best['checkpoint']) + '.zip', 'who': n, 'family': L['parent'], 'kind': 'best', 'target_m': H, 'lane': n,
                                'checkpoint': best['checkpoint'], 'steps': best['steps'], 'short': f"{L['parent']} {cm} best",
                                'label': f"{n}: target {cm}, DEV-best {best['checkpoint']} ({best['steps']:,} steps)"}
        fin = dn.get('final')
        if not fin:
            cks = [c for c in st.get('checkpoints', []) if c['steps'] > 0]
            fin = cks[-1]['checkpoint'] if cks else None
        if fin and (not best or fin != best['checkpoint']):
            s = int(fin.split('_')[1][:-1]) * 1000
            sel[f'FINAL_{n}'] = {'zip': str(d / 'checkpoints' / fin) + '.zip', 'who': n, 'family': L['parent'], 'kind': 'final' if best else 'final (no eligible checkpoint)',
                                 'target_m': H, 'lane': n, 'checkpoint': fin, 'steps': s, 'short': f"{L['parent']} {cm} final",
                                 'label': f"{n}: target {cm}, final {fin} ({s:,} steps)"}
    return sel


def evaluate(root, cfg, cal, sel, quick, workers):
    E = cfg['eval']['final']
    nn, nr = (2, 1) if quick else (E['nominal_seeds'], E['robust_seeds'])
    pols = {n: {'zip': s['zip'], 'who': s['who'], 'target_m': s['target_m']} for n, s in sel.items()}
    cp, kp = str(root / 'config_used.json'), str(root / 'calibration.json')
    T = E16.tasks(pols, E16.GRIPS, E16.seeds(cfg, 'FINAL', nn), cfg, set_name='nominal', cfg_path=cp, cal=kp)
    conds = E16.robust_conditions(cfg, cal, 'full')
    if quick:
        conds = dict(list(conds.items())[:2])
    T += E16.tasks(pols, ('normal',), E16.seeds(cfg, 'FINAL', nr, 500), cfg, pushes=conds, set_name='robust', cfg_path=cp, cal=kp)
    print(f'[V16 final] {len(T)} episodes ({len(sel)} policies)', flush=True)
    P = E16.pool(workers)
    rows = []
    for i, r in enumerate(P.imap_unordered(E16.run, T, chunksize=2)):
        rows.append({k: v for k, v in r.items() if k not in ('track',)})
        if (i + 1) % 250 == 0:
            print(f'[V16 final] {i + 1}/{len(T)}', flush=True)
    P.close()
    return rows


def ep_lower(r):
    a, b = r.get('lift_mean_L', float('nan')), r.get('lift_mean_R', float('nan'))
    return min(a, b) if np.isfinite(a) and np.isfinite(b) else float('nan')


def paired_values(rows, a, b, f, set_name=None, n_boot=4000):
    K = lambda r: (r['set'], r['cond'], r['placement'], r['seed'], r['grip'])   # noqa: E731
    A = {K(r): f(r) for r in rows if r['name'] == a and (set_name is None or r['set'] == set_name)}
    B = {K(r): f(r) for r in rows if r['name'] == b and (set_name is None or r['set'] == set_name)}
    ks = [k for k in A if k in B and np.isfinite(A[k]) and np.isfinite(B[k])]
    if not ks:
        return {'n': 0}
    x, y = np.array([A[k] for k in ks]), np.array([B[k] for k in ks])
    d = x - y
    rng = np.random.default_rng(16)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    bd = d[idx].mean(1)
    return {'n': len(ks), 'a_mean': float(x.mean()), 'b_mean': float(y.mean()), 'diff_mean': float(d.mean()), 'diff_ci95': [float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))],
            'share_a_higher': float(np.mean(d > 0))}


def analyse(rows, sel, cfg):
    res = {'policies': {}, 'paired_parent': {}, 'five_vs_four': {}}
    for n, s in sel.items():
        res['policies'][n] = {'meta': s, **{st: E16.summarize(rows, n, st) for st in ('nominal', 'robust')}, 'all': E16.summarize(rows, n)}
    for n, s in sel.items():
        if s['kind'] == 'parent':
            continue
        p = f"PARENT_{s['family']}"
        res['paired_parent'][n] = {f'{key}_{st}': E16.paired_rate(rows, n, p, key, None if st == 'all' else st) for key in ('balance_fail', 'fall') for st in ('nominal', 'robust', 'all')}
        res['paired_parent'][n]['travel_nominal'] = paired_values(rows, n, p, lambda r: r['travel_m'], 'nominal')
        res['paired_parent'][n]['lower_lift_nominal'] = paired_values(rows, n, p, ep_lower, 'nominal')
    for fam in C16.PARENTS:
        pick = lambda H: next((n for k in ('best', 'final (no eligible checkpoint)', 'final') for n, s in sel.items()   # noqa: E731
                               if s['family'] == fam and s['kind'] == k and s['target_m'] is not None and abs(s['target_m'] - H) < 1e-9), None)
        a, b = pick(0.05), pick(0.04)
        if not (a and b):
            continue
        out = {'five': a, 'four': b}
        for st in ('nominal', 'robust'):
            out[f'lower_lift_{st}'] = paired_values(rows, a, b, ep_lower, st)
            out[f'lift_L_{st}'] = paired_values(rows, a, b, lambda r: r.get('lift_mean_L', float('nan')), st)
            out[f'lift_R_{st}'] = paired_values(rows, a, b, lambda r: r.get('lift_mean_R', float('nan')), st)
            out[f'travel_{st}'] = paired_values(rows, a, b, lambda r: r['travel_m'], st)
            out[f'balance_fail_{st}'] = E16.paired_rate(rows, a, b, 'balance_fail', st)
            out[f'fall_{st}'] = E16.paired_rate(rows, a, b, 'fall', st)
        P = res['policies']
        out['meets'] = {nm: {f'{mk}': P[nm]['nominal']['lift'].get('meet_at', {}).get(mk) for mk in ('40', '50')} for nm in (a, b)}
        res['five_vs_four'][fam] = out
    return res


# ------------------------------------------------------------------ plots
def swing_svg(sw, label, H, w=820, h=320):
    """one annotated swing: ankle lift above the liftoff reference over the swing, the liftoff reference (0), the swing mean and peak, the target."""
    E = html.escape
    S = sw['samples']
    t0 = sw['t_lo']
    xs = [0.0] + [1000 * (t - t0) for t, _ in S]
    ys = [0.0] + [100 * v for _, v in S]
    x1 = max(xs) * 1.05
    y0, y1 = min(-0.3, min(ys) - 0.2), max(100 * H if H else 0, max(ys)) + 0.6
    L, R, T, B = 56, 16, 30, 40
    X = lambda x: L + x / x1 * (w - L - R)                                 # noqa: E731
    Y = lambda y: h - B - (y - y0) / (y1 - y0) * (h - T - B)              # noqa: E731
    o = [f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {w} {h}' width='100%' style='max-width:{w}px;font:11px system-ui'>",
         f"<text x='{L}' y='16' fill='currentColor'>{E(label)}</text>"]
    k = 0.0
    while k <= y1:
        o.append(f"<line x1='{L}' x2='{w - R}' y1='{Y(k):.1f}' y2='{Y(k):.1f}' stroke='currentColor' stroke-opacity='0.10'/><text x='{L - 6}' y='{Y(k) + 4:.1f}' "
                 f"text-anchor='end' fill='currentColor' fill-opacity='0.7'>{k:.1f}</text>")
        k += 0.5
    for xv in np.arange(0, x1, 50):
        o.append(f"<text x='{X(xv):.1f}' y='{h - B + 14}' text-anchor='middle' fill='currentColor' fill-opacity='0.7'>{xv:.0f}</text>")
    o.append(f"<text x='{(L + w - R) / 2}' y='{h - 6}' text-anchor='middle' fill='currentColor'>time since lift-off (ms); touchdown at {1000 * sw['dur']:.0f} ms</text>"
             f"<text x='14' y='{(T + h - B) / 2}' transform='rotate(-90 14 {(T + h - B) / 2})' text-anchor='middle' fill='currentColor'>ankle lift above lift-off (cm)</text>")
    o.append(f"<line x1='{L}' x2='{w - R}' y1='{Y(0):.1f}' y2='{Y(0):.1f}' stroke='currentColor' stroke-width='1.5'/>"
             f"<text x='{w - R - 4}' y='{Y(0) + 14:.1f}' text-anchor='end' fill='currentColor'>lift-off reference: ankle {1000 * sw['h0']:.1f} mm above the floor at the last loaded tick</text>")
    if H:
        o.append(f"<line x1='{L}' x2='{w - R}' y1='{Y(100 * H):.1f}' y2='{Y(100 * H):.1f}' stroke='#e03131' stroke-dasharray='6 4'/>"
                 f"<text x='{w - R - 4}' y='{Y(100 * H) - 5:.1f}' text-anchor='end' fill='#e03131'>target {100 * H:.0f} cm (swing mean)</text>")
    m = 100 * sw['mean']
    o.append(f"<line x1='{X(0)}' x2='{X(xs[-1])}' y1='{Y(m):.1f}' y2='{Y(m):.1f}' stroke='#2a6fdb' stroke-dasharray='3 3' stroke-width='2'/>"
             f"<text x='{X(xs[-1]) + 4:.1f}' y='{Y(m) + 4:.1f}' fill='#2a6fdb'>mean {m:.2f} cm (scored)</text>")
    pts = ' '.join(f'{X(a):.1f},{Y(b):.1f}' for a, b in zip(xs, ys))
    o.append(f"<polyline points='{pts}' fill='none' stroke='#2a6fdb' stroke-width='2.2'/>")
    for a, b in zip(xs[1:], ys[1:]):
        o.append(f"<circle cx='{X(a):.1f}' cy='{Y(b):.1f}' r='2.6' fill='#2a6fdb'/>")
    ip = int(np.argmax(ys))
    o.append(f"<circle cx='{X(xs[ip]):.1f}' cy='{Y(ys[ip]):.1f}' r='5' fill='none' stroke='#d9480f' stroke-width='2'/>"
             f"<text x='{X(xs[ip]) + 8:.1f}' y='{Y(ys[ip]) - 6:.1f}' fill='#d9480f'>peak {ys[ip]:.2f} cm</text>")
    o.append(f"<text x='{L}' y='{h - B - 6 - (h - T - B)}' fill='currentColor' fill-opacity='0.7'>dots = the 20 ms ticks averaged for the swing mean "
             f"({len(S)} airborne ticks); toe clearance peak {1000 * sw['toe_peak']:.1f} mm</text>")
    o.append('</svg>')
    return '\n'.join(o)


def plots(out, root, rows, sel, lanes, cfg):
    (out / 'plots').mkdir(parents=True, exist_ok=True)
    files = {}
    for fam in C16.PARENTS:
        ser = []
        for n in lanes:
            if cfg['lanes'][n]['parent'] != fam:
                continue
            sf = root / n / 'v16_state.json'
            if not sf.exists():
                continue
            st = json.loads(sf.read_text())
            C = st['checkpoints']
            xs = [c['steps'] / 1e6 for c in C]
            ys = [100 * min(c['nominal']['lift']['lift_mean_L'], c['nominal']['lift']['lift_mean_R']) for c in C]
            ser.append((f"{n} (target {100 * cfg['lanes'][n]['target_m']:.0f} cm): lower foot's mean ankle lift, DEV monitor", xs, ys, None))
        sv = F14._svg(ser, 'training steps (millions)', 'mean ankle lift, lower foot (cm)', f'Family {fam} ({FAM[fam]}): progression on DEV episodes', yr=(0, 5.2))
        if sv:
            (out / 'plots' / f'progress_{fam}.svg').write_text(sv)
            files[f'progress_{fam}'] = f'progress_{fam}.svg'
    return files


# ------------------------------------------------------------------ videos (synchronised side | front, ankle dots + live lift)
def _vjob(job):
    import mujoco
    import v9_video as V9V
    from PIL import Image
    import subprocess
    from env_v16 import V16Env
    V9V.VW, V9V.VH = 400, 300
    d = Path(job['out'])
    if (d / 'meta.json').exists():
        return d.name, 'cached'
    d.mkdir(parents=True, exist_ok=True)
    cfg = C16.load_config(job['cfg'])
    cal = C16.calib(job['cal'])
    runs = []
    for w in job['walkers']:
        x = E16.run({**job['episode'], 'name': w['name'], 'zip': w['zip'], 'who': w['who'], 'target_m': w['target_m'], 'cfg': job['cfg'], 'cal': job['cal'], 'capture': True})
        runs.append((w, x))
    env = V16Env(C16.cfg_d_for(cfg, job['walkers'][0]['who'], cal, training=False))
    views = V9V.Views(env.env.model)
    aj = env._aj
    COL = [(255, 210, 0), (255, 0, 210)]                                    # left = yellow, right = magenta
    fovy = math.radians(float(env.env.model.vis.global_.fovy))

    def dots(img, qpos):
        """2D overlay: project each TRUE ankle centre through the camera just used and draw a dot on top (never hidden)."""
        from PIL import Image, ImageDraw
        views.d.qpos[:] = qpos
        mujoco.mj_kinematics(views.m, views.d)
        c = views.cam
        az, el = math.radians(c.azimuth), math.radians(c.elevation)
        fwd = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
        eye = np.asarray(c.lookat, float) - c.distance * fwd
        right = np.cross(fwd, [0.0, 0.0, 1.0])
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        H, W = img.shape[:2]
        fpx = (H / 2) / math.tan(fovy / 2)
        im = Image.fromarray(img)
        dr = ImageDraw.Draw(im)
        for f in (0, 1):
            v = views.d.xanchor[aj[f]] - eye
            z = float(v @ fwd)
            if z <= 1e-3:
                continue
            u, w = W / 2 + fpx * float(v @ right) / z, H / 2 - fpx * float(v @ up) / z
            dr.ellipse([u - 5, w - 5, u + 5, w + 5], fill=COL[f], outline=(0, 0, 0), width=1)
        return np.asarray(im)

    def lift_at(x, t):
        tr = x['trace16'] or []
        if not tr:
            return None, None
        ts = np.array([a[0] for a in tr])
        k = int(np.searchsorted(ts, t, side='right') - 1)
        if k < 0:
            return None, None
        return tr[k][1], tr[k][2]

    tmax = max(x['capture']['t'][-1] for _, x in runs)
    fd = d / 'frames'
    fd.mkdir(exist_ok=True)
    times = np.arange(0.0, tmax + 1e-9, 1 / 30.0)
    for fi, t in enumerate(times):
        grid = []
        for i, (w, x) in enumerate(runs):
            cap = x['capture']
            k = int(np.clip(np.searchsorted(np.asarray(cap['t']), t, side='right') - 1, 0, len(cap['t']) - 1))
            hdg = float(x['trace9'][0]['yaw'])
            org = np.asarray(x['trace9'][0]['torso_xy'], float)
            ims = []
            for v in ('side', 'front'):
                im = views.render(np.asarray(cap['qpos'][k]), v, hdg, org)
                ims.append(dots(im, np.asarray(cap['qpos'][k])))
            lL, lR = lift_at(x, t)
            stop = x['stop'] and t >= x['stop_t'] - 1e-9
            lines = [(f"{w['label']}  t {t:4.2f} s", V9V.rgb(['#333333', '#2563eb', '#0f8a6a', '#b91c1c', '#9333ea'][i % 5])),
                     (f"L ankle (yellow dot): {'+%.1f cm above lift-off' % (100 * lL) if lL is not None else 'on the floor'}", (150, 120, 0)),
                     (f"R ankle (magenta dot): {'+%.1f cm above lift-off' % (100 * lR) if lR is not None else 'on the floor'}", (190, 0, 160))]
            if x['lift_mean_L'] == x['lift_mean_L']:
                lines.append((f"episode mean lift L/R {100 * x['lift_mean_L']:.2f}/{100 * x['lift_mean_R']:.2f} cm", (40, 40, 40)))
            if stop:
                lines.append((f"PROTECTIVE STOP: {x['stop']} at {x['stop_t']:.2f} s", (185, 28, 28)))
            if job['episode'].get('push') and any(abs(t - kk['t']) < 0.35 for kk in x.get('kicks', [])):
                lines.append(('PITCH KICK', (185, 28, 28)))
            ims[0] = V9V.text(ims[0], lines, size=10)
            grid.append(np.concatenate(ims, axis=1))
        g = np.concatenate(grid, axis=0)
        g = g[:g.shape[0] - g.shape[0] % 2, :g.shape[1] - g.shape[1] % 2]
        Image.fromarray(g).save(fd / f'f{fi:05d}.png')
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', '30', '-i', str(fd / 'f%05d.png'), '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '24',
                    str(d / 'walk_1x.mp4')], check=True)
    for p in fd.glob('*.png'):
        p.unlink()
    fd.rmdir()
    swings = {w['name']: [s for s in x['swings16'] if s['completed'] and s.get('samples')] for w, x in runs}
    (d / 'swings.json').write_text(json.dumps({'swings': swings, 'walkers': [w['label'] for w, _ in runs],
                                               'outcomes': {w['label']: {'travel_m': x['travel_m'], 'stop': x['stop'], 'lift_mean_L': x['lift_mean_L'], 'lift_mean_R': x['lift_mean_R']}
                                                            for w, x in runs}}, default=float) + '\n')
    (d / 'meta.json').write_text(json.dumps({'episode': job['episode'], 'walkers': [w['label'] for w, _ in runs]}, indent=1, default=float) + '\n')
    return d.name, 'rendered'


def videos(out, root, cfg, cal, rows, sel, workers):
    import multiprocessing as mp
    jobs = []
    for fam in C16.PARENTS:
        names = [f'PARENT_{fam}'] + sorted([n for n, s in sel.items() if s['family'] == fam and s['kind'] in ('best', 'final (no eligible checkpoint)')],
                                           key=lambda n: sel[n]['target_m'])
        if len(names) < 2:
            continue
        W = [{'name': n, 'zip': sel[n]['zip'], 'who': sel[n]['who'], 'target_m': sel[n]['target_m'], 'label': sel[n]['short']} for n in names]
        nom = sorted([r for r in rows if r['name'] == names[-1] and r['set'] == 'nominal' and r['placement'] == 'v7_cad' and r['grip'] == 'normal' and not r['stop']],
                     key=lambda r: r['seed'])
        if not nom:
            nom = sorted([r for r in rows if r['name'] == names[-1] and r['set'] == 'nominal'], key=lambda r: r['seed'])
        if nom:
            r0 = nom[0]
            jobs.append({'out': str(out / 'videos' / f'typical_{fam}'), 'cfg': str(root / 'config_used.json'), 'cal': str(root / 'calibration.json'), 'walkers': W, 'family': fam,
                         'episode': {k: r0[k] for k in ('seed', 'placement', 'grip', 'mu')} | {'push': None, 'set': 'video', 'cond': 'none'}})
        par = names[0]
        rob = {(r['cond'], r['placement'], r['seed']): r for r in rows if r['name'] == par and r['set'] == 'robust'}
        kids = {n: {(r['cond'], r['placement'], r['seed']): r for r in rows if r['name'] == n and r['set'] == 'robust'} for n in names[1:]}
        cands = [k for k in rob if rob[k]['balance_fail'] and all(k in kids[n] and not kids[n][k]['balance_fail'] for n in names[1:])]
        if not cands:
            cands = [k for k in rob if rob[k]['balance_fail'] and any(k in kids[n] and not kids[n][k]['balance_fail'] for n in names[1:])]
        if not cands:
            cands = sorted(rob, key=lambda k: -rob[k]['pitch_max_deg'])[:1]
        if cands:
            k = sorted(cands, key=lambda k: ('M2' not in k[0], k))[0]
            r0 = rob[k]
            cond = E16.robust_conditions(cfg, cal, 'full')[k[0]]
            jobs.append({'out': str(out / 'videos' / f'recovery_{fam}'), 'cfg': str(root / 'config_used.json'), 'cal': str(root / 'calibration.json'), 'walkers': W, 'family': fam,
                         'episode': {'seed': r0['seed'], 'placement': r0['placement'], 'grip': r0['grip'], 'mu': r0['mu'], 'push': cond, 'set': 'video', 'cond': k[0]}})
    with mp.get_context('spawn').Pool(max(1, min(workers, len(jobs)))) as P:
        for dn, s in P.imap_unordered(_vjob, jobs):
            print(f'[V16 video] {dn}: {s}', flush=True)
    return jobs


# ------------------------------------------------------------------ HTML
def rate(x):
    return f"{x['k']} ({100 * x['rate']:.1f}%)"


def cm(x, nd=2):
    return '-' if x is None or not np.isfinite(x) else f'{100 * x:.{nd}f}'


def mm(x):
    return '-' if x is None or not np.isfinite(x) else f'{1000 * x:.1f}'


def pctv(x):
    return '-' if x is None or not np.isfinite(x) else f'{100 * x:.0f}%'


def answer(res, sel, fam):
    F = res['five_vs_four'].get(fam)
    if not F:
        return f'<p>Family {fam}: the 4 cm or 5 cm walker is missing (see the lane status) - no comparison.</p>'
    a, b = F['five'], F['four']
    Ln, Lr = F['lower_lift_nominal'], F['lower_lift_robust']
    tr = F['travel_nominal']
    bn, brb = F['balance_fail_nominal'], F['balance_fail_robust']
    P = res['policies']
    pa, pb = P[a]['nominal']['lift'], P[b]['nominal']['lift']
    if Ln.get('n'):
        hi = Ln['diff_ci95'][0] > 0
        verdict = ('YES - consistently higher' if hi and Ln['share_a_higher'] >= 0.75 else 'higher on average but NOT consistently' if hi else
                   'NO - not measurably higher')
        txt = (f"<p><b>Family {fam} ({E(FAM[fam])}): {verdict}.</b> On the same {Ln['n']} unsupported held-out walks the 5 cm walker's lower foot averaged "
               f"{100 * Ln['a_mean']:.2f} cm of ankle lift vs {100 * Ln['b_mean']:.2f} cm for the 4 cm walker (difference {100 * Ln['diff_mean']:+.2f} cm, 95% CI "
               f"{100 * Ln['diff_ci95'][0]:+.2f} to {100 * Ln['diff_ci95'][1]:+.2f}; higher in {100 * Ln['share_a_higher']:.0f}% of the walks). Per foot L/R: "
               f"{cm(pa['lift_mean_L'])}/{cm(pa['lift_mean_R'])} cm vs {cm(pb['lift_mean_L'])}/{cm(pb['lift_mean_R'])} cm; swings meeting 4 cm "
               f"{pctv(pa['meet_at']['40']['L'])}/{pctv(pa['meet_at']['40']['R'])} vs {pctv(pb['meet_at']['40']['L'])}/{pctv(pb['meet_at']['40']['R'])}; meeting 5 cm "
               f"{pctv(pa['meet_at']['50']['L'])}/{pctv(pa['meet_at']['50']['R'])} vs {pctv(pb['meet_at']['50']['L'])}/{pctv(pb['meet_at']['50']['R'])}.")
        if Lr.get('n'):
            txt += f" Under matched pitch kicks: {100 * Lr['a_mean']:.2f} vs {100 * Lr['b_mean']:.2f} cm."
        txt += '</p>'
    else:
        txt = f'<p>Family {fam}: no paired completed swings to compare.</p>'
    cost = (f"<p><b>What the extra centimetre costs:</b> balance failures (falls + tilt / rotation stops) unsupported {bn['child_k']}/{bn['n']} vs {bn['parent_k']}/{bn['n']} "
            f"(5 cm vs 4 cm, difference 95% CI {100 * bn['diff_ci95'][0]:+.1f} to {100 * bn['diff_ci95'][1]:+.1f} points), with pitch kicks {brb['child_k']}/{brb['n']} vs "
            f"{brb['parent_k']}/{brb['n']} (CI {100 * brb['diff_ci95'][0]:+.1f} to {100 * brb['diff_ci95'][1]:+.1f}); forward travel in 15 s "
            f"{tr['a_mean']:.3f} vs {tr['b_mean']:.3f} m (difference {tr['diff_mean']:+.3f} m, CI {tr['diff_ci95'][0]:+.3f} to {tr['diff_ci95'][1]:+.3f}).</p>") if tr.get('n') and 'diff_ci95' in bn and 'diff_ci95' in brb else ''
    return txt + cost


E = html.escape


def gallery(out, root, cfg, cal, sel, res, files, vjobs, lanes):
    st = res['policies']
    fz = json.loads((root / 'feasibility.json').read_text()) if (root / 'feasibility.json').exists() else None
    pl = json.loads((root / 'parents_lift.json').read_text()) if (root / 'parents_lift.json').exists() else {}
    L = [f"<!doctype html><html><head><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'><title>V16 Ankle Lift</title>",
         "<style>:root{--bg:#fbfbfa;--fg:#1d1d1b;--mut:#6b6b66;--line:#dcdcd6;--hi:#e8f3ea;--warn:#9a4a00}"
         "@media (prefers-color-scheme:dark){:root{--bg:#181817;--fg:#ececea;--mut:#a3a39d;--line:#3a3a37;--hi:#1f3324;--warn:#f0a050}}"
         "body{background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,sans-serif;max-width:1400px;margin:auto;padding:16px}table{border-collapse:collapse;width:100%;font-size:12px;margin:8px 0}"
         "td,th{border-top:1px solid var(--line);padding:3px 5px;text-align:right;vertical-align:top;white-space:nowrap}td:first-child,th:first-child{text-align:left;white-space:normal}"
         ".mut{color:var(--mut)}.hi{background:var(--hi)}.warn{color:var(--warn)}video{width:100%;max-width:820px;display:block;margin:6px 0}section{margin:24px 0}"
         ".scroll{overflow-x:auto}</style></head><body>"]
    L.append(f"<h1>V16 mean ankle lift: 4 cm vs 5 cm</h1><p class=mut>Run {E(root.name)} | built {time.strftime('%Y-%m-%d %H:%M')} | SIMULATION ONLY | 1.76 kg, both covers, "
             "50 Hz controller, 15 s Pi profile to 0.025 m/s, current actuator limits and stop rules, zero simulation-only lift | fresh held-out FINAL seeds (never used "
             "for any choice) | every attempted episode counts.</p>")
    L.append(f"<p><b>Primary metric.</b> {E(cfg['lift']['metric'])} <b>Completed swing:</b> {E(cfg['lift']['completed'])}</p>")
    # practical answer first
    L.append("<section><h2>Does the 5 cm walker step consistently higher than the 4 cm walker, and what does it cost?</h2>")
    for fam in C16.PARENTS:
        L.append(answer(res, sel, fam))
    if fz:
        s = fz['static']['feet']
        L.append(f"<p class=warn><b>Feasibility (preflight, before training):</b> with the existing joint limits and action authority (+-0.25 rad residual around the reference) "
                 f"the highest possible swing-mean ankle lift is {s['L']['mean_over_swing_bound_mm'] / 10:.1f} cm left / {s['R']['mean_over_swing_bound_mm'] / 10:.1f} cm right "
                 f"(static kinematic ceiling: torso level, no servo lag, no balance), with an instantaneous maximum of {s['L']['max_ankle_lift_mm'] / 10:.1f} / "
                 f"{s['R']['max_ankle_lift_mm'] / 10:.1f} cm. The 5 cm target (and the 4 cm target) is therefore above what these limits allow; the best value achieved is "
                 f"reported in the table. A scripted lift on top of the parents under the real timing reached {fz['5cm']['best_lower_foot_mean_cm']} cm (lower foot).</p>")
    L.append("</section>")
    # the one table
    L.append("<section><h2>Comparison (held-out; per foot = completed swings only)</h2><p class=mut>Mean ankle lift = average over completed swings of each swing's mean "
             "lift above its lift-off reference (primary); typical peak = average of the per-swing peaks; meeting target = share of completed swings whose mean >= the "
             "walker's target (parents: shown at 3 / 4 / 5 cm); L-R = paired successive left and right completed swings (signed mean, + = left higher | mean "
             "absolute); falls = fell / 3 BW break; protective stops = every protective stop (tilt, rotation, heading, fall); drift = mean |cross-track| / final "
             "|cross-track| (mm) and mean |heading error| (deg).</p><div class=scroll><table>"
             "<tr><th>walker</th><th>set</th><th>episodes</th><th>target cm</th><th>mean ankle lift L / R cm</th><th>typical peak L / R cm</th><th>meeting target L / R</th>"
             "<th>L-R signed / abs cm</th><th>toe clearance peak L / R mm</th><th>completed swings</th><th>scrapes</th><th>swing s L / R</th><th>falls</th><th>protective stops</th>"
             "<th>distance m</th><th>drift mm (mean / final), heading deg</th></tr>")
    order = sorted(sel, key=lambda n: (sel[n]['family'], sel[n]['target_m'] or 0, sel[n]['kind'] != 'parent', sel[n]['kind']))
    for n in order:
        s = sel[n]
        for setn in ('nominal', 'robust'):
            v = st[n][setn]
            lf = v['lift']
            H = s['target_m']
            if H:
                mt = lf['meet_at'].get(str(int(round(1000 * H))), {})
                meet = f"{pctv(mt.get('L'))} / {pctv(mt.get('R'))}"
            else:
                meet = ' | '.join(f"{c} cm {pctv(lf['meet_at'][str(10 * c)]['L'])}/{pctv(lf['meet_at'][str(10 * c)]['R'])}" for c in (3, 4, 5))
            cls = ' class=hi' if s['kind'] == 'best' else ''
            L.append(f"<tr{cls}><td>{E(s['label'])}</td><td>{'unsupported' if setn == 'nominal' else 'pitch kicks'}</td><td>{v['n']}</td><td>{'-' if not H else f'{100 * H:.0f}'}</td>"
                     f"<td><b>{cm(lf['lift_mean_L'])} / {cm(lf['lift_mean_R'])}</b></td><td>{cm(lf['lift_peak_L'])} / {cm(lf['lift_peak_R'])}</td><td>{meet}</td>"
                     f"<td>{cm(lf['pair_diff_LR'])} / {cm(lf['pair_absdiff'])}</td><td>{mm(lf['toe_peak_L'])} / {mm(lf['toe_peak_R'])}</td>"
                     f"<td>{pctv(lf['completed_share'])} ({lf['n_L'] + lf['n_R']})</td>"
                     f"<td>{lf['scrape_swings']}</td><td>{lf['dur_L']:.3f} / {lf['dur_R']:.3f}</td><td>{rate(v['fall'])}</td><td>{v['protective']['k']} ({100 * v['protective']['k'] / max(v['n'], 1):.0f}%)</td>"
                     f"<td>{v['travel_m']:.3f}</td><td>{1000 * v['abs_xt_mean_m']:.0f} / {1000 * v['xt_final_abs_m']:.0f}, {v['head_absmean_deg']:.1f}</td></tr>")
    L.append("</table></div>")
    L.append("<h3>Each walker vs its own unchanged parent (paired, same episodes)</h3><div class=scroll><table><tr><th>walker</th><th>balance failures all</th>"
             "<th>unsupported</th><th>pitch kicks</th><th>falls all</th><th>distance (unsupported) child vs parent m</th><th>lower-foot lift child vs parent cm</th></tr>")
    for n in order:
        if n not in res['paired_parent']:
            continue
        x = res['paired_parent'][n]
        f = lambda q: f"{q['child_k']}/{q['n']} vs {q['parent_k']}/{q['n']}"     # noqa: E731
        t, lq = x['travel_nominal'], x['lower_lift_nominal']
        L.append(f"<tr><td>{E(sel[n]['label'])}</td><td>{f(x['balance_fail_all'])}</td><td>{f(x['balance_fail_nominal'])}</td><td>{f(x['balance_fail_robust'])}</td><td>{f(x['fall_all'])}</td>"
                 f"<td>{t.get('a_mean', float('nan')):.3f} vs {t.get('b_mean', float('nan')):.3f}</td><td>{cm(lq.get('a_mean'))} vs {cm(lq.get('b_mean'))}</td></tr>")
    L.append("</table></div></section>")
    # annotated swing
    L.append("<section><h2>What is measured: one annotated swing</h2>")
    shown = 0
    for j in vjobs:
        if not Path(j['out'], 'swings.json').exists() or not Path(j['out']).name.startswith('typical'):
            continue
        sj = json.loads(Path(j['out'], 'swings.json').read_text())
        names = [w['name'] for w in j['walkers']]
        for nm in (names[-1], names[0]):
            S = sj['swings'].get(nm) or []
            S = [x for x in S if x['t_lo'] >= 4.0] or S
            if not S:
                continue
            med = float(np.median([x['mean'] for x in S]))
            sw = min(S, key=lambda x: abs(x['mean'] - med))
            H = sel[nm]['target_m']
            L.append(swing_svg(sw, f"{sel[nm]['label']}: {'left' if sw['foot'] == 0 else 'right'} foot swing at t = {sw['t_lo']:.2f} s (typical: its mean is the "
                                   f"median of this walk's completed swings)", H))
            shown += 1
    if not shown:
        L.append('<p class=mut>no captured swing available</p>')
    L.append("</section>")
    # videos
    L.append("<section><h2>Videos (same episode for every walker; synchronised side | front, real time)</h2><p class=mut>Yellow dot = left ankle centre, magenta dot = right "
             "ankle centre (drawn on top of the image at the ankle joint centre's projected position, so the foot never hides it); the text shows each ankle's live lift above its lift-off reference in cm while that foot is airborne.</p>")
    for j in vjobs:
        nm = Path(j['out']).name
        kind = 'Typical walk (unsupported)' if nm.startswith('typical') else f"Difficult recovery (pitch kick {E(j['episode'].get('cond', ''))})"
        L.append(f"<h3>Family {j['family']} ({E(FAM[j['family']])}): {kind}</h3><p class=mut>rows top to bottom: {E(' | '.join(w['label'] for w in j['walkers']))}</p>"
                 f"<video controls muted src='videos/{nm}/walk_1x.mp4'></video>")
    L.append("</section>")
    # progression + lanes
    L.append("<section><h2>Training progression and budget</h2>")
    for k in ('progress_B', 'progress_A'):
        if k in files:
            L.append((out / 'plots' / files[k]).read_text())
    L.append("<div class=scroll><table><tr><th>lane</th><th>steps</th><th>DEV-best</th><th>final</th><th>block decisions</th><th>why it stopped</th></tr>")
    for n in lanes:
        dn = json.loads((root / n / 'DONE.json').read_text()) if (root / n / 'DONE.json').exists() else {}
        dec = '; '.join(f"{d['block_end'] // 1000000}M: {'extend' if d['extend'] else 'stop'}" + (f" (gain {d['gain']:+.3f})" if d.get('gain') is not None else '') for d in dn.get('decisions', []))
        L.append(f"<tr><td>{n}</td><td>{dn.get('steps', '-'):,}</td><td>{E(str((dn.get('best') or {}).get('checkpoint')))}</td><td>{E(str(dn.get('final')))}</td><td>{E(dec)}</td>"
                 f"<td>{E(str(dn.get('why_stopped', 'incomplete')))}</td></tr>" if dn else f"<tr><td>{n}</td><td colspan=5>incomplete or flagged</td></tr>")
    L.append("</table></div></section>")
    # parents + feasibility details
    L.append("<section><h2>The 3 cm comparison: unchanged parents with this definition (REF seeds)</h2><div class=scroll><table><tr><th>parent</th><th>mean ankle lift L / R cm</th>"
             "<th>typical peak L / R cm</th><th>toe clearance peak L / R mm</th><th>completed share</th></tr>")
    for k, v in pl.items():
        L.append(f"<tr><td>{E(v['label'])}</td><td>{cm(v['lift_mean_L'])} / {cm(v['lift_mean_R'])}</td><td>{cm(v['lift_peak_L'])} / {cm(v['lift_peak_R'])}</td>"
                 f"<td>{1000 * v['toe_peak_L']:.1f} / {1000 * v['toe_peak_R']:.1f}</td><td>{pctv(v['completed_share'])}</td></tr>")
    r3 = cal.get('reference_3cm', {})
    L.append(f"</table></div><p class=mut>{E(str(r3.get('rule')))}: {E(json.dumps(r3.get('parents_about_3cm')))} -> matched 3 cm reference "
             f"{'TRAINED (B_3cm)' if r3.get('train_B_3cm') else 'not needed'}. The earlier V13 / V14 figures were toe clearance (peak of the lowest toe point), not ankle lift.</p>")
    if fz:
        L.append("<h3>Feasibility details</h3><div class=scroll><table><tr><th>probe (parent, scripted lift L, lead)</th><th>episodes</th><th>stops</th><th>mean ankle lift L / R cm</th>"
                 "<th>lower foot cm</th><th>completed</th><th>meets 5 cm L / R</th></tr>")
        for k, v in fz['dynamic'].items():
            L.append(f"<tr><td>{E(k)}</td><td>{v['episodes']}</td><td>{E(', '.join(v['stops']) or '-')}</td><td>{v['mean_ankle_lift_cm_L_R'][0]:.2f} / {v['mean_ankle_lift_cm_L_R'][1]:.2f}</td>"
                     f"<td>{v['lower_foot_mean_cm']:.2f}</td><td>{pctv(v['completed_share'])}</td><td>{pctv(v['meets_5cm_L_R'][0])} / {pctv(v['meets_5cm_L_R'][1])}</td></tr>")
        L.append(f"</table></div><p class=mut>{E(fz['note'])} {E(fz['static']['note'])}</p>")
    L.append(f"<p class=mut>Open: <code>open {out / 'index.html'}</code></p></body></html>")
    (out / 'index.html').write_text('\n'.join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--workers', type=int, default=9)
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--out', default='gallery')
    a = ap.parse_args()
    root = C16.RUNS / a.run
    cfg = C16.load_config(root / 'config_used.json')
    cal = C16.calib(root / 'calibration.json')
    lanes = json.loads((root / 'budget.json').read_text())['active_lanes'] if (root / 'budget.json').exists() else C16.active_lanes(cfg, cal)
    out = root / a.out
    out.mkdir(parents=True, exist_ok=True)
    sel = select(root, cfg, lanes)
    (out / 'selected.json').write_text(json.dumps(sel, indent=1) + '\n')
    rows = evaluate(root, cfg, cal, sel, a.quick, a.workers)
    (out / 'rows.json').write_text(json.dumps([{k: v for k, v in r.items() if k not in ('pitch_trace',)} for r in rows], default=float) + '\n')
    res = analyse(rows, sel, cfg)
    (out / 'report.json').write_text(json.dumps(res, indent=1, default=float) + '\n')
    files = plots(out, root, rows, sel, lanes, cfg)
    vj = videos(out, root, cfg, cal, rows, sel, a.workers)
    gallery(out, root, cfg, cal, sel, res, files, vj, lanes)
    print(f'[V16 final] done -> open {out / "index.html"}', flush=True)


if __name__ == '__main__':
    main()
