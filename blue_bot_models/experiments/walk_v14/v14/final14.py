#!/usr/bin/env python3
"""V14 morning snapshot / final gallery (SIMULATION ONLY).

    .venv/bin/python experiments/walk_v14/v14/final14.py --run <RUN_ID> --mode snapshot|final [--workers N] [--quick]

Policies: both unchanged parents; per lane the DEV-best checkpoint (snapshot: labelled with its checkpoint and step count, training may still be
running) and, in the final, the final checkpoint; Lane B also every saved milestone winner. Matched held-out episodes (snapshot: SNAP seeds;
final: FINAL seeds - never used for any choice): NOMINAL (seeds x 2 cover placements x low / normal grips, 15 s at 0.025 m/s, 1.76 kg) and
ROBUST (seeds x 2 placements x normal grip x forward kicks M1 / M2 at 4 gait phases + backward M1 at 2 phases). Every attempted episode
counts. Outputs <run>/snapshot/ or <run>/gallery/: index.html, report.json, rows.json, plots/, videos/.
"""
import argparse
import glob
import html
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common14 as C14  # noqa: E402
import eval14 as E14  # noqa: E402

LBL = {'A_straight': 'Lane A (from V13 CL straight 4000k)', 'B_clearance': 'Lane B (from V13 CL clearance 3500k)'}


def select(root, cfg, mode):
    sel = {}
    for ln in C14.LANES:
        sel[f'PARENT_{ln}'] = {'zip': str(C14.parent_stem(cfg, ln)) + '.zip', 'lane': ln, 'kind': 'parent', 'label': cfg['lanes'][ln]['label'] + ' (unchanged parent)',
                               'steps': 0, 'checkpoint': 'parent'}
        d = root / ln
        st = json.loads((d / 'v14_state.json').read_text()) if (d / 'v14_state.json').exists() else {}
        best = st.get('best')
        if best:
            sel[f'BEST_{ln}'] = {'zip': str(d / 'checkpoints' / best['checkpoint']) + '.zip', 'lane': ln, 'kind': 'best', 'checkpoint': best['checkpoint'], 'steps': best['steps'],
                                 'label': f"{ln} DEV-best {best['checkpoint']} ({best['steps']:,} steps)"}
        elif st.get('checkpoints'):
            last = [c for c in st['checkpoints'] if c['steps'] > 0]
            if last:
                c = last[-1]
                sel[f'LATEST_{ln}'] = {'zip': str(d / 'checkpoints' / c['checkpoint']) + '.zip', 'lane': ln, 'kind': 'latest (no eligible checkpoint yet)',
                                       'checkpoint': c['checkpoint'], 'steps': c['steps'], 'label': f"{ln} latest {c['checkpoint']} ({c['steps']:,} steps; none eligible yet)"}
        if mode == 'final' and (d / 'DONE.json').exists():
            fin = json.loads((d / 'DONE.json').read_text()).get('final')
            if fin and (not best or fin != best['checkpoint']):
                n = int(fin.split('_')[1][:-1]) * 1000
                sel[f'FINAL_{ln}'] = {'zip': str(d / 'checkpoints' / fin) + '.zip', 'lane': ln, 'kind': 'final', 'checkpoint': fin, 'steps': n,
                                      'label': f"{ln} final {fin} ({n:,} steps)"}
        for mf in sorted(glob.glob(str(d / 'milestones' / '*' / 'milestone.json'))):
            m = json.loads(Path(mf).read_text())
            tag = Path(mf).parent.name
            sel[f'MS_{tag}'] = {'zip': str(Path(mf).parent / m['best_checkpoint']) + '.zip', 'lane': ln, 'kind': 'milestone', 'checkpoint': m['best_checkpoint'],
                                'steps': m['best_steps'], 'train_target_mm': m['train_target_mm'], 'dev_reliable_mm': m['measured_reliable_mm'], 'milestone_dir': str(Path(mf).parent),
                                'label': f"milestone {tag}: {m['best_checkpoint']} ({m['best_steps']:,} steps) - trained toward {m['train_target_mm']} mm"}
    return sel


def evaluate(root, cfg, cal, sel, mode, quick, workers):
    E = cfg['eval'][mode if mode == 'final' else 'snapshot']
    blk = 'FINAL' if mode == 'final' else 'SNAP'
    nn, nr = (2, 1) if quick else (E['nominal_seeds'], E['robust_seeds'])
    pols = {n: (s['zip'], s['lane']) for n, s in sel.items()}
    cp = str(root / 'calibration.json')
    T = E14.tasks(pols, E14.GRIPS, E14.seeds(cfg, blk, nn), 15.0, cfg, set_name='nominal', cal=cp)
    conds = E14.robust_conditions(cfg, cal, 'full')
    if quick:
        conds = dict(list(conds.items())[:2])
    T += E14.tasks(pols, ('normal',), E14.seeds(cfg, blk, nr), 15.0, cfg, pushes=conds, set_name='robust', cal=cp)
    print(f'[V14 {mode}] {len(T)} episodes ({len(sel)} policies)', flush=True)
    P = E14.pool(workers)
    rows = []
    for i, r in enumerate(P.imap_unordered(E14.run, T, chunksize=2)):
        rows.append(r)
        if (i + 1) % 200 == 0:
            print(f'[V14 {mode}] {i + 1}/{len(T)}', flush=True)
    P.close()
    return rows


def analyse(rows, sel, cfg):
    res = {'policies': {}, 'paired': {}}
    for n, s in sel.items():
        res['policies'][n] = {'meta': s, **{st: E14.summarize(rows, n, st) for st in ('nominal', 'robust')}, 'all': E14.summarize(rows, n)}
    for n, s in sel.items():
        if s['kind'] == 'parent':
            continue
        p = f"PARENT_{s['lane']}"
        res['paired'][n] = {f'{key}_{st}': E14.paired_rate(rows, n, p, key, None if st == 'all' else st)
                            for key in ('balance_fail', 'fall') for st in ('nominal', 'robust', 'all')}
        res['paired'][n]['moving_completion_all'] = E14.paired_rate(rows, n, p, 'moving_completion')
    # Lane B: highest reliable clearance and best overall (held-out)
    S = cfg['select']
    B = {n: v for n, v in res['policies'].items() if v['meta']['lane'] == 'B_clearance'}
    if B:
        rel = max(B, key=lambda n: (B[n]['nominal']['reliable_mm'], -B[n]['all']['balance_fail']['rate']))
        def overall(n):                                                         # noqa: E306
            v = B[n]
            bq = 1 - (0.4 * v['nominal']['balance_fail']['rate'] + 0.6 * v['robust']['balance_fail']['rate'])
            mv = v['all']['moving_completion']['rate']
            oq = 0.5 * min(1, v['nominal']['reliable_mm'] / 40) + 0.5 * min(1, v['nominal']['weak_toe_completed_mm'] / 40)
            return S['w_balance'] * bq + S['w_moving'] * mv + S['w_objective'] * oq
        res['B_highest_reliable'] = {'policy': rel, 'reliable_mm': B[rel]['nominal']['reliable_mm']}
        res['B_best_overall'] = {'policy': max(B, key=overall), 'score': overall(max(B, key=overall)), 'scores': {n: overall(n) for n in B}}
    return res


# ------------------------------------------------------------------ plots
def _svg(series, xlab, ylab, title, hline=None, hlab='', xr=None, yr=None, w=820, h=300):
    """dependency-free line chart: series = [(label, xs, ys, (lo, hi) or None)]"""
    import html as H
    pal = ['#2a6fdb', '#d9480f', '#2b8a3e', '#7048e8', '#c2255c', '#0b7285', '#e67700', '#5c940d', '#862e9c', '#495057']
    xs_all = [x for _, xs, _, _ in series for x in xs]
    ys_all = [y for _, _, ys, b in series for y in list(ys) + (list(b[0]) + list(b[1]) if b else []) if np.isfinite(y)]
    if not xs_all or not ys_all:
        return ''
    x0, x1 = xr or (min(xs_all), max(xs_all))
    y0, y1 = yr or (min(ys_all + ([hline] if hline is not None else [])), max(ys_all + ([hline] if hline is not None else [])))
    if y1 - y0 < 1e-9:
        y1 = y0 + 1
    L, R, T, B = 52, 12, 26, 38
    X = lambda x: L + (x - x0) / max(x1 - x0, 1e-9) * (w - L - R)          # noqa: E731
    Y = lambda y: h - B - (y - y0) / (y1 - y0) * (h - T - B)               # noqa: E731
    o = [f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {w} {h + 18 * len(series)}' width='100%' style='max-width:{w}px;font:11px system-ui'>",
         f"<text x='{L}' y='16' fill='currentColor'>{H.escape(title)}</text>"]
    for k in range(6):
        yv = y0 + k * (y1 - y0) / 5
        o.append(f"<line x1='{L}' x2='{w - R}' y1='{Y(yv):.1f}' y2='{Y(yv):.1f}' stroke='currentColor' stroke-opacity='0.12'/>"
                 f"<text x='{L - 6}' y='{Y(yv) + 4:.1f}' text-anchor='end' fill='currentColor' fill-opacity='0.7'>{yv:.1f}</text>")
        xv = x0 + k * (x1 - x0) / 5
        o.append(f"<text x='{X(xv):.1f}' y='{h - B + 14}' text-anchor='middle' fill='currentColor' fill-opacity='0.7'>{xv:.1f}</text>")
    o.append(f"<text x='{(L + w - R) / 2}' y='{h - 6}' text-anchor='middle' fill='currentColor'>{H.escape(xlab)}</text>"
             f"<text x='12' y='{(T + h - B) / 2}' transform='rotate(-90 12 {(T + h - B) / 2})' text-anchor='middle' fill='currentColor'>{H.escape(ylab)}</text>")
    if hline is not None:
        o.append(f"<line x1='{L}' x2='{w - R}' y1='{Y(hline):.1f}' y2='{Y(hline):.1f}' stroke='#e03131' stroke-dasharray='5 4'/>"
                 f"<text x='{w - R - 4}' y='{Y(hline) - 4:.1f}' text-anchor='end' fill='#e03131'>{H.escape(hlab)}</text>")
    for i, (lab, xs, ys, band) in enumerate(series):
        c = pal[i % len(pal)]
        if band:
            pts = [(X(x), Y(y)) for x, y in zip(xs, band[1]) if np.isfinite(y)] + [(X(x), Y(y)) for x, y in reversed(list(zip(xs, band[0]))) if np.isfinite(y)]
            o.append(f"<polygon points='{' '.join(f'{a:.1f},{b:.1f}' for a, b in pts)}' fill='{c}' fill-opacity='0.13' stroke='none'/>")
        pts = [(X(x), Y(y)) for x, y in zip(xs, ys) if np.isfinite(y)]
        o.append(f"<polyline points='{' '.join(f'{a:.1f},{b:.1f}' for a, b in pts)}' fill='none' stroke='{c}' stroke-width='2'/>")
        o.append(f"<rect x='{L}' y='{h + 4 + 18 * i}' width='14' height='3' fill='{c}'/><text x='{L + 20}' y='{h + 9 + 18 * i}' fill='currentColor'>{H.escape(lab[:110])}</text>")
    o.append('</svg>')
    return '\n'.join(o)


def plots(out, rows, sel, res):
    (out / 'plots').mkdir(parents=True, exist_ok=True)
    files = {}
    grid = np.arange(0, 15.01, 0.1)
    for ln in C14.LANES:
        names = [n for n, s in sel.items() if s['lane'] == ln and s['kind'] in ('parent', 'best', 'final', 'latest (no eligible checkpoint yet)')]
        ser = []
        for n in names:
            M = []
            for r in rows:
                if r['name'] == n and r['set'] == 'nominal' and r['pitch_trace']:
                    t, p = np.array(r['pitch_trace']).T
                    M.append(np.interp(grid, t, p, right=np.nan))
            if M:
                M = np.array(M)
                with np.errstate(all='ignore'):
                    ser.append((f"{sel[n]['label']} (mean; band p10-p90)", grid, np.nanmean(M, 0), (np.nanpercentile(M, 10, 0), np.nanpercentile(M, 90, 0))))
        sv = _svg(ser, 'time (s)', 'forward pitch (deg, + nose down)', f'{LBL[ln]}: forward pitch over time, nominal held-out episodes', hline=15.0,
                  hlab='tilt stop 15 deg', xr=(0, 15))
        if sv:
            (out / 'plots' / f'pitch_{ln}.svg').write_text(sv)
            files[f'pitch_{ln}'] = f'pitch_{ln}.svg'
    B = [n for n, s in sel.items() if s['lane'] == 'B_clearance']
    for foot in ('L', 'R'):
        ser = []
        for n in B:
            hr = res['policies'][n]['nominal']['hit_rate']
            mk = sorted(int(x) for x in hr)
            ser.append((sel[n]['label'], mk, [hr[str(m)][foot] for m in mk], None))
        sv = _svg(ser, 'toe clearance mark (mm)', 'share of completed steps', f'Lane B, {foot} foot: share of completed forward steps clearing each height (held-out nominal)',
                  hline=0.8, hlab='80 % criterion', yr=(0, 1))
        if sv:
            (out / 'plots' / f'B_hits_{foot}.svg').write_text(sv)
            files[f'B_hits_{foot}'] = f'B_hits_{foot}.svg'
    return files


# ------------------------------------------------------------------ videos
def _vjob(job):
    import v11_video as VV
    import v9_video as V9V
    from env_v14 import V14Env
    V9V.VW, V9V.VH = 400, 300
    d = Path(job['out'])
    if (d / 'meta.json').exists():
        return d.name, 'cached'
    d.mkdir(parents=True, exist_ok=True)
    cfg = C14.load_config(Path(job['cal']).parent / 'config_used.json')
    runs, labels = {}, []
    for w in job['walkers']:
        x = E14.run({**job['episode'], 'name': w['name'], 'zip': w['zip'], 'lane': w['lane'], 'cal': job['cal'], 'capture': True})
        stop = f" STOP {x['stop']} {x['stop_t']:.1f}s" if x['stop'] else ''
        lab = f"{w['label']} | {x['travel_m']:.2f} m | pitch max {x['pitch_max_deg']:.1f}{stop}"
        runs[lab] = x
        labels.append(lab)
    env = V14Env(C14.cfg_d_for(cfg, job['walkers'][0]['lane'], C14.calib(job['cal']), training=False, scorer_lane=None))
    views = V9V.Views(env.env.model)
    tmax = max(runs[w]['capture']['t'][-1] for w in labels)
    VV.render(labels, runs, views, d, 'walk_1x', np.arange(0.0, tmax + 1e-9, 1 / 30.0), ('side', 'front'))
    (d / 'meta.json').write_text(json.dumps({'episode': {k: v for k, v in job['episode'].items()}, 'walkers': labels}, indent=1, default=float) + '\n')
    return d.name, 'rendered'


def videos(out, root, cfg, rows, sel, workers):
    import multiprocessing as mp
    cp = str(root / 'calibration.json')
    jobs = []
    for ln in C14.LANES:
        child = next((n for k in ('best', 'final', 'latest (no eligible checkpoint yet)') for n, s in sel.items() if s['lane'] == ln and s['kind'] == k), None)
        if child is None:
            continue
        par = f'PARENT_{ln}'
        W = [{'name': n, 'zip': sel[n]['zip'], 'lane': ln, 'label': sel[n]['label']} for n in (par, child)]
        nom = sorted([r for r in rows if r['name'] == par and r['set'] == 'nominal' and r['placement'] == 'v7_cad' and r['grip'] == 'normal'], key=lambda r: r['seed'])
        if nom:
            r0 = nom[0]
            jobs.append({'out': str(out / 'videos' / f'typical_{ln}'), 'cal': cp, 'walkers': W,
                         'episode': {k: r0[k] for k in ('seed', 'placement', 'grip', 'mu')} | {'seconds': 15.0, 'push': None, 'set': 'video', 'cond': 'none'}})
        rob = {(r['cond'], r['placement'], r['seed']): r for r in rows if r['name'] == par and r['set'] == 'robust'}
        robc = {(r['cond'], r['placement'], r['seed']): r for r in rows if r['name'] == child and r['set'] == 'robust'}
        cands = [k for k in rob if k in robc and rob[k]['balance_fail'] and not robc[k]['balance_fail']]
        if not cands:
            cands = sorted(robc, key=lambda k: -robc[k]['pitch_max_deg'])[:1]
        if cands:
            k = sorted(cands, key=lambda k: ('M2' not in k[0], k))[0]
            r0 = robc[k]
            cond = E14.robust_conditions(cfg, C14.calib(cp), 'full')[k[0]]
            jobs.append({'out': str(out / 'videos' / f'recovery_{ln}'), 'cal': cp, 'walkers': W,
                         'episode': {'seed': r0['seed'], 'placement': r0['placement'], 'grip': r0['grip'], 'mu': r0['mu'], 'seconds': 15.0, 'push': cond, 'set': 'video',
                                     'cond': k[0]}})
    with mp.get_context('spawn').Pool(min(workers, len(jobs) or 1)) as P:
        for d, s in P.imap_unordered(_vjob, jobs):
            print(f'[V14 video] {d}: {s}', flush=True)
    return jobs


# ------------------------------------------------------------------ HTML
def pct(c):
    return f"{c['k']}/{c['n'] if 'n' in c else ''}"


def rate(x):
    return f"{x['k']} ({100 * x['rate']:.1f}%, 95% CI {100 * x['ci95'][0]:.0f}-{100 * x['ci95'][1]:.0f}%)"


def gallery(out, root, cfg, cal, sel, res, files, vjobs, mode, status):
    E = html.escape
    st = res['policies']
    L = [f"<!doctype html><html><head><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'><title>V14 {'Snapshot' if mode == 'snapshot' else 'Gallery'}</title>",
         "<style>:root{--bg:#fbfbfa;--fg:#1d1d1b;--mut:#6b6b66;--line:#dcdcd6;--card:#fff;--hi:#e8f3ea;--warn:#9a4a00}"
         "@media (prefers-color-scheme:dark){:root{--bg:#181817;--fg:#ececea;--mut:#a3a39d;--line:#3a3a37;--card:#222220;--hi:#1f3324;--warn:#f0a050}}"
         "body{background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,sans-serif;max-width:1300px;margin:auto;padding:16px}table{border-collapse:collapse;width:100%;font-size:12.5px;margin:8px 0}"
         "td,th{border-top:1px solid var(--line);padding:3px 5px;text-align:right;vertical-align:top}td:first-child,th:first-child{text-align:left}.mut{color:var(--mut)}.hi{background:var(--hi)}"
         ".warn{color:var(--warn)}video{width:100%;max-width:820px;display:block;margin:6px 0}img{max-width:100%}section{margin:22px 0}.scroll{overflow-x:auto}</style></head><body>"]
    title = 'V14 morning snapshot' if mode == 'snapshot' else 'V14 final gallery'
    L.append(f"<h1>{title}</h1><p class=mut>Run {E(root.name)} | built {time.strftime('%Y-%m-%d %H:%M')} | SIMULATION ONLY | 1.76 kg, both covers, 50 Hz controller, "
             f"Pi profile 15 s ramping to 0.025 m/s, existing stop rules | held-out seeds: {'SNAP' if mode == 'snapshot' else 'FINAL'} block (never used for any choice)</p>")
    if status:
        L.append(f"<p><b>Training status:</b> {E(status)}</p>")
    L.append("<p class=mut>Outcome classes: <b>fall</b> = fell or 3 BW break; <b>balance stop</b> = protective tilt (15 deg) or rotation (3 rad/s) stop - on the robot this releases "
             "torque and the robot drops unless caught; <b>balance failure</b> = fall + balance stop; <b>heading stop</b> = 20 deg heading protection; "
             "<b>moving completion</b> = 15 s without a stop AND travel >= 0.5 x the commanded distance. Rates carry Wilson 95% intervals; child-vs-parent changes are paired "
             "on identical episodes with bootstrap intervals.</p>")
    for ln in C14.LANES:
        names = [n for n, s in sel.items() if s['lane'] == ln]
        L.append(f"<section><h2>{E(LBL[ln])}</h2>")
        if ln == 'A_straight':
            L.append(f"<p class=mut>Physical parent (2026-12-04): {E(cfg['lanes'][ln]['physical'])}</p>")
        L.append("<div class=scroll><table><tr><th>policy</th><th>set</th><th>episodes</th><th>falls</th><th>balance stops (by reason)</th><th>heading stops</th>"
                 "<th>moving completions</th><th>distance m</th><th>pitch max / mean deg</th><th>toe on completed steps L / R mm</th><th>reliable mm (both feet &ge;80%)</th>"
                 "<th>|cross-track| mean / final mm</th><th>|heading| mean deg</th><th>toe drag share</th><th>slip mm/s</th></tr>")
        for n in names:
            for setn in ('nominal', 'robust'):
                v = st[n][setn]
                cls = ' class=hi' if sel[n]['kind'] in ('best',) else ''
                bs = ', '.join(f'{k} {c}' for k, c in v['stops_by_reason'].items() if k in ('tilt', 'gyro')) or '-'
                L.append(f"<tr{cls}><td>{E(sel[n]['label'])}</td><td>{setn}</td><td>{v['n']}</td><td>{rate(v['fall'])}</td><td>{rate(v['balance_stop'])}<br><span class=mut>{E(bs)}</span></td>"
                         f"<td>{rate(v['heading_stop'])}</td><td>{rate(v['moving_completion'])}</td><td>{v['travel_m']:.3f}</td><td>{v['pitch_max_deg']:.1f} / {v['pitch_mean_deg']:.1f}</td>"
                         f"<td>{v['toe_med_completed_mm_L']:.1f} / {v['toe_med_completed_mm_R']:.1f}</td><td>{v['reliable_mm']}</td>"
                         f"<td>{1000 * v['abs_xt_mean_m']:.0f} / {1000 * v['xt_final_abs_m']:.0f}</td><td>{v['head_absmean_deg']:.1f}</td><td>{v['drag_share']:.2f}</td><td>{v['slip_mmps']:.1f}</td></tr>")
        L.append("</table></div>")
        L.append("<h3>Balance vs the lane's own parent (paired, same episodes)</h3><div class=scroll><table><tr><th>child</th><th>measure</th><th>child</th><th>parent</th><th>relative reduction</th><th>verdict</th></tr>")
        for n in names:
            if n not in res['paired']:
                continue
            for k in ('balance_fail_all', 'balance_fail_nominal', 'balance_fail_robust', 'fall_all'):
                x = res['paired'][n][k]
                rr = '-' if x.get('relative_reduction') is None else (f"{100 * x['relative_reduction']:.0f}% (95% CI {100 * x['relative_reduction_ci95'][0]:.0f} to "
                                                                      f"{100 * x['relative_reduction_ci95'][1]:.0f}%)")
                L.append(f"<tr><td>{E(sel[n]['label'])}</td><td>{k.replace('_', ' ')}</td><td>{x['child_k']}/{x['n']}</td><td>{x['parent_k']}/{x['n']}</td><td>{rr}</td>"
                         f"<td>{E(x.get('verdict', ''))}</td></tr>")
        L.append("</table></div>")
        if f'pitch_{ln}' in files:
            L.append((out / 'plots' / files[f'pitch_{ln}']).read_text())
        for j in vjobs:
            nm = Path(j['out']).name
            if not nm.endswith(ln):
                continue
            kind = 'Typical walk (nominal, same episode)' if nm.startswith('typical') else f"Difficult recovery ({E(j['episode'].get('cond', ''))}, same episode and kick)"
            L.append(f"<h3>{kind}</h3><p class=mut>Synchronised side | front, 1x; top = {E(j['walkers'][0]['label'])}, bottom = {E(j['walkers'][1]['label'])}</p>"
                     f"<video controls muted src='videos/{nm}/walk_1x.mp4'></video>")
        if ln == 'B_clearance':
            fz = json.loads((root / 'feasibility75.json').read_text()) if (root / 'feasibility75.json').exists() else None
            L.append("<h3>Clearance progression (held-out nominal, per foot, completed forward steps that land and accept weight)</h3>")
            if fz:
                L.append(f"<p class=warn>Feasibility (real geometry, existing action limits, zero sim-only lift, static, torso level): toe ceiling "
                         f"{fz['feet']['L']['max_toe_clear_mm']} mm left / {fz['feet']['R']['max_toe_clear_mm']} mm right. 75 mm is NOT reachable; 70 mm neither; "
                         f"60 mm is at the right foot's static limit. Those milestones were trained as requested; their results are reported as measured.</p>")
            ms = [n for n in names if sel[n]['kind'] in ('parent', 'milestone', 'best', 'final', 'latest (no eligible checkpoint yet)')]
            L.append("<div class=scroll><table><tr><th>walker</th><th>trained toward</th><th>step</th><th>reliable mm (held-out)</th><th>hit rate at its target L / R</th>"
                     "<th>completion</th><th>falls</th><th>protective stops</th><th>distance m</th><th>pitch max</th><th>toe drag</th><th>slip mm/s</th></tr>")
            hiR, best = res.get('B_highest_reliable', {}).get('policy'), res.get('B_best_overall', {}).get('policy')
            for n in ms:
                v, a = st[n]['nominal'], st[n]['all']
                tgt = sel[n].get('train_target_mm', '-' if sel[n]['kind'] == 'parent' else 'current')
                hr = v['hit_rate'].get(str(tgt), None) if isinstance(tgt, int) else None
                tag = (' &#9733; highest reliable clearance' if n == hiR else '') + (' &#9733; best overall' if n == best else '')
                L.append(f"<tr{' class=hi' if tag else ''}><td>{E(sel[n]['label'])}{tag}</td><td>{tgt}</td><td>{sel[n]['steps']:,}</td><td>{v['reliable_mm']}</td>"
                         f"<td>{'%.2f / %.2f' % (hr['L'], hr['R']) if hr else '-'}</td><td>{rate(a['completed15'])}</td><td>{rate(a['fall'])}</td>"
                         f"<td>{sum(c for k, c in a['stops_by_reason'].items() if k in ('tilt', 'gyro', 'heading'))}</td><td>{v['travel_m']:.3f}</td><td>{v['pitch_max_deg']:.1f}</td>"
                         f"<td>{v['drag_share']:.2f}</td><td>{v['slip_mmps']:.1f}</td></tr>")
            L.append("</table></div>")
            for k in ('B_hits_L', 'B_hits_R'):
                if k in files:
                    L.append((out / 'plots' / files[k]).read_text())
            for n in ms:
                md = sel[n].get('milestone_dir')
                if md and (Path(md) / 'side_1x.mp4').exists():
                    rel = Path(md).relative_to(root)
                    L.append(f"<h4>{E(sel[n]['label'])}: side view, ruler, red line at the target</h4><video controls muted src='../{rel}/side_1x.mp4'></video>")
        L.append("</section>")
    L.append(f"<section><h2>Notes</h2><p class=mut>Servo response check: simulated command-to-feedback delay "
             f"{json.dumps(json.loads((root / 'servo_delay.json').read_text())['sim_per_joint'] if (root / 'servo_delay.json').exists() else {})[:0]}"
             f"{E(str(_delay_txt(root)))}. Disturbance sizes M1 {cal['push']['M1']} / M2 {cal['push']['M2']} rad/s (preflight probe on the parents).</p></section>")
    L.append(f"<p class=mut>Open: <code>open {out / 'index.html'}</code></p></body></html>")
    (out / 'index.html').write_text('\n'.join(L))


def _delay_txt(root):
    f = root / 'servo_delay.json'
    if not f.exists():
        return 'not run'
    d = json.loads(f.read_text())
    lags = [v['delay_ms'] for v in d['sim_per_joint'].values()]
    return f'{min(lags)}-{max(lags)} ms per joint (physical 70-90 ms); no delay added'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--mode', choices=['snapshot', 'final'], required=True)
    ap.add_argument('--workers', type=int, default=None)
    ap.add_argument('--quick', action='store_true')
    a = ap.parse_args()
    root = C14.RUNS / a.run
    cfg = C14.load_config(root / 'config_used.json')
    cal = C14.calib(root / 'calibration.json')
    out = root / ('snapshot' if a.mode == 'snapshot' else 'gallery')
    out.mkdir(parents=True, exist_ok=True)
    workers = a.workers or (3 if a.mode == 'snapshot' else 9)
    sel = select(root, cfg, a.mode)
    status = None
    if a.mode == 'snapshot':
        parts = []
        for ln in C14.LANES:
            st = json.loads((root / ln / 'v14_state.json').read_text()) if (root / ln / 'v14_state.json').exists() else {}
            cur = st.get('curriculum')
            parts.append(f"{ln}: {st.get('steps', 0):,} steps" + (f"; current target {cur['H_mm']} mm; completed milestones {[m['H_mm'] for m in cur['milestones']] or 'none'}" if cur else ''))
        status = 'training still running - ' + ' | '.join(parts)
    (out / 'selected.json').write_text(json.dumps(sel, indent=1) + '\n')
    rows = evaluate(root, cfg, cal, sel, a.mode, a.quick, workers)
    slim = [{k: v for k, v in r.items() if k not in ('capture', 'trace9', 'tds', 'swings')} for r in rows]
    (out / 'rows.json').write_text(json.dumps(slim, default=float) + '\n')
    res = analyse(rows, sel, cfg)
    (out / 'report.json').write_text(json.dumps(res, indent=1, default=float) + '\n')
    files = plots(out, rows, sel, res)
    vj = videos(out, root, cfg, rows, sel, workers)
    gallery(out, root, cfg, cal, sel, res, files, vj, a.mode, status)
    print(f'[V14 {a.mode}] done -> open {out / "index.html"}', flush=True)


if __name__ == '__main__':
    main()
