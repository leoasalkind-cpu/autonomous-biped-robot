#!/usr/bin/env python3
"""V13 held-out final + videos + gallery (SIMULATION ONLY) -> runs/<run>/final/{report.json, rows.json, summary.csv} and runs/<run>/gallery/index.html

    .venv/bin/python experiments/walk_v13/v13/final13.py --run <RUN_ID> [--workers 9] [--no-video] [--seeds N]

Policies on IDENTICAL held-out FINAL episodes (30 seeds x 2 mass placements x low / normal grips, 20 s Pi profile, 1.806 kg, command 0.025 m/s;
the speed runs and both parents also at 0.045 and 0.065 m/s): both unchanged parents and each run's best intermediate checkpoint (best.json,
chosen on DEV monitor seeds; if no checkpoint beat the parent there, the run's final checkpoint is shown and flagged). Paired 95 % bootstrap
intervals vs the run's own parent. Stops are listed with reason and time. Resumable: rows cached in final/rows.json.
"""
import argparse
import csv
import html
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common13 as C13  # noqa: E402
import eval13 as E13  # noqa: E402

PRIMARY = {'width': ('align13', +1, 'alignment quality (width / lean / common-mode, width-objective bands)'),
           'straight': ('abs_xt_mean_m', -1, 'mean |cross-track| from the starting line (m)'),
           'speed': ('v_ss', +1, 'steady speed at 0.065 m/s command (m/s)'),
           'clearance': ('weak_toe40', +1, 'weaker foot: share of completed steps with toe peak >= 40 mm'),
           'step_length': ('gap_weak_mm', +1, 'weaker side median clean-step gap (mm)')}
DETAIL = {'width': [('align13', 3), ('lean_absdev_deg', 2), ('cm_lean_absmean_deg', 2), ('dm_lean_absmean_deg', 2), ('width_ratio_L', 2), ('width_ratio_R', 2)],
          'straight': [('abs_xt_mean_m', 3), ('xt_final_abs_m', 3), ('head_absmean_deg', 2), ('travel_m', 3)],
          'speed': [('v_ss', 3), ('track_err', 3), ('travel_m', 3), ('slip_rate', 1)],
          'clearance': [('toe40_L', 2), ('toe40_R', 2), ('toe_med_mm_L', 1), ('toe_med_mm_R', 1), ('completed_L', 1), ('completed_R', 1), ('repeat40', 2),
                        ('toe_max_mm_L', 1), ('toe_max_mm_R', 1), ('foot_med_mm_L', 1), ('foot_med_mm_R', 1)],
          'step_length': [('gap_med_mm_L', 1), ('gap_med_mm_R', 1), ('gap_asym', 2), ('impact_p90_bw', 2), ('travel_m', 3)]}
TRADE = [('completed', 2, +1), ('v_avg', 3, +1), ('align13', 3, +1), ('weak_toe_med_mm', 1, +1), ('weak_toe_share', 3, -1), ('slip_rate', 1, -1), ('abs_xt_mean_m', 3, -1)]
LABEL = {'completed': 'completion', 'v_avg': 'avg speed m/s', 'align13': 'alignment q', 'weak_toe_med_mm': 'weak toe median mm', 'weak_toe_share': 'toe-contact (drag) share',
         'slip_rate': 'slip mm/s', 'abs_xt_mean_m': '|cross-track| m', 'lean_absdev_deg': 'touchdown lean |dev| deg', 'cm_lean_absmean_deg': 'common-mode lean deg',
         'dm_lean_absmean_deg': 'weight-transfer lean deg', 'width_ratio_L': 'width / standing L', 'width_ratio_R': 'width / standing R', 'xt_final_abs_m': 'end drift m',
         'head_absmean_deg': '|heading error| deg', 'travel_m': 'distance m', 'v_ss': 'steady speed m/s', 'track_err': 'tracking error vs v* m/s',
         'toe40_L': 'L: completed steps >= 40 mm', 'toe40_R': 'R: completed steps >= 40 mm', 'toe_med_mm_L': 'L median toe peak mm', 'toe_med_mm_R': 'R median toe peak mm',
         'completed_L': 'L completed steps / walk', 'completed_R': 'R completed steps / walk', 'repeat40': 'walks with both feet >= 40 mm (>= 3 each)',
         'toe_max_mm_L': 'L max toe peak mm', 'toe_max_mm_R': 'R max toe peak mm', 'foot_med_mm_L': 'L whole-foot median mm', 'foot_med_mm_R': 'R whole-foot median mm',
         'gap_med_mm_L': 'L median step gap mm', 'gap_med_mm_R': 'R median step gap mm', 'gap_asym': 'gap asymmetry', 'impact_p90_bw': 'landing load p90 (BW)',
         'gap_weak_mm': 'weaker-side gap mm', 'weak_toe40': 'weak foot >= 40 mm share'}


def chosen(root, cfg):
    sel = {}
    for p in C13.PARENTS:
        sel[f'{p}_parent'] = {'stem': cfg['parents'][p]['stem'], 'parent': p, 'objective': None, 'label': f"{cfg['parents'][p]['label']} (unchanged parent)", 'steps': 0}
    for n in C13.RUN_NAMES:
        p, o = C13.split(n)
        d = root / n
        b = json.loads((d / 'best.json').read_text()) if (d / 'best.json').exists() else None
        flag = None
        if not list((d / 'checkpoints').glob('checkpoint_*k.zip')) if (d / 'checkpoints').exists() else True:
            continue                                         # failed before its first checkpoint: listed as missing in the gallery
        if b is None or b['checkpoint'] == 'checkpoint_0k':
            cks = sorted((d / 'checkpoints').glob('checkpoint_*k.zip'), key=lambda z: int(z.stem.split('_')[1][:-1]))
            ck = cks[-1].stem
            flag = 'no checkpoint beat the parent on the DEV monitors (or none was eligible); showing the final checkpoint'
        else:
            ck = b['checkpoint']
        stem = (d / 'checkpoints' / ck).relative_to(C13.PKG).as_posix()
        sel[n] = {'stem': stem, 'parent': p, 'objective': o, 'checkpoint': ck, 'steps': int(ck.split('_')[1][:-1]) * 1000, 'label': f'{n} {ck}', 'flag': flag,
                  'dev_best': b}
    for s in sel.values():
        s['zip_sha256'] = C13.sha(str(C13.PKG / s['stem']) + '.zip')
    return sel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--workers', type=int, default=9)
    ap.add_argument('--no-video', action='store_true')
    ap.add_argument('--seeds', type=int)
    a = ap.parse_args()
    t0 = time.time()
    root = C13.RUNS / a.run
    cfg = C13.load_config(root / 'config_used.json')
    out = root / 'final'
    out.mkdir(exist_ok=True)
    sel = chosen(root, cfg)
    (out / 'selected.json').write_text(json.dumps(sel, indent=1, default=float) + '\n')
    seeds = E13.seeds(cfg, 'FINAL', a.seeds or cfg['eval']['final_seeds'])
    sec = float(cfg['eval']['final_seconds'])
    rc = out / 'rows.json'
    rows = json.loads(rc.read_text()) if rc.exists() else []
    have = {(r['name'], r['cmd']) for r in rows}
    jobs = []
    for n, s in sel.items():
        cmds = cfg['eval']['speed_cmds'] if (s['objective'] in (None, 'speed')) else [0.025]
        for c in cmds:
            if (n, c) not in have:
                jobs.append((n, c))
    if jobs:
        P = E13.pool(a.workers)
        for c in sorted({c for _, c in jobs}):
            pols = {n: (str(C13.PKG / sel[n]['stem']) + '.zip', sel[n]['parent']) for n, cc in jobs if cc == c}
            rows += E13.evaluate(pols, E13.GRIPS, seeds, P, sec, [c], cfg)
            rc.write_text(json.dumps(rows, default=float) + '\n')
            print(f'[V13 final] command {c}: {len(pols)} policies x {len(seeds) * 4} episodes, {(time.time() - t0) / 60:.1f} min', flush=True)
        P.close()
    res = analyse(rows, sel, cfg)
    res.update({'run': a.run, 'seeds': seeds, 'selected': sel})
    if not a.no_video:
        res['videos'] = videos(root, rows, sel, cfg, seeds, a.workers)
    (out / 'report.json').write_text(json.dumps(res, indent=1, default=float) + '\n')
    with open(out / 'summary.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        keys = sorted({k for v in res['summary'].values() for k in v if isinstance(v[k], (int, float))})
        w.writerow(['policy', 'cmd'] + keys)
        for k, v in res['summary'].items():
            w.writerow(k.split('@') + [v.get(x) for x in keys])
    gallery(root, res, cfg)
    print(f'[V13 final] {(time.time() - t0) / 60:.1f} min -> {root / "gallery" / "index.html"}', flush=True)


def analyse(rows, sel, cfg):
    S = {}
    for n in sel:
        for c in sorted({r['cmd'] for r in rows if r['name'] == n}):
            S[f'{n}@{c}'] = E13.summarize(rows, n, c)
    pairs, verdict = {}, {}
    for n, s in sel.items():
        if s['objective'] is None:
            continue
        par = f"{s['parent']}_parent"
        o = s['objective']
        c = 0.065 if o == 'speed' else 0.025
        keys = [k for k, _ in DETAIL[o]] + [k for k, _, _ in TRADE] + [PRIMARY[o][0]]
        pairs[n] = {f'{k}@{cc}': E13.paired(rows, n, par, k, cc) for k in dict.fromkeys(keys) for cc in ([0.025, 0.045, 0.065] if o == 'speed' else [0.025])}
        k, sgn, _ = PRIMARY[o]
        p = pairs[n][f'{k}@{c}']
        comp = pairs[n]['completed@0.025']
        good = np.isfinite(p['mean']) and ((sgn > 0 and p['ci'][0] > 0) or (sgn < 0 and p['ci'][1] < 0))
        comp_ok = not (comp['ci'][1] < -0.05)
        rel = abs(p['mean']) / max(abs(S[f'{par}@{c}'].get(k, np.nan)), 1e-6) if np.isfinite(p['mean']) else 0.0
        verdict[n] = {'primary': k, 'cmd': c, 'diff': p, 'reliable_improvement': bool(good and comp_ok), 'gain_rel': float(sgn * np.sign(p['mean']) * rel) if np.isfinite(p['mean']) else 0.0,
                      'completion_diff': comp, 'note': ('reliable improvement' if good and comp_ok else 'improved but completion dropped' if good else 'no reliable improvement')}
    best_obj = {}
    for o in C13.OBJECTIVES:
        cand = [n for n in verdict if C13.split(n)[1] == o and verdict[n]['reliable_improvement']]
        best_obj[o] = max(cand, key=lambda n: verdict[n]['gain_rel']) if cand else None
    rank = []
    for n in sel:
        x = S.get(f'{n}@0.025')
        if not x:
            continue
        q = [min(1, x['v_avg'] / 0.10), x.get('align13', 0.0), min(1, x['weak_toe_med_mm'] / 40), 1 - min(1, x['abs_xt_mean_m'] / 0.10), 1 - min(1, x['slip_rate'] / 40),
             1 - min(1, x['weak_toe_share'] / 0.3)]
        rank.append({'name': n, 'overall': float(x['completed'] * np.mean(q)), 'completion': x['completed'], 'parts': q})
    rank.sort(key=lambda r: -r['overall'])
    return {'summary': S, 'paired': pairs, 'verdict': verdict, 'best_per_objective': best_obj, 'ranking': rank,
            'overall_doc': 'overall = completion x mean(min(1, avg speed / 0.10 m/s), alignment q, min(1, weaker-foot median toe peak / 40 mm), 1 - min(1, |cross-track| / 0.10 m), '
                           '1 - min(1, slip / 40 mm/s), 1 - min(1, toe-contact share / 0.3)); held-out FINAL episodes at 0.025 m/s'}


# ------------------------------------------------------------------ videos
def _vjob(job):
    import v11_video as VV
    import v9_video as V9V
    from env_v13 import V13Env
    V9V.VW, V9V.VH = job.get('vw', 400), job.get('vh', 300)
    root = C13.RUNS / job['run']
    cfg = C13.load_config(root / 'config_used.json')
    d = root / 'gallery' / 'videos' / job['dir']
    if (d / 'meta.json').exists():
        return job['dir'], 'cached'
    d.mkdir(parents=True, exist_ok=True)
    sel = json.loads((root / 'final' / 'selected.json').read_text())
    mu = E13.grip_mu(cfg, job['grip'], job['seed'])
    runs, labels, meta = {}, [], {}
    for n in job['walkers']:
        s = sel[n]
        x = E13.run({'name': n, 'zip': str(C13.PKG / s['stem']) + '.zip', 'parent': s['parent'], 'seconds': job['seconds'], 'placement': job['placement'], 'seed': job['seed'],
                     'grip': job['grip'], 'mu': mu, 'cmd': job['cmd'], 'capture': True})
        stop = f" STOP {x['stop']} {x['stop_t']:.1f}s" if x['stop'] else ''
        lab = f"{s['label'].replace(' (unchanged parent)', ' PARENT')} | {x['v_avg']:.3f} m/s{stop}"
        runs[lab] = x
        labels.append(lab)
        meta[n] = {'label': lab, 'v_avg': x['v_avg'], 'stop': x['stop'], 'stop_t': x.get('stop_t'), 'toe_med_mm_L': x['toe_med_mm_L'], 'toe_med_mm_R': x['toe_med_mm_R'],
                   'gap_med_mm_L': x['gap_med_mm_L'], 'gap_med_mm_R': x['gap_med_mm_R'], 'abs_xt_mean_m': x['abs_xt_mean_m'], 'align13': x.get('align13')}
    env = V13Env(C13.cfg_d_for(cfg, 'CL', None, C13.calib(root), seconds=job['seconds']))
    views = V9V.Views(env.env.model)
    if job.get('line_mm'):
        _line(views, job['line_mm'] / 1000.0)
    tmax = max(runs[w]['capture']['t'][-1] for w in labels)
    vl = tuple(job.get('views', ('side', 'front')))
    VV.render(labels, runs, views, d, 'walk_1x', np.arange(0.0, tmax + 1e-9, 1 / 30.0), vl)
    if job.get('slow'):
        lo, hi = job['slow']
        al = {}
        for w in labels:
            td = [t for t in runs[w]['tds'] if t['alt'] and t['t_td'] >= 4.0]
            al[w] = td[0]['t_td'] if td else 4.0
        VV.render(labels, runs, views, d, 'touchdown_0.25x', np.arange(lo, hi + 1e-9, 1 / 120.0), ('side', 'front'), extra='  [0.25x]', align=al)
    (d / 'meta.json').write_text(json.dumps({'job': job, 'mu': mu, 'walkers': meta}, indent=1, default=float) + '\n')
    return job['dir'], 'rendered'


def _line(views, z):
    """a thin red bar at height z above the floor, along the walking direction under the robot (the 40 mm clearance line)."""
    import math
    r = views.r

    class Proxy:
        def __getattr__(self, k):
            return getattr(r, k)

        def render(self):
            sc = r.scene
            p = views.d.xpos[1]
            h = views._h
            ax = np.array([math.cos(h), math.sin(h)])
            lat = np.array([-ax[1], ax[0]])
            rot = np.array([[ax[0], lat[0], 0.0], [ax[1], lat[1], 0.0], [0.0, 0.0, 1.0]]).flatten()
            red = np.array([0.9, 0.05, 0.05, 1.0], np.float32)
            for sgn in (-1.0, 1.0):                          # two lines along the walking direction, just outside each foot (side view)
                c = np.array([p[0], p[1]]) + sgn * 0.075 * lat
                views._add(sc, views.mj.mjtGeom.mjGEOM_BOX, [0.20, 0.0012, 0.0012], [c[0], c[1], z], red, rot)
            c = np.array([p[0], p[1]]) + 0.09 * ax                # one line across the walking direction ahead of the feet (front view)
            views._add(sc, views.mj.mjtGeom.mjGEOM_BOX, [0.0012, 0.10, 0.0012], [c[0], c[1], z], red, rot)
            return r.render()
    views.r = Proxy()
    orig = views.render

    def render(qpos, view, h, origin, ruler=True, paths=None):
        views._h = h
        return orig(qpos, view, h, origin, ruler, paths)
    views.render = render


def videos(root, rows, sel, cfg, seeds, workers):
    import multiprocessing as mp
    ep = {'seed': seeds[0], 'placement': 'v7_cad', 'grip': 'normal', 'seconds': float(cfg['eval']['final_seconds'])}
    jobs = []
    for o in C13.OBJECTIVES:
        for p in C13.PARENTS:
            n = f'{p}_{o}'
            if n not in sel:
                continue
            j = {'run': root.name, 'dir': f'{o}_{p}', 'walkers': [f'{p}_parent', n], 'cmd': 0.065 if o == 'speed' else 0.025, **ep}
            if o == 'straight':
                j['views'] = ('side', 'front', 'top')
                j['vw'], j['vh'] = 320, 240
            if o in ('width', 'step_length'):
                j['slow'] = (-0.30, 0.40)
            if o == 'clearance':
                j['slow'] = (-0.40, 0.12)
                j['line_mm'] = 40
            jobs.append(j)
            R = [r for r in rows if r['name'] == n and r['stopped']]
            if R:
                w = min(R, key=lambda r: (r['stop_t'], r['seed']))
                jobs.append({'run': root.name, 'dir': f'stop_{n}', 'walkers': [n, f'{p}_parent'], 'cmd': w['cmd'], 'seed': w['seed'], 'placement': w['placement'], 'grip': w['grip'],
                             'seconds': ep['seconds'], 'vw': 320, 'vh': 240, **({'line_mm': 40} if o == 'clearance' else {})})
    with mp.get_context('spawn').Pool(min(workers, 7)) as P:
        for d, s in P.imap_unordered(_vjob, jobs):
            print(f'[V13 video] {d}: {s}', flush=True)
    return {'episode': ep, 'jobs': [j['dir'] for j in jobs]}


# ------------------------------------------------------------------ gallery
def gallery(root, res, cfg):
    e = html.escape
    G = root / 'gallery'
    G.mkdir(exist_ok=True)
    S, V, sel = res['summary'], res['verdict'], res['selected']
    reach = json.loads((root / 'reachability.json').read_text())
    trace = json.loads((root / 'speed_trace.json').read_text())
    cal = json.loads((root / 'calibration.json').read_text())

    def meta(d):
        p = G / 'videos' / d / 'meta.json'
        return json.loads(p.read_text()) if p.exists() else None

    def vid(src, cap):
        if not (G / src).exists():
            return f'<figure class=clip><div class=missing>video not rendered</div><figcaption>{cap}</figcaption></figure>'
        return f'<figure class=clip><video src="{e(src)}" controls muted loop playsinline preload="metadata"></video><figcaption>{cap}</figcaption></figure>'

    def num(x, d):
        return '-' if x is None or (isinstance(x, float) and not np.isfinite(x)) else f'{x:.{d}f}'

    def diffcell(n, k, d, c, sgn=+1):
        p = res['paired'].get(n, {}).get(f'{k}@{c}')
        if not p or not np.isfinite(p['mean']):
            return '<td>-</td>'
        lo, hi = p['ci']
        cls = ('up' if sgn * p['mean'] > 0 else 'down') if (lo > 0 or hi < 0) else ''
        return f'<td class="{cls}">{p["mean"]:+.{d}f}<span class=ci>[{lo:+.{d}f}, {hi:+.{d}f}]</span></td>'

    def stops(n, c=None):
        L = [x for k, v in S.items() if k.split('@')[0] == n and (c is None or abs(float(k.split('@')[1]) - c) < 1e-9) for x in v['stop_list']]
        if not L:
            return 'no stops'
        return f'{len(L)} stop(s): ' + '; '.join(f"{x['stop']} at {x['t']:.1f} s (seed {x['seed']} {x['placement']} {x['grip']} @ {x['cmd']} m/s)" for x in L[:8]) + (' ...' if len(L) > 8 else '')

    rows_html = []
    for o in C13.OBJECTIVES:
        k, sgn, kdoc = PRIMARY[o]
        c = 0.065 if o == 'speed' else 0.025
        best = res['best_per_objective'][o]
        verdict_txt = (f'Strongest reliable improvement: <b>{e(best)}</b>.' if best else '<b>No reliable improvement</b> on the primary measure (paired 95% interval includes zero, wrong sign, or completion fell by more than 0.05) for either parent.')
        H = [f'<section id="{o}"><h2>{e(o)}: {e(cfg["objectives"][o]["label"])}</h2><p class=note>Primary measure: {e(kdoc)}. {verdict_txt}</p>']
        for p in C13.PARENTS:
            n = f'{p}_{o}'
            par = f'{p}_parent'
            if n not in sel:
                H.append(f'<h3>{p} parent &rarr; {e(n)} <span class="tag flat">no checkpoint - run failed or flagged (see SUMMARY.md / failures/)</span></h3>')
                continue
            s = sel[n]
            m = meta(f'{o}_{p}')
            H.append(f'<h3>{p} parent &rarr; {e(s["label"])} <span class="tag {"good" if V[n]["reliable_improvement"] else "flat"}">{e(V[n]["note"])}</span></h3>')
            H.append(f'<p class=paths><code>{e(sel[par]["stem"])}</code> &rarr; <code>{e(s["stem"])}</code> ({s["steps"] / 1e6:.1f}M steps; DEV-selected'
                     + (f'; <b>{e(s["flag"])}</b>' if s.get('flag') else '') + ')</p>')
            H.append('<div class=grid>')
            H.append(vid(f'videos/{o}_{p}/walk_1x.mp4', f'1&times; synchronised, {"side | front | top" if o == "straight" else "side | front"}; same start; command {c} m/s'
                         + (f" &middot; this clip: parent {m['walkers'][par]['v_avg']:.3f} m/s, descendant {m['walkers'][n]['v_avg']:.3f} m/s" if m else '')))
            if o in ('width', 'step_length', 'clearance'):
                H.append(vid(f'videos/{o}_{p}/touchdown_0.25x.mp4', '0.25&times; ' + ('full swing before touchdown, red line = 40 mm above the floor' if o == 'clearance'
                                                                                       else 'touchdown and weight acceptance')))
            if (G / 'videos' / f'stop_{n}' / 'walk_1x.mp4').exists():
                sm = meta(f'stop_{n}')
                H.append(vid(f'videos/stop_{n}/walk_1x.mp4', f"earliest held-out stop of {e(n)} with its parent on the same episode ({e(sm['walkers'][n]['stop'])} at {sm['walkers'][n]['stop_t']:.1f} s)"))
            H.append('</div>')
            cmds = [0.025, 0.045, 0.065] if o == 'speed' else [0.025]
            T = ['<div class=scroll><table><tr><th>measure</th>' + ''.join(f'<th>parent{"" if len(cmds) == 1 else f" @{cc}"}</th><th>descendant</th><th>diff [95%]</th>' for cc in cmds) + '</tr>']
            for kk, d in DETAIL[o] + [(x, d2) for x, d2, _ in TRADE if x not in dict(DETAIL[o])]:
                T.append(f'<tr><td>{e(LABEL.get(kk, kk))}</td>' + ''.join(f"<td>{num(S.get(f'{par}@{cc}', {}).get(kk), d)}</td><td>{num(S.get(f'{n}@{cc}', {}).get(kk), d)}</td>"
                                                                       + diffcell(n, kk, d, cc, dict((x, s3) for x, _, s3 in TRADE).get(kk, +1)) for cc in cmds) + '</tr>')
            T.append('</table></div>')
            H.append(''.join(T))
            H.append(f'<p class=note>Held-out stops &mdash; parent: {e(stops(par, 0.025))}. Descendant: {e(stops(n))}.</p>')
        H.append('</section>')
        rows_html.append(''.join(H))
    rk = ['<div class=scroll><table><tr><th>#</th><th>walker</th><th>overall</th><th>completion</th><th>speed</th><th>alignment</th><th>clearance</th><th>straight</th><th>slip</th><th>drag</th></tr>']
    for i, r in enumerate(res['ranking']):
        rk.append(f"<tr><td>{i + 1}</td><td>{e(sel[r['name']]['label'])}</td><td><b>{r['overall']:.3f}</b></td><td>{r['completion']:.2f}</td>" + ''.join(f'<td>{q:.2f}</td>' for q in r['parts']) + '</tr>')
    rk.append('</table></div>')
    tr = ''.join(f"<tr><td>{x['parent']}</td><td>{x['cmd_mps']:.3f}</td><td>{x['cmd_displacement_m']:.2f}</td><td>{x['actual_displacement_m']:.2f}</td><td>{x['elapsed_s']:.1f}</td>"
                 f"<td>{x['steady_speed_mps']:.3f}</td><td>{x['ratio_steady_to_cmd']:.2f}</td></tr>" for x in trace['rows'])
    best_overall = sel[res['ranking'][0]['name']]['label'] if res['ranking'] else '-'
    budget = json.loads((root / 'budget.json').read_text())
    sst = json.loads((root / 'supervisor_state.json').read_text()) if (root / 'supervisor_state.json').exists() else {}
    fails = sorted(p.name for p in (root / 'failures').glob('*.txt')) if (root / 'failures').exists() else []
    fail_html = ('<section id=failures><h2>Failures and repairs</h2><p class=note>'
                 + (('Flagged runs: ' + '; '.join(f"{e(k)} ({e(str(v.get('why')))})" for k, v in sst.get('flagged', {}).items()) + '. ') if sst.get('flagged') else 'No run was flagged. ')
                 + (f"{len(fails)} failure record(s) in failures/: {e(', '.join(fails))}. " if fails else 'No crashes or stalls. ')
                 + (f"Claude repair sessions used: {len(sst.get('repairs', []))} (" + '; '.join(f"{e(r['run'])}: {'OK' if r.get('ok') else 'unsuccessful'}" for r in sst.get('repairs', [])) + ').' if sst.get('repairs') else 'No Claude repair sessions used.')
                 + '</p></section>')
    page = f'''<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>V13 Walk Gallery</title><style>
:root{{--bg:#fafaf9;--fg:#1c1917;--mut:#57534e;--card:#fff;--line:#e7e5e4;--up:#15803d;--down:#b91c1c;--acc:#1d4ed8}}
@media (prefers-color-scheme:dark){{:root:not([data-theme=light]){{--bg:#1c1917;--fg:#f5f5f4;--mut:#a8a29e;--card:#292524;--line:#44403c;--up:#4ade80;--down:#f87171;--acc:#93c5fd}}}}
body{{background:var(--bg);color:var(--fg);font:14px/1.45 -apple-system,system-ui,sans-serif;margin:0;padding:16px 24px 64px;max-width:1500px}}
h1{{font-size:22px}} h2{{font-size:18px;margin:30px 0 6px;border-top:1px solid var(--line);padding-top:16px}} h3{{font-size:14px;margin:16px 0 4px}}
.note{{color:var(--mut);max-width:1150px}} .paths{{font-size:12px;color:var(--mut);word-break:break-all}} nav a{{margin-right:14px;color:var(--acc)}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(520px,1fr));gap:12px}} .clip{{margin:0;background:var(--card);border:1px solid var(--line);border-radius:8px;padding:8px}}
video{{width:100%;background:#000;border-radius:4px}} figcaption{{font-size:12.5px;margin-top:6px}} .missing{{padding:40px;text-align:center;color:var(--mut)}}
.scroll{{overflow-x:auto;margin:8px 0}} table{{border-collapse:collapse;font-size:12.5px;background:var(--card)}} td,th{{border:1px solid var(--line);padding:4px 7px;text-align:right;white-space:nowrap}}
td:first-child,th:first-child,td:nth-child(2){{text-align:left}} td.up{{color:var(--up);font-weight:600}} td.down{{color:var(--down);font-weight:600}} .ci{{display:block;font-size:10.5px;color:var(--mut);font-weight:400}}
.tag{{font-size:11px;padding:2px 7px;border-radius:9px;margin-left:6px;border:1px solid var(--line)}} .tag.good{{color:var(--up)}} .tag.flat{{color:var(--mut)}}
@media (max-width:640px){{body{{padding:12px 16px}} .grid{{grid-template-columns:1fr}}}}
</style></head><body>
<h1>BlueBot Walk V13: ten overnight runs</h1>
<p class=note>Run <code>{e(root.name)}</code>, simulation only. Parents: V12-AL 14000k and V12-CL 4000k. {budget['steps'] / 1e6:.1f}M additional steps per run. Best checkpoint per run chosen on DEV monitor seeds; every number below is on 120 fresh held-out FINAL episodes (30 seeds &times; 2 mass placements &times; low + normal grip, 20 s) with identical episodes for parent and descendant. Coloured differences: paired 95% interval excludes zero (green = better). Generated {time.strftime('%Y-%m-%d %H:%M')}.</p>
<nav>{''.join(f'<a href="#{o}">{o}</a>' for o in C13.OBJECTIVES)}<a href="#overall">overall</a><a href="#notes">trace &amp; reach</a></nav>
{fail_html}<section id=overall><h2>Best overall walker: {e(best_overall)}</h2><p class=note>{e(res['overall_doc'])}. Parents included.</p>{''.join(rk)}</section>
{''.join(rows_html)}
<section id=notes><h2>Speed command trace and 40 mm reachability (preflight)</h2>
<p class=note>{e(trace['interpretation'])}</p><div class=scroll><table><tr><th>parent</th><th>command m/s</th><th>commanded distance m</th><th>actual distance m</th><th>elapsed s</th><th>steady speed m/s</th><th>steady / command</th></tr>{tr}</table></div>
<p class=note>{e(reach['diagnosis'])}</p>
<p class=note>Calibration (REF seeds): AL steady speed {cal['parents']['AL']['v_ss_0p025']:.3f} m/s, CL {cal['parents']['CL']['v_ss_0p025']:.3f} m/s; clean-step gap AL {1000 * cal['parents']['AL']['gap_median_m']:.1f} mm, CL {1000 * cal['parents']['CL']['gap_median_m']:.1f} mm; AL 14000k reference width {cal['reference']['width_ratio_median']:.2f} &times; standing width.</p></section>
</body></html>'''
    (G / 'index.html').write_text(page)


if __name__ == '__main__':
    main()
