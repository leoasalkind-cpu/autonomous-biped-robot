#!/usr/bin/env python3
"""V12 progress gallery (SIMULATION ONLY; writes only inside experiments/walk_v12/gallery; reads runs/, never edits them).

    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python experiments/walk_v12/gallery/make_gallery.py eval   [--run v12_c1_20261202] [--workers 9]
    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python experiments/walk_v12/gallery/make_gallery.py videos [--workers 6]
    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python experiments/walk_v12/gallery/make_gallery.py html

eval    every gallery checkpoint (parent, C2, and per arm an intermediate 7000k, the DEV-best and the latest 14000k) on a NEW seed block
        SHORTLIST = 15,800,000 (disjoint from every V11 / V12 block; FINAL stays the untouched held-out report) x 2 mass placements x
        low / normal grips, 20 s Pi profile, identical episodes, swing lift 0 (no V12 checkpoint ever used one). -> shortlist_rows.json
videos  main comparison = the SAME episode as the V12 final's representative clip (FINAL seed 15600024, v7_cad, normal grip, 1.806 kg,
        same start pose / floor / 0 -> 0.025 m/s Pi profile), 1x real time, side | front.  per-model clip, per-arm composite
        (parent / 7000k / best / latest), quarter-speed touchdown composite, and the worst SHORTLIST episode of every model that stopped.
html    gallery/index.html (relative links; opens offline).
"""
import argparse
import html
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'v12'))
import common12 as C12  # noqa: E402
import eval12 as E12  # noqa: E402

RUN = 'v12_c1_20261202'
SHORTLIST_BLOCK = 15800000
N_SEEDS = 30
SECONDS = 20.0
MID = 'checkpoint_7000k'
LATEST = 'checkpoint_14000k'
REP = {'seed': 15600024, 'placement': 'v7_cad', 'grip': 'normal'}
VID = HERE / 'videos'


def root():
    return C12.RUNS / RUN


def models():
    """ordered {name: info}; one entry per DISTINCT checkpoint."""
    r = root()
    cfg = C12.load_config(r / 'config_used.json')
    M = {'PARENT': {'arm': None, 'role': 'parent', 'stem': cfg['parent']['stem'], 'steps': 0, 'label': 'Parent V11 V9B-C1 1500k'},
         'C2': {'arm': None, 'role': 'comparator', 'stem': cfg['controls']['C2']['stem'], 'steps': None, 'label': 'Comparator V11 V9B-C2 2000k'}}
    for arm in C12.ARMS:
        best = json.loads((r / arm / 'best.json').read_text())['checkpoint']
        cks = {}
        for ck, role in ((MID, 'intermediate'), (best, 'best'), (LATEST, 'latest')):
            cks.setdefault(ck, []).append(role)
        for ck in sorted(cks, key=lambda c: int(c.split('_')[1][:-1])):
            k = int(ck.split('_')[1][:-1])
            M[f'{arm}_{k}k'] = {'arm': arm, 'role': '+'.join(cks[ck]), 'checkpoint': ck, 'steps': 1000 * k,
                                'stem': (r / arm / 'checkpoints' / ck).relative_to(C12.PKG).as_posix(), 'label': f'V12-{arm} {ck} ({"+".join(cks[ck])})'}
    for n, m in M.items():
        m['zip_sha256'] = C12.sha(str(C12.PKG / m['stem']) + '.zip')
        m['ff_m'] = 0.0
    return M


def speed(r):
    t = r['stop_t'] if r.get('stopped') and r.get('stop_t') else r['seconds']
    return r['travel_m'] / max(float(t), 1e-6)


def cmd_eval(a):
    r = root()
    cfg_path = str(r / 'config_used.json')
    cfg = C12.load_config(cfg_path)
    cfg['eval']['seeds']['SHORTLIST'] = SHORTLIST_BLOCK
    M = models()
    out = HERE / 'shortlist_rows.json'
    rows = json.loads(out.read_text()) if out.exists() else []
    done = {x['name'] for x in rows}
    todo = {n: (str(C12.PKG / m['stem']) + '.zip', 0.0) for n, m in M.items() if n not in done}
    seeds = E12.seeds(cfg, 'SHORTLIST', N_SEEDS)
    t0 = time.time()
    if todo:
        P = E12.pool(a.workers)
        for g in E12.GRIPS:
            rows += E12.evaluate(todo, g, seeds, P, 0.025, SECONDS, cfg, cfg_path=cfg_path)
            print(f'[gallery eval] {g} done, {time.time() - t0:.0f} s', flush=True)
        P.close()
        for x in rows:
            x.pop('tds', None), x.pop('swings', None)
        out.write_text(json.dumps(rows, default=float) + '\n')
    (HERE / 'models.json').write_text(json.dumps({'run': RUN, 'shortlist_seed_block': SHORTLIST_BLOCK, 'n_seeds': N_SEEDS, 'models': M}, indent=1) + '\n')
    print(f'[gallery eval] {len(rows)} rows, {(time.time() - t0) / 60:.1f} min', flush=True)


KEYS = ['speed_mps', 'stopped', 'broke', 'fell', 'travel_m', 'weak_clear_mm', 'clear_med_mm_L', 'clear_med_mm_R', 'weak_hit20', 'slip_rate', 'lean_absdev_deg',
        'cm_lean_absmean_deg', 'width_ratio', 'weak_toe_share', 'kick_drag', 'score12']


def derive(r):
    r = dict(r)
    r['speed_mps'] = speed(r)
    r['weak_clear_mm'] = min(r['clear_med_mm_L'], r['clear_med_mm_R'])
    r['lean_absdev_deg'] = 0.5 * (r['lean_absdev_deg_L'] + r['lean_absdev_deg_R'])
    r['width_ratio'] = 0.5 * (r['width_ratio_L'] + r['width_ratio_R'])
    r['kick_drag'] = 0.5 * (r['kick_drag_L'] + r['kick_drag_R'])
    return r


def table(rows, M):
    R = [derive(x) for x in rows]
    T = {}
    for n in M:
        Rn = [x for x in R if x['name'] == n]
        T[n] = {'n': len(Rn)}
        for k in KEYS:
            v = np.array([x[k] for x in Rn], float)
            v = v[np.isfinite(v)]
            T[n][k] = float(v.mean()) if len(v) else float('nan')
        for g in E12.GRIPS:
            T[n][f'stopped_{g}'] = float(np.mean([x['stopped'] for x in Rn if x['grip'] == g]))
        T[n]['stops'] = {s: sum(1 for x in Rn if x['stop'] == s) for s in sorted({x['stop'] for x in Rn if x['stop']})}
        if n != 'PARENT':
            T[n]['paired'] = {k: E12.paired(R, n, 'PARENT', k) for k in ('speed_mps', 'stopped', 'weak_clear_mm', 'slip_rate', 'lean_absdev_deg', 'cm_lean_absmean_deg', 'score12')}
    return T


# ------------------------------------------------------------------ videos
def _job(job):
    import v11_video as VV
    import v9_video as V9V
    V9V.VW, V9V.VH = job.get('vw', 400), job.get('vh', 300)
    from env_v12 import V12Env
    r = root()
    cfg_path = str(r / 'config_used.json')
    cfg = C12.load_config(cfg_path)
    d = VID / job['dir']
    if (d / 'meta.json').exists():
        return job['dir'], 'cached'
    d.mkdir(parents=True, exist_ok=True)
    M = models()
    mu = E12.grip_mu(cfg, job['grip'], job['seed'])
    runs, labels = {}, []
    for n in job['walkers']:
        x = E12.run({'name': n, 'zip': str(C12.PKG / M[n]['stem']) + '.zip', 'ff_m': 0.0, 'H': 0.025, 'seconds': SECONDS, 'placement': job['placement'],
                     'seed': job['seed'], 'grip': job['grip'], 'mu': mu, 'cfg_path': cfg_path, 'capture': True})
        steps = M[n]['steps']
        lab = f"{n.replace('_', ' ')} {'' if steps is None else f'| {steps / 1e6:.1f}M '}| {speed(x):.3f} m/s"
        runs[lab] = x
        labels.append(lab)
    env = V12Env(C12.cfg_d_for(cfg, None, 0.025, 0.0, seconds=SECONDS))
    views = V9V.Views(env.env.model)
    tmax = max(runs[w]['capture']['t'][-1] for w in labels)
    VV.render(labels, runs, views, d, 'walk_side_front_1x', np.arange(0.0, tmax + 1e-9, 1 / 30.0), ('side', 'front'))
    if job.get('touchdown'):
        al = {}
        for w in labels:
            td = [t for t in runs[w]['tds'] if t['alt'] and t['t_td'] >= 4.0]
            al[w] = td[0]['t_td'] if td else 4.0
        VV.render(labels, runs, views, d, 'touchdown_side_front_0.25x', np.arange(-0.30, 0.40 + 1e-9, 1 / 120.0), ('side', 'front'), extra='  [0.25x]', align=al)
    meta = {'job': job, 'mu': mu, 'walkers': {}}
    for n, w in zip(job['walkers'], labels):
        x = runs[w]
        meta['walkers'][n] = {'label': w, 'speed_mps': speed(x), 'stop': x['stop'], 'stop_t': x.get('stop_t'), 'travel_m': x['travel_m'],
                              'clear_med_mm_L': x['clear_med_mm_L'], 'clear_med_mm_R': x['clear_med_mm_R'], 'slip_rate': x['slip_rate'],
                              'lean_dev_deg_L': x['lean_dev_deg_L'], 'lean_dev_deg_R': x['lean_dev_deg_R'], 'width_ratio_L': x['width_ratio_L'],
                              'width_ratio_R': x['width_ratio_R'], 'score12': x['score12']}
    (d / 'meta.json').write_text(json.dumps(meta, indent=1, default=float) + '\n')
    return job['dir'], 'rendered'


def cmd_videos(a):
    M = models()
    rows = [derive(x) for x in json.loads((HERE / 'shortlist_rows.json').read_text())]
    jobs = []
    for n in M:
        jobs.append({'dir': f'model_{n}', 'walkers': [n], **REP})
    for arm in C12.ARMS:
        w = ['PARENT'] + [n for n in M if M[n]['arm'] == arm]
        jobs.append({'dir': f'arm_{arm}', 'walkers': w, 'touchdown': True, 'vw': 320, 'vh': 240, **REP})
    for n in M:
        Rn = [x for x in rows if x['name'] == n and x['stopped']]
        if not Rn:
            continue
        wr = min(Rn, key=lambda x: (x['stop_t'] or 99, x['seed']))           # earliest stop
        jobs.append({'dir': f'stop_{n}', 'walkers': [n, 'PARENT'] if n != 'PARENT' else [n], 'seed': wr['seed'], 'placement': wr['placement'], 'grip': wr['grip'],
                     'vw': 320, 'vh': 240})
    print(f'[gallery videos] {len(jobs)} jobs', flush=True)
    import multiprocessing as mp
    with mp.get_context('spawn').Pool(a.workers) as P:
        for d, s in P.imap_unordered(_job, jobs):
            print(f'  {d}: {s}', flush=True)


# ------------------------------------------------------------------ html
def cmd_html(a):
    M = json.loads((HERE / 'models.json').read_text())['models']
    rows = json.loads((HERE / 'shortlist_rows.json').read_text())
    T = table(rows, M)
    (HERE / 'shortlist_summary.json').write_text(json.dumps(T, indent=1, default=float) + '\n')
    fin = json.loads((root() / 'final' / 'final.json').read_text())
    sel = fin['selected']
    st = {arm: json.loads((root() / arm / 'v12_state.json').read_text()) for arm in C12.ARMS}
    e = html.escape

    def meta(d):
        p = VID / d / 'meta.json'
        return json.loads(p.read_text()) if p.exists() else None

    def vid(src, cap, sub=''):
        return (f'<figure class="clip"><video src="{e(src)}" controls muted loop playsinline preload="metadata"></video>'
                f'<figcaption><b>{cap}</b>{"<br>" + sub if sub else ""}</figcaption></figure>')

    def stat(n):
        t = T[n]
        return (f"{t['speed_mps']:.3f} m/s avg &middot; stops {100 * t['stopped']:.1f}% &middot; weak-foot clear {t['weak_clear_mm']:.1f} mm "
                f"&middot; slip {t['slip_rate']:.1f} mm/s &middot; lean |dev| {t['lean_absdev_deg']:.1f}&deg; &middot; cm lean {t['cm_lean_absmean_deg']:.1f}&deg;")

    def rep_label(n):
        m = meta(f'model_{n}')
        if not m:
            return M[n]['label']
        w = m['walkers'][n]
        stop = f" &middot; <span class=bad>STOP {e(w['stop'])} at {w['stop_t']:.1f} s</span>" if w['stop'] else ''
        st_ = '' if M[n]['steps'] is None else f" &middot; {M[n]['steps'] / 1e6:.1f}M steps"
        return f"{e(M[n]['label'])}{st_} &middot; <b>{w['speed_mps']:.3f} m/s</b> in this clip{stop}"

    rel_fin = '../runs/' + RUN + '/final/videos/'
    H = []
    H.append('<section><h2>Main comparison: every model on the same episode</h2><p class=note>Same seed (FINAL 15600024), starting pose, v7_cad mass placement, '
             'normal-grip floor, 0 &rarr; 0.025 m/s Pi speed profile, 20 s walk and return to crouch, 1&times; playback. Left = side view (stride, clearance; '
             'floor ruler marks every 50 mm), right = front view (hip sway, leg splay). Speed in the caption is this clip&rsquo;s forward travel / walking time; '
             'the line below is the mean over 120 fresh SHORTLIST episodes.</p>')
    H.append('<h3>References</h3><div class=grid>')
    for n in ('PARENT', 'C2'):
        H.append(vid(f'videos/model_{n}/walk_side_front_1x.mp4', rep_label(n), stat(n)))
    H.append('</div></section>')
    for arm in C12.ARMS:
        desc = {'AL': 'stronger leg-alignment reward only (clearance target held at 25 mm)', 'CL': 'clearance curriculum only (20 mm stage; never graduated)',
                'AC': 'alignment + clearance curriculum (20 mm stage; never graduated)'}[arm]
        s = st[arm]
        H.append(f'<section id="{arm}"><h2>V12-{arm}</h2><p class=note>{desc}. Trained {s["steps"] / 1e6:.0f}M steps, stopped on budget; DEV-best {e(s["best"]["checkpoint"])}; '
                 f'swing lift 0 mm throughout. Clips ordered by training step.</p>')
        H.append('<h3>Synchronised: parent / 7000k / best / latest</h3><div class=grid2>')
        H.append(vid(f'videos/arm_{arm}/walk_side_front_1x.mp4', f'{arm} composite, 1&times;'))
        H.append(vid(f'videos/arm_{arm}/touchdown_side_front_0.25x.mp4', f'{arm} first established touchdown after 4 s, 0.25&times;'))
        H.append('</div><h3>Each checkpoint</h3><div class=grid>')
        for n in [k for k in M if M[k]['arm'] == arm]:
            H.append(vid(f'videos/model_{n}/walk_side_front_1x.mp4', rep_label(n), stat(n)))
        H.append('</div></section>')
    allst = {}
    for n in M:
        for k, v in T[n]['stops'].items():
            allst[k] = allst.get(k, 0) + v
    H.append('<section id="stops"><h2>Stops and falls</h2><p class=note>Stop triggers over all 1,320 SHORTLIST episodes: '
             + ', '.join(f'{e(k)} {v}' for k, v in sorted(allst.items(), key=lambda kv: -kv[1]))
             + ' (tilt = the 15&deg; tilt protection; broke = impact / overspeed protection). New clips: each model&rsquo;s earliest-stopping SHORTLIST episode beside the parent on the same episode. Existing clips: the V12 final&rsquo;s '
             'worst held-out episode per arm (side | front | top).</p><div class=grid2>')
    for n in M:
        m = meta(f'stop_{n}')
        if m:
            w = m['walkers'][n]
            H.append(vid(f'videos/stop_{n}/walk_side_front_1x.mp4', f"{e(M[n]['label'])}: STOP {e(w['stop'])} at {w['stop_t']:.1f} s",
                         f"seed {m['job']['seed']} {e(m['job']['placement'])} {m['job']['grip']} grip &middot; {w['speed_mps']:.3f} m/s before the stop &middot; "
                         f"{T[n]['stops']} in 120 episodes"))
    for arm in C12.ARMS:
        v = fin['videos'].get(f'failure {arm}')
        if v:
            H.append(vid(rel_fin + f'failure_{arm}/walk_side_front_top_1x.mp4', f"Existing: {e(sel[arm]['label'])} worst held-out episode ({e(v['stop'])})",
                         f"FINAL seed {v['seed']} {e(v['placement'])} {v['grip']} grip, with the parent"))
    H.append('</div></section>')
    H.append('<section><h2>Existing V12 final clips (best checkpoints only)</h2><div class=grid2>')
    H.append(vid(rel_fin + 'representative/walk_side_front_top_1x.mp4', 'Representative episode: parent, C2, AL 13000k, CL 4000k, AC 2000k (side | front | top), 1&times;'))
    H.append(vid(rel_fin + 'representative/startup_side_front_0.25x.mp4', 'Same, startup 0&ndash;3 s at 0.25&times;'))
    H.append('</div></section>')

    def cell(n, k, d, pct=False):
        v = T[n][k]
        s = f'{100 * v:.1f}%' if pct else f'{v:.{d}f}'
        p = T[n].get('paired', {}).get(k)
        if p:
            lo, hi = p['ci']
            sig = ' up' if lo > 0 else ' down' if hi < 0 else ''
            sc = 100 if pct else 1
            s += f'<span class="d{sig}">{sc * p["mean"]:+.{1 if pct else d}f}</span>'
        return f'<td>{s}</td>'
    TB = ['<section id="table"><h2>Multi-seed comparison (SHORTLIST: 30 fresh seeds &times; 2 placements &times; low + normal grip = 120 episodes, 20 s)</h2>'
          '<p class=note>Small number = paired difference vs the parent on identical episodes; coloured when its 95% interval excludes zero. '
          'Speed = forward travel / walking time. Lean |dev| = touchdown leg lean vs neutral (lower = straighter legs); cm lean = common-mode lean in double support.</p>'
          '<div class=scroll><table><tr><th>model</th><th>steps</th><th>speed m/s</th><th>stops</th><th>stops low / normal</th><th>weak-foot clear mm</th>'
          '<th>20 mm hit (weak)</th><th>slip mm/s</th><th>lean |dev| &deg;</th><th>cm lean &deg;</th><th>width / stand</th><th>toe share</th><th>kick-drag</th><th>score12</th></tr>']
    for n in M:
        stp = '' if M[n]['steps'] is None else f"{M[n]['steps'] / 1e6:.1f}M"
        TB.append(f"<tr><td>{e(M[n]['label'])}</td><td>{stp}</td>"
                  + cell(n, 'speed_mps', 3) + cell(n, 'stopped', 1, True)
                  + f"<td>{100 * T[n]['stopped_low']:.1f}% / {100 * T[n]['stopped_normal']:.1f}%</td>"
                  + cell(n, 'weak_clear_mm', 1) + f"<td>{T[n]['weak_hit20']:.2f}</td>" + cell(n, 'slip_rate', 1) + cell(n, 'lean_absdev_deg', 1)
                  + cell(n, 'cm_lean_absmean_deg', 1) + f"<td>{T[n]['width_ratio']:.2f}</td><td>{T[n]['weak_toe_share']:.3f}</td><td>{T[n]['kick_drag']:.2f}</td>"
                  + cell(n, 'score12', 3) + '</tr>')
    TB.append('</table></div></section>')
    try:
        SL = (HERE / 'shortlist.html').read_text()
    except FileNotFoundError:
        SL = ''
    page = f'''<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>V12 Walk Gallery</title><style>
:root{{--bg:#fafaf9;--fg:#1c1917;--mut:#57534e;--card:#fff;--line:#e7e5e4;--up:#15803d;--down:#b91c1c;--acc:#1d4ed8}}
@media (prefers-color-scheme:dark){{:root:not([data-theme=light]){{--bg:#1c1917;--fg:#f5f5f4;--mut:#a8a29e;--card:#292524;--line:#44403c;--up:#4ade80;--down:#f87171;--acc:#93c5fd}}}}
body{{background:var(--bg);color:var(--fg);font:14px/1.45 -apple-system,system-ui,sans-serif;margin:0;padding:16px 24px 64px;max-width:1500px}}
h1{{font-size:22px;margin:4px 0}} h2{{font-size:18px;margin:28px 0 6px;border-top:1px solid var(--line);padding-top:16px}} h3{{font-size:14px;margin:14px 0 6px;color:var(--mut)}}
.note{{color:var(--mut);margin:4px 0 10px;max-width:1100px}} nav a{{margin-right:14px;color:var(--acc)}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(460px,1fr));gap:14px}} .grid2{{display:grid;grid-template-columns:repeat(auto-fill,minmax(600px,1fr));gap:14px}}
.clip{{margin:0;background:var(--card);border:1px solid var(--line);border-radius:8px;padding:8px}} video{{width:100%;border-radius:4px;background:#000}}
figcaption{{font-size:12.5px;margin-top:6px}} .bad{{color:var(--down);font-weight:600}}
.scroll{{overflow-x:auto}} table{{border-collapse:collapse;font-size:12.5px;background:var(--card)}} td,th{{border:1px solid var(--line);padding:4px 7px;text-align:right;white-space:nowrap}}
td:first-child,th:first-child{{text-align:left}} .d{{display:block;font-size:10.5px;color:var(--mut)}} .d.up{{color:var(--up)}} .d.down{{color:var(--down)}}
.sl{{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:6px 16px;max-width:1100px}}
@media (max-width:640px){{body{{padding:12px 16px}} .grid,.grid2{{grid-template-columns:1fr}}}}
</style></head><body>
<h1>BlueBot Walk V12: training progress gallery</h1>
<p class=note>Run <code>{RUN}</code> (all three arms finished 14.0M steps on 2026-12-02; simulation only). Parent V11 V9B-C1 checkpoint_1500k. No checkpoint uses the sim-only swing lift.
Generated {time.strftime('%Y-%m-%d %H:%M')}.</p>
<nav><a href="#shortlist">Shortlist</a><a href="#table">Table</a><a href="#AL">AL</a><a href="#CL">CL</a><a href="#AC">AC</a><a href="#stops">Stops</a></nav>
<section id=shortlist>{SL}</section>
{''.join(TB)}
{''.join(H)}
</body></html>'''
    (HERE / 'index.html').write_text(page)
    print(f'-> {HERE / "index.html"}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['eval', 'videos', 'html'])
    ap.add_argument('--workers', type=int, default=9)
    a = ap.parse_args()
    {'eval': cmd_eval, 'videos': cmd_videos, 'html': cmd_html}[a.cmd](a)


if __name__ == '__main__':
    main()
