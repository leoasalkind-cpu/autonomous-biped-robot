#!/usr/bin/env python3
"""Stop and Stand V15 gallery (SIMULATION ONLY).

    .venv/bin/python experiments/stop_and_stand_v15/s15/final15.py --run <RUN_ID> --mode partial|final [--workers N] [--quick]

For every finished run: the walking parent with the stop_and_stand_v1 scripted routine (the BASELINE, wherever the parent's walker runs in this
stack - all five do), the V15 DEV-best checkpoint and (final mode) the V15 final checkpoint, on identical held-out episodes (FINAL seeds, never
used for any choice): stop episodes (Stop_and_Stand() at a seed-derived time in [3, 12] s, 8 s hold) and no-stop walks (15 s). Reports the
frozen success rate, stopping distance, settle time, extra steps, peak pitch / roll, falls and protective stops by reason, all broken out by
the foot in swing at the request; no-stop: distance, heading, clearance and completion vs the run's own parent. Videos: synchronised side |
front, a red STOP marker from the command frame, STANDING once the v1 test is met, through the hold. Output <run>/gallery/index.html.
"""
import argparse
import html
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common15 as C15  # noqa: E402
import eval15 as E15  # noqa: E402


def select(root, mode):
    P = json.loads((root / 'parents.json').read_text())
    cfg = C15.load_config(root / 'config_used.json')
    sel = {}
    for n in cfg['order']:
        if n not in P or P[n].get('missing') or not (root / n / 'DONE.json').exists():
            continue
        st = json.loads((root / n / 's15_state.json').read_text())
        done = json.loads((root / n / 'DONE.json').read_text())
        sel[f'{n}|BASELINE'] = {'run': n, 'kind': 'baseline', 'zip': str(C15.PKG / P[n]['stem']) + '.zip', 'parent_stem': P[n]['stem'], 'mode': 'parent',
                                'label': f"{P[n]['label']} + stop_and_stand_v1 scripted stop (baseline)"}
        best = st.get('best')
        if best:
            sel[f'{n}|BEST'] = {'run': n, 'kind': 'best', 'zip': str(root / n / 'checkpoints' / best['checkpoint']) + '.zip', 'parent_stem': P[n]['stem'], 'mode': 'learner',
                                'label': f"{n} DEV-best {best['checkpoint']} ({best['steps']:,} steps)", 'checkpoint': best['checkpoint'], 'steps': best['steps']}
        fin = done.get('final')
        if mode == 'final' and fin and (not best or fin != best['checkpoint']):
            k = int(fin.split('_')[1][:-1]) * 1000
            sel[f'{n}|FINAL'] = {'run': n, 'kind': 'final', 'zip': str(root / n / 'checkpoints' / fin) + '.zip', 'parent_stem': P[n]['stem'], 'mode': 'learner',
                                 'label': f"{n} final {fin} ({k:,} steps)", 'checkpoint': fin, 'steps': k}
    return sel, P, cfg


def evaluate(root, cfg, sel, quick, workers, mode):
    F = cfg['eval']['final']
    ns, nn = (2, 1) if quick else ((F['stop_seeds'], F['nostop_seeds']) if mode == 'final' else (10, 4))
    T = E15.tasks({n: {k: s[k] for k in ('zip', 'parent_stem', 'mode', 'run', 'kind')} for n, s in sel.items()}, cfg, 'FINAL', ns, nn, F['t_stop_s'], F['hold_s'],
                  cfg_path=str(root / 'config_used.json'))
    print(f'[V15 {mode}] {len(T)} episodes, {len(sel)} policies', flush=True)
    P = E15.pool(workers)
    rows = []
    for i, r in enumerate(P.imap_unordered(E15.run, T, chunksize=2)):
        rows.append(r)
        if (i + 1) % 200 == 0:
            print(f'[V15 {mode}] {i + 1}/{len(T)}', flush=True)
    P.close()
    return rows


# ------------------------------------------------------------------ videos with the STOP marker
def _render(walkers, runs, views, out, name, times):
    import subprocess
    import v11_video as VV
    import v9_video as V9V
    from PIL import Image
    fd = out / f'frames_{name}'
    fd.mkdir(parents=True, exist_ok=True)
    for fi, t in enumerate(times):
        rows = []
        for w in walkers:
            r = runs[w]
            imgs = [VV._frame(views, r, t, v) for v in ('side', 'front')]
            lines = [(f"{w} | t {t:.2f} s", (20, 20, 20))]
            rq, stand = r.get('req_t'), r.get('standing_t')
            if rq is not None and t >= rq:
                lines.append((f"Stop_and_Stand() at {rq:.2f} s ({r['swing_at_req']})", (185, 28, 28)))
            if stand is not None and t >= stand:
                lines.append((f"STANDING since {stand:.2f} s (settle {stand - rq:.2f} s)", (21, 128, 61)))
            if r.get('protective_stop') and t >= (r.get('stop_end_t') or 1e9) - 0.05:
                lines.append((f"PROTECTIVE STOP: {r['protective_stop']}", (185, 28, 28)))
            imgs[0] = V9V.text(imgs[0], lines, size=10)
            imgs = [np.array(im, dtype=np.uint8, copy=True) for im in imgs]
            if rq is not None and rq <= t < rq + 0.7:                      # the red STOP marker on the command frame and just after
                for im in imgs:
                    im[6:34, im.shape[1] - 96:im.shape[1] - 6] = (200, 20, 20)
                for im in imgs:
                    _stamp(im, 'STOP', im.shape[1] - 88, 10)
            rows.append(np.concatenate(imgs, axis=1))
        grid = np.concatenate(rows, axis=0)
        grid = grid[:grid.shape[0] - grid.shape[0] % 2, :grid.shape[1] - grid.shape[1] % 2]
        Image.fromarray(grid.astype(np.uint8)).save(fd / f'f{fi:05d}.png')
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', '30', '-i', str(fd / 'f%05d.png'), '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '23',
                    str(out / f'{name}.mp4')], check=True)
    for p in fd.glob('*.png'):
        p.unlink()
    fd.rmdir()


def _stamp(im, s, x, y):
    from PIL import Image, ImageDraw, ImageFont
    pil = Image.fromarray(im.astype(np.uint8))
    d = ImageDraw.Draw(pil)
    try:
        f = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Bold.ttf', 20)
    except Exception:                                          # noqa: BLE001
        f = ImageFont.load_default()
    d.text((x, y), s, fill=(255, 255, 255), font=f)
    im[:] = np.asarray(pil)


def _vjob(job):
    import v9_video as V9V
    from env_s15 import V15Env
    V9V.VW, V9V.VH = 400, 300
    out = Path(job['out'])
    if (out / 'meta.json').exists():
        return out.name, 'cached'
    out.mkdir(parents=True, exist_ok=True)
    runs, labels = {}, []
    for w in job['walkers']:
        x = E15.run({**job['episode'], **w, 'capture': True})
        if x.get('protective_stop'):
            x['stop_end_t'] = x['capture']['t'][-1]
        lab = w['label'][:70]
        runs[lab] = x
        labels.append(lab)
    cfg = C15.load_config(job['episode']['cfg'])
    env = V15Env(C15.cfg_d_for(cfg, job['walkers'][0]['parent_stem']), mode='parent')
    views = V9V.Views(env.env.model)
    tmax = max(runs[w]['capture']['t'][-1] for w in labels)
    _render(labels, runs, views, out, 'stop_1x', np.arange(0.0, tmax + 1e-9, 1 / 30.0))
    (out / 'meta.json').write_text(json.dumps({'episode': {k: v for k, v in job['episode'].items()}, 'walkers': labels,
                                               'results': {l: {k: runs[l].get(k) for k in ('success', 'swing_at_req', 'req_t', 'settle_s', 'stop_dist_m', 'extra_steps',
                                                                                            'protective_stop')} for l in labels}}, indent=1, default=float) + '\n')
    return out.name, 'rendered'


def videos(out, root, cfg, rows, sel, workers):
    import multiprocessing as mp
    jobs = []
    for n in sorted({s['run'] for s in sel.values()}):
        ws = [k for k in (f'{n}|BASELINE', f'{n}|BEST') if k in sel]
        if len(ws) < 2:
            continue
        S = sorted([r for r in rows if r['name'] == f'{n}|BEST' and r['stop_spec'] is not None and r['placement'] == 'v7_cad' and r['grip'] == 'normal'],
                   key=lambda r: r['seed'])
        if not S:
            continue
        r0 = next((r for r in S if r['success']), S[0])
        ep = {k: r0[k] for k in ('seed', 'placement', 'grip', 'mu')} | {'stop': r0['stop_spec'], 'set': 'video', 'cfg': str(root / 'config_used.json')}
        W = [{'name': k, 'zip': sel[k]['zip'], 'parent_stem': sel[k]['parent_stem'], 'mode': sel[k]['mode'], 'run': n, 'kind': sel[k]['kind'],
              'label': ('BASELINE v1 scripted stop on the parent' if sel[k]['kind'] == 'baseline' else f"V15 {sel[k]['checkpoint']}")} for k in ws]
        jobs.append({'out': str(out / 'videos' / n), 'walkers': W, 'episode': ep})
    if jobs:
        with mp.get_context('spawn').Pool(min(workers, len(jobs))) as Pl:
            for d, s in Pl.imap_unordered(_vjob, jobs):
                print(f'[V15 video] {d}: {s}', flush=True)
    return jobs


# ------------------------------------------------------------------ report
def analyse(rows, sel):
    res = {n: {'meta': s, **E15.summarize(rows, n)} for n, s in sel.items()}
    rec = None
    cands = [n for n, s in sel.items() if s['kind'] in ('best', 'final')]
    if cands:
        def key(n):
            r = res[n]
            ok_walk = r['nostop']['moving_completion']['rate']
            return (r['success']['ci95'][0], r['success']['rate'], -r['protective']['rate'], ok_walk)
        best = max(cands, key=key)
        rec = {'policy': best, 'why': key(best)}
    return res, rec


def page(out, root, cfg, sel, res, rec, P, jobs, mode):
    E = html.escape
    rate = lambda x: f"{x['k']} ({100 * x['rate']:.0f}%, 95% CI {100 * x['ci95'][0]:.0f}-{100 * x['ci95'][1]:.0f}%)" if x['rate'] == x['rate'] else '-'   # noqa: E731
    L = ["<!doctype html><html><head><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'><title>Stop and Stand V15</title><style>"
         ":root{--bg:#fbfbfa;--fg:#1d1d1b;--mut:#6b6b66;--line:#dcdcd6;--hi:#e8f3ea}@media (prefers-color-scheme:dark){:root{--bg:#181817;--fg:#ececea;--mut:#a3a39d;"
         "--line:#3a3a37;--hi:#1f3324}}body{background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,sans-serif;max-width:1300px;margin:auto;padding:16px}"
         "table{border-collapse:collapse;width:100%;font-size:12.5px;margin:8px 0}td,th{border-top:1px solid var(--line);padding:3px 5px;text-align:right;vertical-align:top}"
         "td:first-child,th:first-child{text-align:left}.mut{color:var(--mut)}.hi{background:var(--hi)}video{width:100%;max-width:820px;display:block}.scroll{overflow-x:auto}</style></head><body>"]
    L.append(f"<h1>Stop and Stand V15 {'(results so far)' if mode == 'partial' else 'final gallery'}</h1><p class=mut>Run {E(root.name)} | built {time.strftime('%Y-%m-%d %H:%M')} | "
             "SIMULATION ONLY | 1.76 kg, both covers, 50 Hz controller, calibrated actuator / bus model, protective limits unchanged | held-out FINAL seeds | "
             "every attempted episode counts</p>")
    if rec:
        r = res[rec['policy']]
        L.append(f"<h2>Recommendation: test first on hardware</h2><p class=hi><b>{E(sel[rec['policy']]['label'])}</b> - frozen stop-and-hold success "
                 f"{rate(r['success'])}; falls / protective stops after the request {r['protective']['k']}/{r['n_stop']}; median stopping distance "
                 f"{1000 * r['stop_dist_m']['median']:.0f} mm, settle {r['settle_s']['median']:.2f} s, {r['extra_steps']['median']:.0f} extra steps; no-stop walk "
                 f"completion {rate(r['nostop']['completed'])}, {r['nostop']['travel_m']:.2f} m. Chosen by the lower 95% bound of the success rate, then the rate, "
                 "then fewer protective stops, then the no-stop walk.</p>")
    L.append("<p class=mut>SUCCESS (frozen before training, config15 success): no fall / protective stop / early end; the stop_and_stand_v1 standing test met within "
             "4.0 s; then through the whole hold: both feet loaded &ge;99% of ticks, 0 lift-offs, torso drift &le;30 mm, each sole's slide &le;5 mm, 0.5 s mean IMU "
             "rate &le;0.10 rad/s and torso speed &le;10 mm/s, tilt change &le;3&deg;. A settling step before standing is allowed.</p>")
    L.append("<div class=scroll><table><tr><th>policy</th><th>stop episodes</th><th>success</th><th>falls</th><th>protective stops (by reason)</th><th>stop distance median / p90 mm</th>"
             "<th>settle median / p90 s</th><th>extra steps median</th><th>peak pitch / roll median deg</th><th>most failed checks</th></tr>")
    for n, s in sel.items():
        r = res[n]
        fc = ', '.join(f'{k} {v}' for k, v in sorted(r['failed_checks'].items(), key=lambda x: -x[1])[:3]) or '-'
        cls = ' class=hi' if rec and n == rec['policy'] else ''
        L.append(f"<tr{cls}><td>{E(s['label'])}</td><td>{r['n_stop']}</td><td>{rate(r['success'])}</td><td>{r['fall']['k']}</td><td>{r['protective']['k']} "
                 f"<span class=mut>{E(json.dumps(r['protective_by_reason']))}</span></td><td>{1000 * r['stop_dist_m']['median']:.0f} / {1000 * r['stop_dist_m']['p90']:.0f}</td>"
                 f"<td>{r['settle_s']['median']:.2f} / {r['settle_s']['p90']:.2f}</td><td>{r['extra_steps']['median']:.0f}</td>"
                 f"<td>{r['peak_pitch_deg']['median']:.1f} / {r['peak_roll_deg']['median']:.1f}</td><td class=mut>{E(fc)}</td></tr>")
    L.append("</table></div><h2>By the foot in swing at the request</h2><div class=scroll><table><tr><th>policy</th><th>phase at request</th><th>n</th><th>success</th>"
             "<th>stop distance mm</th><th>settle s</th><th>extra steps</th><th>falls / protective</th></tr>")
    for n, s in sel.items():
        for sw, v in res[n]['by_swing'].items():
            L.append(f"<tr><td>{E(s['label'])}</td><td>{E(sw)}</td><td>{v['n']}</td><td>{100 * v['success']:.0f}% (CI {100 * v['ci95'][0]:.0f}-{100 * v['ci95'][1]:.0f})</td>"
                     f"<td>{1000 * v['stop_dist_m']:.0f}</td><td>{v['settle_s']:.2f}</td><td>{v['extra_steps']:.0f}</td><td>{v['falls_or_protective']}</td></tr>")
    L.append("</table></div><h2>No-stop walks: each V15 walker vs its own parent</h2><div class=scroll><table><tr><th>policy</th><th>episodes</th><th>completion</th>"
             "<th>distance m</th><th>|heading| deg</th><th>|cross-track| mm</th><th>toe clearance L / R mm</th></tr>")
    for n, s in sel.items():
        v = res[n]['nostop']
        L.append(f"<tr><td>{E(s['label'])}</td><td>{res[n]['n_nostop']}</td><td>{rate(v['completed'])}</td><td>{v['travel_m']:.3f}</td><td>{v['head_absmean_deg']:.1f}</td>"
                 f"<td>{1000 * v['abs_xt_mean_m']:.0f}</td><td>{v['toe_med_completed_mm_L']:.1f} / {v['toe_med_completed_mm_R']:.1f}</td></tr>")
    L.append("</table></div><h2>Videos: the same stop episode, baseline (top) vs V15 (bottom)</h2>")
    for j in jobs:
        nm = Path(j['out']).name
        if (Path(j['out']) / 'stop_1x.mp4').exists():
            L.append(f"<h3>{E(nm)}</h3><p class=mut>Synchronised side | front, 1x; red STOP marker on the command frame; footage through the standing hold. "
                     f"Request at {j['episode']['stop']['t_stop']:.2f} s, hold {j['episode']['stop']['hold']:.0f} s.</p><video controls muted src='videos/{nm}/stop_1x.mp4'></video>")
    L.append("<h2>Parents (path and sha256 recorded before training)</h2><ul>")
    for n, p in P.items():
        L.append(f"<li>{E(n)}: " + (E(f"MISSING - {p['missing']}") if p.get('missing') else E(f"{p['label']} | {p['stem']} | sha256 {p['zip_sha256'][:16]}..."))
                 + (E(f" | highest-clearance checkpoint kept separately: {p['highest_clearance']['stem']} (DEV reliable {p['highest_clearance']['reliable_mm_DEV']} mm)")
                    if p.get('highest_clearance') else '') + "</li>")
    L.append(f"</ul><p class=mut>Open: <code>open {out / 'index.html'}</code></p></body></html>")
    (out / 'index.html').write_text('\n'.join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--mode', choices=['partial', 'final'], required=True)
    ap.add_argument('--workers', type=int, default=None)
    ap.add_argument('--quick', action='store_true')
    a = ap.parse_args()
    root = C15.RUNS / a.run
    sel, P, cfg = select(root, a.mode)
    if not sel:
        print('[V15 gallery] no finished run yet', flush=True)
        return
    out = root / 'gallery'
    out.mkdir(parents=True, exist_ok=True)
    workers = a.workers or (3 if a.mode == 'partial' else 9)
    rows = evaluate(root, cfg, sel, a.quick, workers, a.mode)
    (out / 'rows.json').write_text(json.dumps([{k: v for k, v in r.items() if k not in ('capture', 'tds')} for r in rows], default=float) + '\n')
    res, rec = analyse(rows, sel)
    (out / 'report.json').write_text(json.dumps({'results': res, 'recommendation': rec, 'mode': a.mode}, indent=1, default=float) + '\n')
    jobs = videos(out, root, cfg, rows, sel, workers)
    page(out, root, cfg, sel, res, rec, P, jobs, a.mode)
    print(f'[V15 gallery] {a.mode} done -> open {out / "index.html"}', flush=True)


if __name__ == '__main__':
    main()
