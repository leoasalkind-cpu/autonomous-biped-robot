#!/usr/bin/env python3
"""V13 physical scorecard: one page, 12 walkers, each descendant beside its own V12 parent.

    .venv/bin/python experiments/walk_v13/physical/make_scorecard.py --export <export dir>

Reads <export>/walkers.json (identity), runs/v13_20261203/final/report.json (held-out simulation, 0.025 m/s, 120 episodes) and
<export>/trial_log.csv (physical trials you fill in). Writes <export>/scorecard.html and scorecard.csv. Blank physical fields stay
"not yet run"; values marked visual in the log are shown with a "(visual)" tag. Every physical value is the median over that walker's
completed (non-interrupted) trials, with the trial count; interrupted trials are listed but not averaged.
"""
import argparse
import csv
import html
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = HERE.parents[2]
RUN = PKG / 'experiments' / 'walk_v13' / 'runs' / 'v13_20261203'
OBJS = ['width', 'straight', 'speed', 'clearance', 'step_length']
PHYS = [('forward_mm', 'Forward distance, mm'), ('lateral_mm', 'Sideways from start line, mm (left +)'),
        ('heading_deg_log', 'Heading change, deg (log)'), ('ankle_spacing_mm', 'Ankle spacing, mm (front)'),
        ('inward_lean', 'Inward leg lean (front)'), ('step_length_mm', 'Step length, mm (side)'),
        ('toe_clearance_mm', 'Toe clearance, mm (side)'), ('completed_steps', 'Completed steps'), ('stops', 'Stops'),
        ('slips', 'Slips'), ('toe_catches', 'Toe catches')]
SIM = [('v_ss', 'speed m/s', 3), ('abs_xt_mean_m', '|cross-track| m', 3), ('align13', 'alignment', 3),
       ('toe_med_mm_L', 'toe med L mm', 1), ('toe_med_mm_R', 'toe med R mm', 1), ('gap_weak_mm', 'step gap (weak) mm', 1),
       ('stopped', 'stop share', 3), ('slip_mmps', 'slip mm/s', 1)]


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def phys_summary(trials):
    done = [t for t in trials if (t.get('interrupted') or '').strip().lower() not in ('y', 'yes', '1', 'true')
            and (t.get('walking_ticks') or '').strip() not in ('', '0')]
    out = {'n_done': len(done), 'n_all': len(trials),
           'interrupted': [f"{t['order']}: {t.get('interrupt_reason') or t.get('stop_reason') or '?'}" for t in trials if t not in done]}
    for k, _ in PHYS:
        vals = [t.get(k, '').strip() for t in done if t.get(k, '').strip()]
        nums = [num(v) for v in vals if num(v) is not None]
        vis = any('visual' in (t.get('measured_or_visual') or '').lower() and k in (t.get('measured_or_visual') or '') for t in done)
        if nums:
            out[k] = (f"{statistics.median(nums):.0f}" if abs(statistics.median(nums)) >= 10 else f"{statistics.median(nums):.1f}") + \
                     (f" (n={len(nums)})" if len(nums) > 1 else '') + (' (visual)' if vis else '')
        elif vals:
            out[k] = '; '.join(vals) + (' (visual)' if vis else '')
        else:
            out[k] = ''
    out['stop_reasons'] = '; '.join(sorted({t.get('stop_reason', '').strip() for t in done if t.get('stop_reason', '').strip()}))
    out['videos'] = [v for t in trials for v in (t.get('video_front', ''), t.get('video_side', '')) if v.strip()]
    out['logs'] = [t.get('pi_log', '') for t in trials if t.get('pi_log', '').strip()]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--export', required=True)
    a = ap.parse_args()
    ex = Path(a.export).resolve()
    walkers = {w['name']: w for w in json.loads((ex / 'walkers.json').read_text())}
    summ = json.loads((RUN / 'final' / 'report.json').read_text())['summary']
    trials = list(csv.DictReader(open(ex / 'trial_log.csv'))) if (ex / 'trial_log.csv').exists() else []
    by = {}
    for t in trials:
        if t.get('pass', '').strip() != 'baseline':
            by.setdefault(t['trial'], []).append(t)
    rows = []
    for obj in OBJS:
        for par in ('AL', 'CL'):
            for name in (f'{par}_parent', f'{par}_{obj}'):
                w = walkers[name]
                s = summ.get(f'{name}@0.025', {})
                p = phys_summary(by.get(w['trial'], []))
                rows.append((obj, par, name, w, s, p))
    with open(ex / 'scorecard.csv', 'w', newline='') as f:
        cw = csv.writer(f)
        cw.writerow(['objective', 'parent', 'trial', 'walker', 'checkpoint', 'zip_sha256'] + [f'sim_{k}' for k, _, _ in SIM] +
                    ['phys_trials_done', 'phys_trials_all'] + [f'phys_{k}' for k, _ in PHYS] + ['stop_reasons', 'interrupted'])
        for obj, par, name, w, s, p in rows:
            cw.writerow([obj, par, w['trial'], w['walker'], w['checkpoint'], w['zip_sha256']] +
                        [round(s[k], d) if k in s else '' for k, _, d in SIM] + [p['n_done'], p['n_all']] +
                        [p[k] for k, _ in PHYS] + [p['stop_reasons'], ' | '.join(p['interrupted'])])
    gal = Path('..') / '..' / 'runs' / 'v13_20261203' / 'gallery'

    def cell(name, w, s, p):
        sim = ''.join(f"<tr><td>{lab}</td><td>{s[k]:.{d}f}</td></tr>" for k, lab, d in SIM if k in s)
        ph = ''.join(f"<tr><td>{lab}</td><td>{html.escape(p[k]) or '<span class=na>not yet run</span>'}</td></tr>" for k, lab in PHYS)
        vids = ' '.join(f"<a href='{html.escape(str(gal / v))}'>sim video</a>" for v in w['videos'][:1])
        logp = PKG / w['log']
        logs = f"<a href='{html.escape(str(logp))}'>sim log</a>"
        pv = ' '.join(f"<a href='{html.escape(v)}'>{html.escape(Path(v).name)}</a>" for v in p['videos']) or '<span class=na>no physical video yet</span>'
        pl = ' '.join(f"<a href='{html.escape(v)}'>{html.escape(Path(v).name)}</a>" for v in p['logs']) or '<span class=na>no Pi log yet</span>'
        intr = ('<p class=warn>Interrupted: ' + html.escape(' | '.join(p['interrupted'])) + '</p>') if p['interrupted'] else ''
        return (f"<div class=card><h4>{w['trial']} <small>{w['walker']}</small></h4>"
                f"<p class=id>{w['checkpoint']} · sha {w['zip_sha256'][:12]}{(' · ' + html.escape(w['note'])) if w['note'] else ''}</p>"
                f"<p>{vids} · {logs}<br>Physical: {pv}<br>Pi log: {pl}</p>"
                f"<p>Physical trials completed: {p['n_done']} of {p['n_all']}" + (f" · stops: {html.escape(p['stop_reasons'])}" if p['stop_reasons'] else '') + "</p>"
                f"{intr}<div class=two><table><caption>Simulation (held-out, 0.025 m/s)</caption>{sim}</table>"
                f"<table><caption>Physical (median of completed trials)</caption>{ph}</table></div></div>")
    secs = []
    for obj in OBJS:
        pairs = []
        for par in ('AL', 'CL'):
            pn, dn = f'{par}_parent', f'{par}_{obj}'
            pr = next(r for r in rows if r[2] == pn and r[0] == obj)
            dr = next(r for r in rows if r[2] == dn)
            pairs.append(f"<div class=pair>{cell(pn, pr[3], pr[4], pr[5])}{cell(dn, dr[3], dr[4], dr[5])}</div>")
        secs.append(f"<section><h2>{obj.replace('_', ' ')}</h2>{''.join(pairs)}</section>")
    page = f"""<!doctype html><html><head><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>
<title>V13 Physical Scorecard</title><style>
:root{{--bg:#fbfbfa;--fg:#1d1d1b;--mut:#6b6b66;--line:#dcdcd6;--card:#fff;--warn:#9a4a00}}
@media (prefers-color-scheme:dark){{:root{{--bg:#181817;--fg:#ececea;--mut:#a3a39d;--line:#3a3a37;--card:#222220;--warn:#f0a050}}}}
body{{background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,sans-serif;margin:0;padding:16px;max-width:1200px;margin:auto}}
h2{{text-transform:capitalize;border-bottom:1px solid var(--line);padding-bottom:4px}} a{{color:inherit}}
.pair{{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:12px 0}} @media(max-width:760px){{.pair{{grid-template-columns:1fr}}}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px}} .card h4{{margin:0}} small,.id,.na{{color:var(--mut)}}
.two{{display:grid;grid-template-columns:1fr 1fr;gap:8px}} table{{border-collapse:collapse;width:100%;font-size:12.5px}}
caption{{text-align:left;font-weight:600;padding:4px 0}} td{{border-top:1px solid var(--line);padding:2px 4px}} td:last-child{{text-align:right}}
.warn{{color:var(--warn)}}</style></head><body>
<h1>V13 physical scorecard</h1>
<p>Each row puts a V13 descendant beside its own V12 parent (the parent card repeats in every objective row). Simulation numbers are the held-out
gallery evaluation; physical numbers are medians over completed trials from <code>trial_log.csv</code>. "(visual)" marks values judged from video
without a scale or reference mark.</p>{''.join(secs)}
<h2>Question</h2><p><b>Which physical gait do you want to improve next?</b></p></body></html>"""
    (ex / 'scorecard.html').write_text(page)
    print(ex / 'scorecard.html')


if __name__ == '__main__':
    main()
