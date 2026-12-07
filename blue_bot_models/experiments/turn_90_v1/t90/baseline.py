#!/usr/bin/env python3
"""turn_90_v1 step 1: the EXISTING A1, B2 and C2 at +-90 deg before anything changes (SIMULATION ONLY, evaluation only).

    PYTHONPATH=portable .venv/bin/python experiments/turn_90_v1/t90/baseline.py [--n 20] [--offset 0]
MATCHED: every candidate and both directions run on the same T90_DEV (cell, seed) pairs (six cells, n seeds each, offset 0 by default,
fresh: no earlier experiment used the 500M block). Each episode is traced read-only (motion_trace's recorder) to find where a failed
turn first went wrong (getting started / sustaining rotation / braking / holding still) and the heading and rotation rate when braking
begins and when HOLD_HOME begins. Scoring = cmp_scenarios.run_episode (unchanged) + t90_common.outcome.
OUTPUT results/baseline_90.json (+ rows: results/baseline_90_rows.json), results/baseline_90_heading.png
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t90_common as C  # noqa: E402

CANDS = ('A1', 'B2', 'C2')


def worker(task):
    import t90_dispatch  # noqa: F401
    import controllers_v2  # noqa: F401
    try:
        return C.diagnose(task)
    except Exception as ex:
        import traceback
        return {'cand': task['cand']['name'], 'cell': task['cell'], 'seed': task['seed'], 'angle_deg': task['angle_deg'],
                'direction': 'left' if task['angle_deg'] > 0 else 'right', 'error': repr(ex), 'tb': traceback.format_exc()}


def tasks_for(cands, block, n, offset, angle, cells=None):
    cells = cells or C.CS.CELL_NAMES
    return [dict(cand=c, cell=cl, seed=s, angle_deg=sg * angle, post_hold_s=C.HOLD_S, sweep=True)
            for c in cands for cl in cells for s in C.seed_list(block, cl, n, offset) for sg in (+1, -1)]


def run(tasks, workers=7, label=''):
    import multiprocessing as mp
    t0 = time.time()
    with mp.get_context('spawn').Pool(workers) as pool:
        out = []
        for i, r in enumerate(pool.imap_unordered(worker, tasks, chunksize=1)):
            out.append(r)
            if label and (i + 1) % max(1, len(tasks) // 10) == 0:
                print(f'  [{label}] {i + 1}/{len(tasks)} episodes, {time.time() - t0:.0f} s', flush=True)
    return out


def phase_table(rows):
    """where failures first went wrong + heading / rate at braking and HOLD_HOME, per direction."""
    out = {}
    for d in ('left', 'right'):
        rr = [r for r in rows if r.get('direction') == d and 'error' not in r and r.get('standable', True)]
        fails = [r for r in rr if r['outcome'] != 'success']
        ph = {p: 0 for p in C.PHASES}
        by = {}
        for r in fails:
            p = (r.get('first_wrong') or {}).get('phase', 'unknown')
            ph[p] = ph.get(p, 0) + 1
            by.setdefault(p, {}).setdefault(r['outcome'], 0)
            by[p][r['outcome']] += 1
        sig = {}
        for r in fails:
            if r['outcome'] == 'stop':
                k = f"{r['first_wrong']['phase']}: {r['first_wrong']['signal']} {r['first_wrong']['where']}".strip()
                sig[k] = sig.get(k, 0) + 1

        def dist(key, field):
            v = [r['marks'][key][field] for r in rr if r.get('marks', {}).get(key)]
            return {'n': len(v), 'median': C._q(v, 50), 'p05': C._q(v, 5), 'p95': C._q(v, 95)} if v else None
        out[d] = {'n': len(rr), 'failures': len(fails), 'first_wrong_phase': ph, 'first_wrong_by_outcome': by, 'stop_first_signals': sig,
                  'at_braking': {f: dist('brake', f) for f in ('t', 'heading_deg', 'rate_dps', 'err_deg')},
                  'at_settle': {f: dist('settle', f) for f in ('t', 'heading_deg', 'rate_dps', 'err_deg')},
                  'at_hold': {f: dist('hold', f) for f in ('t', 'heading_deg', 'rate_dps', 'err_deg')},
                  'phase_tracking_median': {p: {k: C._q([r['phase_tracking'][p][k] for r in rr if p in r.get('phase_tracking', {})], 50)
                                                for k in ('track_err_max_deg', 'lag_max_deg', 'dead_max_deg', 'tilt_max_deg', 'rate_max_dps')}
                                            for p in C.PHASES}}
    return out


def plot(rows, path):
    """heading turned vs time after the command, one panel per candidate x direction, coloured by outcome (Pillow; no matplotlib)."""
    from PIL import Image, ImageDraw, ImageFont
    try:
        F = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', 15)
        FB = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Bold.ttf', 17)
    except OSError:
        F = FB = ImageFont.load_default()
    col = {'success': (31, 119, 180), 'heading_miss': (255, 127, 14), 'hold_fail': (148, 103, 189), 'stop': (214, 39, 40), 'no_hold': (127, 127, 127)}
    W, H, top = 1800, 900, 70
    img = Image.new('RGB', (W, H), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.text((20, 12), 'turn_90_v1 baseline: actual heading (true yaw) after turn_left / turn_right(90), matched T90_DEV pairs '
           '(grey band = within 3 deg; x = protective stop)', fill=(20, 20, 20), font=FB)
    lx = 20
    for k, c in col.items():
        d.line([(lx, 50), (lx + 24, 50)], fill=c, width=3)
        d.text((lx + 30, 42), k, fill=(40, 40, 40), font=F)
        lx += 160
    pw, ph = (W - 60) // 3, (H - top - 40) // 2
    tmax = {'A1': 90.0, 'B2': 15.0, 'C2': 15.0}
    for j, c in enumerate(CANDS):
        for i, dr in enumerate(('left', 'right')):
            x0, y0 = 40 + j * pw, top + 10 + i * ph
            x1, y1 = x0 + pw - 30, y0 + ph - 40
            px = lambda t: x0 + 45 + (x1 - x0 - 45) * min(t, tmax[c]) / tmax[c]
            py = lambda h: y1 - (y1 - y0 - 20) * (h + 10) / 120.0
            d.rectangle([x0 + 45, py(93), x1, py(87)], fill=(228, 228, 228))
            for hv in (0, 30, 60, 90):
                d.line([(x0 + 45, py(hv)), (x1, py(hv))], fill=(235, 235, 235) if hv != 90 else (90, 90, 90), width=1)
                d.text((x0 + 8, py(hv) - 8), f'{hv}', fill=(90, 90, 90), font=F)
            step = 10 if c == 'A1' else 3
            for tv in range(0, int(tmax[c]) + 1, step):
                d.text((px(tv) - 6, y1 + 4), f'{tv}', fill=(90, 90, 90), font=F)
            d.rectangle([x0 + 45, y0 + 20, x1, y1], outline=(180, 180, 180))
            d.text((x0 + 50, y0), f'{c}  turn_{dr}(90)   (s after the command; deg turned)', fill=(20, 20, 20), font=FB)
            for r in rows:
                if r.get('cand') != c or r.get('direction') != dr or 'heading_series' not in r or r.get('outcome') == 'excluded':
                    continue
                pts = [(px(t), py(h)) for t, h in r['heading_series'] if t <= tmax[c]]
                if len(pts) > 1:
                    d.line(pts, fill=col.get(r['outcome'], (0, 0, 0)), width=1)
                if r['outcome'] == 'stop' and pts:
                    x, y = pts[-1]
                    d.line([(x - 4, y - 4), (x + 4, y + 4)], fill=col['stop'], width=2)
                    d.line([(x - 4, y + 4), (x + 4, y - 4)], fill=col['stop'], width=2)
    img.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=20)
    ap.add_argument('--offset', type=int, default=0)
    ap.add_argument('--workers', type=int, default=7)
    ap.add_argument('--plot-only', action='store_true')
    a = ap.parse_args()
    if a.plot_only:
        return plot(json.loads((C.RESULTS / 'baseline_90_rows.json').read_text()), C.RESULTS / 'baseline_90_heading.png')
    C.assert_blocks()
    C.book_dev('baseline A1/B2/C2 +-90', a.offset, a.n, CANDS, [90])
    cands = [C.cand(n) for n in CANDS]
    t0 = time.time()
    rows = run(tasks_for(cands, 'T90_DEV', a.n, a.offset, C.ANGLE), a.workers, 'baseline')
    res = {'what': 'existing A1 / B2 / C2 at +-90 deg, matched T90_DEV pairs', 'n_per_cell': a.n, 'offset': a.offset, 'block': 'T90_DEV',
           'cells': C.CS.CELL_NAMES, 'wall_s': time.time() - t0, 'success_rule': C.__doc__.split('SUCCESS')[1].split('time_to')[0].strip(),
           'candidates': {}}
    for c in CANDS:
        rr = [r for r in rows if r.get('cand') == c]
        res['candidates'][c] = {'summary': C.summarise([r for r in rr if 'error' not in r]), 'phases': phase_table(rr),
                                'errors': [r for r in rr if 'error' in r][:3]}
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    (C.RESULTS / 'baseline_90.json').write_text(json.dumps(res, indent=1, default=float))
    (C.RESULTS / 'baseline_90_rows.json').write_text(json.dumps(rows, default=float))
    plot(rows, C.RESULTS / 'baseline_90_heading.png')
    for c in CANDS:
        for d in ('left', 'right'):
            s = res['candidates'][c]['summary'][d]
            p = res['candidates'][c]['phases'][d]
            print(f"{c} {d:5s} n {s['n']:3d} excl {s['excluded_not_standable']} success {s['success']:3d} ({100 * s['success_rate']:.0f} %)  stops {s['stops']} "
                  f"{s['stop_reasons']}  heading miss {s['heading_miss']}  hold fail {s['hold_fail']} {s['hold_fail_limits']}  no hold {s['no_hold']}  "
                  f"first wrong {p['first_wrong_phase']}  turn {s['turn_s_median']:.1f}/{s['turn_s_p95']:.1f} s")
    print('wall', round(time.time() - t0), 's')


if __name__ == '__main__':
    main()
