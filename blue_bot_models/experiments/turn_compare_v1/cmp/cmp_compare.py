#!/usr/bin/env python3
"""Matched comparison of turning candidates (SIMULATION ONLY; evaluation only).

    # test on development seeds (scripted stand-ins until B1 / C1 are selected):
    .venv/bin/python experiments/turn_compare_v1/cmp/cmp_compare.py --cands A1 B-scripted C-scripted --seeds CMP_DEV --n 3 --tag dev_test
    # Phase 1 comparison that guides Phase 2 (fresh validation seeds):
    .venv/bin/python experiments/turn_compare_v1/cmp/cmp_compare.py --cands A1 B1 C1 --seeds CMP_VALID --n 10 --tag phase1_valid
    # only after A1 B1 C1 A2 B2 C2 are all fixed (one use):
    .venv/bin/python experiments/turn_compare_v1/cmp/cmp_compare.py --cands A1 B1 C1 A2 B2 C2 --seeds CMP_FINAL --n 20 --tag final --all-six-fixed

SEED BLOCKS: CMP_DEV (development), CMP_VALID (NEW, fresh: the Phase 1 -> Phase 2 comparison), CMP_FINAL (untouched until all six
candidates are fixed). Every use of CMP_VALID / CMP_FINAL is written to results/seed_ledger.json. CMP_VALID refuses a candidate
set different from the one it was first used with (it must stay fresh for what it is meant to decide); CMP_FINAL refuses anything
but the six fixed candidates and refuses a second use.
MATCHED: every candidate and both directions run on the same (cell, seed) list (six cells, n standable-or-not seeds per cell; the
non-standable starts are excluded and counted, as before).
PER CANDIDATE AND DIRECTION: completion (HOLD_HOME without a protective stop) with a Wilson 95 % interval; protective stops and their
reasons; final heading error (mean, p95 |error|); overshoot p95; settled-and-still rate (the 5 s hold meets every T6 limit);
turn time; displacement from the start (A's measure; reported for all); arc deviation and intended-endpoint error (B / C);
FLOOR SPACE swept by the whole robot (median, p95) and the clearance radius around the start point (median, p95); and each
candidate's own frozen pass criteria (A: turn_in_place_v1 T1-T6; B / C: arc criteria) left and right separately; command
handling (turn_commands scenario, one per cell).
OUTPUT results/compare_<tag>/: summary.json, rows.json, table.md, reliability_vs_space.png
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cmp_sim as CS  # noqa: E402
import cmp_scenarios as SC  # noqa: E402
import cmp_candidates as CC  # noqa: E402

SEEDS = {**CS.SEEDS, 'CMP_VALID': 303_000_000}          # CMP_VALID: new, fresh (303.0M - 303.106M), disjoint from every block
LEDGER = CS.EXP / 'results' / 'seed_ledger.json'
SIX = {'A1', 'B1', 'C1', 'A2', 'B2', 'C2'}
HOLD_LIM = dict(drift=5.0, yaw=0.5, slide=3.0, loaded=0.99, tilt=3.0)


def seed_list(block, cell, n, offset=0):
    return list(range(SEEDS[block] + 1000 * CS.CELL_NAMES.index(cell) + offset, SEEDS[block] + 1000 * CS.CELL_NAMES.index(cell) + offset + n))


def check_blocks():
    span = 6 * 1000 + 100_000
    blocks = {k: (v, v + (CS.TRAIN_SPAN if k == 'ARC_TRAIN' else span)) for k, v in SEEDS.items()}
    blocks['older experiments'] = (0, 104_000_000)
    ks = list(blocks)
    for i in range(len(ks)):
        for j in range(i + 1, len(ks)):
            a, b = blocks[ks[i]], blocks[ks[j]]
            assert a[1] <= b[0] or b[1] <= a[0], f'seed blocks overlap: {ks[i]} {a} / {ks[j]} {b}'
    return blocks


def ledger_gate(block, cands, tag, all_six):
    led = json.loads(LEDGER.read_text()) if LEDGER.exists() else {'uses': []}
    names = sorted(c['name'] for c in cands)
    prior = [u for u in led['uses'] if u['block'] == block]
    if block == 'CMP_FINAL':
        if not all_six or set(names) != SIX:
            raise SystemExit('CMP_FINAL is reserved for the comparison after A1 B1 C1 A2 B2 C2 are all fixed (pass all six and --all-six-fixed)')
        if prior:
            raise SystemExit(f'CMP_FINAL was already used ({prior[0]["time"]}); it is a one-time held-out evaluation')
    if block == 'CMP_VALID' and prior and sorted(prior[0]['cands']) != names:
        raise SystemExit(f"CMP_VALID was first used for {prior[0]['cands']}; it stays fresh for that decision - use CMP_DEV for anything else")
    if block in ('CMP_VALID', 'CMP_FINAL'):
        led['uses'].append({'block': block, 'cands': names, 'policies': {c['name']: c.get('policy') for c in cands}, 'tag': tag,
                            'time': time.strftime('%Y-%m-%dT%H:%M:%S')})
        LEDGER.write_text(json.dumps(led, indent=1))


def wilson(k, n, z=1.96):
    if n == 0:
        return (float('nan'), float('nan'))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def q(x, p):
    x = [v for v in x if v is not None and np.isfinite(v)]
    return float(np.percentile(x, p)) if x else float('nan')


def still(r):
    return (r['reached_hold'] and not r['unsafe'] and r['stayed_hold'] and r['hold_drift_mm'] <= HOLD_LIM['drift']
            and abs(r['hold_yaw_drift_deg']) <= HOLD_LIM['yaw'] and r['hold_foot_slide_mm'] <= HOLD_LIM['slide'] and r['hold_liftoffs'] == 0
            and r['hold_both_loaded'] >= HOLD_LIM['loaded'] and r['hold_tilt_deg'] <= HOLD_LIM['tilt'])


def summarize(rows, cand, A):
    out = {}
    turn = [r for r in rows if r.get('scenario', 'turn') == 'turn' and r.get('standable') and 'error' not in r]
    for d in ('left', 'right'):
        rr = [r for r in turn if r['direction'] == d]
        n = len(rr)
        done = [r for r in rr if r['completed'] and not r['unsafe']]
        k = len(done)
        stops = [r for r in rr if r['unsafe']]
        reasons = {}
        for r in stops:
            reasons[r['unsafe_reason']] = reasons.get(r['unsafe_reason'], 0) + 1
        err = [r['heading_err_deg'] for r in done]
        s = {'n': n, 'completed': k, 'completion': k / n if n else float('nan'), 'completion_ci95': wilson(k, n),
             'stops': len(stops), 'stop_rate': len(stops) / n if n else float('nan'), 'stop_ci95': wilson(len(stops), n), 'stop_reasons': reasons,
             'no_hold_timeouts': sum(1 for r in rr if not r['completed'] and not r['unsafe']),
             'heading_err_mean_deg': float(np.mean(err)) if err else float('nan'), 'heading_err_p95_abs_deg': q([abs(e) for e in err], 95),
             'overshoot_p95_deg': q([r['overshoot_deg'] for r in done], 95),
             'settled_still': sum(still(r) for r in done) / n if n else float('nan'), 'turn_s_median': q([r['turn_s'] for r in done], 50),
             'max_disp_p95_mm': q([r['max_dist_mm'] for r in done], 95), 'final_disp_median_mm': q([r['final_disp_mm'] for r in done], 50),
             'swept_cm2_median': q([r.get('swept_area_cm2') for r in done], 50), 'swept_cm2_p95': q([r.get('swept_area_cm2') for r in done], 95),
             'clearance_mm_median': q([r.get('clearance_radius_mm') for r in done], 50), 'clearance_mm_p95': q([r.get('clearance_radius_mm') for r in done], 95),
             'robot_area_cm2': q([r.get('robot_area_cm2') for r in done], 50)}
        if cand['kind'] == 'arc':
            s.update(arc_dev_p95_mm=q([r['arc_dev_max_mm'] for r in done], 95), end_err_median_mm=q([r['end_err_mm'] for r in done], 50),
                     end_err_p95_mm=q([r['end_err_mm'] for r in done], 95), end_along_mean_mm=q([r['end_along_mm'] for r in done], 50),
                     end_across_mean_mm=q([r['end_across_mm'] for r in done], 50))
        out[d] = s
    # own frozen criteria
    if cand['kind'] == 'pivot':
        import tip_criteria as TCR
        res = TCR.evaluate(rows, A)
        key = '_pass_T1_T6'
    else:
        import arc_criteria as AC
        res = AC.evaluate(rows, A, cand['radius'])
        key = '_pass_gate'
    out['criteria'] = {d: {'pass': res[d][key], 'fails': [k for k, v in res[d].items() if not k.startswith('_') and not v['pass']]} for d in ('left', 'right')}
    out['criteria']['T7_commands'] = res.get('T7_commands')
    out['criteria']['T8_symmetry'] = res.get('T8_symmetry')
    out['excluded_not_standable'] = res['excluded_not_standable']
    out['errors'] = res['errors']
    return out


def fmt(v, d=1, pct=False):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return '–'
    return f'{100 * v:.{d}f} %' if pct else f'{v:.{d}f}'


def table_md(S, cands, A, block, n_cell):
    L = [f'# Turn comparison, ±{A:.0f}°, seed block {block} ({n_cell} seeds per cell × 6 cells, matched, left and right separately)', '']
    hdr = ['', *[f"{c['name']} {d}" for c in cands for d in ('L', 'R')]]
    L.append('| ' + ' | '.join(hdr) + ' |')
    L.append('|' + '---|' * len(hdr))

    def row(lab, fn):
        L.append('| ' + ' | '.join([lab] + [fn(S[c['name']][d], c) for c in cands for d in ('left', 'right')]) + ' |')
    row('turns scored', lambda s, c: str(s['n']))
    row('completed (95 % CI)', lambda s, c: f"{fmt(s['completion'], 0, True)} ({fmt(s['completion_ci95'][0], 0, True)}–{fmt(s['completion_ci95'][1], 0, True)})")
    row('protective stops', lambda s, c: f"{s['stops']} " + (str(s['stop_reasons']).replace("'", '') if s['stops'] else ''))
    row('heading error mean / p95 (deg)', lambda s, c: f"{fmt(s['heading_err_mean_deg'])} / {fmt(s['heading_err_p95_abs_deg'])}")
    row('overshoot p95 (deg)', lambda s, c: fmt(s['overshoot_p95_deg']))
    row('settled and still', lambda s, c: fmt(s['settled_still'], 0, True))
    row('turn time median (s)', lambda s, c: fmt(s['turn_s_median']))
    row('displacement max p95 / final median (mm)', lambda s, c: f"{fmt(s['max_disp_p95_mm'], 0)} / {fmt(s['final_disp_median_mm'], 0)}")
    row('arc deviation p95 (mm)', lambda s, c: fmt(s.get('arc_dev_p95_mm'), 0) if c['kind'] == 'arc' else 'n/a')
    row('endpoint error median / p95 (mm)', lambda s, c: f"{fmt(s.get('end_err_median_mm'), 0)} / {fmt(s.get('end_err_p95_mm'), 0)}" if c['kind'] == 'arc' else 'n/a')
    row('floor swept median / p95 (cm²)', lambda s, c: f"{fmt(s['swept_cm2_median'], 0)} / {fmt(s['swept_cm2_p95'], 0)}")
    row('clearance radius median / p95 (mm)', lambda s, c: f"{fmt(s['clearance_mm_median'], 0)} / {fmt(s['clearance_mm_p95'], 0)}")
    L.append('| own pass criteria | ' + ' | '.join(('PASS' if S[c['name']]['criteria'][d]['pass'] else 'fail: ' + ', '.join(S[c['name']]['criteria'][d]['fails']))
                                                    for c in cands for d in ('left', 'right')) + ' |')
    L += ['', 'Robot footprint at rest ≈ ' + fmt(S[cands[0]['name']]['left']['robot_area_cm2'], 0) + ' cm². Floor swept = union of the top-down shadows of all 13 '
          'robot collision boxes during the turn (2 mm grid). Clearance radius = farthest swept point from the start torso position. '
          'Completion = HOLD_HOME without a protective stop. Settled and still = the 5 s hold meets every T6 limit.']
    for c in cands:
        t7 = S[c['name']]['criteria'].get('T7_commands')
        if t7:
            L.append(f"- {c['name']} command handling: {fmt(t7['value'], 0, True)} of {t7['n']} ({'PASS' if t7['pass'] else 'fail'})")
    return '\n'.join(L) + '\n'


def plot(S, cands, A, block, path):
    """reliability (completion, Wilson 95 % CI) vs floor space (median swept area): one point per candidate and direction."""
    from PIL import Image, ImageDraw, ImageFont

    def font(sz, b=False):
        for p in (('/System/Library/Fonts/Supplemental/Arial Bold.ttf',) if b else ('/System/Library/Fonts/Supplemental/Arial.ttf',)):
            try:
                return ImageFont.truetype(p, sz)
            except OSError:
                pass
        return ImageFont.load_default()
    SER = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17']
    s2 = 2
    Wd, Hd = 1100 * s2, 700 * s2
    im = Image.new('RGB', (Wd, Hd), '#ffffff')
    d = ImageDraw.Draw(im)
    x0, y0, x1, y1 = 110 * s2, 130 * s2, 820 * s2, 610 * s2
    xs = [S[c['name']][dd]['swept_cm2_median'] for c in cands for dd in ('left', 'right')]
    xs = [v for v in xs if np.isfinite(v)] or [0, 1]
    xlo, xhi = 0.85 * min(xs), max(xs) * 1.12
    X = lambda v: x0 + (x1 - x0) * (v - xlo) / (xhi - xlo)
    Y = lambda v: y1 - (y1 - y0) * v
    d.text((40 * s2, 24 * s2), f'Reliability vs floor space, ±{A:.0f}° turns ({block})', fill='#191919', font=font(24 * s2, True))
    d.text((40 * s2, 62 * s2), 'Completion = HOLD_HOME without a protective stop (bar: Wilson 95 % interval). Floor space = median area swept by the '
                               'whole robot.', fill='#666666', font=font(14 * s2))
    for v in np.linspace(0, 1, 6):
        d.line([(x0, Y(v)), (x1, Y(v))], fill='#e7e7e7', width=s2)
        d.text((x0 - 50 * s2, Y(v) - 8 * s2), f'{100 * v:.0f} %', fill='#666666', font=font(13 * s2))
    step = next(s for s in (10, 20, 25, 50, 100, 200, 250, 500, 1000) if (xhi - xlo) / s <= 8)
    v = math.ceil(xlo / step) * step
    while v <= xhi:
        d.line([(X(v), y0), (X(v), y1)], fill='#e7e7e7', width=s2)
        d.text((X(v) - 14 * s2, y1 + 8 * s2), f'{v:.0f}', fill='#666666', font=font(13 * s2))
        v += step
    d.line([(x0, y1), (x1, y1)], fill='#c2c2c2', width=s2)
    d.text(((x0 + x1) / 2 - 120 * s2, y1 + 32 * s2), 'floor area swept, median (cm²)', fill='#666666', font=font(14 * s2))
    d.text((20 * s2, y0 - 28 * s2), 'turns completed', fill='#666666', font=font(14 * s2))
    for ci, c in enumerate(cands):
        col = SER[ci % len(SER)]
        for dd, filled, dx in (('left', True, -4), ('right', False, 4)):
            s = S[c['name']][dd]
            if not np.isfinite(s['swept_cm2_median']):
                continue
            px, py = X(s['swept_cm2_median']) + dx * s2, Y(s['completion'])
            lo, hi = s['completion_ci95']
            d.line([(px, Y(lo)), (px, Y(hi))], fill=col, width=2 * s2)
            r = 7 * s2
            d.ellipse([px - r, py - r, px + r, py + r], fill=col if filled else '#ffffff', outline=col, width=3 * s2)
            lab = f"{c['name']} {dd[0].upper()}"
            tw = d.textlength(lab, font=font(13 * s2))
            ty = py - (26 if filled else -10) * s2 - 8 * s2 * (ci % 2)
            d.text((px - tw - 10 * s2 if filled else px + 10 * s2, ty), lab, fill='#191919', font=font(13 * s2))
    lx, ly = 850 * s2, 120 * s2
    for ci, c in enumerate(cands):
        col = SER[ci % len(SER)]
        d.ellipse([lx, ly + 4 * s2, lx + 14 * s2, ly + 18 * s2], fill=col)
        d.text((lx + 22 * s2, ly), c['name'], fill='#191919', font=font(15 * s2, True))
        d.text((lx + 22 * s2, ly + 20 * s2), c['label'][:34], fill='#666666', font=font(11 * s2))
        ly += 52 * s2
    d.ellipse([lx, ly + 4 * s2, lx + 14 * s2, ly + 18 * s2], fill='#666666')
    d.text((lx + 22 * s2, ly), 'filled = turn_left', fill='#191919', font=font(13 * s2))
    d.ellipse([lx, ly + 28 * s2, lx + 14 * s2, ly + 42 * s2], fill='#ffffff', outline='#666666', width=2 * s2)
    d.text((lx + 22 * s2, ly + 24 * s2), 'hollow = turn_right', fill='#191919', font=font(13 * s2))
    im.resize((Wd // s2, Hd // s2), Image.LANCZOS).save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cands', nargs='+', required=True)
    ap.add_argument('--seeds', required=True, choices=['CMP_DEV', 'CMP_VALID', 'CMP_FINAL'])
    ap.add_argument('--n', type=int, default=10, help='seeds per cell')
    ap.add_argument('--angle', type=float, default=15.0)
    ap.add_argument('--offset', type=int, default=0, help='CMP_DEV only: offset inside the block')
    ap.add_argument('--tag', required=True)
    ap.add_argument('--workers', type=int, default=7)
    ap.add_argument('--all-six-fixed', action='store_true')
    ap.add_argument('--replot', action='store_true', help='redraw table / plot of an existing tag from its summary.json (no episodes)')
    a = ap.parse_args()
    check_blocks()
    if a.seeds != 'CMP_DEV' and a.offset:
        raise SystemExit('--offset is for CMP_DEV only (validation / final seeds always start at the block start)')
    cands = [CC.get(n) for n in a.cands]
    out = CS.EXP / 'results' / f'compare_{a.tag}'
    if out.exists() and not a.replot:
        raise SystemExit(f'{out} exists (new tag required; nothing is overwritten)')
    if a.replot:
        J = json.loads((out / 'summary.json').read_text())
        (out / 'table.md').write_text(table_md(J['summary'], cands, a.angle, a.seeds, a.n))
        plot(J['summary'], cands, a.angle, a.seeds, out / 'reliability_vs_space.png')
        return print('replotted', out)
    ledger_gate(a.seeds, cands, a.tag, a.all_six_fixed)
    out.mkdir(parents=True)
    tasks = []
    for c in cands:
        for cell in CS.CELL_NAMES:
            ss = seed_list(a.seeds, cell, a.n, a.offset)
            for s in ss:
                for sg in (1, -1):
                    tasks.append(dict(cand=c, cell=cell, seed=s, angle_deg=sg * a.angle, post_hold_s=5.0, sweep=True))
            tasks.append(dict(cand=c, cell=cell, seed=ss[0], angle_deg=a.angle, scenario='turn_commands', sweep=False))
    t0 = time.time()
    rows = SC.run_many(tasks, a.workers, label=f'compare {a.tag}')
    for r in rows:
        r.pop('events', None)
    S = {c['name']: summarize([r for r in rows if r['cand'] == c['name']], c, a.angle) for c in cands}
    meta = {'cands': cands, 'seeds': a.seeds, 'seed_base': SEEDS[a.seeds], 'offset': a.offset, 'n_per_cell': a.n, 'angle_deg': a.angle,
            'wall_s': time.time() - t0, 'time': time.strftime('%Y-%m-%dT%H:%M:%S'), 'errors': sum('error' in r for r in rows)}
    (out / 'summary.json').write_text(json.dumps({'meta': meta, 'summary': S}, indent=1, default=float))
    (out / 'rows.json').write_text(json.dumps(rows, default=float))
    (out / 'table.md').write_text(table_md(S, cands, a.angle, a.seeds, a.n))
    plot(S, cands, a.angle, a.seeds, out / 'reliability_vs_space.png')
    print((out / 'table.md').read_text())
    print(f"{len(rows)} episodes, {meta['errors']} errors, {meta['wall_s']:.0f} s -> {out}")


if __name__ == '__main__':
    main()
