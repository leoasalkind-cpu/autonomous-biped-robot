#!/usr/bin/env python3
"""V12 held-out final (SIMULATION ONLY): runs/<run>/final/{report.md, summary.csv, episodes.csv, final.json, selected.json, videos/}.

    .venv/bin/python experiments/walk_v12/v12/final12.py --run <RUN_ID> [--no-video]

Policies on IDENTICAL held-out FINAL episodes (30 seeds x 2 mass placements x low / normal grips, 20 s Pi profile, 1.806 kg): the parent
V11 V9B-C1 1500k, the frozen comparators V11 V9B-C2 2000k and V9-B 6500k, and each arm's selected checkpoint (best.json) with the swing lift it
was selected with; an arm selected WITH a lift is also run WITHOUT it (what the unmodified Pi controller would do). Paired 95 % intervals vs
the parent. Videos: one matched representative episode (median parent-vs-arms score12, normal grip) with every policy, side | front | top
with the 50 mm floor ruler, real time + quarter-speed startup and touchdown; one failure (worst episode) per arm beside the parent on the
same episode. Resumable: rows are cached in final/rows.json.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common12 as C12  # noqa: E402
import eval12 as E12  # noqa: E402

KEYS_T = [('score12', 'score12', 3), ('stopped', 'stops', 2), ('broke', 'protective stop (impact / overspeed)', 2), ('fell', 'falls', 2), ('travel_m', 'travel m', 3),
          ('travel_2p5', 'startup travel (0-2.5 s) m', 3), ('travel_est', 'cruise travel m', 3), ('clear_med_mm_L', 'clearance L mm', 1), ('clear_med_mm_R', 'clearance R mm', 1),
          ('hit20_L', '20 mm hit L', 2), ('hit20_R', '20 mm hit R', 2), ('hit25_L', '25 mm hit L', 2), ('hit25_R', '25 mm hit R', 2), ('hit35_L', '35 mm hit L', 2),
          ('hit35_R', '35 mm hit R', 2), ('hit50_L', '50 mm hit L', 2), ('hit50_R', '50 mm hit R', 2), ('gate_fwd_share_L', 'loaded forward landing L', 2),
          ('gate_fwd_share_R', 'loaded forward landing R', 2), ('toe_share_L', 'swing toe-contact share L', 3), ('toe_share_R', 'swing toe-contact share R', 3),
          ('kick_drag_L', 'kick-then-drag L', 2), ('kick_drag_R', 'kick-then-drag R', 2), ('slip_rate', 'loaded-foot slip mm/s', 1), ('slip_mm', 'loaded-foot slip mm (raw, per walk)', 0),
          ('drag_share', 'swing-toe drag share', 3), ('lean_dev_deg_L', 'touchdown leg lean vs neutral L deg (+ out)', 1), ('lean_dev_deg_R', 'touchdown leg lean vs neutral R deg', 1),
          ('frontal_deg_L', 'touchdown frontal angle L deg (absolute)', 1), ('frontal_deg_R', 'touchdown frontal angle R deg', 1),
          ('stance_lean_mean_deg_L', 'stance lean L deg', 1), ('stance_lean_mean_deg_R', 'stance lean R deg', 1), ('cm_lean_mean_deg', 'common-mode lean deg (double support)', 1),
          ('dm_lean_absmean_deg', 'weight-transfer (differential) |deg|', 1), ('width_ratio_L', 'width / standing width L', 2), ('width_ratio_R', 'width / standing width R', 2),
          ('xt_peak_m', 'cross-track peak m', 3), ('xt_final_abs_m', 'end drift m', 3), ('head_max_deg', 'heading max deg', 1), ('bilateral', 'bilateral clean steps', 2),
          ('pitch_fwd_max', 'max forward pitch deg', 1), ('ret_success', 'return-to-crouch success', 2), ('phase_startup_score', 'startup phase', 2),
          ('phase_steady_score', 'cruise phase', 2), ('ff_mm', 'swing lift mm (sim-only)', 0)]
PAIR = ['score12', 'stopped', 'broke', 'travel_m', 'weak_hit20', 'weak_hit25', 'clear_med_mm_L', 'clear_med_mm_R', 'lean_absdev_deg_L', 'lean_absdev_deg_R', 'cm_lean_absmean_deg',
        'width_ratio_L', 'width_ratio_R', 'slip_rate', 'slip_mm', 'weak_toe_share', 'kick_drag_L', 'kick_drag_R', 'xt_final_abs_m', 'ret_success']


def selected(root, cfg):
    sel = {'PARENT': {'stem': cfg['parent']['stem'], 'ff_m': 0.0, 'label': cfg['parent']['label']}}
    for k, v in cfg['controls'].items():
        sel[k] = {'stem': v['stem'], 'ff_m': 0.0, 'label': v['label']}
    for arm in C12.ARMS:
        b = json.loads((root / arm / 'best.json').read_text()) if (root / arm / 'best.json').exists() else None
        if not b or b['checkpoint'] == 'checkpoint_0k':
            sel[arm] = {'stem': cfg['parent']['stem'], 'ff_m': 0.0, 'label': f'{arm}: no eligible improvement (= parent)', 'checkpoint': 'checkpoint_0k'}
            continue
        stem = (root / arm / 'checkpoints' / b['checkpoint']).relative_to(C12.PKG).as_posix()
        sel[arm] = {'stem': stem, 'ff_m': float(b.get('ff_m_applied', 0.0)), 'label': f"V12-{arm} {b['checkpoint']}", 'checkpoint': b['checkpoint'], 'dev_score12': b['score'],
                    'H_mm': 1000 * b.get('H_m', 0.025)}
        if sel[arm]['ff_m'] > 0:
            sel[f'{arm}_nolift'] = dict(sel[arm], ff_m=0.0, label=sel[arm]['label'] + ' WITHOUT the swing lift (unmodified controller)')
    for n, s in sel.items():
        p = C12.PKG / s['stem']
        s['zip_sha256'] = C12.sha(str(p) + '.zip')
        s['vecnormalize_sha256'] = C12.sha(str(p) + '_vecnormalize.pkl')
        s['config_sha256'] = C12.sha(str(p) + '_config.json')
        if Path(str(p) + '_v12.json').exists():
            s['controller_sha256'] = C12.sha(str(p) + '_v12.json')
    return sel


def f(v, d):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return '-'
    return f'{v:.{d}f}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--no-video', action='store_true')
    ap.add_argument('--workers', type=int, default=9)
    ap.add_argument('--seeds', type=int, default=None)
    a = ap.parse_args()
    t0 = time.time()
    root = C12.RUNS / a.run
    cfg_path = str(root / 'config_used.json')
    cfg = C12.load_config(cfg_path)
    out = root / 'final'
    out.mkdir(exist_ok=True)
    sel = selected(root, cfg)
    (out / 'selected.json').write_text(json.dumps(sel, indent=1) + '\n')
    sec = float(cfg['eval']['final_seconds'][-1])
    seeds = E12.seeds(cfg, 'FINAL', a.seeds or cfg['eval']['final_seeds'])
    rc = out / 'rows.json'
    rows = json.loads(rc.read_text()) if rc.exists() else []
    done = {r['name'] for r in rows}
    todo = {n: (str(C12.PKG / s['stem']) + '.zip', s['ff_m']) for n, s in sel.items() if n not in done}
    if todo:
        P = E12.pool(a.workers)
        for g in E12.GRIPS:
            rows += E12.evaluate(todo, g, seeds, P, 0.025, sec, cfg, cfg_path=cfg_path)
        P.close()
        rc.write_text(json.dumps(rows, default=float) + '\n')
    names = list(sel)
    S = {n: {g: E12.summarize([r for r in rows if r['grip'] == g], n) for g in E12.GRIPS} for n in names}
    for n in names:
        S[n]['both'] = E12.summarize(rows, n)
    P2 = {n: {k: E12.paired(rows, n, 'PARENT', k) for k in PAIR} for n in names if n != 'PARENT'}
    # milestones per foot (FINAL, both grips): a milestone counts as reached by a foot when >= 70 % of its established swings clear it
    mil = {n: {foot: [m for m in (20, 25, 35, 50) if S[n]['both'].get(f'hit{m}_{foot}', 0.0) >= 0.70] for foot in C12.FOOT} for n in names}
    dev = {}
    for arm in C12.ARMS:
        st = root / arm / 'v12_state.json'
        if st.exists():
            s = json.loads(st.read_text())
            dev[arm] = {'stages': s.get('stages'), 'top_graduated': s.get('top_graduated'), 'rescreens': s.get('rescreens'), 'best': s.get('best'), 'steps': s.get('steps')}
    with open(out / 'summary.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['policy', 'grip'] + [k for k, _, _ in KEYS_T])
        for n in names:
            for g in ('both',) + E12.GRIPS:
                w.writerow([n, g] + [S[n][g].get(k) for k, _, _ in KEYS_T])
    with open(out / 'episodes.csv', 'w', newline='') as fh:
        cols = ['name', 'grip', 'placement', 'seed', 'mu', 'seconds', 'stop', 'stop_t'] + [k for k in E12.KEYS if k not in ('stop',)]
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow(r)
    # videos
    vids = {}
    if not a.no_video:
        import v11_video as VV
        import v9_video as V9V
        from env_v12 import V12Env
        arms = [n for n in names if n in C12.ARMS]
        R20 = [r for r in rows if r['grip'] == 'normal' and r['name'] in arms]
        by = {}
        for r in R20:
            by.setdefault((r['seed'], r['placement']), []).append(r['score12'])
        mean_ep = {k: float(np.mean(v)) for k, v in by.items() if len(v) == len(arms)}
        vd = out / 'videos'
        vd.mkdir(exist_ok=True)
        env = V12Env(C12.cfg_d_for(cfg, None, 0.025, 0.0, seconds=sec))
        views = V9V.Views(env.env.model)

        def film(walkers, grip, seed, pl, d, tag):
            if (d / 'meta.json').exists():
                return
            d.mkdir(parents=True, exist_ok=True)
            runs = {}
            mu = E12.grip_mu(cfg, grip, seed)
            for w in walkers:
                s = sel[w]
                runs[w] = E12.run({'name': w, 'zip': str(C12.PKG / s['stem']) + '.zip', 'ff_m': s['ff_m'], 'H': 0.025, 'seconds': sec, 'placement': pl, 'seed': seed,
                                   'grip': grip, 'mu': mu, 'cfg_path': cfg_path, 'capture': True})
            tmax = max(runs[w]['capture']['t'][-1] for w in walkers)
            VV.render(walkers, runs, views, d, 'walk_side_front_top_1x', np.arange(0.0, tmax + 1e-9, 1 / 30.0), ('side', 'front', 'top'))
            VV.render(walkers, runs, views, d, 'startup_side_front_0.25x', np.arange(0.0, 3.0 + 1e-9, 1 / 120.0), ('side', 'front'), extra='  [0.25x]')
            al = {}
            for w in walkers:
                td = [x for x in runs[w]['tds'] if x['alt'] and x['t_td'] >= 4.0]
                al[w] = td[0]['t_td'] if td else 4.0
            VV.render(walkers, runs, views, d, 'touchdown_side_front_0.25x', np.arange(-0.30, 0.40 + 1e-9, 1 / 120.0), ('side', 'front'), extra='  [0.25x, aligned to its touchdown]', align=al)
            for w in walkers:
                with open(d / f'touchdowns_{w}.csv', 'w', newline='') as fh:
                    wr = csv.writer(fh)
                    wr.writerow(['t_s', 'foot', 'alternating', 'max_load_bw', 'gap_mm', 'width_mm', 'width_ratio', 'frontal_deg', 'lean_dev_deg'])
                    for td in runs[w]['tds']:
                        wr.writerow([f"{td['t_td']:.2f}", C12.FOOT[int(td['foot'])], int(td['alt']), f"{td['max_load']:.2f}", f"{1000 * td['gap']:.1f}", f"{1000 * td['width']:.1f}",
                                     f"{td.get('width_ratio', float('nan')):.2f}", f"{td.get('frontal_deg', float('nan')):.1f}", f"{td.get('lean_dev_deg', float('nan')):.1f}"])
                with open(d / f'swings_{w}.csv', 'w', newline='') as fh:
                    wr = csv.writer(fh)
                    wr.writerow(['t_window_start_s', 'foot', 'peak_clearance_mm', 'toe_contact_ticks', 'window_ticks', 'gate'])
                    for s in runs[w]['swings']:
                        wr.writerow([f"{s['t0']:.2f}", C12.FOOT[int(s['foot'])], f"{1000 * s['h']:.1f}", s['toe'], s['n'], s.get('gate')])
            (d / 'meta.json').write_text(json.dumps({'tag': tag, 'walkers': {w: sel[w] for w in walkers}, 'grip': grip, 'mu': mu, 'seed': seed, 'placement': pl, 'seconds': sec,
                                                     'metrics': {w: {k: runs[w].get(k) for k in ('score12', 'stop', 'travel_m', 'clear_med_mm_L', 'clear_med_mm_R', 'lean_dev_deg_L',
                                                                                                  'lean_dev_deg_R', 'cm_lean_mean_deg', 'width_ratio_L', 'width_ratio_R', 'slip_rate')}
                                                                 for w in walkers}}, indent=1, default=float) + '\n')
        if mean_ep:
            med = float(np.median(list(mean_ep.values())))
            seed, pl = min(mean_ep, key=lambda k: (abs(mean_ep[k] - med), k[0]))
            walkers = ['PARENT', 'C2'] + arms
            film(walkers, 'normal', seed, pl, vd / 'representative', 'representative (matched episode)')
            vids['representative'] = {'seed': seed, 'placement': pl, 'grip': 'normal', 'walkers': walkers}
        for arm in arms:
            Rn = [r for r in rows if r['name'] == arm]
            if not Rn:
                continue
            fr = min(Rn, key=lambda r: (-r['stopped'], r['score12'], r['seed']))
            film([arm, 'PARENT'], fr['grip'], fr['seed'], fr['placement'], vd / f'failure_{arm}', f'failure of {arm} (its worst 20 s episode)')
            vids[f'failure {arm}'] = {'seed': fr['seed'], 'placement': fr['placement'], 'grip': fr['grip'], 'stop': fr['stop'], 'score12': fr['score12']}
        (vd / 'videos.json').write_text(json.dumps(vids, indent=1, default=float) + '\n')
    res = {'run': a.run, 'selected': sel, 'summary': S, 'paired_vs_parent': P2, 'milestones_final': mil, 'dev_curriculum': dev, 'videos': vids, 'seeds': seeds,
           'minutes': round((time.time() - t0) / 60, 1)}
    (out / 'final.json').write_text(json.dumps(res, indent=1, default=float) + '\n')
    (out / 'report.md').write_text(report(res, cfg, root))
    print((out / 'report.md').read_text())
    print(f'[V12 final] {res["minutes"]} min -> {out.relative_to(C12.PKG)}', flush=True)


def ci(p, d=2, scale=1.0):
    return f"{scale * p['mean']:+.{d}f} [{scale * p['ci'][0]:+.{d}f}, {scale * p['ci'][1]:+.{d}f}]"


def report(res, cfg, root):
    S, P2, sel = res['summary'], res['paired_vs_parent'], res['selected']
    names = list(sel)
    feas = json.loads((root / 'feasibility.json').read_text())
    L = [f"# BlueBot V12 held-out final (simulation only), run `{res['run']}`", '',
         f"Held-out FINAL seeds ({len(res['seeds'])}) x 2 mass placements (1.806 kg) x low / normal grips, 20 s Pi profile (0 -> 0.025 m/s at 0.010 m/s^2, "
         'then the Pi return to crouch); every policy on identical episodes; physical left / right (foot 0 = left). Simulation grips only.', '',
         '## Selected checkpoints and hashes', '', '| policy | checkpoint | swing lift (sim-only) | zip sha256 (= Pi policy.model_sha256) | vecnormalize sha256 | controller (_v12.json) sha256 |',
         '|---|---|---|---|---|---|']
    for n, s in sel.items():
        L.append(f"| {n} | `{s['stem']}` | {1000 * s['ff_m']:.0f} mm | `{s['zip_sha256']}` | `{s['vecnormalize_sha256'][:16]}` | `{s.get('controller_sha256', '-')[:16]}` |")
    L += ['', '## Clearance milestones', '', f"Feasibility (frozen before training): {feas['diagnosis']} Trained ladder: {feas['ladder_trained_mm']} mm.", '']
    for arm, d in res['dev_curriculum'].items():
        L.append(f"- **{arm}** (DEV, training): stages {[(round(1000 * s['H']), round(1000 * s['ff_m'])) for s in (d['stages'] or [])]} (H mm, lift mm); "
                 f"graduated: {[round(1000 * x['H']) for x in (d.get('top_graduated') or [])] or 'none at the top'}; re-screens: "
                 f"{[(r['H'], [(t['lift_mm'], t['ok']) for t in r['tried']]) for r in (d.get('rescreens') or [])] or 'none'}")
    L += ['', 'Milestones reached on the held-out episodes (>= 70 % of established swings of that foot clear it, both grips):', '',
          '| policy | left foot | right foot |', '|---|---|---|']
    for n in names:
        L.append(f"| {n} | {res['milestones_final'][n]['L'] or 'none'} | {res['milestones_final'][n]['R'] or 'none'} |")
    L += ['', '## Summary (20 s, low + normal grips)', '', '| metric | ' + ' | '.join(names) + ' |', '|---|' + '---|' * len(names)]
    for k, lab, d in KEYS_T:
        L.append(f'| {lab} | ' + ' | '.join(f(S[n]['both'].get(k), d) for n in names) + ' |')
    L += ['', '## Low vs normal grip', '', '| policy | score12 low / normal | stops low / normal | slip mm/s low / normal | weak 20 mm hit low / normal | cm lean low / normal |', '|---|---|---|---|---|---|']
    for n in names:
        L.append(f"| {n} | {f(S[n]['low']['score12'], 3)} / {f(S[n]['normal']['score12'], 3)} | {f(S[n]['low']['stopped'], 2)} / {f(S[n]['normal']['stopped'], 2)} | "
                 f"{f(S[n]['low']['slip_rate'], 1)} / {f(S[n]['normal']['slip_rate'], 1)} | {f(S[n]['low']['weak_hit20'], 2)} / {f(S[n]['normal']['weak_hit20'], 2)} | "
                 f"{f(S[n]['low']['cm_lean_mean_deg'], 1)} / {f(S[n]['normal']['cm_lean_mean_deg'], 1)} |")
    L += ['', '## Paired differences vs the parent (mean [95 %], identical episodes)', '', '| policy | ' + ' | '.join(PAIR) + ' |', '|---|' + '---|' * len(PAIR)]
    for n, p in P2.items():
        L.append(f'| {n} | ' + ' | '.join(ci(p[k], 3 if k in ('score12', 'weak_hit20', 'weak_hit25', 'width_ratio_L', 'width_ratio_R', 'weak_toe_share', 'xt_final_abs_m') else 1) for k in PAIR) + ' |')
    L += ['', '## Answers', '']
    for arm in [n for n in names if n in C12.ARMS]:
        p = P2[arm]
        lean_better = p['lean_absdev_deg_L']['ci'][1] < 0 and p['lean_absdev_deg_R']['ci'][1] < 0
        cm_better = p['cm_lean_absmean_deg']['ci'][1] < 0
        costs = [k for k, bad in (('slip_rate', p['slip_rate']['ci'][0] > 0), ('weak_toe_share', p['weak_toe_share']['ci'][0] > 0), ('stopped', p['stopped']['ci'][0] > 0),
                                  ('broke', p['broke']['ci'][0] > 0), ('kick_drag', p['kick_drag_L']['ci'][0] > 0 or p['kick_drag_R']['ci'][0] > 0)) if bad]
        L.append(f"- **{arm}** ({sel[arm]['label']}, swing lift {1000 * sel[arm]['ff_m']:.0f} mm): touchdown leg lean |dev| L / R {ci(p['lean_absdev_deg_L'], 1)} / "
                 f"{ci(p['lean_absdev_deg_R'], 1)} deg, common-mode {ci(p['cm_lean_absmean_deg'], 1)} deg -> leg lean {'IMPROVED' if (lean_better or cm_better) else 'not improved'}; "
                 f"width L / R {ci(p['width_ratio_L'], 3)} / {ci(p['width_ratio_R'], 3)} x W0; weaker-foot 20 mm hit {ci(p['weak_hit20'], 3)}, 25 mm {ci(p['weak_hit25'], 3)}; "
                 f"costs (interval above 0): {', '.join(costs) if costs else 'none in slip, toe drag, stops, protective stops or kick-then-drag'}.")
    L += ['', '## Hardware notes', '',
          '- The swing lift is a simulation-only controller difference; any arm selected with a lift > 0 needs the same lift implemented and validated on the Pi before a floor trial (its `_nolift` row shows the unmodified controller).',
          '- Pi speed cap, 5 s floor limit, 15.0 deg tilt and every other protection are unchanged; nothing here was deployed.', '',
          'Files: `summary.csv`, `episodes.csv`, `final.json`, `selected.json`, `videos/` (representative + one failure per arm; side | front | top; 50 mm floor ruler).']
    return '\n'.join(L) + '\n'


if __name__ == '__main__':
    main()
