#!/usr/bin/env python3
"""Surface evaluation + report (SIMULATION ONLY, Mac). Every walk = the full V19 session at 1.839 kg (converter at its ESTIMATED position),
Pi tilt rule + every Pi protection: walk 10 s at 0.025 m/s -> Stop_and_Stand -> hold 3 s -> Walk_Forward 5 s from standing -> Stop_and_Stand
-> hold 2 s. Surfaces = results/surface_ranges.json eval_surfaces (parquet, medium, high, rug; ESTIMATES).
  DEV4  (29200000..): checkpoint selection per child: 4 seeds x 2 placements per surface; key = failures incl. stalls over all surfaces,
        then parquet failures, then |sideways| median, then -distance.
  HELD4 (29500000.., never used before): frozen parent + the three selected children, IDENTICAL starts: 20 seeds x 2 placements per surface.
Outcome classes per walk: completed (10 s, no stop, >= 10 cm forward) / STALL (upright, no stop, < 10 cm) / fall (sim fall, broken) /
watchdog stop (by Pi reason). Parquet loss flag: child parquet successes < parent - 2, or parquet distance median < 95 % of the parent's.
    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python experiments/surface_20261209/eval_surf.py [--report-only]"""
import argparse
import hashlib
import json
import math
import multiprocessing as mp
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = HERE.parents[1]
sys.path.insert(0, str(HERE))
import surf as S  # noqa: E402
from surfenv import BRANCHES  # noqa: E402

RES = S.RES
STATUS = RES / 'eval_status.json'
DEV0, HELD0 = 29200000, 29500000
N_DEV, N_HELD = 4, 20
WORKERS = 9
MAX_CANDS = 5
SURFS = ('parquet', 'medium', 'high', 'rug')


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def st_load():
    return json.loads(STATUS.read_text()) if STATUS.exists() else {'log': []}


def st_save(s):
    STATUS.write_text(json.dumps(s, indent=1, default=str))


def say(s, m):
    line = f"{time.strftime('%H:%M:%S')} {m}"
    print(line, flush=True)
    s['log'].append(line)
    st_save(s)


def surfaces():
    return json.loads((RES / 'surface_ranges.json').read_text())['eval_surfaces']


def tasks(models, seed0, n):
    ev = surfaces()
    return [{'label': l, 'zip': str(z), 'family': 'v19', 'seed': seed0 + i, 'surface': sn, 'placement': pl, 'cond': 'nominal', 'set': 'SURF',
             'mass': '1.839', 'surf': ev[sn]} for l, z in models for sn in SURFS for pl in ('v7_shell', 'v7_cad') for i in range(n)]


def pool(T, s, tag):
    rows = []
    with mp.get_context('spawn').Pool(WORKERS, maxtasksperchild=40) as p:
        for i, r in enumerate(p.imap_unordered(S.run_surf, T, chunksize=1)):
            rows.append(r)
            if (i + 1) % 120 == 0 or i + 1 == len(T):
                say(s, f'{tag} {i + 1}/{len(T)}')
    return rows


def cands(b):
    run = S.RUNS / b
    ck = sorted((run / 'checkpoints').glob('c3_*k.zip'), key=lambda p: int(p.stem.split('_')[1][:-1]))
    ck = [p for p in ck if int(p.stem.split('_')[1][:-1]) >= 800]
    if len(ck) > MAX_CANDS - 1:
        idx = sorted({round(i * (len(ck) - 1) / (MAX_CANDS - 2)) for i in range(MAX_CANDS - 1)})
        ck = [ck[i] for i in idx]
    fin = sorted((run / 'final').glob('c3_final_*k.zip'))
    return [(f'{b}@{p.stem}', p) for p in ck + fin[-1:]]


def walk_fail(r):
    return bool(r['stop']) and r['stop_t'] <= 10.02


def is_fall(r):
    return str(r.get('stop_class') or '').startswith('sim fall')


def med(v):
    v = sorted(x for x in v if x is not None)
    return v[len(v) // 2] if v else None


def mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def corr(a, b):
    n = len(a)
    if n < 5:
        return None
    ma, mb = sum(a) / n, sum(b) / n
    sa, sb = math.sqrt(sum((x - ma) ** 2 for x in a)), math.sqrt(sum((y - mb) ** 2 for y in b))
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (sa * sb) if sa and sb else None


def agg(R):
    n = len(R)
    F = [r for r in R if walk_fail(r)]
    st = [r for r in R if r['stall']]
    ok = [r for r in R if not walk_fail(r) and not r['stall']]
    walked = [r for r in R if not walk_fail(r)]
    hold = [r for r in walked if (r.get('brake') or {}).get('hold_ok')]
    rr = [r for r in R if r.get('restart_reached')]
    rw = [r for r in rr if (r['restart'] or {}).get('walk_completed') and not r['restart_stall']]
    rh = [r for r in rr if (r['restart'] or {}).get('hold_ok')]
    E2 = [r['surf']['early_2s'] for r in R]
    foot = lambda side, k: med([r['foot'][side].get(k) for r in ok])  # noqa: E731
    sur = lambda side, k: med([(r['surf'][k] or {}).get(side) for r in ok])  # noqa: E731
    stepd = [(r['foot']['phys_left'].get('step_mm') or 0) - (r['foot']['phys_right'].get('step_mm') or 0) for r in ok]
    liftd = [(r['foot']['phys_left'].get('lift_mm') or 0) - (r['foot']['phys_right'].get('lift_mm') or 0) for r in ok]
    return {'n': n, 'completed': len(ok), 'stalls': len(st), 'falls': sum(1 for r in F if is_fall(r)),
            'watchdog': dict(Counter(r['stop'] for r in F if not is_fall(r))), 'failures': len(F) + len(st),
            'dist_med': med([r['dist_m'] for r in R]), 'dist_med_ok': med([r['dist_m'] for r in ok]),
            'lat_signed_mean_cm': mean([100 * r['lat_end_m'] for r in walked]), 'lat_abs_med_cm': med([abs(100 * r['lat_end_m']) for r in walked]),
            'head_abs_med_deg': med([abs(r['head_end_deg']) for r in walked if r['head_end_deg'] is not None]),
            'early': {'stops_first_2s': sum(1 for r in F if r['stop_t'] <= 2.0), 'peak_pitch_med': med([e['peak_pitch_deg'] for e in E2]),
                      'peak_roll_med': med([e['peak_abs_roll_deg'] for e in E2]), 'peak_tilt_max': max([e['peak_tilt_deg'] for e in E2] or [0]),
                      'min_margin_med': med([e['min_rule_margin_deg'] for e in E2]), 'dist_2s_med': med([e['dist_m'] for e in E2])},
            'steady': {'step_mm_L_R': [foot('phys_left', 'step_mm'), foot('phys_right', 'step_mm')], 'lift_mm_L_R': [foot('phys_left', 'lift_mm'), foot('phys_right', 'lift_mm')],
                       'stance_L_R': [foot('phys_left', 'stance_share'), foot('phys_right', 'stance_share')],
                       'slip_mmps_L_R': [foot('phys_left', 'slip_mmps'), foot('phys_right', 'slip_mmps')],
                       'pivot_dps_L_R': [sur('phys_left', 'pivot_deg_per_stance_s'), sur('phys_right', 'pivot_deg_per_stance_s')],
                       'toe_clear_mm_L_R': [sur('phys_left', 'swing_apex_clear_mm'), sur('phys_right', 'swing_apex_clear_mm')],
                       'dragged_steps_per_walk': mean([sum(r['surf']['scuff_events'].values()) for r in R]),
                       'corr_step_LR_vs_heading': corr(stepd, [r['head_end_deg'] for r in ok]), 'corr_lift_LR_vs_lateral': corr(liftd, [r['lat_end_m'] for r in ok])},
            'session': {'walk_ok': [len(walked) - sum(1 for r in walked if r['stall']), n], 'brake_hold': [len(hold), len(walked)], 'restart_reached': [len(rr), n],
                        'restart_walk': [len(rw), len(rr)], 'restart_stalls': sum(1 for r in rr if r['restart_stall']),
                        'restart_fail': dict(Counter((r['restart'] or {}).get('stop') for r in rr if (r['restart'] or {}).get('stop') and not (r['restart'] or {}).get('walk_completed'))),
                        'restart_hold': [len(rh), len(rr)]}}


def key(A):
    tot = sum(A[sn]['failures'] for sn in SURFS)
    return (tot, A['parquet']['failures'], sum(A[sn]['falls'] for sn in SURFS), A['parquet']['lat_abs_med_cm'] or 99, -(A['parquet']['dist_med'] or 0))


def dev(s):
    for b in BRANCHES:
        if b in s.get('dev', {}):
            continue
        C = cands(b)
        if not C:
            say(s, f'DEV {b}: no checkpoints')
            continue
        T = tasks(C, DEV0, N_DEV)
        say(s, f'DEV {b}: {len(C)} checkpoints, {len(T)} sessions')
        rows = pool(T, s, f'DEV {b}')
        (RES / f'dev_{b}_rows.json').write_text(json.dumps(rows, default=float))
        A = {l: {sn: agg([r for r in rows if r['label'] == l and r['surface'] == sn]) for sn in SURFS} for l, _ in C}
        ranked = sorted(A, key=lambda l: key(A[l]))
        z = dict(C)[ranked[0]]
        s.setdefault('dev', {})[b] = {'best': ranked[0], 'zip': str(z), 'sha256': sha(z), 'vecnormalize_sha256': sha(str(z)[:-4] + '_vecnormalize.pkl'),
                                      'ranking': [(l, key(A[l])) for l in ranked]}
        say(s, f'DEV {b}: best {ranked[0]} key {key(A[ranked[0]])}')


def held(s):
    models = [(S.PARENT_LABEL, Path(str(S.PARENT) + '.zip'))] + [(s['dev'][b]['best'], Path(s['dev'][b]['zip'])) for b in BRANCHES if b in s.get('dev', {})]
    T = tasks(models, HELD0, N_HELD)
    say(s, f'HELD: {len(models)} models, {len(T)} sessions')
    rows = pool(T, s, 'HELD')
    (RES / 'held_rows.json').write_text(json.dumps(rows, default=float))
    s['held'] = {'models': [(l, str(z)) for l, z in models], 'agg': {l: {sn: agg([r for r in rows if r['label'] == l and r['surface'] == sn]) for sn in SURFS} for l, _ in models}}
    st_save(s)


def f(x, d=1):
    return '-' if x is None else f'{x:.{d}f}'


def wd(w):
    return ', '.join(f'{k} {v}' for k, v in sorted(w.items(), key=lambda kv: -kv[1])) or 'none'


def report(s):
    L = ['# Blue-Bot surface campaign 2026-12-09: parquet / medium / high grip / rug (SIMULATION ONLY)\n',
         f"Generated {time.strftime('%Y-%m-%d %H:%M')}. Code: `experiments/surface_20261209/`. Parent of all three children: **{S.PARENT_LABEL}** "
         f"(`{S.PARENT.relative_to(PKG)}.zip`, sha256 `{sha(str(S.PARENT) + '.zip')}`). Training and evaluation at 1.839 kg (converter position ESTIMATED; jittered in training).\n"]
    if 'held' not in s:
        L.append(f"**STATUS: INCOMPLETE** - held-out evaluation not finished. Log: `experiments/surface_20261209/eval.log`; status `results/eval_status.json`.\n")
    rg = json.loads((RES / 'surface_ranges.json').read_text()) if (RES / 'surface_ranges.json').exists() else None
    L.append('## Contact model and what the simulator can represent\n')
    L.append('- As built: ground, soles and shoes all **condim 3 = sliding friction only** (torsional 0.005 m and rolling 1e-4 coefficients inactive), contact solref (0.02 s, 1.0), '
             'solimp width 0.001 m, no margin (`results/contact_inspection.json`). Earlier harness: parquet mu 0.40-0.50, "mat" mu 0.725-1.2, training mu 0.5-1.2.')
    L.append('- Represented now: sliding grip (mu), **pivot resistance** (condim 4 + torsional coefficient in m), **sole sinking** (softer solref timeconst s / wider solimp width m), '
             '**pile height / toe catch** (ground margin m: contact and friction start this far above the floor, so a low toe meets resistance). '
             '**Not representable**: fibre loops snagging a toe edge, direction-dependent pile, rug creep or bunching, uneven thickness.')
    L.append('- **No coefficient is measured: every surface value is an ESTIMATE in simulator units.**\n')
    if rg:
        L.append('## Parent sweep and chosen ranges\n')
        sm = json.loads((RES / 'sweep_summary.json').read_text())
        L.append('| condition | mu | condim | torsion (m) | solref timeconst (s) | solimp width (m) | pile margin (m) | success / walks | stalls | falls | watchdog | distance median (m) | dragged steps / walk |')
        L.append('|---|---|---|---|---|---|---|---|---|---|---|---|---|')
        for k, v in sm.items():
            sp = v['spec']
            L.append(f"| {k} | {sp['mu'][0]}-{sp['mu'][1]} | {sp['condim']} | {sp['torsion']} | {sp['solref_t']} | {sp['solimp_w']} | {sp['margin']} | {v['success']}/{v['n']} | {v['stalls']} | "
                     f"{v['falls']} | {v['watchdog']} | {f(v['dist_med'], 3)} | {f(v['scuffs_per_walk'], 2)} |")
        L.append(f"\nChoices: {json.dumps(rg['choice'])}. Notes: {'; '.join(rg['notes'])}.\n")
        L.append('Training mixes (weight, range; ESTIMATES):\n')
        for b, mix in rg['train_mix'].items():
            L.append(f"- **{b}**: " + '; '.join(f"{w:.0%} {r['name']} (mu {r['mu']}, condim {r['condim']}, torsion {r['torsion']} m, solref {r['solref_t']} s, solimp w {r['solimp_w']} m, margin {r['margin']} m)" for w, r in mix))
        L.append('\nEvaluation surfaces: ' + '; '.join(f"**{k}** mu {v['mu']}, condim {v['condim']}, torsion {v['torsion']} m, solref {v['solref_t']} s, solimp w {v['solimp_w']} m, margin {v['margin']} m"
                                                    for k, v in rg['eval_surfaces'].items()) + '\n')
    L.append('## Training\n')
    for b in BRANCHES:
        stf = S.RUNS / b / 'train_state.json'
        if stf.exists():
            ts = json.loads(stf.read_text())
            h = (ts.get('history') or [{}])[-1]
            L.append(f"- **{b}**: {ts.get('started')} -> {ts.get('updated')}, {(ts.get('final') or {}).get('steps', h.get('steps'))} steps, {len(ts.get('checkpoints') or [])} checkpoints, "
                     f"resumes {len(ts.get('resumes') or [])}; last window: completion {f(h.get('completed'), 2)} (parquet {f(h.get('completed_parquet'), 2)}, other surfaces {f(h.get('completed_other_surfaces'), 2)}), stall rate {f(h.get('stall_rate'), 2)}.")
    ev = (HERE / 'events.log').read_text().splitlines() if (HERE / 'events.log').exists() else []
    bad = [x for x in ev if 'exited' in x or 'STALL' in x or 'NOT' in x or 'FAILED' in x]
    L.append('- Supervisor: ' + ('; '.join(x[11:] for x in bad) if bad else 'no failures') + '\n')
    for b in BRANCHES:
        if b in s.get('dev', {}):
            d = s['dev'][b]
            L.append(f"- DEV selection {b}: **{d['best']}** (key failures-all-surfaces, parquet failures, falls, abs sideways, -distance = {d['ranking'][0][1]}); ranking {[x[0].split('@')[1] for x in d['ranking']]}")
    L.append('')
    if 'held' in s:
        H = s['held']
        A = H['agg']
        lbls = [l for l, _ in H['models']]
        par = lbls[0]
        L.append('## Held-out comparison (HELD4 seeds, identical starts, 40 sessions per model per surface)\n')
        L.append('Outcome counts per 40: completed = 10 s, no stop, >= 10 cm; **stall** = upright and unstopped but < 10 cm in 10 s (failed walk, counted apart from falls and watchdog stops).\n')
        for sn in SURFS:
            L.append(f"### {sn}\n")
            L.append('| model | completed | stalls | falls | watchdog stops by cause | distance median (m) | sideways signed mean / abs median (cm) | abs heading median (deg) | '
                     'brake hold / walked | restart reached | restart 5 s walk ok / reached (stalls) | hold after restart / reached |')
            L.append('|---|---|---|---|---|---|---|---|---|---|---|---|')
            for l in lbls:
                a = A[l][sn]
                se = a['session']
                L.append(f"| {l} | {a['completed']}/{a['n']} | {a['stalls']} | {a['falls']} | {wd(a['watchdog'])} | {f(a['dist_med'], 3)} | {f(a['lat_signed_mean_cm'])} / {f(a['lat_abs_med_cm'])} | "
                         f"{f(a['head_abs_med_deg'])} | {se['brake_hold'][0]}/{se['brake_hold'][1]} | {se['restart_reached'][0]}/{se['restart_reached'][1]} | "
                         f"{se['restart_walk'][0]}/{se['restart_walk'][1]} ({se['restart_stalls']}) | {se['restart_hold'][0]}/{se['restart_hold'][1]} |")
            L.append('')
        L.append('### First 2 s (startup), scored separately\n')
        L.append('| model | surface | stops in first 2 s | peak forward pitch median (deg) | peak abs roll median (deg) | peak total tilt max (deg) | min Pi-rule margin median (deg) | distance at 2 s median (m) |')
        L.append('|---|---|---|---|---|---|---|---|')
        for l in lbls:
            for sn in SURFS:
                e = A[l][sn]['early']
                L.append(f"| {l} | {sn} | {e['stops_first_2s']} | {f(e['peak_pitch_med'])} | {f(e['peak_roll_med'])} | {f(e['peak_tilt_max'])} | {f(e['min_margin_med'])} | {f(e['dist_2s_med'], 3)} |")
        L.append('\n### Steady walking: feet and straightness (completed walks, medians, physical L / R)\n')
        L.append('| model | surface | step length L / R (mm) | swing lift L / R (mm) | toe clearance at swing apex L / R (mm) | dragged steps / walk | stance slip L / R (mm/s) | stance pivot L / R (deg/s) | corr(step L-R, heading) | corr(lift L-R, sideways) |')
        L.append('|---|---|---|---|---|---|---|---|---|---|')
        for l in lbls:
            for sn in SURFS:
                t = A[l][sn]['steady']
                p2 = lambda v, d=1: f"{f(v[0], d)} / {f(v[1], d)}"  # noqa: E731
                L.append(f"| {l} | {sn} | {p2(t['step_mm_L_R'])} | {p2(t['lift_mm_L_R'])} | {p2(t['toe_clear_mm_L_R'])} | {f(t['dragged_steps_per_walk'], 2)} | {p2(t['slip_mmps_L_R'])} | "
                         f"{p2(t['pivot_dps_L_R'])} | {f(t['corr_step_LR_vs_heading'], 2)} | {f(t['corr_lift_LR_vs_lateral'], 2)} |")
        L.append('\n## Parquet check and recommendation\n')
        P = A[par]['parquet']
        good = []
        for l in lbls[1:]:
            c = A[l]['parquet']
            flag = c['completed'] < P['completed'] - 2 or (c['dist_med'] or 0) < 0.95 * (P['dist_med'] or 0)
            tot = sum(A[l][sn]['failures'] for sn in SURFS)
            totp = sum(A[par][sn]['failures'] for sn in SURFS)
            L.append(f"- {l}: parquet {c['completed']}/{c['n']} vs parent {P['completed']}/{P['n']}, distance {f(c['dist_med'], 3)} vs {f(P['dist_med'], 3)} m -> "
                     f"{'**PARQUET LOSS FLAGGED**' if flag else 'parquet kept'}; failures over all four surfaces {tot}/{sum(A[l][sn]['n'] for sn in SURFS)} vs parent {totp}/{sum(A[par][sn]['n'] for sn in SURFS)} "
                     f"(falls {sum(A[l][sn]['falls'] for sn in SURFS)} vs {sum(A[par][sn]['falls'] for sn in SURFS)}, stalls {sum(A[l][sn]['stalls'] for sn in SURFS)} vs {sum(A[par][sn]['stalls'] for sn in SURFS)}).")
            if not flag and tot < totp and all(A[l][sn]['falls'] <= A[par][sn]['falls'] + 1 for sn in SURFS):
                good.append((tot, sum(A[l][sn]['falls'] for sn in SURFS), l))
        best_all = None
        if good:
            good.sort()
            cand = good[0][2]
            if all(A[cand][sn]['failures'] <= min(A[x][sn]['failures'] for x in lbls) + 1 for sn in SURFS):
                best_all = cand
        if best_all:
            L.append(f"\n**Recommendation for the demo: {best_all}** - fewest failures over the four surfaces without parquet loss and within 1 of the best on every surface. "
                     'It needs a Mac export into a session bundle (same stop / standing / restart / turn as v19_sess_w6000k) before any Pi test.')
        elif good:
            L.append(f"\nNo single child is best on every surface. Fewest total failures without parquet loss: **{good[0][2]}**; see the per-surface tables for which child to prefer on which floor.")
        else:
            L.append('\nNo child beat the frozen parent without a parquet loss: **keep v19_sess_w6000k** for the demo.')
    L.append('\n## Checkpoints\n')
    for b in BRANCHES:
        if b in s.get('dev', {}):
            d = s['dev'][b]
            L.append(f"- {b} selected `{Path(d['zip']).relative_to(PKG)}` sha256 `{d['sha256']}`; normaliser sha256 `{d['vecnormalize_sha256']}`; all checkpoints in `experiments/surface_20261209/runs/{b}/`.")
    L.append('\nNothing here touched the Pi, the seven Columbia presets, the archive, the parents or Gemini\'s default.')
    (HERE / 'REPORT_SURFACE.md').write_text('\n'.join(L) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--report-only', action='store_true')
    a = ap.parse_args()
    s = st_load()
    if not a.report_only:
        try:
            dev(s)
            report(s)
            if 'held' not in s:
                held(s)
        except Exception as ex:                                         # noqa: BLE001
            import traceback
            s.setdefault('errors', []).append(traceback.format_exc()[-3000:])
            say(s, f'FAILED {ex!r}')
    report(s)
    say(s, 'report written: REPORT_SURFACE.md')


if __name__ == '__main__':
    main()
