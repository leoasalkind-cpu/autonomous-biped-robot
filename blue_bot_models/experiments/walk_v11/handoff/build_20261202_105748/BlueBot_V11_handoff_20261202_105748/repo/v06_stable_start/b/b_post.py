#!/usr/bin/env python3
"""V06-B post-training: selection -> FRESH locked final at MATCHED commands -> promotion gate -> REVIEW.md / review.json -> registry
-> videos. EVALUATION ONLY.

    .venv/bin/python v06_stable_start/b/b_post.py runs_v2/v06_B2_speed [--video]
    .venv/bin/python v06_stable_start/b/b_post.py <run> --selftest           # tiny development-seed pipeline check, no lock

CANDIDATES: the best development checkpoint of every speed stage the training run PASSED (v06b_state.json).
SELECTION (V06B2_SELECT, 16 seeds / goal cell, new; both start protocols): each candidate at its stage target, V06-A2 at the same
command and V06-A2 at 0.065 (today's promoted robot). A candidate is flagged if, vs V06-A2 at 0.065: unsafe (either protocol)
> +0.03, stiff/slow > +0.08, hard landings > 1 % / td, startup surge > +5 mm, hand-over pitch-rate peak > +8 deg/s - or if it is
less safe than V06-A2 simply commanded to the same speed (unsafe > +0.02). The selected checkpoint is the FASTEST STAGE whose
candidate is unflagged (= the last safe stage; never an automatic advance), best selection score within the stage.
FINAL_LOCK_B2.json is written before the final (a rerun needs --allow-final-reuse).
LOCKED FINAL (V06B2_FINAL, 40 seeds / goal cell, new; no earlier locked seeds are used): Goal V2, V04-A 500K, V05-A 450K,
V06-A2 400K and V06-B, ALL at the same commands 0.065, 0.070, 0.075 m/s (+ 0.080 if the selected stage is 0.080), plus Goal V2
at 0.05 (its own target), robot and legacy start protocols.
PROMOTION GATE (all must hold; v* = the selected stage's target):
  SPEED (measured, not commanded)  cruise speed at v* >= 1.05 x V06-A2 at 0.065, paired CI lower > 0, on BOTH protocols;
                                   time to 1 m at v* shorter than V06-A2 at 0.065 (legacy, paired CI upper < 0)
  LEARNED, NOT JUST COMMANDED      vs V06-A2 commanded to v*: unsafe not credibly worse on both protocols AND better on at least
                                   one of: unsafe (CI upper < 0, either protocol), stiff/slow (mean <= -0.03, CI upper < 0),
                                   late failures (CI upper < 0), cruise (+0.002 m/s, CI lower > 0), time to 1 m (CI upper < 0)
  STARTUP PRESERVED (robot start, vs V06-A2 at 0.065)  surge mean <= +3 mm and CI upper <= +5 mm; pitch peak mean <= +0.5 deg and CI
                                   upper <= +1.0; pitch-rate peak <= +5 deg/s; roll <= +0.5 deg; roll rate <= +10 deg/s; stops 0-2 s not
                                   credibly worse; first-step success >= -0.03; stall <= +0.02; slip <= +2 mm/s; impact <= +0.2 BW
  HAND-OVER (1.4-3.0 s)            pitch-rate peak <= +5 deg/s, roll-rate peak <= +10 deg/s, pitch / roll oscillations <= +0.3
  FULL WALK at v* (both protocols) unsafe not credibly worse than V06-A2 at 0.065 and than Goal V2 at 0.05; stiff/slow CI lower <= 0
                                   and mean <= +0.05; hard landings <= 1 % and <= +0.003; 3 BW stops <= +0.01; startup failures and
                                   late failures each <= +0.02; worst cell <= +0.10; torque-clipped <= 0.5 %, p99 joint speed <= 0.88,
                                   p99 torque <= +0.10; 1 m success >= -0.03; cadence >= 0.9 x
("not credibly worse" = CI lower <= 0, mean <= +0.02, CI upper <= +0.05, identical paired episodes.)
"""
import argparse
import json
import multiprocessing as mp
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
V6 = HERE.parent
for p in (str(V6), str(V6 / 'a2'), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import v06_common as C  # noqa: E402
import v06_post as P  # noqa: E402
import a2_eval as AE  # noqa: E402
import b_common as B  # noqa: E402

ROOT = V6.parent
SAME = [None]


def tk(v):
    return f'{v:.3f}'


def base_specs():
    return {'goal_v2': (str(C.V2_BEST), 'v2'), 'v04a_500k': ((str(C.V04A) + '.zip', str(C.V04A) + '_vecnormalize.pkl'), 'v2'),
            'v05a_450k': ((str(C.V05A) + '.zip', str(C.V05A) + '_vecnormalize.pkl'), 'v2'), 'v06a2': (B.b_spec(None), 'v2')}


def run_both(pols, seeds, pool):
    """pols {key: (spec, ref, v)} -> R {proto: {key: {cell: rows}}}, Sm {proto: {key: summary}}, unstandable list."""
    raw = AE.evaluate(pols, seeds, pool, start='robot')
    common = set.intersection(*[set(by) for by in raw.values()])
    per = [{(c, r['seed']) for c, rows in by.items() if c in common for r in rows if r.get('standable', 1.0) < 0.5} for by in raw.values()]
    SAME[0] = all(x == per[0] for x in per)
    rr, unst = AE.VV.standable_only(raw)
    rl = AE.evaluate(pols, seeds, pool, start='legacy')
    for res in (rr, rl):                                   # per-episode late failure (unsafe, not a 0-2 s startup stop)
        for by in res.values():
            for rows in by.values():
                for r in rows:
                    r['late'] = float(r['unsafe'] > 0 and (r.get('su_back_stop', 0.0) + r.get('su_fwd_stop', 0.0)) == 0)
    v_of = {n: p[2] for n, p in pols.items()}
    return {'robot': rr, 'legacy': rl}, {'robot': AE.summarize(rr, v_of), 'legacy': AE.summarize(rl, v_of)}, unst


def nw(x):
    return P.not_worse(x)


def gate(R, Sm, vs):
    c, b, bt, g2 = f'v06b@{tk(vs)}', f'v06a2@{tk(0.065)}', f'v06a2@{tk(vs)}', f'goal_v2@{tk(0.05)}'
    cond, Pd = [], {}

    def add(name, ok, detail):
        cond.append((name, bool(ok), detail))

    def pr(proto, a_, b_, key, cells=None):
        x = P.pair(R[proto], a_, b_, key, cells)
        Pd[f'{proto}|{key}|{a_} - {b_}'] = x
        return x
    # speed
    for proto in ('legacy', 'robot'):
        x = pr(proto, c, b, 'cruise_mps')
        X, Bv = Sm[proto][c]['cruise_mps'], Sm[proto][b]['cruise_mps']
        add(f'speed ({proto}): cruise >= 1.05 x V06-A2@0.065, CI lower > 0', x['lo'] > 0 and X >= 1.05 * Bv, f"{X:.4f} vs {Bv:.4f} m/s ({X / max(Bv, 1e-9):.3f} x); diff [{x['lo']:+.4f}, {x['hi']:+.4f}]")
    x = pr('legacy', c, b, 'time_to_1m_s')
    add('speed: time to 1 m shorter than V06-A2@0.065 (CI upper < 0)', x['hi'] < 0, f"{x['mean']:+.2f} s [{x['lo']:+.2f}, {x['hi']:+.2f}] (n {x['n']})")
    # learned, not just commanded
    better, notw = [], True
    for proto in ('legacy', 'robot'):
        x = pr(proto, c, bt, 'unsafe')
        notw &= nw(x)
        if x['hi'] < 0:
            better.append(f'unsafe ({proto})')
        ss = pr(proto, c, bt, 'unsafe', [cl for cl in AE.VV.STIFFSLOW_CELLS if cl in R[proto][c]])
        if ss['mean'] <= -0.03 and ss['hi'] < 0:
            better.append(f'stiff/slow ({proto})')
    for proto in ('legacy', 'robot'):
        x = pr(proto, c, bt, 'late')
        if x['hi'] < 0:
            better.append(f'late failures ({proto})')
    for key, nm in (('cruise_mps', 'cruise'), ('time_to_1m_s', 'time to 1 m')):
        x = pr('legacy', c, bt, key)
        if (key == 'cruise_mps' and x['lo'] > 0 and x['mean'] >= 0.002) or (key == 'time_to_1m_s' and x['hi'] < 0):
            better.append(nm)
    lt = {proto: (Sm[proto][c]['unsafe_late'], Sm[proto][bt]['unsafe_late']) for proto in ('legacy', 'robot')}
    add(f'learned: not credibly less safe than V06-A2 commanded to {vs:.3f}', notw, 'paired unsafe on both protocols')
    add(f'learned: better than V06-A2 commanded to {vs:.3f} on >= 1 criterion', bool(better), ', '.join(better) or
        f"none (late-failure rates {lt})")
    # startup preserved
    X, Bv = Sm['robot'][c], Sm['robot'][b]
    s = pr('robot', c, b, 'st_surge_mm_06')
    add('startup: surge mean <= +3 mm, CI upper <= +5 mm', s['mean'] <= 3.0 and s['hi'] <= 5.0, f"{s['mean']:+.2f} [{s['lo']:+.2f}, {s['hi']:+.2f}] mm (V06-A2 {Bv['st_surge_mm_06']:.1f})")
    s = pr('robot', c, b, 'st_pitch_max')
    add('startup: pitch peak mean <= +0.5 deg, CI upper <= +1.0', s['mean'] <= 0.5 and s['hi'] <= 1.0, f"{s['mean']:+.2f} [{s['lo']:+.2f}, {s['hi']:+.2f}] deg")
    for nm, key, m in (('pitch-rate peak <= +5 dps', 'st_rate_p_peak', 5.0), ('roll <= +0.5 deg', 'st_roll_absmax', 0.5), ('roll rate <= +10 dps', 'st_rate_r_peak', 10.0),
                       ('slip <= +2 mm/s', 'st_slip_mm_s', 2.0), ('impact <= +0.2 BW', 'st_impact_max_bw', 0.2), ('stall <= +0.02', 'stall', 0.02)):
        add(f'startup: {nm}', X[key] <= Bv[key] + m, f'{X[key]:.3f} vs {Bv[key]:.3f}')
    add('startup: first-step success >= -0.03', X['first_step_success'] >= Bv['first_step_success'] - 0.03, f"{X['first_step_success']:.3f} vs {Bv['first_step_success']:.3f}")
    s = pr('robot', c, b, 'st_stop2s')
    add('startup: stops 0-2 s not credibly worse', nw(s), f"{s['mean']:+.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}]")
    for nm, key, m in (('pitch-rate peak <= +5 dps', 'ho_rate_p_peak', 5.0), ('roll-rate peak <= +10 dps', 'ho_rate_r_peak', 10.0),
                       ('pitch oscillations <= +0.3', 'ho_osc_p', 0.3), ('roll oscillations <= +0.3', 'ho_osc_r', 0.3)):
        add(f'hand-over: {nm}', np.isfinite(X[key]) and X[key] <= Bv[key] + m, f'{X[key]:.2f} vs {Bv[key]:.2f}')
    # full walk
    for proto in ('robot', 'legacy'):
        X, Bv = Sm[proto][c], Sm[proto][b]
        s = pr(proto, c, b, 'unsafe')
        add(f'{proto}: unsafe not worse than V06-A2@0.065', nw(s), f"{s['mean']:+.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}]")
        s = pr(proto, c, g2, 'unsafe', [cl for cl in R[proto][c] if cl in R[proto][g2] and AE.VV.CELLS[cl][3] == 'goal'])
        add(f'{proto}: unsafe not worse than Goal V2@0.05', nw(s), f"{s['mean']:+.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}]")
        s = pr(proto, c, b, 'unsafe', [cl for cl in AE.VV.STIFFSLOW_CELLS if cl in R[proto][c]])
        add(f'{proto}: stiff/slow not worse', s['lo'] <= 0 and s['mean'] <= 0.05, f"{s['mean']:+.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}]")
        add(f'{proto}: hard landings <= 1 % and <= +0.003', X['hard25_per_td'] <= 0.01 and X['hard25_per_td'] <= Bv['hard25_per_td'] + 0.003,
            f"{X['hard25_per_td']:.4f} vs {Bv['hard25_per_td']:.4f}")
        for nm, key, m in (('3 BW stops <= +0.01', 'broke_rate', 0.01), ('startup failures <= +0.02', 'unsafe_early', 0.02), ('late failures <= +0.02', 'unsafe_late', 0.02),
                           ('worst cell <= +0.10', 'unsafe_worst_cell', 0.10), ('p99 torque <= +0.10 stall', 'tau_ratio_p99', 0.10)):
            add(f'{proto}: {nm}', X[key] <= Bv[key] + m, f'{X[key]:.3f} vs {Bv[key]:.3f}')
        add(f'{proto}: torque-clipped <= 0.5 %, p99 joint speed <= 0.88', X['sat_frac'] <= 0.005 and X['speed_ratio_p99'] <= 0.88, f"{X['sat_frac']:.4f}, {X['speed_ratio_p99']:.3f}")
        add(f'{proto}: 1 m success >= -0.03, cadence >= 0.9 x', X['reached_1m'] >= Bv['reached_1m'] - 0.03 and X['cadence_steps_s'] >= 0.9 * Bv['cadence_steps_s'],
            f"1 m {X['reached_1m']:.3f} vs {Bv['reached_1m']:.3f}; cadence {X['cadence_steps_s']:.2f} vs {Bv['cadence_steps_s']:.2f}")
    return all(x[1] for x in cond), cond, Pd


ST = ['st_stop2s', 'st_surge_mm_06', 'st_vx_peak_06', 'st_pitch_max', 'st_pitch_min', 'st_roll_absmax', 'st_rate_p_peak', 'st_rate_r_peak', 'st_t_first_lift',
      'st_slip_mm_s', 'st_impact_max_bw', 'first_step_success', 'stall'] + AE.HO_KEYS
SAFE = ['unsafe_goal', 'unsafe_stress', 'unsafe_stiffslow3', 'unsafe_early', 'unsafe_late', 'unsafe_worst_cell', 'broke_rate', 'hard25_per_td', 'peak_p99_bw',
        'peak_max_bw', 'ds_med_ms']
WALK = ['cruise_mps', 'cruise_ratio', 'avg_speed_mps', 'step_len_mm', 'cadence_steps_s', 'forward_m', 'reached_1m', 'time_to_1m_s', 'slip_mm_s',
        'speed_ratio_p99', 'tau_ratio_p99', 'sat_frac']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--select-n', type=int, default=16)
    ap.add_argument('--final-n', type=int, default=40)
    ap.add_argument('--video', action='store_true')
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--allow-final-reuse', action='store_true')
    a = ap.parse_args()
    run = Path(a.run).resolve()
    st = json.loads((run / 'v06b_state.json').read_text())
    passed = {f"{x['v']:.3f}": x for x in st.get('stages_passed', [])}
    cands = {k: v['checkpoint'] for k, v in st.get('best_by_stage', {}).items() if k in passed}
    stamp = time.strftime('%Y%m%d_%H%M%S')
    out = V6 / 'results' / (f'selftest_b_{stamp}' if a.selftest else f'review_B2_{stamp}')
    out.mkdir(parents=True, exist_ok=True)
    reg = ROOT / 'model_registry' / 'V06_stable_start.json'
    if not cands:
        msg = f"No V06-B speed stage passed during training (stopped: {st.get('stopped')}). V06-A2 400K remains the promoted model; nothing to evaluate."
        (out / 'REVIEW.md').write_text(f'# V06-B review\n\n{msg}\n')
        print('[V06B review]', msg)
        if not a.selftest:
            (V6 / 'results' / 'LATEST_REVIEW_B2.txt').write_text(str(out) + '\n')
            R0 = json.loads(reg.read_text())
            R0.setdefault('results', {})['V06-B2'] = {'status': 'no stage passed', 'review': str(out), 'evaluated': stamp}
            reg.write_text(json.dumps(R0, indent=1) + '\n')
        return
    pool = mp.get_context('spawn').Pool(a.workers)
    t0 = time.time()
    bs = base_specs()
    pols = {}
    for key, ck in cands.items():
        v = float(key)
        pols[f'cand_{key}@{tk(v)}'] = (B.b_spec(str(run / 'checkpoints' / ck) + '.zip'), 'v2', v)
        pols[f'v06a2@{tk(v)}'] = (bs['v06a2'][0], 'v2', v)
    pols[f'v06a2@{tk(0.065)}'] = (bs['v06a2'][0], 'v2', 0.065)
    seeds = AE.seed_set('V06B2_DEV', 2, AE.VV.GOAL_CELLS, offset=400) if a.selftest else AE.seed_set('V06B2_SELECT', a.select_n, AE.VV.GOAL_CELLS)
    R, Sm, _ = run_both(pols, seeds, pool)
    sel = {}
    for key, ck in cands.items():
        v = float(key)
        c, b, bt = f'cand_{key}@{tk(v)}', f'v06a2@{tk(0.065)}', f'v06a2@{tk(v)}'
        x, xl, y, yl, z = Sm['robot'][c], Sm['legacy'][c], Sm['robot'][b], Sm['legacy'][b], Sm['legacy'][bt]
        flags = [f for f, badf in (('robot unsafe', x['unsafe_goal'] > y['unsafe_goal'] + 0.03), ('legacy unsafe', xl['unsafe_goal'] > yl['unsafe_goal'] + 0.03),
                                   ('stiff/slow', xl['unsafe_stiffslow3'] > yl['unsafe_stiffslow3'] + 0.08), ('hard landings', max(x['hard25_per_td'], xl['hard25_per_td']) > 0.01),
                                   ('startup surge', x['st_surge_mm_06'] > y['st_surge_mm_06'] + 5.0), ('hand-over', x['ho_rate_p_peak'] > y['ho_rate_p_peak'] + 8.0),
                                   ('less safe than V06-A2 commanded to the same speed', xl['unsafe_goal'] > z['unsafe_goal'] + 0.02)) if badf]
        sel[key] = {'checkpoint': ck, 'flags': flags, 'cruise': xl['cruise_mps'], 'cruise_v06a2_065': yl['cruise_mps'], 'cruise_v06a2_same': z['cruise_mps'],
                    'unsafe_legacy': xl['unsafe_goal'], 'unsafe_v06a2_065': yl['unsafe_goal'], 'unsafe_v06a2_same': z['unsafe_goal'],
                    'score': AE.VV.dev_score(x, xl) + 3.0 * xl['cruise_mps'] / max(yl['cruise_mps'], 1e-6)}
    ok_keys = sorted([k for k in sel if not sel[k]['flags']], key=float)
    chosen = ok_keys[-1] if ok_keys else max(sel, key=lambda k: sel[k]['score'])
    vs = float(chosen)
    ck = cands[chosen]
    print(f"[V06B select] candidates {cands}; selected stage {chosen} ({ck}); flags {sel[chosen]['flags']}; {time.time() - t0:.0f}s", flush=True)
    lock = {'run': str(run), 'stage': chosen, 'checkpoint': ck, 'spec': list(B.b_spec(str(run / 'checkpoints' / ck) + '.zip')), 'selection': sel,
            'locked_at': stamp, 'final_seed_set': 'V06B2_FINAL', 'final_n': a.final_n}
    lock_path = V6 / 'results' / 'FINAL_LOCK_B2.json'
    if not a.selftest:
        if lock_path.exists() and not a.allow_final_reuse:
            raise SystemExit(f'{lock_path} exists: the V06-B locked final seeds were already used (rerun only with --allow-final-reuse)')
        lock_path.write_text(json.dumps(lock, indent=1, default=float))
    targets = sorted({0.065, 0.070, 0.075, vs})
    fpols = {f'goal_v2@{tk(0.05)}': (bs['goal_v2'][0], 'v2', 0.05)}
    for v in targets:
        for n, (sp, ref) in bs.items():
            fpols[f'{n}@{tk(v)}'] = (sp, ref, v)
        fpols[f'v06b@{tk(v)}'] = (tuple(lock['spec']), 'v2', v)
    fin = AE.seed_set('V06B2_DEV', 2, offset=450) if a.selftest else AE.seed_set('V06B2_FINAL', a.final_n)
    fin = {c: s for c, s in fin.items() if AE.VV.CELLS[c][3] == 'goal' or c == 'sequence'}
    R, Sm, unst = run_both(fpols, fin, pool)
    pool.close(); pool.join()
    ok, cond, Pd = gate(R, Sm, vs)
    secs = time.time() - t0
    L = [f"# V06-B review{' (SELFTEST - development seeds, not a result)' if a.selftest else ''}\n",
         f"Run `{run}`; passed stages {list(passed)}; candidates {cands}; **selected stage {chosen} m/s = {ck}** (flags: {sel[chosen]['flags'] or 'none'}). "
         f"Selection on {'V06B2_DEV' if a.selftest else 'V06B2_SELECT'}; locked final on {'V06B2_DEV (selftest)' if a.selftest else 'V06B2_FINAL'} "
         f"({2 if a.selftest else a.final_n} seeds / goal cell); all policies at the same commands {targets} (+ Goal V2 at 0.05); {secs / 60:.1f} min.\n",
         f"Robot protocol excludes {len(unst)} starts that cannot stand (identical across policies: {SAME[0]}); legacy keeps every start.\n",
         f"## Promotion gate: **{'PASS' if ok else 'FAIL'}** (V06-B at {vs:.3f} m/s)\n", '| condition | ok | detail |', '|---|---|---|']
    L += [f'| {n} | {"yes" if o else "**NO**"} | {d} |' for n, o, d in cond]
    L += ['\n## Selection (each passed stage)\n', '| stage | checkpoint | cruise | V06-A2@0.065 | V06-A2 same command | unsafe legacy | V06-A2@0.065 | V06-A2 same | flags |',
          '|---|---|---|---|---|---|---|---|---|']
    L += [f"| {k} | {s_['checkpoint']} | {s_['cruise']:.4f} | {s_['cruise_v06a2_065']:.4f} | {s_['cruise_v06a2_same']:.4f} | {s_['unsafe_legacy']:.3f} | "
          f"{s_['unsafe_v06a2_065']:.3f} | {s_['unsafe_v06a2_same']:.3f} | {', '.join(s_['flags']) or '-'} |" for k, s_ in sorted(sel.items())]
    for v in targets:
        names = [f'{n}@{tk(v)}' for n in list(bs) + ['v06b']]
        for proto in ('robot', 'legacy'):
            L += [f'\n## {proto} start, command {v:.3f} m/s - startup and hand-over\n', P.table(Sm[proto], names, ST),
                  f'\n## {proto} start, command {v:.3f} m/s - safety and touchdowns\n', P.table(Sm[proto], names, SAFE),
                  f'\n## {proto} start, command {v:.3f} m/s - walking (commanded vs measured: cruise_ratio)\n', P.table(Sm[proto], names, WALK)]
    L += ['\n## Paired differences used by the gate (identical episodes; 95 % CI)\n', '| comparison | mean | 95 % CI | n |', '|---|---|---|---|']
    L += [f"| {k} | {x['mean']:+.4f} | [{x['lo']:+.4f}, {x['hi']:+.4f}] | {x['n']} |" for k, x in Pd.items()]
    (out / 'REVIEW.md').write_text('\n'.join(L) + '\n')
    review = {'selftest': a.selftest, 'run': str(run), 'passed_stages': list(passed), 'candidates': cands, 'selection': sel, 'selected_stage': chosen, 'lock': lock,
              'passed': ok, 'conditions': [{'name': n, 'ok': o, 'detail': d} for n, o, d in cond], 'paired': Pd, 'targets': targets,
              'final': {p: {n: {k: v for k, v in s.items() if k != 'cells'} for n, s in Sm[p].items()} for p in Sm},
              'specs': {n: (list(p_[0]) if isinstance(p_[0], tuple) else p_[0]) for n, p_ in fpols.items()}, 'unstandable': unst,
              'unstandable_identical': SAME[0], 'seconds': secs}
    (out / 'review.json').write_text(json.dumps(review, indent=1, default=float))
    (out / 'final_rows.json').write_text(json.dumps(R, default=float))
    print(f"[V06B review] gate {'PASS' if ok else 'FAIL'} at {vs:.3f} m/s -> {out / 'REVIEW.md'}", flush=True)
    if not a.selftest:
        (V6 / 'results' / 'LATEST_REVIEW_B2.txt').write_text(str(out) + '\n')
        R0 = json.loads(reg.read_text())
        R0.setdefault('results', {})['V06-B2'] = {'status': 'promoted' if ok else 'not promoted (gate failed)', 'review': str(out), 'stage_mps': vs,
                                                  'selected': str(run / 'checkpoints' / ck) + '.zip', 'spec': lock['spec'],
                                                  'gate_failures': [n for n, o, _ in cond if not o], 'evaluated': stamp}
        R0['status'] = f"V06-B2 evaluated: {'PASS' if ok else 'FAIL'} at {vs:.3f} m/s"
        reg.write_text(json.dumps(R0, indent=1) + '\n')
    if a.video:
        py = str(ROOT / '.venv' / 'bin' / 'python')
        for start, mode in (('robot', 'matched'), ('legacy', 'matched'), ('robot', 'operating')):
            subprocess.run([py, str(HERE / 'b_video.py'), str(out), '--start', start, '--mode', mode] + (['--selftest-frames'] if a.selftest else []), check=False)


if __name__ == '__main__':
    main()
