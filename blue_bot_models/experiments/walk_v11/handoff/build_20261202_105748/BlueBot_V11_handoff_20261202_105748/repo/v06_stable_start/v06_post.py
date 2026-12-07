#!/usr/bin/env python3
"""V06 post-training: selection -> LOCKED final -> promotion gate -> REVIEW.md / review.json -> registry -> videos.
EVALUATION ONLY (no training).

    .venv/bin/python v06_stable_start/v06_post.py runs_v2/v06_A_startup [--video]                 # V06-A (stable startup)
    .venv/bin/python v06_stable_start/v06_post.py runs_v2/v06_B_speed --mode B [--video]          # V06-B (progressive speed)
    .venv/bin/python v06_stable_start/v06_post.py <run> --selftest                                # tiny dev-seed dry run, no lock

V06-A
  Candidates: the 3 best non-BAD development checkpoints (dev score) + the last checkpoint.
  SELECTION on V06_SELECT (16 seeds / goal cell): every candidate and V05-A 450K at 0.065 m/s, robot protocol (standable
  starts) and legacy protocol, full 32 s. The selected checkpoint is the best selection score among candidates without a
  safety flag (unsafe on either protocol > V05-A + 0.03, hard landings > 1 % / touchdown); if all are flagged, the best
  flagged one goes to the final and is reported as such.
  FINAL_LOCK.json is written BEFORE the locked final (a rerun needs --allow-final-reuse).
  LOCKED FINAL on V06_FINAL (40 seeds / goal cell, never used before): Goal V2 and V04-A at 0.05 (their walking target),
  V05-A and V06-A at 0.065 (theirs), both start protocols, 12 goal cells (+ the sequence cell for the 0.05 policies).
  PROMOTION GATE (fixed thresholds, never relaxed to pass; all must hold) -> also the condition to start V06-B:
    STARTUP, robot protocol, standable starts, paired V06-A - V05-A on identical episodes:
      forward surge 0-0.6 s   reduced by >= 50 % of V05-A's, 95 % CI upper < 0
      forward pitch peak      reduced by >= 2.0 deg, CI upper < 0
      pitch-rate peak         CI upper < 0, or pitch RMS reduced by >= 30 %
      backward pitch          no more than 1.5 deg deeper than V05-A's (no trading the lunge for a backward rock)
      roll                    peak roll <= V05-A + 1.0 deg, peak roll rate <= V05-A + 10 deg/s
      startup stops 0-2 s     not credibly worse: CI lower <= 0, mean <= +0.02, CI upper <= +0.05
      first steps             first-step success >= V05-A - 0.03; 'stall' (< 2 alternating steps by 3 s) <= V05-A + 0.02
      slip / impact           startup stance slip <= V05-A + 2 mm/s; startup peak impact <= V05-A + 0.2 BW
    FULL WALK at 0.065, BOTH protocols, goal cells:
      unsafe vs V05-A         not credibly worse: CI lower <= 0, mean <= +0.02, CI upper <= +0.05
      unsafe vs Goal V2@0.05  same rule (paired, identical physics)
      stiff/slow (3 cells)    vs V05-A: CI lower <= 0 and mean <= +0.05
      hard landings           <= 1 % of touchdowns and <= V05-A + 0.003; 3 BW stops <= V05-A + 0.01
      late failures (> 2 s)   <= V05-A + 0.02
      progress                forward >= 0.95 x V05-A, cruise >= 0.95 x, cadence >= 0.9 x, 1 m success >= V05-A - 0.03,
                              time to 1 m <= V05-A + 1.0 s
V06-B (mode B): candidates = the best development checkpoint of every PASSED speed stage; each is evaluated at its own stage
  target on V06B_SELECT and the best selection score (startup + safety + 3 x cruise ratio, unflagged first) goes to ONE locked
  final on V06B_FINAL vs V06-A (0.065), V05-A (0.065), V04-A and Goal V2 (0.05). Gate: startup not worse than V06-A (surge
  +10 mm, pitch peak +1 deg, pitch rate +8 dps, oscillations +0.3, roll +1 deg, stops not credibly worse), full walk not
  credibly worse than V06-A and Goal V2 on both protocols, stiff/slow, hard landings, late failures, actuator limits, and a
  speed gain (cruise >= 1.05 x V06-A's, CI lower > 0). If no stage passed during training there is nothing to evaluate.
"""
import argparse
import csv
import json
import math
import multiprocessing as mp
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import v06_common as C  # noqa: E402
import v06_startup as S  # noqa: E402
import v06_eval as VV  # noqa: E402

V2 = VV.W.BASELINES['goal_v2'][0]
V04A = C.V04A
SEEDS_B = {'V06B_DEV': 5_700_000, 'V06B_SELECT': 5_800_000, 'V06B_FINAL': 5_900_000}
C.SEEDS.update(SEEDS_B)
STRESS = dict(st_surge=0.5, st_pitch=2.0, st_back=1.5, st_roll=1.0, st_rrate=10.0, st_slip=2.0, st_impact=0.2, first_step=0.03, stall=0.02)


def base_pols():
    return {'goal_v2': (V2, 'v2', 0.05), 'v04a_500k': ((str(V04A) + '.zip', str(V04A) + '_vecnormalize.pkl'), 'v2', 0.05),
            'v05a_450k': ((str(C.V05A) + '.zip', str(C.V05A) + '_vecnormalize.pkl'), 'v2', VV.OP_V)}


def ci(d):
    d = np.asarray([x for x in d if np.isfinite(x)], float)
    if d.size < 2:
        return {'mean': float('nan'), 'lo': float('nan'), 'hi': float('nan'), 'n': int(d.size)}
    h = 1.96 * d.std(ddof=1) / math.sqrt(d.size)
    return {'mean': float(d.mean()), 'lo': float(d.mean() - h), 'hi': float(d.mean() + h), 'n': int(d.size)}


def pair(res, a, b, key, cells=None):
    d = []
    for c in (cells or [c for c in res[a] if c in res[b] and VV.CELLS[c][3] == 'goal']):
        ra, rb = {r['seed']: r for r in res[a][c]}, {r['seed']: r for r in res[b][c]}
        d += [float(ra[s][key]) - float(rb[s][key]) for s in ra if s in rb]
    return ci(d)


def not_worse(x, mean_max=0.02, hi_max=0.05):
    return x['lo'] <= 0 and x['mean'] <= mean_max and x['hi'] <= hi_max


def candidates(run, k=3):
    st_b = run / 'v06b_state.json'
    if st_b.exists():                     # V06-B: the best development checkpoint of every PASSED stage (+ the last one)
        stt = json.loads(st_b.read_text())
        passed = {f"{x['v']:.3f}" for x in stt.get('stages_passed', [])}
        names = [v['checkpoint'] for key, v in stt.get('best_by_stage', {}).items() if key in passed]
        return list(dict.fromkeys(names)), []
    rows = list(csv.DictReader(open(run / 'metrics.csv'))) if (run / 'metrics.csv').exists() else []
    good = sorted([r for r in rows if r['bad'] == 'False'], key=lambda r: -float(r['score']))[:k]
    names = [r['checkpoint'] for r in good]
    cks = sorted((run / 'checkpoints').glob('checkpoint_*k.zip'), key=lambda p: int(p.stem.split('_')[1][:-1]))
    if cks and cks[-1].stem not in names:
        names.append(cks[-1].stem)
    return names, rows


SAME = [None]


def evaluate_both(pols, seeds, pool):
    raw = VV.evaluate(pols, seeds, pool, start='robot')
    common = set.intersection(*[set(by) for by in raw.values()])          # the sequence cell runs only for the 0.05 policies
    per = [{(c, r['seed']) for c, rows in by.items() if c in common for r in rows if r.get('standable', 1.0) < 0.5} for by in raw.values()]
    SAME[0] = all(x == per[0] for x in per)
    rr, unst = VV.standable_only(raw)
    rl = VV.evaluate(pols, seeds, pool, start='legacy')
    v_of = {n: p[2] for n, p in pols.items()}
    return {'robot': rr, 'legacy': rl}, {'robot': VV.summarize(rr, v_of), 'legacy': VV.summarize(rl, v_of)}, unst


def gate_a(R, Sm, cand, ref='v05a_450k', v2='goal_v2'):
    """-> (pass, conditions list[(name, ok, detail)], paired dict)."""
    r, l = R['robot'], R['legacy']
    sr, sl = Sm['robot'], Sm['legacy']
    P = {}
    for k in ('st_surge_mm_06', 'st_pitch_max', 'st_pitch_min', 'st_rate_p_peak', 'st_pitch_rms', 'st_roll_absmax', 'st_rate_r_peak', 'st_stop2s',
              'first_step_success', 'stall', 'st_slip_mm_s', 'st_impact_max_bw', 'unsafe'):
        P[f'robot|{k}'] = pair(r, cand, ref, k)
    for k in ('unsafe', 'st_pitch_max', 'st_surge_mm_06', 'st_stop2s'):
        P[f'legacy|{k}'] = pair(l, cand, ref, k)
    for proto, res in (('robot', r), ('legacy', l)):
        P[f'{proto}|unsafe_vs_v2'] = pair(res, cand, v2, 'unsafe')
        P[f'{proto}|stiffslow'] = pair(res, cand, ref, 'unsafe', cells=[c for c in VV.STIFFSLOW_CELLS if c in res[cand]])
        P[f'{proto}|forward'] = pair(res, cand, ref, 'forward_m')
        P[f'{proto}|reached'] = pair(res, cand, ref, 'reached_1m')
    x, b = sr[cand], sr[ref]
    cond = []

    def add(name, ok, detail):
        cond.append((name, bool(ok), detail))
    s = P['robot|st_surge_mm_06']
    add('startup: forward surge -50 %', s['hi'] < 0 and s['mean'] <= -STRESS['st_surge'] * b['st_surge_mm_06'],
        f"{s['mean']:+.1f} mm [{s['lo']:+.1f}, {s['hi']:+.1f}] vs V05-A {b['st_surge_mm_06']:.1f} mm")
    s = P['robot|st_pitch_max']
    add('startup: forward pitch peak -2 deg', s['hi'] < 0 and s['mean'] <= -STRESS['st_pitch'], f"{s['mean']:+.2f} deg [{s['lo']:+.2f}, {s['hi']:+.2f}]")
    s, s2 = P['robot|st_rate_p_peak'], P['robot|st_pitch_rms']
    add('startup: pitch rate or pitch RMS reduced', s['hi'] < 0 or s2['mean'] <= -0.3 * b['st_pitch_rms'],
        f"rate {s['mean']:+.1f} dps [{s['lo']:+.1f}, {s['hi']:+.1f}]; RMS {s2['mean']:+.2f} deg (V05-A {b['st_pitch_rms']:.2f})")
    s = P['robot|st_pitch_min']
    add('startup: backward pitch not deeper by > 1.5 deg', s['mean'] >= -STRESS['st_back'], f"{s['mean']:+.2f} deg")
    s, s2 = P['robot|st_roll_absmax'], P['robot|st_rate_r_peak']
    add('startup: roll <= +1 deg, roll rate <= +10 dps', s['mean'] <= STRESS['st_roll'] and s2['mean'] <= STRESS['st_rrate'],
        f"roll {s['mean']:+.2f} deg, rate {s2['mean']:+.1f} dps")
    s = P['robot|st_stop2s']
    add('startup: stops 0-2 s not credibly worse', not_worse(s), f"{s['mean']:+.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}]")
    add('startup: first-step success >= V05-A - 0.03', x['first_step_success'] >= b['first_step_success'] - STRESS['first_step'],
        f"{x['first_step_success']:.3f} vs {b['first_step_success']:.3f}")
    add('startup: stall <= V05-A + 0.02', x['stall'] <= b['stall'] + STRESS['stall'], f"{x['stall']:.3f} vs {b['stall']:.3f}")
    add('startup: slip <= V05-A + 2 mm/s', x['st_slip_mm_s'] <= b['st_slip_mm_s'] + STRESS['st_slip'], f"{x['st_slip_mm_s']:.1f} vs {b['st_slip_mm_s']:.1f}")
    add('startup: peak impact <= V05-A + 0.2 BW', x['st_impact_max_bw'] <= b['st_impact_max_bw'] + STRESS['st_impact'],
        f"{x['st_impact_max_bw']:.2f} vs {b['st_impact_max_bw']:.2f}")
    for proto in ('robot', 'legacy'):
        X, B = Sm[proto][cand], Sm[proto][ref]
        s = pair(R[proto], cand, ref, 'unsafe')
        add(f'{proto}: unsafe not worse than V05-A', not_worse(s), f"{s['mean']:+.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}]")
        s = P[f'{proto}|unsafe_vs_v2']
        add(f'{proto}: unsafe not worse than Goal V2 @0.05', not_worse(s), f"{s['mean']:+.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}]")
        s = P[f'{proto}|stiffslow']
        add(f'{proto}: stiff/slow not worse', s['lo'] <= 0 and s['mean'] <= 0.05, f"{s['mean']:+.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}]")
        add(f'{proto}: hard landings <= 1 % and <= V05-A + 0.003', X['hard25_per_td'] <= 0.01 and X['hard25_per_td'] <= B['hard25_per_td'] + 0.003,
            f"{X['hard25_per_td']:.4f} vs {B['hard25_per_td']:.4f}")
        add(f'{proto}: 3 BW stops <= V05-A + 0.01', X['broke_rate'] <= B['broke_rate'] + 0.01, f"{X['broke_rate']:.3f} vs {B['broke_rate']:.3f}")
        add(f'{proto}: late failures <= V05-A + 0.02', X['unsafe_late'] <= B['unsafe_late'] + 0.02, f"{X['unsafe_late']:.3f} vs {B['unsafe_late']:.3f}")
        ok = (X['forward_m'] >= 0.95 * B['forward_m'] and X['cruise_mps'] >= 0.95 * B['cruise_mps'] and X['cadence_steps_s'] >= 0.9 * B['cadence_steps_s']
              and X['reached_1m'] >= B['reached_1m'] - 0.03 and (not np.isfinite(B['time_to_1m_s']) or X['time_to_1m_s'] <= B['time_to_1m_s'] + 1.0))
        add(f'{proto}: walking progress kept', ok, f"forward {X['forward_m']:.3f}/{B['forward_m']:.3f}, cruise {X['cruise_mps']:.3f}/{B['cruise_mps']:.3f}, "
            f"cadence {X['cadence_steps_s']:.2f}/{B['cadence_steps_s']:.2f}, 1 m {X['reached_1m']:.3f}/{B['reached_1m']:.3f} in "
            f"{X['time_to_1m_s']:.1f}/{B['time_to_1m_s']:.1f} s")
    return all(c[1] for c in cond), cond, P


def gate_b(R, Sm, cand, ref='v06a', v2='goal_v2'):
    """V06-B stage: startup preserved vs V06-A (not worse by the margins), full walk not worse, speed gain."""
    cond = []
    x, b = Sm['robot'][cand], Sm['robot'][ref]

    def add(name, ok, detail):
        cond.append((name, bool(ok), detail))
    add('startup: surge <= V06-A + 10 mm', x['st_surge_mm_06'] <= b['st_surge_mm_06'] + 10.0, f"{x['st_surge_mm_06']:.1f} vs {b['st_surge_mm_06']:.1f}")
    add('startup: pitch peak <= V06-A + 1.0 deg', x['st_pitch_max'] <= b['st_pitch_max'] + 1.0, f"{x['st_pitch_max']:.2f} vs {b['st_pitch_max']:.2f}")
    add('startup: pitch-rate peak <= V06-A + 8 dps', x['st_rate_p_peak'] <= b['st_rate_p_peak'] + 8.0, f"{x['st_rate_p_peak']:.1f} vs {b['st_rate_p_peak']:.1f}")
    add('startup: oscillations <= V06-A + 0.3', x['st_osc_p'] <= b['st_osc_p'] + 0.3 and x['st_osc_r'] <= b['st_osc_r'] + 0.3,
        f"pitch {x['st_osc_p']:.2f}/{b['st_osc_p']:.2f}, roll {x['st_osc_r']:.2f}/{b['st_osc_r']:.2f}")
    add('startup: roll <= V06-A + 1 deg', x['st_roll_absmax'] <= b['st_roll_absmax'] + 1.0, f"{x['st_roll_absmax']:.2f} vs {b['st_roll_absmax']:.2f}")
    s = pair(R['robot'], cand, ref, 'st_stop2s')
    add('startup: stops not credibly worse', not_worse(s), f"{s['mean']:+.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}]")
    for proto in ('robot', 'legacy'):
        X, B = Sm[proto][cand], Sm[proto][ref]
        for other in (ref, v2):
            s = pair(R[proto], cand, other, 'unsafe')
            add(f'{proto}: unsafe not worse than {other}', not_worse(s), f"{s['mean']:+.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}]")
        s = pair(R[proto], cand, ref, 'unsafe', cells=[c for c in VV.STIFFSLOW_CELLS if c in R[proto][cand]])
        add(f'{proto}: stiff/slow not worse', s['lo'] <= 0 and s['mean'] <= 0.05, f"{s['mean']:+.3f}")
        add(f'{proto}: hard landings <= 1 % and <= V06-A + 0.003', X['hard25_per_td'] <= 0.01 and X['hard25_per_td'] <= B['hard25_per_td'] + 0.003,
            f"{X['hard25_per_td']:.4f} vs {B['hard25_per_td']:.4f}")
        add(f'{proto}: late failures <= V06-A + 0.02', X['unsafe_late'] <= B['unsafe_late'] + 0.02, f"{X['unsafe_late']:.3f} vs {B['unsafe_late']:.3f}")
        add(f'{proto}: actuators (torque-clipped <= 0.5 %, joint speed p99 <= 0.88)', X['sat_frac'] <= 0.005 and X['speed_ratio_p99'] <= 0.88,
            f"{X['sat_frac']:.4f}, {X['speed_ratio_p99']:.2f}")
    s = pair(R['legacy'], cand, ref, 'cruise_mps')
    add('speed: cruise >= 1.05 x V06-A, CI lower > 0', s['lo'] > 0 and Sm['legacy'][cand]['cruise_mps'] >= 1.05 * Sm['legacy'][ref]['cruise_mps'],
        f"{Sm['legacy'][cand]['cruise_mps']:.3f} vs {Sm['legacy'][ref]['cruise_mps']:.3f} m/s; diff {s['mean']:+.4f} [{s['lo']:+.4f}, {s['hi']:+.4f}]")
    return all(c[1] for c in cond), cond


def table(Sm, names, keys, labels=None):
    L = ['| metric | ' + ' | '.join(labels or names) + ' |', '|' + '---|' * (len(names) + 1)]
    for k in keys:
        L.append(f'| {k} | ' + ' | '.join(f"{Sm[n].get(k, float('nan')):.3f}" for n in names) + ' |')
    return '\n'.join(L)


ST_SHOW = ['st_stop2s', 'st_pitch_max', 'st_pitch_min', 'st_pitch_rms', 'st_roll_absmax', 'st_roll_rms', 'st_rate_p_peak', 'st_rate_r_peak',
           'st_rate_p_rms', 'st_osc_p', 'st_osc_r', 'st_surge_mm_06', 'st_vx_peak_06', 'st_t_first_lift', 'st_single_frac', 'st_stance_load_max',
           'st_slip_mm_s', 'st_impact_max_bw', 'st_err_sag_06', 'st_res_sag_06', 'first_step_success', 'stall']
SAFE_SHOW = ['unsafe_goal', 'unsafe_stress', 'unsafe_stiffslow3', 'unsafe_early', 'unsafe_late', 'broke_rate', 'hard25_per_td', 'peak_p99_bw',
             'peak_max_bw', 'ds_med_ms', 'ds_lt30_frac']
WALK_SHOW = ['forward_m', 'cruise_mps', 'avg_speed_mps', 'cadence_steps_s', 'step_len_mm', 'reached_1m', 'time_to_1m_s', 'slip_mm_s',
             'sat_frac', 'speed_ratio_p99']


def run_videos(review, run_name, extra=()):
    py = str(ROOT / '.venv' / 'bin' / 'python')
    for start in ('robot', 'legacy'):
        cmd = [py, str(HERE / 'v06_video.py'), str(review), '--start', start, *extra]
        print('video:', ' '.join(cmd), flush=True)
        subprocess.run(cmd, check=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--mode', choices=('A', 'B'), default='A')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--select-n', type=int, default=16)
    ap.add_argument('--final-n', type=int, default=40)
    ap.add_argument('--video', action='store_true')
    ap.add_argument('--selftest', action='store_true', help='dev seeds, 2 per cell, no lock / registry (pipeline check)')
    ap.add_argument('--allow-final-reuse', action='store_true')
    a = ap.parse_args()
    run = Path(a.run).resolve()
    names, rows = candidates(run)
    if not names:
        raise SystemExit(f'no candidates in {run} (no checkpoint, or for V06-B no passed speed stage) - nothing to evaluate')
    stamp = time.strftime('%Y%m%d_%H%M%S')
    out = HERE / 'results' / (f'selftest_{stamp}' if a.selftest else f'review{"_B" if a.mode == "B" else ""}_{stamp}')
    out.mkdir(parents=True, exist_ok=True)
    pool = mp.get_context('spawn').Pool(a.workers)
    t0 = time.time()
    if a.mode == 'A':
        mk = lambda n: (S.spec(str(run / 'checkpoints' / n) + '.zip'), 'v2', VV.OP_V)
    else:
        LA = json.loads((HERE / 'results' / 'V06A_PASSED.json').read_text())
        module = LA['module_zip']

        def mk(n):
            stem = run / 'checkpoints' / n
            v = float(json.loads(Path(str(stem) + '_v06b.json').read_text())['stage_v'])
            return (('v06', module, str(stem) + '.zip', str(stem) + '_vecnormalize.pkl') + tuple(LA['spec'][4:5]), 'v2', v)
    sel_seeds = VV.seed_set('V06_DEV', 2, VV.GOAL_CELLS, offset=400) if a.selftest else \
        VV.seed_set('V06_SELECT' if a.mode == 'A' else 'V06B_SELECT', a.select_n, VV.GOAL_CELLS)
    ref = 'v05a_450k' if a.mode == 'A' else 'v06a'
    pols = {n: mk(n) for n in names}
    if a.mode == 'A':
        pols['v05a_450k'] = base_pols()['v05a_450k']
    else:
        pols['v06a'] = (tuple(LA['spec']), 'v2', VV.OP_V)
        pols['goal_v2'] = base_pols()['goal_v2']
    R, Sm, unst = evaluate_both(pols, sel_seeds, pool)
    sel = {}
    for n in names:
        x, xl = Sm['robot'][n], Sm['legacy'][n]
        b, bl = Sm['robot'][ref], Sm['legacy'][ref]
        flag = []
        if x['unsafe_goal'] > b['unsafe_goal'] + 0.03:
            flag.append('robot unsafe')
        if xl['unsafe_goal'] > bl['unsafe_goal'] + 0.03:
            flag.append('legacy unsafe')
        if max(x['hard25_per_td'], xl['hard25_per_td']) > 0.01:
            flag.append('hard landings')
        sc = VV.dev_score(x, xl) + (3.0 * xl['cruise_mps'] / max(bl['cruise_mps'], 1e-6) if a.mode == 'B' else 0.0)
        sel[n] = {'score': sc, 'flags': flag, 'target': pols[n][2]}
    pool_ok = [n for n in names if not sel[n]['flags']]
    best = max(pool_ok or names, key=lambda n: sel[n]['score'])
    print(f"[V06 select] candidates {names}; best {best} (flags {sel[best]['flags']}); {time.time() - t0:.0f}s", flush=True)
    (out / 'select_rows.json').write_text(json.dumps({p: {n: {c: rr for c, rr in by.items()} for n, by in res.items()} for p, res in R.items()}, default=float))
    lock_path = HERE / 'results' / ('FINAL_LOCK.json' if a.mode == 'A' else 'FINAL_LOCK_B.json')
    lock = {'run': str(run), 'best': best, 'spec': list(pols[best][0]) if isinstance(pols[best][0], tuple) else pols[best][0], 'target': pols[best][2],
            'selection': sel, 'locked_at': stamp, 'final_seed_set': 'V06_FINAL' if a.mode == 'A' else 'V06B_FINAL', 'final_n': a.final_n}
    if not a.selftest:
        if lock_path.exists() and not a.allow_final_reuse:
            raise SystemExit(f'{lock_path} exists: the locked final seeds were already used (rerun only with --allow-final-reuse)')
        lock_path.write_text(json.dumps(lock, indent=1, default=float))
    fin_seeds = VV.seed_set('V06_DEV', 2, offset=450) if a.selftest else \
        VV.seed_set('V06_FINAL' if a.mode == 'A' else 'V06B_FINAL', a.final_n)
    fpols = base_pols()
    cand = 'v06a' if a.mode == 'A' else 'v06b'
    fpols[cand] = pols[best]
    if a.mode == 'B':
        fpols['v06a'] = (tuple(LA['spec']), 'v2', VV.OP_V)
    R, Sm, unst = evaluate_both(fpols, fin_seeds, pool)
    pool.close(); pool.join()
    if a.mode == 'A':
        ok, cond, P = gate_a(R, Sm, cand)
    else:
        ok, cond = gate_b(R, Sm, cand)
        P = {}
    names_f = list(fpols)
    labels = [f"{n} @{fpols[n][2]:.3f}" for n in names_f]
    secs = time.time() - t0
    L = [f"# V06-{a.mode} review{' (SELFTEST - development seeds, not a result)' if a.selftest else ''}\n",
         f"Run `{run}`; candidates {names}; selected **{best}** (selection flags: {sel[best]['flags'] or 'none'}). "
         f"Selection on {'V06_DEV (selftest)' if a.selftest else ('V06_SELECT' if a.mode == 'A' else 'V06B_SELECT')}, locked final on "
         f"{'V06_DEV (selftest)' if a.selftest else lock['final_seed_set']} ({'2' if a.selftest else a.final_n} seeds / cell). Evaluation time {secs / 60:.1f} min.\n",
         '**Start protocols.** *robot* = the servos hold the home pose for 1.5 s, then gait phase 0 (what the Pi does after homing); starts in which '
         f'the robot cannot even stand still are excluded from robot-protocol numbers (identical for every policy, {len(unst)} of them; identical across policies: {SAME[0]}). '
         '*legacy* = the start of every earlier review (reset joint noise, random gait phase), all starts kept.\n',
         f"## Promotion gate: **{'PASS' if ok else 'FAIL'}**" + (' -> V06-B (progressive speed) may be started' if ok and a.mode == 'A' else '') + '\n',
         '| condition | ok | detail |', '|---|---|---|'] + [f'| {n} | {"yes" if o else "**NO**"} | {d} |' for n, o, d in cond]
    for proto in ('robot', 'legacy'):
        L += [f'\n## {proto} protocol - startup (first 2 s; surge = CoM ahead of the commanded distance at 0-0.6 s)\n', table(Sm[proto], names_f, ST_SHOW, labels),
              f'\n## {proto} protocol - full-walk safety and touchdowns\n', table(Sm[proto], names_f, SAFE_SHOW, labels),
              f'\n## {proto} protocol - walking\n', table(Sm[proto], names_f, WALK_SHOW, labels)]
    if P:
        L += ['\n## Paired differences V06-A - V05-A (identical episodes; 95 % CI)\n', '| comparison | mean | 95 % CI | n |', '|---|---|---|---|']
        L += [f"| {k} | {v['mean']:+.4f} | [{v['lo']:+.4f}, {v['hi']:+.4f}] | {v['n']} |" for k, v in P.items()]
    (out / 'REVIEW.md').write_text('\n'.join(L) + '\n')
    review = {'mode': a.mode, 'selftest': a.selftest, 'run': str(run), 'candidates': names, 'selection': sel, 'lock': lock, 'passed': ok,
              'conditions': [{'name': n, 'ok': o, 'detail': d} for n, o, d in cond], 'paired': P, 'unstandable_robot_starts': unst, 'unstandable_identical_across_policies': SAME[0],
              'final': {p: {n: {k: v for k, v in s.items() if k != 'cells'} for n, s in Sm[p].items()} for p in Sm},
              'final_cells': {p: {n: s.get('cells', {}) for n, s in Sm[p].items()} for p in Sm}, 'targets': {n: fpols[n][2] for n in fpols},
              'specs': {n: (list(fpols[n][0]) if isinstance(fpols[n][0], tuple) else fpols[n][0]) for n in fpols}, 'seconds': secs}
    (out / 'review.json').write_text(json.dumps(review, indent=1, default=float))
    (out / 'final_rows.json').write_text(json.dumps({p: res for p, res in R.items()}, default=float))
    print(f"[V06 review] gate {'PASS' if ok else 'FAIL'} -> {out / 'REVIEW.md'}", flush=True)
    if not a.selftest:
        (HERE / 'results' / ('LATEST_REVIEW.txt' if a.mode == 'A' else 'LATEST_REVIEW_B.txt')).write_text(str(out) + '\n')
        if ok and a.mode == 'A':
            (HERE / 'results' / 'V06A_PASSED.json').write_text(json.dumps({'review': str(out), 'module_zip': lock['spec'][1], 'spec': lock['spec'],
                                                                            'checkpoint': best, 'run': str(run)}, indent=1))
        reg = ROOT / 'model_registry' / 'V06_stable_start.json'
        R0 = json.loads(reg.read_text())
        R0.setdefault('results', {})[f'V06-{a.mode}'] = {'status': 'promoted' if ok else 'not promoted (gate failed)', 'review': str(out),
                                                         'selected': best, 'spec': review['specs'][cand], 'gate_failures': [n for n, o, _ in cond if not o],
                                                         'evaluated': stamp}
        R0['status'] = f"V06-{a.mode} evaluated: {'PASS' if ok else 'FAIL'}"
        reg.write_text(json.dumps(R0, indent=1) + '\n')
    if a.video:
        run_videos(out, run.name, extra=(['--selftest-frames'] if a.selftest else []))


if __name__ == '__main__':
    main()
