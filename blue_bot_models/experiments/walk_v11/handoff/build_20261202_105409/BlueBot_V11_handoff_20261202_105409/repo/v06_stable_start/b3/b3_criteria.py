"""V06-B3 decision rules (EVALUATION ONLY). Every comparison is PAIRED on identical episodes against V06-A2 400K evaluated on the same
seeds, both at 0.065 m/s ('a2_065' = today's promoted robot) and at the same 0.070 command ('a2_070' = V06-A2 simply commanded faster).

Why these rules (results/pm_b2.md): V06-B2 was stopped by ONE 3-body-weight stop in 48 episodes (margin 0.02 -> a single event was
'BAD'); its stiff/slow warnings were 2 vs 1 failure in 12 episodes and identical to V06-A2 commanded to the same speed (the guard
compared against V06-A2 at 0.065, so it charged the policy for the command); its only healthy checkpoint at target missed the
stage timer by 7k steps. So: larger, fixed screening sets; counts and paired confidence intervals instead of single-episode rates;
a WARN is re-tested on independent seeds; only a confirmed or a severe regression acts; mastery has to be shown twice.

SCREEN (every 50k; legacy 96 + robot 72 episodes) -> 'OK' | 'WARN' | 'SEVERE'
  SEVERE (stop now)   legacy unsafe >= A2@0.070 + 0.15 | >= 4 three-body-weight stops (legacy + robot) | hard landings > 2 % of touchdowns |
                      startup surge > A2@0.065 + 10 mm or pitch peak > +2 deg | cruise < 0.8 x 0.070 or forward < 0.7 x A2@0.065 (refusing
                      to walk) | NaN
  WARN (-> confirm)   unsafe (either protocol) > A2@0.065 + 0.04 | stiff/slow (legacy 3 cells) > A2@0.070 + 0.06 | >= 2 three-body-weight
                      stops | hard landings / td > A2@0.065 + 0.003 | late failures > A2@0.065 + 0.04 | startup surge > +4 mm or pitch
                      peak > +0.75 deg | hand-over pitch-rate peak > +6 deg/s | cruise < A2@0.065's
CONFIRM (screen + an independent 240-episode set, pooled; paired 95 % CIs vs V06-A2)
  BAD if any:  unsafe vs A2@0.065 (either protocol): mean > +0.04 and CI lower > 0 | stiff/slow vs A2@0.070: mean > +0.06 and CI lower > 0 |
               three-body-weight stops >= 3 and rate > A2@0.065 + 1 % | hard landings / td > A2@0.065 + 0.003 | late failures vs A2@0.065
               mean > +0.04 and CI lower > 0 | startup surge mean > +4 mm or pitch > +0.75 deg (CI lower > 0) | hand-over > +6 deg/s
  otherwise the WARN is cleared (evaluation noise) and training continues.
MASTERY of 0.070 (a mastery block: legacy 192 + robot 120 episodes, 32 s; ALL must hold; must pass on BOTH independent blocks)
  M1  speed      cruise >= 0.0721 m/s (1.03 x command) and >= A2@0.070's - 0.0005 on both protocols; vs A2@0.065 paired CI lower > 0
  M2  safety     unsafe vs A2@0.065 not credibly worse on both protocols (CI lower <= 0, mean <= +0.02, CI upper <= +0.06)
  M3  stiff/slow vs A2@0.065 (3 cells, both protocols pooled): mean <= +0.03 and CI lower <= 0
  M4  learned    vs A2@0.070: unsafe mean <= 0 on both protocols AND better on >= 1 of: unsafe, stiff/slow, late failures (CI upper < 0)
                 or cruise (CI lower > 0)
  M5  impacts    hard landings <= 1 % of touchdowns and <= A2@0.065 + 0.002; three-body-weight stops <= A2@0.065 rate + 0.5 %;
                 peak touchdown force p99 <= A2@0.065 + 0.15 BW
  M6  transfer   median double support >= A2@0.065 - 3 ms; share of touchdowns with double support < 30 ms <= A2@0.065 + 0.02
  M7  startup    robot start vs A2@0.065: surge mean <= +3 mm, pitch peak mean <= +0.5 deg; hand-over pitch-rate peak <= +5 deg/s,
                 pitch / roll oscillations <= +0.3
  M8  gait       cadence within 0.9-1.1 x A2@0.065; step length >= A2@0.065's; forward >= 0.95 x
  M9  1 m        success >= A2@0.065 - 0.03 and time to 1 m <= A2@0.065's (legacy)
  M10 late       late failures <= A2@0.065 + 0.02 (both protocols)
SCORE (best-safe checkpoint and plateau detection; screen data, identical seeds every time):
  dev score (startup + safety, v06_eval.dev_score) + 3 x cruise / A2@0.065 cruise - 2 x stiff/slow (legacy) - 0.5 x three-body-weight stops
"""
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
V6 = HERE.parent
for p in (str(V6), str(V6 / 'a2')):
    if p not in sys.path:
        sys.path.insert(0, p)
import a2_eval as AE  # noqa: E402

SS = AE.VV.STIFFSLOW_CELLS


def describe():
    return __doc__


def add_late(res):
    for by in res.values():
        for rows in by.values():
            for r in rows:
                r['late'] = float(r['unsafe'] > 0 and (r.get('su_back_stop', 0.0) + r.get('su_fwd_stop', 0.0)) == 0)


def ci(d):
    d = np.asarray([x for x in d if np.isfinite(x)], float)
    if d.size < 2:
        return {'mean': float('nan'), 'lo': float('nan'), 'hi': float('nan'), 'n': int(d.size)}
    h = 1.96 * d.std(ddof=1) / math.sqrt(d.size)
    return {'mean': float(d.mean()), 'lo': float(d.mean() - h), 'hi': float(d.mean() + h), 'n': int(d.size)}


def pair(res, a, b, key, cells=None):
    d = []
    for c in (cells or [c for c in res[a] if c in res[b]]):
        if c not in res[a] or c not in res[b]:
            continue
        A, Bm = {r['seed']: r for r in res[a][c]}, {r['seed']: r for r in res[b][c]}
        d += [float(A[s][key]) - float(Bm[s][key]) for s in A if s in Bm]
    return ci(d)


def pair2(R, a, b, key, cells=None):
    """paired over both protocols pooled."""
    out = []
    for p in ('legacy', 'robot'):
        res = R[p]
        for c in (cells or [c for c in res[a] if c in res[b]]):
            if c not in res[a] or c not in res[b]:
                continue
            A, Bm = {r['seed']: r for r in res[a][c]}, {r['seed']: r for r in res[b][c]}
            out += [float(A[s][key]) - float(Bm[s][key]) for s in A if s in Bm]
    return ci(out)


def count(res, name, key):
    return int(sum(r[key] for rows in res[name].values() for r in rows))


def n_eps(res, name):
    return int(sum(len(rows) for rows in res[name].values()))


def ss_rate(res, name):
    rows = [r for c in SS if c in res[name] for r in res[name][c]]
    return float(np.mean([r['unsafe'] for r in rows])) if rows else float('nan')


def brief(Sm):
    L, Rb = Sm['legacy'], Sm['robot']
    out = {'cruise_l': L['cand']['cruise_mps'], 'unsafe_l': L['cand']['unsafe_goal'], 'unsafe_r': Rb['cand']['unsafe_goal'], 'ss_l': L['cand']['unsafe_stiffslow3'],
           'hard_td': max(L['cand']['hard25_per_td'], Rb['cand']['hard25_per_td']), 'ds_med': L['cand']['ds_med_ms'], 'surge': Rb['cand']['st_surge_mm_06'],
           'pitch': Rb['cand']['st_pitch_max'], 'late_l': L['cand']['unsafe_late'], 'broke_n': None}
    for b in ('a2_065', 'a2_070'):
        out.update({f'{b}_cruise_l': L[b]['cruise_mps'], f'{b}_unsafe_l': L[b]['unsafe_goal'], f'{b}_ss_l': L[b]['unsafe_stiffslow3'], f'{b}_surge': Rb[b]['st_surge_mm_06']})
    out['broke_n'] = int(round(L['cand']['broke_rate'] * L['cand']['n_goal'] + Rb['cand']['broke_rate'] * Rb['cand']['n_goal']))
    return out


def score(Sm):
    L, Rb = Sm['legacy'], Sm['robot']
    return float(AE.VV.dev_score(Rb['cand'], L['cand']) + 3.0 * L['cand']['cruise_mps'] / max(L['a2_065']['cruise_mps'], 1e-6)
                 - 2.0 * L['cand']['unsafe_stiffslow3'] - 0.5 * (L['cand']['broke_rate'] * L['cand']['n_goal'] + Rb['cand']['broke_rate'] * Rb['cand']['n_goal']))


def screen(R, Sm):
    L, Rb = Sm['legacy'], Sm['robot']
    c, b5, b7 = 'cand', 'a2_065', 'a2_070'
    keys = ('unsafe_goal', 'cruise_mps', 'hard25_per_td', 'st_surge_mm_06', 'st_pitch_max', 'forward_m', 'ho_rate_p_peak', 'unsafe_late')
    if any(not np.isfinite(S_[c].get(k, np.nan)) for S_ in (L, Rb) for k in keys if not (S_ is Rb and k == 'cruise_mps')):
        return 'SEVERE', ['NaN metric']
    broke = count(R['legacy'], c, 'broke') + count(R['robot'], c, 'broke')
    hard = max(L[c]['hard25_per_td'], Rb[c]['hard25_per_td'])
    sev = []
    if L[c]['unsafe_goal'] >= L[b7]['unsafe_goal'] + 0.15:
        sev.append(f"legacy unsafe {L[c]['unsafe_goal']:.3f} >= A2@0.070 {L[b7]['unsafe_goal']:.3f} + 0.15")
    if broke >= 4:
        sev.append(f'{broke} three-body-weight stops')
    if hard > 0.02:
        sev.append(f'hard landings {hard:.4f} / td > 2 %')
    if Rb[c]['st_surge_mm_06'] > Rb[b5]['st_surge_mm_06'] + 10.0 or Rb[c]['st_pitch_max'] > Rb[b5]['st_pitch_max'] + 2.0:
        sev.append(f"startup broken: surge {Rb[c]['st_surge_mm_06']:.1f} mm, pitch {Rb[c]['st_pitch_max']:.2f} deg")
    if L[c]['cruise_mps'] < 0.8 * 0.070 or L[c]['forward_m'] < 0.7 * L[b5]['forward_m']:
        sev.append(f"refusing to walk: cruise {L[c]['cruise_mps']:.4f}, forward {L[c]['forward_m']:.2f}")
    if sev:
        return 'SEVERE', sev
    w = []
    for nm, S_ in (('legacy', L), ('robot', Rb)):
        if S_[c]['unsafe_goal'] > S_[b5]['unsafe_goal'] + 0.04:
            w.append(f"{nm} unsafe {S_[c]['unsafe_goal']:.3f} > A2@0.065 {S_[b5]['unsafe_goal']:.3f} + 0.04")
    if L[c]['unsafe_stiffslow3'] > L[b7]['unsafe_stiffslow3'] + 0.06:
        w.append(f"stiff/slow {L[c]['unsafe_stiffslow3']:.3f} > A2@0.070 {L[b7]['unsafe_stiffslow3']:.3f} + 0.06")
    if broke >= 2:
        w.append(f'{broke} three-body-weight stops')
    if hard > max(L[b5]['hard25_per_td'], Rb[b5]['hard25_per_td']) + 0.003:
        w.append(f'hard landings {hard:.4f} / td')
    if L[c]['unsafe_late'] > L[b5]['unsafe_late'] + 0.04:
        w.append(f"late failures {L[c]['unsafe_late']:.3f} > A2@0.065 {L[b5]['unsafe_late']:.3f} + 0.04")
    if Rb[c]['st_surge_mm_06'] > Rb[b5]['st_surge_mm_06'] + 4.0 or Rb[c]['st_pitch_max'] > Rb[b5]['st_pitch_max'] + 0.75:
        w.append(f"startup surge {Rb[c]['st_surge_mm_06']:.1f} / pitch {Rb[c]['st_pitch_max']:.2f}")
    if Rb[c]['ho_rate_p_peak'] > Rb[b5]['ho_rate_p_peak'] + 6.0:
        w.append(f"hand-over pitch rate {Rb[c]['ho_rate_p_peak']:.1f}")
    if L[c]['cruise_mps'] < L[b5]['cruise_mps']:
        w.append(f"cruise {L[c]['cruise_mps']:.4f} below A2@0.065 {L[b5]['cruise_mps']:.4f}")
    return ('WARN', w) if w else ('OK', [])


def pool_results(R1, R2):
    """merge two evaluations of the same policies on disjoint seeds."""
    out = {}
    for p in R1:
        out[p] = {}
        for n in R1[p]:
            out[p][n] = {}
            for c in set(R1[p][n]) | set(R2[p].get(n, {})):
                out[p][n][c] = list(R1[p][n].get(c, [])) + list(R2[p].get(n, {}).get(c, []))
    return out


def confirm(R):
    c, b5, b7 = 'cand', 'a2_065', 'a2_070'
    bad = []
    for p in ('legacy', 'robot'):
        x = pair(R[p], c, b5, 'unsafe')
        if x['mean'] > 0.04 and x['lo'] > 0:
            bad.append(f"{p} unsafe vs A2@0.065 {x['mean']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}] (n {x['n']})")
        x = pair(R[p], c, b5, 'late')
        if x['mean'] > 0.04 and x['lo'] > 0:
            bad.append(f"{p} late failures vs A2@0.065 {x['mean']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}]")
    x = pair(R['legacy'], c, b7, 'unsafe', [s for s in SS if s in R['legacy'][c]])
    if x['mean'] > 0.06 and x['lo'] > 0:
        bad.append(f"stiff/slow vs A2@0.070 {x['mean']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}] (n {x['n']})")
    nb = count(R['legacy'], c, 'broke') + count(R['robot'], c, 'broke')
    ne = n_eps(R['legacy'], c) + n_eps(R['robot'], c)
    nb5 = count(R['legacy'], b5, 'broke') + count(R['robot'], b5, 'broke')
    ne5 = n_eps(R['legacy'], b5) + n_eps(R['robot'], b5)
    if nb >= 3 and nb / max(ne, 1) > nb5 / max(ne5, 1) + 0.01:
        bad.append(f'{nb} three-body-weight stops in {ne} episodes (A2@0.065: {nb5} in {ne5})')
    td = sum(r['td'] for p in R for rows in R[p][c].values() for r in rows)
    hd = sum(r['hard25'] for p in R for rows in R[p][c].values() for r in rows) / max(td, 1)
    td5 = sum(r['td'] for p in R for rows in R[p][b5].values() for r in rows)
    hd5 = sum(r['hard25'] for p in R for rows in R[p][b5].values() for r in rows) / max(td5, 1)
    if hd > hd5 + 0.003:
        bad.append(f'hard landings {hd:.4f} / td vs A2@0.065 {hd5:.4f}')
    s = pair(R['robot'], c, b5, 'st_surge_mm_06')
    if s['mean'] > 4.0 and s['lo'] > 0:
        bad.append(f"startup surge {s['mean']:+.2f} mm")
    s = pair(R['robot'], c, b5, 'st_pitch_max')
    if s['mean'] > 0.75 and s['lo'] > 0:
        bad.append(f"startup pitch {s['mean']:+.2f} deg")
    s = pair(R['robot'], c, b5, 'ho_rate_p_peak')
    if s['mean'] > 6.0 and s['lo'] > 0:
        bad.append(f"hand-over pitch rate {s['mean']:+.1f} deg/s")
    return ('BAD', bad) if bad else ('CLEARED', [])


def mastery(R, Sm, cand='cand', b5='a2_065', b7='a2_070'):
    """-> (passed, [(name, ok, detail), ...])"""
    L, Rb = Sm['legacy'], Sm['robot']
    cond = []

    def add(name, ok, detail):
        cond.append((name, bool(ok), detail))

    def nw(x, hi=0.06):
        return x['lo'] <= 0 and x['mean'] <= 0.02 and x['hi'] <= hi
    ok1, det = True, []
    for p, S_ in (('legacy', L), ('robot', Rb)):
        x = pair(R[p], cand, b5, 'cruise_mps')
        ok1 &= S_[cand]['cruise_mps'] >= 0.0721 and S_[cand]['cruise_mps'] >= S_[b7]['cruise_mps'] - 0.0005 and x['lo'] > 0
        det.append(f"{p} {S_[cand]['cruise_mps']:.4f} (A2@.065 {S_[b5]['cruise_mps']:.4f}, A2@.070 {S_[b7]['cruise_mps']:.4f}; vs .065 CI lo {x['lo']:+.4f})")
    add('M1 speed', ok1, '; '.join(det))
    ok2, det = True, []
    for p in ('legacy', 'robot'):
        x = pair(R[p], cand, b5, 'unsafe')
        ok2 &= nw(x)
        det.append(f"{p} {x['mean']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}] n {x['n']}")
    add('M2 safety vs A2@0.065', ok2, '; '.join(det))
    x = pair2(R, cand, b5, 'unsafe', SS)
    add('M3 stiff/slow vs A2@0.065', x['mean'] <= 0.03 and x['lo'] <= 0, f"{x['mean']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}] n {x['n']}")
    better, notw = [], True
    for p in ('legacy', 'robot'):
        x = pair(R[p], cand, b7, 'unsafe')
        notw &= x['mean'] <= 0
        if x['hi'] < 0:
            better.append(f'unsafe ({p})')
        x = pair(R[p], cand, b7, 'late')
        if x['hi'] < 0:
            better.append(f'late ({p})')
        x = pair(R[p], cand, b7, 'cruise_mps')
        if x['lo'] > 0:
            better.append(f'cruise ({p})')
    x = pair2(R, cand, b7, 'unsafe', SS)
    if x['hi'] < 0:
        better.append('stiff/slow')
    add('M4 learned vs A2@0.070 (same command)', notw and bool(better), (', '.join(better) or 'no significant gain') + ('' if notw else '; unsafe mean above A2@0.070'))
    nb = count(R['legacy'], cand, 'broke') + count(R['robot'], cand, 'broke')
    ne = n_eps(R['legacy'], cand) + n_eps(R['robot'], cand)
    nb5 = count(R['legacy'], b5, 'broke') + count(R['robot'], b5, 'broke')
    hard = max(L[cand]['hard25_per_td'], Rb[cand]['hard25_per_td'])
    hard5 = max(L[b5]['hard25_per_td'], Rb[b5]['hard25_per_td'])
    add('M5 impacts', hard <= 0.01 and hard <= hard5 + 0.002 and nb / max(ne, 1) <= nb5 / max(ne, 1) + 0.005 and L[cand]['peak_p99_bw'] <= L[b5]['peak_p99_bw'] + 0.15,
        f"hard/td {hard:.4f} (A2 {hard5:.4f}); 3BW {nb}/{ne} (A2 {nb5}); peak p99 {L[cand]['peak_p99_bw']:.2f} (A2 {L[b5]['peak_p99_bw']:.2f})")
    add('M6 weight transfer', L[cand]['ds_med_ms'] >= L[b5]['ds_med_ms'] - 3.0 and L[cand]['ds_lt30_frac'] <= L[b5]['ds_lt30_frac'] + 0.02,
        f"DS median {L[cand]['ds_med_ms']:.0f} ms (A2 {L[b5]['ds_med_ms']:.0f}); DS < 30 ms {L[cand]['ds_lt30_frac']:.3f} (A2 {L[b5]['ds_lt30_frac']:.3f})")
    s1, s2 = pair(R['robot'], cand, b5, 'st_surge_mm_06'), pair(R['robot'], cand, b5, 'st_pitch_max')
    X, Bv = Rb[cand], Rb[b5]
    add('M7 startup + hand-over', s1['mean'] <= 3.0 and s2['mean'] <= 0.5 and X['ho_rate_p_peak'] <= Bv['ho_rate_p_peak'] + 5.0
        and X['ho_osc_p'] <= Bv['ho_osc_p'] + 0.3 and X['ho_osc_r'] <= Bv['ho_osc_r'] + 0.3,
        f"surge {s1['mean']:+.2f} mm, pitch {s2['mean']:+.2f} deg, hand-over rate {X['ho_rate_p_peak']:.1f} ({Bv['ho_rate_p_peak']:.1f}), osc {X['ho_osc_p']:.2f}/{X['ho_osc_r']:.2f}")
    add('M8 gait', 0.9 * L[b5]['cadence_steps_s'] <= L[cand]['cadence_steps_s'] <= 1.1 * L[b5]['cadence_steps_s'] and L[cand]['step_len_mm'] >= L[b5]['step_len_mm']
        and L[cand]['forward_m'] >= 0.95 * L[b5]['forward_m'],
        f"cadence {L[cand]['cadence_steps_s']:.2f} ({L[b5]['cadence_steps_s']:.2f}), step {L[cand]['step_len_mm']:.1f} mm ({L[b5]['step_len_mm']:.1f}), forward {L[cand]['forward_m']:.2f}")
    add('M9 1 m', L[cand]['reached_1m'] >= L[b5]['reached_1m'] - 0.03 and L[cand]['time_to_1m_s'] <= L[b5]['time_to_1m_s'],
        f"{L[cand]['reached_1m']:.3f} in {L[cand]['time_to_1m_s']:.1f} s (A2 {L[b5]['reached_1m']:.3f} in {L[b5]['time_to_1m_s']:.1f} s)")
    add('M10 late failures', all(S_[cand]['unsafe_late'] <= S_[b5]['unsafe_late'] + 0.02 for S_ in (L, Rb)),
        f"legacy {L[cand]['unsafe_late']:.3f} ({L[b5]['unsafe_late']:.3f}), robot {Rb[cand]['unsafe_late']:.3f} ({Rb[b5]['unsafe_late']:.3f})")
    return all(x[1] for x in cond), cond
