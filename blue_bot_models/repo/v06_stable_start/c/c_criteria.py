"""V06-C decision rules per speed stage v (EVALUATION ONLY). Every comparison is PAIRED on identical episodes. References on the same seeds:
  anchor  V06-A2 400K at 0.065 m/s       - the original promoted robot: FIXED safety anchor at every stage (no cumulative drift)
  prev    the previous mastered model at ITS speed (0.070: V06-B3-A 300K)   - "today's best", the speed it must beat
  prev_v  the previous mastered model commanded to v                          - "just command it faster": what training must improve on
SCREEN / CONFIRM: V06-B3's rules (b3_criteria.screen / confirm) with A2@0.065 := anchor and A2@0.070 := prev_v, plus
  SEVERE  p99 joint speed > 0.92 of no-load or torque-clipped samples > 2 % (an actuator limit the model does not represent well)
  WARN    p99 joint speed > 0.85; cruise below the previous stage's cruise at its own speed
MASTERY of stage v (one block: legacy 192 + robot 120 steady episodes, 32 s, + 96 robot-start ACCELERATION episodes prev_speed -> v;
must pass on BOTH independent blocks at checkpoints >= 50k apart):
  C1  speed       cruise between 1.00 v and 1.15 v on both protocols (tracking, no excessive overshoot); higher than prev at its own speed
                  (paired CI lower > 0); >= prev_v's cruise - 0.0005
  C2  safety      unsafe not credibly worse than the anchor AND than prev, both protocols (CI lower <= 0, mean <= +0.02, CI upper <= +0.06)
  C3  stiff/slow  vs the anchor, both protocols pooled: mean <= +0.03 and CI lower <= 0
  C4  learned     vs prev_v: unsafe mean <= 0 on both protocols and better on >= 1 of unsafe, stiff/slow, late failures (CI upper < 0) or
                  cruise (CI lower > 0)
  C5  impacts     hard landings <= 1 % / td and <= anchor + 0.002; three-body-weight stops <= anchor rate + 0.5 %; peak force p99 <= anchor + 0.15 BW
  C6  transfer    double support median >= anchor - 3 ms; share < 30 ms <= anchor + 0.02
  C7  startup     robot start vs anchor: surge <= +3 mm, pitch peak <= +0.5 deg; hand-over pitch-rate peak <= +5 deg/s, oscillations <= +0.3
  C8  gait        cadence within 0.9-1.1 x anchor; step length >= prev's; forward >= 0.95 x anchor
  C9  1 m         success >= anchor - 0.03; time to 1 m <= prev's
  C10 late        late failures <= anchor + 0.02 (both protocols)
  C11 actuators   torque-clipped <= 0.5 %; p99 joint speed <= 0.85 of no-load; p99 torque <= 0.55 of stall
  C12 accelerate  under the identical prev_speed -> v schedule (robot start), vs prev: unsafe not credibly worse (CI upper <= +0.06, mean <= +0.02);
                  failures after the switch <= prev + 0.02; median transition pitch-rate ratio (post / pre) <= prev + 0.10; mean overshoot of
                  the 1.5 s window speed <= prev + 0.05; median settle time <= prev + 1.0 s
SCORE (best-safe checkpoint and plateau): V06-B3's score with the anchor as reference.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
V6 = HERE.parent
for p in (str(V6), str(V6 / 'a2'), str(V6 / 'b3')):
    if p not in sys.path:
        sys.path.insert(0, p)
import b3_criteria as K  # noqa: E402

SS = K.SS
MAP = {'cand': 'cand', 'anchor': 'a2_065', 'prev_v': 'a2_070'}


def as_b3(R, Sm):
    """rename anchor -> a2_065, prev_v -> a2_070 (B3's names) for the shared screen / confirm / score logic."""
    m = {k: v for k, v in MAP.items()}
    return ({p: {m[n]: R[p][n] for n in m if n in R[p]} for p in R}, {p: {m[n]: Sm[p][n] for n in m if n in Sm[p]} for p in Sm})


def screen(R, Sm, v):
    Rb, Sb = as_b3(R, Sm)
    verdict, why = K.screen(Rb, Sb)
    L = Sm['legacy']
    sev, warn = [], []
    if L['cand']['speed_ratio_p99'] > 0.92 or L['cand']['sat_frac'] > 0.02:
        sev.append(f"actuator limit: joint speed p99 {L['cand']['speed_ratio_p99']:.2f}, torque-clipped {L['cand']['sat_frac']:.3f}")
    if L['cand']['cruise_mps'] < 0.8 * v:
        sev.append(f"refusing to walk at {v:.3f}: cruise {L['cand']['cruise_mps']:.4f}")
    if L['cand']['speed_ratio_p99'] > 0.85:
        warn.append(f"joint speed p99 {L['cand']['speed_ratio_p99']:.2f} > 0.85")
    if 'prev' in L and L['cand']['cruise_mps'] < L['prev']['cruise_mps']:
        warn.append(f"cruise {L['cand']['cruise_mps']:.4f} below the previous stage's {L['prev']['cruise_mps']:.4f}")
    if sev or verdict == 'SEVERE':
        return 'SEVERE', (why if verdict == 'SEVERE' else []) + sev
    if warn or verdict == 'WARN':
        return 'WARN', why + warn
    return 'OK', []


def confirm(R):
    Rb = {p: {MAP[n]: R[p][n] for n in MAP if n in R[p]} for p in R}
    return K.confirm(Rb)


def score(Sm):
    _, Sb = as_b3({'legacy': {}, 'robot': {}}, Sm)
    return K.score(Sb)


def brief(Sm):
    _, Sb = as_b3({'legacy': {}, 'robot': {}}, Sm)
    b = K.brief(Sb)
    b['prev_cruise_l'] = Sm['legacy'].get('prev', {}).get('cruise_mps', float('nan'))
    b['speed_p99'] = Sm['legacy']['cand']['speed_ratio_p99']
    return b


def mastery(R, Sm, v, RA=None, SA=None):
    """R / Sm: steady episodes {proto: {cand, anchor, prev, prev_v}}; RA / SA: acceleration episodes {cand, prev} (robot start)."""
    L, Rb = Sm['legacy'], Sm['robot']
    pair, pair2, nw = K.pair, K.pair2, (lambda x, hi=0.06: x['lo'] <= 0 and x['mean'] <= 0.02 and x['hi'] <= hi)
    cond = []

    def add(name, ok, detail):
        cond.append((name, bool(ok), detail))
    ok1, det = True, []
    for p, S_ in (('legacy', L), ('robot', Rb)):
        cr = S_['cand']['cruise_mps']
        x = pair(R[p], 'cand', 'prev', 'cruise_mps')
        ok1 &= v <= cr <= 1.15 * v and x['lo'] > 0 and cr >= S_['prev_v']['cruise_mps'] - 0.0005
        det.append(f"{p} {cr:.4f} ({cr / v:.3f} x cmd; prev {S_['prev']['cruise_mps']:.4f}, vs prev CI lo {x['lo']:+.4f}; prev@v {S_['prev_v']['cruise_mps']:.4f})")
    add('C1 speed', ok1, '; '.join(det))
    ok2, det = True, []
    for p in ('legacy', 'robot'):
        for ref in ('anchor', 'prev'):
            x = pair(R[p], 'cand', ref, 'unsafe')
            ok2 &= nw(x)
            det.append(f"{p} vs {ref} {x['mean']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}]")
    add('C2 safety vs anchor and prev', ok2, '; '.join(det))
    x = pair2(R, 'cand', 'anchor', 'unsafe', SS)
    add('C3 stiff/slow vs anchor', x['mean'] <= 0.03 and x['lo'] <= 0, f"{x['mean']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}] n {x['n']}")
    better, notw = [], True
    for p in ('legacy', 'robot'):
        x = pair(R[p], 'cand', 'prev_v', 'unsafe')
        notw &= x['mean'] <= 0
        better += [f'unsafe ({p})'] if x['hi'] < 0 else []
        x = pair(R[p], 'cand', 'prev_v', 'late')
        better += [f'late ({p})'] if x['hi'] < 0 else []
        x = pair(R[p], 'cand', 'prev_v', 'cruise_mps')
        better += [f'cruise ({p})'] if x['lo'] > 0 else []
    x = pair2(R, 'cand', 'prev_v', 'unsafe', SS)
    better += ['stiff/slow'] if x['hi'] < 0 else []
    add('C4 learned vs prev commanded to v', notw and bool(better), (', '.join(better) or 'no significant gain') + ('' if notw else '; unsafe mean above prev@v'))
    nb = K.count(R['legacy'], 'cand', 'broke') + K.count(R['robot'], 'cand', 'broke')
    ne = K.n_eps(R['legacy'], 'cand') + K.n_eps(R['robot'], 'cand')
    nb5 = K.count(R['legacy'], 'anchor', 'broke') + K.count(R['robot'], 'anchor', 'broke')
    hard = max(L['cand']['hard25_per_td'], Rb['cand']['hard25_per_td'])
    hard5 = max(L['anchor']['hard25_per_td'], Rb['anchor']['hard25_per_td'])
    add('C5 impacts', hard <= 0.01 and hard <= hard5 + 0.002 and nb / max(ne, 1) <= nb5 / max(ne, 1) + 0.005 and L['cand']['peak_p99_bw'] <= L['anchor']['peak_p99_bw'] + 0.15,
        f"hard/td {hard:.4f} (anchor {hard5:.4f}); 3BW {nb}/{ne} (anchor {nb5}); peak p99 {L['cand']['peak_p99_bw']:.2f} (anchor {L['anchor']['peak_p99_bw']:.2f})")
    add('C6 weight transfer', L['cand']['ds_med_ms'] >= L['anchor']['ds_med_ms'] - 3.0 and L['cand']['ds_lt30_frac'] <= L['anchor']['ds_lt30_frac'] + 0.02,
        f"DS median {L['cand']['ds_med_ms']:.0f} ms ({L['anchor']['ds_med_ms']:.0f}); < 30 ms {L['cand']['ds_lt30_frac']:.3f} ({L['anchor']['ds_lt30_frac']:.3f})")
    s1, s2 = pair(R['robot'], 'cand', 'anchor', 'st_surge_mm_06'), pair(R['robot'], 'cand', 'anchor', 'st_pitch_max')
    X, Bv = Rb['cand'], Rb['anchor']
    add('C7 startup + hand-over', s1['mean'] <= 3.0 and s2['mean'] <= 0.5 and X['ho_rate_p_peak'] <= Bv['ho_rate_p_peak'] + 5.0 and X['ho_osc_p'] <= Bv['ho_osc_p'] + 0.3
        and X['ho_osc_r'] <= Bv['ho_osc_r'] + 0.3, f"surge {s1['mean']:+.2f} mm, pitch {s2['mean']:+.2f} deg, hand-over {X['ho_rate_p_peak']:.1f} ({Bv['ho_rate_p_peak']:.1f})")
    add('C8 gait', 0.9 * L['anchor']['cadence_steps_s'] <= L['cand']['cadence_steps_s'] <= 1.1 * L['anchor']['cadence_steps_s'] and L['cand']['step_len_mm'] >= L['prev']['step_len_mm']
        and L['cand']['forward_m'] >= 0.95 * L['anchor']['forward_m'],
        f"cadence {L['cand']['cadence_steps_s']:.2f} (anchor {L['anchor']['cadence_steps_s']:.2f}); step {L['cand']['step_len_mm']:.1f} mm (prev {L['prev']['step_len_mm']:.1f}); forward {L['cand']['forward_m']:.2f}")
    add('C9 1 m', L['cand']['reached_1m'] >= L['anchor']['reached_1m'] - 0.03 and L['cand']['time_to_1m_s'] <= L['prev']['time_to_1m_s'],
        f"{L['cand']['reached_1m']:.3f} in {L['cand']['time_to_1m_s']:.1f} s (anchor {L['anchor']['reached_1m']:.3f}; prev {L['prev']['time_to_1m_s']:.1f} s)")
    add('C10 late failures', all(S_['cand']['unsafe_late'] <= S_['anchor']['unsafe_late'] + 0.02 for S_ in (L, Rb)),
        f"legacy {L['cand']['unsafe_late']:.3f} ({L['anchor']['unsafe_late']:.3f}), robot {Rb['cand']['unsafe_late']:.3f} ({Rb['anchor']['unsafe_late']:.3f})")
    add('C11 actuators', max(L['cand']['sat_frac'], Rb['cand']['sat_frac']) <= 0.005 and max(L['cand']['speed_ratio_p99'], Rb['cand']['speed_ratio_p99']) <= 0.85
        and max(L['cand']['tau_ratio_p99'], Rb['cand']['tau_ratio_p99']) <= 0.55,
        f"torque-clipped {max(L['cand']['sat_frac'], Rb['cand']['sat_frac']):.4f}, joint speed p99 {max(L['cand']['speed_ratio_p99'], Rb['cand']['speed_ratio_p99']):.2f}, torque p99 {max(L['cand']['tau_ratio_p99'], Rb['cand']['tau_ratio_p99']):.2f}")
    if RA is not None:
        x = pair(RA, 'cand', 'prev', 'unsafe')
        xf = pair(RA, 'cand', 'prev', 'tr_fail_after')
        C_, P_ = SA['cand'], SA['prev']
        ok12 = (x['mean'] <= 0.02 and x['hi'] <= 0.06 and xf['mean'] <= 0.02 and C_['tr_ratio_med'] <= P_['tr_ratio_med'] + 0.10
                and C_['tr_overshoot'] <= P_['tr_overshoot'] + 0.05 and (not np.isfinite(P_['tr_settle_med']) or C_['tr_settle_med'] <= P_['tr_settle_med'] + 1.0))
        add('C12 acceleration (prev speed -> v)', ok12, f"unsafe {x['mean']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}]; fail after switch {xf['mean']:+.3f}; rate ratio "
            f"{C_['tr_ratio_med']:.2f} ({P_['tr_ratio_med']:.2f}); overshoot {C_['tr_overshoot']:.3f} ({P_['tr_overshoot']:.3f}); settle {C_['tr_settle_med']:.2f} s ({P_['tr_settle_med']:.2f})")
    return all(c[1] for c in cond), cond


def describe():
    return __doc__
