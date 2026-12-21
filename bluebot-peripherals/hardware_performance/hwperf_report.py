"""Build the hardware performance report from the extracted cache (no device access; reads cache/ + annotations).

Writes (all in this folder):
  REPORT.md            the report (generated numbers + the reviewed findings.md included at the top)
  hwperf_model.json    machine-readable measured hardware model + dual-controller scenarios (for the Mac simulations)
  runs.csv             one row per walker log (floor, rehearsal, suspended)
  history.jsonl        one line per update (what changed)
"""
import csv
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr, poisson, binomtest, wilcoxon

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hwperf_bussim as bs  # noqa: E402
import hwperf_cache as hc  # noqa: E402
from hwperf_extract import IDS, JOINTS  # noqa: E402

STALE_MS = 120.0
RNG = np.random.default_rng(20261212)
JN = [f'{j} (ID{i})' for j, i in zip(JOINTS, IDS)]


# ------------------------------------------------------------------ helpers
def g(d, *ks, default=None):
    for k in ks:
        if isinstance(d, dict):
            d = d.get(k)
        elif isinstance(d, list) and isinstance(k, int) and -len(d) <= k < len(d):
            d = d[k]
        else:
            return default
        if d is None:
            return default
    return d


def nmean(a):
    a = [x for x in a if x is not None and np.isfinite(x)]
    return float(np.mean(a)) if a else np.nan


def q(a, p):
    a = np.asarray([x for x in a if x is not None], float)
    a = a[np.isfinite(a)]
    return float(np.percentile(a, p)) if a.size else np.nan


def f(x, n=2, sign=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return 'n/a'
    return f'{x:+.{n}f}' if sign else f'{x:.{n}f}'


def iqr(a, n=1):
    return f'{f(q(a, 50), n)} [{f(q(a, 25), n)}–{f(q(a, 75), n)}]'


def sp_ci(x, y, B=600):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = len(x)
    if n < 8:
        return np.nan, np.nan, np.nan, n
    r = spearmanr(x, y).statistic
    bs_ = []
    for _ in range(B):
        i = RNG.integers(0, n, n)
        if np.ptp(x[i]) > 0 and np.ptp(y[i]) > 0:
            bs_.append(np.corrcoef(frank(x[i]), frank(y[i]))[0, 1])
    return r, np.percentile(bs_, 2.5), np.percentile(bs_, 97.5), n


def frank(a):
    """Average ranks (ties averaged), fast for small arrays."""
    u, inv, cnt = np.unique(a, return_inverse=True, return_counts=True)
    cum = np.cumsum(cnt)
    return (cum - (cnt - 1) / 2.0)[inv]


def within_group(x, y, grp, min_n=4, B=400):
    """Spearman-like association inside groups (walkers): ranks centred within each group with >= min_n runs, pooled
    Pearson; bootstrap over runs within groups (all resamples of a group ranked in one vectorised call)."""
    x, y, grp = np.asarray(x, float), np.asarray(y, float), np.asarray(grp)
    ok = np.isfinite(x) & np.isfinite(y)
    groups = [gname for gname in set(grp[ok]) if ((grp == gname) & ok).sum() >= min_n]
    if not groups:
        return np.nan, np.nan, np.nan, 0, 0
    XS, YS, X0, Y0 = [], [], [], []
    for gname in sorted(groups):
        ii = np.where((grp == gname) & ok)[0]
        n = len(ii)
        R = np.vstack([np.arange(n), RNG.integers(0, n, (B, n))])      # row 0 = the data itself
        rx = rankdata(x[ii][R], axis=1)
        ry = rankdata(y[ii][R], axis=1)
        XS.append((rx - rx.mean(1, keepdims=True)) / n)
        YS.append((ry - ry.mean(1, keepdims=True)) / n)
    X, Y = np.hstack(XS), np.hstack(YS)
    num = (X * Y).sum(1)
    den = np.sqrt((X * X).sum(1) * (Y * Y).sum(1))
    with np.errstate(all='ignore'):
        r = num / den
    r0, rb = r[0], r[1:][np.isfinite(r[1:])]
    if not np.isfinite(r0) or rb.size < 10:
        return np.nan, np.nan, np.nan, X.shape[1], len(groups)
    return float(r0), float(np.percentile(rb, 2.5)), float(np.percentile(rb, 97.5)), X.shape[1], len(groups)


def ci_txt(r, lo, hi, n, extra=''):
    if not np.isfinite(r):
        return f'n/a (n={n})'
    return f'{r:+.2f} [{lo:+.2f}, {hi:+.2f}] n={n}{extra}'


def strength(lo, hi):
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return 'n/a'
    if lo > 0 or hi < 0:
        m = min(abs(lo), abs(hi))
        return 'clear' if m >= 0.2 else 'weak but non-zero'
    return 'not distinguishable from 0'


def table(rows, header):
    out = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    for r in rows:
        out.append('| ' + ' | '.join(str(c) for c in r) + ' |')
    return '\n'.join(out)


# ------------------------------------------------------------------ annotations
def load_annotations():
    p = HERE / 'annotations.json'
    if not p.exists():
        return {'logs': {}, 'sessions': []}
    return json.loads(p.read_text())


def context_for(rec, ann):
    m = rec['meta']
    e = ann.get('logs', {}).get(rec['file'])
    stamp = f"{m.get('date')}_{m.get('time')}"
    if e is None:
        for s in ann.get('sessions', []):
            if s['from'] <= stamp <= s['to']:
                e = s
                break
    surface = (e or {}).get('surface', 'unknown')
    assist = (e or {}).get('assist', 'unknown')
    if 'parquet' in (m.get('trial_note') or '').lower() and surface == 'unknown':
        surface = 'parquet'
    return surface, assist


# ------------------------------------------------------------------ run scalars
def scalars(r):
    a = r.get('act') or [None] * 8
    ph = r.get('phys') or {}
    lift = ph.get('kin_lift') or {}
    pw = r.get('power') or {}
    c = r.get('comm') or {}
    lm = [g(x, 'lag_model') if x else None for x in a]
    return {
        'reads_per_tick': c.get('reads_per_tick'), 'per_joint_hz': nmean(c.get('per_joint_hz') or []),
        'age_p50': g(c, 'age_at_tick_ms', 'p50'), 'age_p95': g(c, 'age_at_tick_ms', 'p95'),
        'gap_p95': g(c, 'same_joint_gap_ms', 'p95'), 'gap_max': g(c, 'same_joint_gap_ms', 'max'),
        'servo_errors': g(c, 'bus_summary', 'servo_errors'), 'position_reads': g(c, 'bus_summary', 'position_reads'),
        'status_reads': g(c, 'bus_summary', 'status_reads'),
        'read_ms_p50': g(c, 'bus_summary', 'position_read_ms', 'p50'),
        'write_wait_p99': g(c, 'bus_summary', 'write_wait_ms (submit -> on the wire)', 'p99'),
        'cpu_p99': g(r, 'timing', 'cpu_ms_tick', 'p99'), 'overruns': g(r, 'timing', 'overruns'),
        'delay_mean': nmean([g(x, 'delay_ms') for x in a]),
        'Td_mean': nmean([g(x, 'Td_ms') for x in lm]), 'tau_mean': nmean([g(x, 'tau_ms') for x in lm]),
        'tau_hiproll': nmean([g(lm[j], 'tau_ms') for j in (0, 4)]),
        'gain_hiproll': nmean([g(a[j], 'gain') for j in (0, 4)]), 'gain_ankle': nmean([g(a[j], 'gain') for j in (3, 7)]),
        'gain_pitchknee': nmean([g(a[j], 'gain') for j in (1, 2, 5, 6)]),
        'resid_lag_model': nmean([g(x, 'rms_deg') for x in lm]),
        'resid_delay_gain': nmean([g(x, 'rms_at_delay_deg') for x in a]),
        'vin_rest': pw.get('rest_mean') or pw.get('tick0_mean'), 'vin_rest_spread': pw.get('rest_spread'),
        'vin_drop_med': g(pw, 'gait_drop_vs_own_rest_V', 'median'), 'vin_drop_p10': g(pw, 'gait_drop_vs_own_rest_V', 'p10'),
        'vin_gait_min': g(pw, 'gait_vin', 'min'),
        'temp_max': g(r, 'thermal', 'max_any_c'), 'temp_L_ankle_max': g(r, 'thermal', 'max_c', 3),
        'pitch_mean': g(ph, 'pitch', 'mean'), 'pitch_std': g(ph, 'pitch', 'std'), 'roll_std': g(ph, 'roll', 'std'),
        'gyro_p95': g(ph, 'gyro_norm', 'p95'), 'angacc_p95': g(ph, 'ang_accel_rad_s2', 'p95'),
        'tilt_max': ph.get('tilt_max'), 'tilt_margin_min': ph.get('tilt_margin_min'),
        'heading_absmax': ph.get('heading_err_absmax'),
        'yaw_rate_abs': abs(ph['walk_yaw_rate_dps']) if ph.get('walk_yaw_rate_dps') is not None else None,
        'yaw_swing_rms': ph.get('walk_yaw_swing_dps_rms'),
        'lift_ratio_L': g(lift, 'L', 'ratio_median'), 'lift_ratio_R': g(lift, 'R', 'ratio_median'),
        'lift_mm_L': g(lift, 'L', 'meas_peak_mm'), 'lift_mm_R': g(lift, 'R', 'meas_peak_mm'),
        'lift_cmd_mm_L': g(lift, 'L', 'cmd_peak_mm'), 'lift_cmd_mm_R': g(lift, 'R', 'cmd_peak_mm'),
        'lift_sampling_ratio': nmean([g(lift, k, 'sampling_only_ratio') for k in 'LR']),
        'lift_ratio': nmean([g(lift, k, 'ratio_median') for k in 'LR']),
        'gait_s': g(r, 'meta', 'gait_s'), 'walk_s': ph.get('walk_s'), 'turn_s': g(r, 'meta', 'turn_s'),
    }


OUTCOME_CLASS = {
    'completed': 'completed', 'stale servo (communication)': 'hardware: communication', 'servo temperature': 'hardware: thermal',
    'supply voltage': 'power: supply refused', 'stale IMU': 'Pi load / IMU timing', 'tilt': 'dynamics: tilt',
    'heading watchdog': 'dynamics: heading', 'body rotation (gyro)': 'dynamics: rotation',
    'refused before walking': 'procedure: refused before walking'}


# ------------------------------------------------------------------ main build
def build():
    t_build = time.strftime('%Y-%m-%d %H:%M')
    ann = load_annotations()
    allrec = hc.load_all()
    broken = [r['file'] for r in allrec if 'error' in r]
    A = [r for r in allrec if 'meta' in r and not r['meta']['fake']]
    for r in A:
        r['S'] = scalars(r)
        r['surface'], r['assist'] = context_for(r, ann)
    floor_all = [r for r in A if r['meta']['mode'] == 'ppo_floor']
    FL = [r for r in floor_all if 'phys' in r]
    FW = [r for r in FL if (r['meta']['gait_s'] or 0) >= 2]
    RH = [r for r in A if r['meta']['mode'] == 'ppo_rehearsal' and 'comm' in r]
    SU = [r for r in A if r['meta']['mode'] == 'ppo_suspended' and 'act' in r]
    latest = max((f"{r['meta']['date']}_{r['meta']['time']}" for r in A if r['meta'].get('date')), default='?')
    dates = sorted({r['meta']['date'] for r in floor_all if r['meta'].get('date')})
    data = {'generated': t_build, 'data_through': latest, 'source_logs': '~/bluebot_walk_v13_ism330/logs (read-only)'}
    md = []
    S = lambda rs, k: [r['S'].get(k) for r in rs]  # noqa: E731

    # ============================================================ inventory
    inv = Counter((r['meta']['mode'], OUTCOME_CLASS.get(r['meta']['stop_category'], 'other / not recorded')) for r in A)
    pw_s = sum((r['meta']['gait_s'] or 0) + (r['meta']['stand_s'] or 0) for r in FL)
    gait_s = sum(r['meta']['gait_s'] or 0 for r in FL)
    walkers = Counter(r['meta']['walker'] for r in FW)
    fams = Counter(r['meta']['family'] for r in FW)
    surf = Counter(r['surface'] for r in FW)
    asst = Counter(r['assist'] for r in FW)
    data['inventory'] = {'floor_logs': len(floor_all), 'floor_powered_with_ticks': len(FL), 'floor_walked_2s': len(FW),
                         'rehearsals': len(RH), 'suspended': len(SU), 'powered_floor_s': round(pw_s), 'stepping_s': round(gait_s),
                         'dates': dates, 'unreadable_logs': broken, 'surface': dict(surf), 'assist': dict(asst)}

    # ============================================================ communication
    recent = lambda rs: [r for r in rs if (r['meta']['date'] or '') >= '20261208']  # noqa: E731
    fl_err = sum(r['S']['servo_errors'] or 0 for r in FL)
    fl_reads = sum((r['S']['position_reads'] or 0) + (r['S']['status_reads'] or 0) for r in FL)
    rh_err = sum(r['S']['servo_errors'] or 0 for r in RH)
    rh_reads = sum((r['S']['position_reads'] or 0) + (r['S']['status_reads'] or 0) for r in RH)
    rate_fl = fl_err / fl_reads if fl_reads else np.nan
    exp_rh = rate_fl * rh_reads
    p_rh = poisson.cdf(rh_err, exp_rh) if exp_rh > 0 else np.nan
    stale = [r for r in floor_all if r['meta']['stop_category'] == 'stale servo (communication)']
    stale_drop = [r for r in stale if (r['S']['servo_errors'] or 0) > 0]
    stale_sched = [r for r in stale if not (r['S']['servo_errors'] or 0) > 0]
    err_runs = [r for r in FL if (r['S']['servo_errors'] or 0) > 0]
    err_to_stale = sum(1 for r in err_runs if r['meta']['stop_category'] == 'stale servo (communication)')
    stale_per_min = len(stale) / (pw_s / 60) if pw_s else np.nan
    drop_stale_per_min = len(stale_drop) / (pw_s / 60) if pw_s else np.nan

    def comm_row(name, rs):
        return [name, len(rs), iqr(S(rs, 'reads_per_tick'), 2), iqr(S(rs, 'per_joint_hz'), 1), iqr(S(rs, 'read_ms_p50'), 2),
                iqr(S(rs, 'age_p50'), 0), iqr(S(rs, 'age_p95'), 0), iqr(S(rs, 'gap_p95'), 0), f(q(S(rs, 'gap_max'), 100), 0)]
    comm_tab = table([comm_row('floor, all dates', FL), comm_row('floor, Dec 8 on', recent(FL)),
                      comm_row('rehearsal (torque off), all', RH), comm_row('rehearsal, Dec 8 on', recent(RH))],
                     ['set', 'runs', 'reads/tick', 'per-joint Hz', 'position read p50 ms', 'age at command p50 ms',
                      'age p95 ms', 'same-joint gap p95 ms', 'largest gap ms'])
    by_date = []
    for dte in dates:
        rs = [r for r in FL if r['meta']['date'] == dte]
        rr = [r for r in RH if r['meta']['date'] == dte]
        by_date.append([dte, len(rs), f(q(S(rs, 'reads_per_tick'), 50), 2), f(q(S(rs, 'age_p95'), 50), 0),
                        sum(r['S']['servo_errors'] or 0 for r in rs), sum(1 for r in rs if r in stale),
                        len(rr), f(q(S(rr, 'reads_per_tick'), 50), 2), sum(r['S']['servo_errors'] or 0 for r in rr)])
    date_tab = table(by_date, ['date', 'floor runs', 'reads/tick', 'age p95 ms', 'floor read errors', 'stale stops',
                               'rehearsals', 'reads/tick', 'rehearsal read errors'])
    stale_rows = []
    for r in sorted(stale, key=lambda r: (r['meta']['date'], r['meta']['time'])):
        stale_rows.append([f"{r['meta']['date']} {r['meta']['time']}", r['meta']['walker'], (r['meta']['stop_reason'] or '')[13:60],
                           r['S']['servo_errors'], f(r['S']['reads_per_tick'], 2), f(r['S']['cpu_p99'], 1), r['S']['overruns'],
                           r['meta'].get('fault_state'), 'dropped reply' if r in stale_drop else 'no read error: scheduling / CPU stall'])
    stale_tab = table(stale_rows, ['log', 'walker', 'stop', 'read errors', 'reads/tick', 'CPU p99 ms', 'overruns', 'state', 'mechanism'])

    # tick-level feedback-age test (pooled within-run)
    def pooled_within(key, lag, absval=False):
        zs = []
        for r in FW:
            s = g(r, 'within', 'series')
            if not s:
                continue
            a_, b_ = np.array(s['age_mean'], float), np.array(s[key], float)
            if absval:
                b_ = np.abs(b_)
            if a_.size < 60:
                continue
            x, y = (a_[:-lag], b_[lag:]) if lag else (a_, b_)
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() < 40 or np.ptp(x[ok]) == 0:
                continue
            rho = spearmanr(x[ok], y[ok]).statistic
            if np.isfinite(rho):
                zs.append((np.arctanh(np.clip(rho, -.99, .99)), ok.sum() - 3))
        if not zs:
            return np.nan, np.nan, np.nan, 0
        z = np.array([a for a, _ in zs])
        w = np.array([b for _, b in zs], float)
        zm, se = (z * w).sum() / w.sum(), 1 / math.sqrt(w.sum())
        return math.tanh(zm), math.tanh(zm - 1.96 * se), math.tanh(zm + 1.96 * se), len(z)
    tick_rows = []
    tick_data = {}
    for key, lab, absv in (('gyro_res', 'torso rotation |gyro| (phase-residual)', False),
                           ('pitch_res', '|pitch| (phase-residual)', True),
                           ('track_res', 'joint tracking error (phase-residual)', False)):
        row = [lab]
        for lag in (0, 1, 5, 10):
            r_, lo, hi, n = pooled_within(key, lag, absv)
            tick_data[f'{key}+{lag}'] = [r_, lo, hi, n]
            row.append(f'{f(r_, 3, True)} [{f(lo, 3, True)}, {f(hi, 3, True)}]')
        tick_rows.append(row)
    tick_tab = table(tick_rows, ['outcome', 'same tick', '+20 ms', '+100 ms', '+200 ms'])

    data['communication'] = {
        'bus': {'adapter': 'CH340 (ch341 driver, USB full speed, no latency timer)', 'baud': 115200, 'servos_on_bus': 8,
                'move_frame_bytes': 10, 'read_request_bytes': 6, 'position_reply_bytes': 8,
                'wire_ms_position_read': round(14 * 10 / 115200 * 1000, 3), 'wire_ms_batch_of_8_moves': round(80 * 10 / 115200 * 1000, 2),
                'status_read_period_s': 0.1, 'vin_refresh_per_servo_s': 1.6, 'serial_timeout_ms': 20},
        'floor_recent': {k: {'p25': q(S(recent(FL), k), 25), 'p50': q(S(recent(FL), k), 50), 'p75': q(S(recent(FL), k), 75)}
                         for k in ('reads_per_tick', 'per_joint_hz', 'read_ms_p50', 'age_p50', 'age_p95', 'gap_p95', 'gap_max', 'write_wait_p99')},
        'read_errors': {'floor_errors': fl_err, 'floor_reads': fl_reads, 'floor_rate_per_read': rate_fl,
                        'rehearsal_errors': rh_err, 'rehearsal_reads': rh_reads, 'expected_rehearsal_at_floor_rate': exp_rh,
                        'poisson_p_rehearsal_le_observed': p_rh},
        'stale_stops': {'total': len(stale), 'dropped_reply': len(stale_drop), 'scheduling': len(stale_sched),
                        'floor_runs_with_read_error': len(err_runs), 'of_which_stale_stop': err_to_stale,
                        'per_powered_minute': stale_per_min, 'dropped_reply_per_powered_minute': drop_stale_per_min},
        'tick_level_age_effect': tick_data}

    # ============================================================ actuators
    def joint_tab(rs):
        rows, jd = [], {}
        for j in range(8):
            act = [r['act'][j] for r in rs if r.get('act') and r['act'][j]]
            lm = [x['lag_model'] for x in act if x.get('lag_model')]
            u = [x['unity_gain'] for x in lm]
            rows.append([JN[j], len(act), iqr([x['delay_ms'] for x in act], 0), iqr([x['gain'] for x in act], 2),
                         iqr([x['rms_at_delay_deg'] for x in act], 2), iqr([x['Td_ms'] for x in u], 0), iqr([x['tau_ms'] for x in u], 0),
                         iqr([x['rms_deg'] for x in u], 2), iqr([x['k'] for x in lm], 2)])
            jd[JOINTS[j]] = {
                'n_runs': len(act),
                'pure_delay_ms': {p: q([x['delay_ms'] for x in act], v) for p, v in (('p25', 25), ('p50', 50), ('p75', 75))},
                'amplitude_gain_at_delay': {p: q([x['gain'] for x in act], v) for p, v in (('p25', 25), ('p50', 50), ('p75', 75))},
                'lag_model_unity_gain': {'Td_ms': {p: q([x['Td_ms'] for x in u], v) for p, v in (('p25', 25), ('p50', 50), ('p75', 75))},
                                         'tau_ms': {p: q([x['tau_ms'] for x in u], v) for p, v in (('p25', 25), ('p50', 50), ('p75', 75))},
                                         'rms_deg_p50': q([x['rms_deg'] for x in u], 50)},
                'lag_model_free_gain': {'k_p50': q([x['k'] for x in lm], 50), 'Td_ms_p50': q([x['Td_ms'] for x in lm], 50),
                                        'tau_ms_p50': q([x['tau_ms'] for x in lm], 50)},
                'residual_rms_deg_delay_gain_model_p50': q([x['rms_at_delay_deg'] for x in act], 50),
                'commanded_std_deg_p50': q([x.get('cmd_std_deg') for x in act], 50)}
        return table(rows, ['joint', 'runs', 'pure delay ms', 'amplitude gain', 'residual deg (delay+gain)',
                            'Td ms (lag model)', 'tau ms (lag model)', 'residual deg (lag model)', 'k if free']), jd
    act_tab, act_data = joint_tab(FW)
    sus_tab, sus_data = joint_tab(SU) if SU else ('(no suspended run)', {})
    # L/R pairs
    lr_rows, lr_data = [], {}
    for name, (a_, b_) in (('hip roll', (0, 4)), ('hip pitch', (1, 5)), ('knee', (2, 6)), ('ankle', (3, 7))):
        for key, lab in (('gain', 'gain'), ('rms_at_delay_deg', 'residual deg'), ('delay_ms', 'delay ms')):
            pairs = np.array([(r['act'][a_][key], r['act'][b_][key]) for r in FW if r.get('act') and r['act'][a_] and r['act'][b_]], float)
            if len(pairs) < 8:
                continue
            d = pairs[:, 0] - pairs[:, 1]
            nz = d[d != 0]
            p = binomtest(int((nz > 0).sum()), len(nz)).pvalue if len(nz) else np.nan
            lr_rows.append([name, lab, f(np.median(pairs[:, 0]), 3), f(np.median(pairs[:, 1]), 3), f(np.median(d), 3, True),
                            f'{np.mean(d > 0):.2f}', f'{p:.1e}' if np.isfinite(p) else 'n/a', len(pairs)])
            lr_data[f'{name} {lab}'] = {'L_med': float(np.median(pairs[:, 0])), 'R_med': float(np.median(pairs[:, 1])),
                                        'L_minus_R_med': float(np.median(d)), 'frac_L_gt_R': float(np.mean(d > 0)), 'sign_test_p': p, 'n': len(pairs)}
    lp = np.array([(r['S']['lift_ratio_L'], r['S']['lift_ratio_R']) for r in FW
                   if r['S']['lift_ratio_L'] is not None and r['S']['lift_ratio_R'] is not None], float)
    d = lp[:, 0] - lp[:, 1]
    p_lift = binomtest(int((d > 0).sum()), int((d != 0).sum())).pvalue
    lr_rows.append(['swing lift (kinematic)', 'measured/commanded', f(np.median(lp[:, 0]), 3), f(np.median(lp[:, 1]), 3),
                    f(np.median(d), 3, True), f'{np.mean(d > 0):.2f}', f'{p_lift:.1e}', len(lp)])
    lr_tab = table(lr_rows, ['joint pair', 'metric', 'left median', 'right median', 'L−R median', 'share of runs L>R', 'sign-test p', 'runs'])
    lift_data = {'ratio_meas_over_cmd_p50': q(S(FW, 'lift_ratio'), 50), 'sampling_only_ratio_p50': q(S(FW, 'lift_sampling_ratio'), 50),
                 'L_meas_mm_p50': q(S(FW, 'lift_mm_L'), 50), 'R_meas_mm_p50': q(S(FW, 'lift_mm_R'), 50),
                 'L_cmd_mm_p50': q(S(FW, 'lift_cmd_mm_L'), 50), 'R_cmd_mm_p50': q(S(FW, 'lift_cmd_mm_R'), 50),
                 'L_ratio_p50': float(np.median(lp[:, 0])), 'R_ratio_p50': float(np.median(lp[:, 1])), 'L_gt_R_sign_p': p_lift}
    lift_data['actuator_ratio_corrected'] = lift_data['ratio_meas_over_cmd_p50'] / lift_data['sampling_only_ratio_p50']
    data['actuators'] = {'joints_floor': act_data, 'joints_suspended': sus_data, 'left_right': lr_data, 'kinematic_lift': lift_data}

    # ============================================================ power
    rest_off = np.array([[v - r['power']['rest_mean'] for v in r['power']['rest_vin']] for r in A
                         if g(r, 'power', 'rest_vin') and None not in r['power']['rest_vin']])
    samp = []
    for r in FL:
        for t, j, v, phs, st, dv in r['power'].get('samples', []):
            if dv is not None:
                samp.append((j, st, -1 if phs is None else phs, dv, id(r)))
    samp = np.array(samp, float) if samp else np.zeros((0, 5))
    st_rows, st_data = [], {}
    for code, name in ((0, 'standing, torque on'), (1, 'walking'), (2, 'turning'), (3, 'braking / stopping')):
        m = samp[:, 1] == code
        if m.sum():
            st_rows.append([name, int(m.sum()), f(np.median(samp[m, 3]), 3, True), f(np.percentile(samp[m, 3], 10), 3, True),
                            f(np.percentile(samp[m, 3], 1), 3, True), f(samp[m, 3].min(), 3, True)])
            st_data[name] = {'n': int(m.sum()), 'median': float(np.median(samp[m, 3])), 'p10': float(np.percentile(samp[m, 3], 10)),
                             'p1': float(np.percentile(samp[m, 3], 1)), 'min': float(samp[m, 3].min())}
    st_tab = table(st_rows, ['state', 'fresh samples', 'median ΔV vs own rest', 'p10', 'p1', 'min'])
    gm = np.isin(samp[:, 1], (1, 2, 3)) & (samp[:, 2] >= 0)
    leg = (samp[:, 0] >= 4).astype(int)
    phs = samp[:, 2]
    lsw = (phs > 0.05) & (phs < 0.45)
    rsw = (phs > 0.55) & (phs < 0.95)
    own = np.where(leg == 0, lsw, rsw)
    oth = np.where(leg == 0, rsw, lsw)
    sw_rows = []
    for name, m in (('this servo\'s leg swinging (unloaded)', gm & own), ('this servo\'s leg in single support (loaded)', gm & oth),
                    ('double support', gm & ~own & ~oth)):
        sw_rows.append([name, int(m.sum()), f(np.median(samp[m, 3]), 3, True), f(np.mean(samp[m, 3]), 3, True)])
    sw_tab = table(sw_rows, ['gait moment of the sample', 'samples', 'median ΔV', 'mean ΔV'])
    # chain position: per run median drop per servo while stepping, paired hip-roll vs ankle (both legs)
    per_run = defaultdict(lambda: defaultdict(list))
    for j, st, ph_, dv, rid in samp[gm]:
        per_run[rid][int(j)].append(dv)
    chain = []
    for rid, dj in per_run.items():
        if all(len(dj.get(j, [])) >= 1 for j in range(8)):
            chain.append([np.median(dj[j]) for j in range(8)])
    chain = np.array(chain)
    chain_rows = []
    if len(chain) >= 8:
        for j in range(8):
            chain_rows.append([JN[j], f(np.median(chain[:, j]), 3, True)])
        hip = chain[:, [0, 4]].mean(1)
        ank = chain[:, [3, 7]].mean(1)
        dd = hip - ank
        w_p = wilcoxon(dd).pvalue if np.any(dd != 0) else np.nan
        chain_data = {'runs': len(chain), 'median_by_servo': {JOINTS[j]: float(np.median(chain[:, j])) for j in range(8)},
                      'hip_minus_ankle_med_V': float(np.median(dd)), 'frac_runs_hip_higher': float(np.mean(dd > 0)), 'wilcoxon_p': w_p}
    else:
        chain_data = {'runs': len(chain)}
    chain_tab = table(chain_rows, ['servo', 'median over runs of the run-median ΔV while stepping']) if chain_rows else '(too few runs)'
    # session drain: rest voltage vs time within a date
    pairs_v = []
    vin_corr = []
    for key, lab in (('gain_hiproll', 'hip-roll amplitude gain'), ('gain_ankle', 'ankle amplitude gain'),
                     ('gain_pitchknee', 'hip-pitch/knee amplitude gain'), ('resid_delay_gain', 'residual after delay+gain (deg)'),
                     ('resid_lag_model', 'residual after lag model (deg)'), ('Td_mean', 'dead time Td (ms)'), ('tau_mean', 'lag tau (ms)'),
                     ('tau_hiproll', 'hip-roll tau (ms)'), ('lift_ratio', 'swing lift ratio'), ('temp_max', 'max servo temperature')):
        x, y = np.array(S(FW, 'vin_rest'), float), np.array(S(FW, key), float)
        grp = np.array([r['meta']['walker'] for r in FW])
        r1 = sp_ci(x, y)
        r2 = within_group(x, y, grp)
        vin_corr.append([lab, ci_txt(*r1), ci_txt(r2[0], r2[1], r2[2], r2[3], f', {r2[4]} walkers'), strength(r2[1], r2[2])])
        pairs_v.append({'y': key, 'pooled': list(r1), 'within_walker': list(r2)})
    vin_tab = table(vin_corr, ['actuator metric vs rest supply voltage', 'pooled Spearman [95% CI]', 'within the same walker [95% CI]', 'within-walker evidence'])
    tmp_corr = []
    for key, lab in (('gain_ankle', 'ankle amplitude gain'), ('resid_delay_gain', 'residual after delay+gain (deg)'), ('tau_mean', 'lag tau (ms)')):
        x, y = np.array(S(FW, 'temp_max'), float), np.array(S(FW, key), float)
        grp = np.array([r['meta']['walker'] for r in FW])
        r1, r2 = sp_ci(x, y), within_group(x, y, grp)
        tmp_corr.append([lab, ci_txt(*r1), ci_txt(r2[0], r2[1], r2[2], r2[3], f', {r2[4]} walkers'), strength(r2[1], r2[2])])
    tmp_tab = table(tmp_corr, ['metric vs max servo temperature', 'pooled', 'within walker', 'within-walker evidence'])
    vr = np.array(S(FW, 'vin_rest'), float)
    data['power'] = {'rest_vin_V': {'min': q(vr, 0), 'p10': q(vr, 10), 'p50': q(vr, 50), 'p90': q(vr, 90), 'max': q(vr, 100)},
                     'per_servo_rest_offset_V': {JOINTS[j]: {'mean': float(rest_off[:, j].mean()), 'sd': float(rest_off[:, j].std())} for j in range(8)} if len(rest_off) else {},
                     'drop_vs_own_rest_by_state_V': st_data, 'chain_position': chain_data, 'vin_vs_actuator': pairs_v,
                     'sampling': 'one voltage read per servo every 1.6 s (status read every 0.1 s, alternating temperature/voltage over 8 servos); no pack voltage or current is logged',
                     'supply_refusals': {'floor': sum(1 for r in floor_all if r['meta']['stop_category'] == 'supply voltage'),
                                         'rehearsal': sum(1 for r in A if r['meta']['mode'] == 'ppo_rehearsal' and r['meta']['stop_category'] == 'supply voltage')}}

    # ============================================================ physical vs hardware
    Xk = [('reads_per_tick', 'reads per tick'), ('age_p95', 'feedback age p95'), ('gap_p95', 'same-joint gap p95'),
          ('Td_mean', 'servo dead time'), ('tau_mean', 'servo lag tau'), ('gain_hiproll', 'hip-roll gain'), ('gain_ankle', 'ankle gain'),
          ('resid_lag_model', 'servo residual'), ('vin_rest', 'rest Vin'), ('vin_drop_med', 'Vin drop while stepping'),
          ('temp_max', 'max servo temp'), ('cpu_p99', 'Pi CPU/tick p99')]
    Yk = [('pitch_std', 'pitch sd'), ('roll_std', 'roll sd'), ('gyro_p95', '|gyro| p95'), ('angacc_p95', 'ang. accel p95'),
          ('yaw_rate_abs', '|walk yaw drift|'), ('tilt_margin_min', 'tilt margin'), ('lift_ratio', 'swing lift ratio'), ('gait_s', 'stepping s')]
    grp = np.array([r['meta']['walker'] for r in FW])
    rows_p, rows_w, cor_data = [], [], {}
    for kx, lx in Xk:
        rp, rw = [lx], [lx]
        x = np.array(S(FW, kx), float)
        for ky, ly in Yk:
            y = np.array(S(FW, ky), float)
            ok = np.isfinite(x) & np.isfinite(y)
            r1 = spearmanr(x[ok], y[ok]).statistic if ok.sum() > 8 else np.nan
            r2 = within_group(x, y, grp, B=250)
            mark = '**' if np.isfinite(r2[1]) and (r2[1] > 0 or r2[2] < 0) else ''
            rp.append(f(r1, 2, True))
            rw.append(f'{mark}{f(r2[0], 2, True)}{mark}')
            cor_data[f'{kx}|{ky}'] = {'pooled': r1, 'within': r2[0], 'within_ci': [r2[1], r2[2]], 'n': int(ok.sum())}
        rows_p.append(rp)
        rows_w.append(rw)
    cor_tab_p = table(rows_p, ['hardware metric ↓ / physical →'] + [ly for _, ly in Yk])
    cor_tab_w = table(rows_w, ['hardware metric ↓ / physical →'] + [ly for _, ly in Yk])
    data['correlations'] = cor_data

    # ============================================================ outcomes
    oc = defaultdict(list)
    for r in FW:
        oc[OUTCOME_CLASS.get(r['meta']['stop_category'], 'other')].append(r)
    oc_rows = []
    for k in sorted(oc, key=lambda k: -len(oc[k])):
        rs = oc[k]
        oc_rows.append([k, len(rs), f(q(S(rs, 'gait_s'), 50), 1), f(q(S(rs, 'vin_rest'), 50), 2), f(q(S(rs, 'gain_hiproll'), 50), 3),
                        f(q(S(rs, 'gain_ankle'), 50), 3), f(q(S(rs, 'lift_ratio'), 50), 3), f(q(S(rs, 'age_p95'), 50), 0),
                        f(q(S(rs, 'temp_max'), 50), 0)])
    oc_tab = table(oc_rows, ['how the run ended (stepped ≥ 2 s)', 'runs', 'stepping s', 'rest Vin', 'hip-roll gain', 'ankle gain',
                             'lift ratio', 'age p95 ms', 'max temp C'])
    # within-walker: dynamics stops vs completed/scripted
    dyn = {'dynamics: tilt', 'dynamics: heading', 'dynamics: rotation'}
    ycls = np.array([1.0 if OUTCOME_CLASS.get(r['meta']['stop_category']) in dyn else
                     (0.0 if r['meta']['stop_category'] == 'completed' else np.nan) for r in FW])
    oc_w = []
    for kx, lx in Xk + [('lift_ratio', 'swing lift ratio'), ('yaw_swing_rms', 'yaw swing rms')]:
        x = np.array(S(FW, kx), float)
        r2 = within_group(x, ycls, grp, min_n=4, B=250)
        oc_w.append([lx, ci_txt(r2[0], r2[1], r2[2], r2[3], f', {r2[4]} walkers'), strength(r2[1], r2[2])])
    oc_w_tab = table(oc_w, ['metric', 'association with ending in a dynamics stop (vs completed), within walker', 'evidence'])
    all_oc = Counter(OUTCOME_CLASS.get(r['meta']['stop_category'], 'other / not recorded') for r in floor_all)
    data['outcomes'] = {'floor_all_logs': dict(all_oc), 'walked_2s': {k: len(v) for k, v in oc.items()}}

    # ============================================================ bus model + dual controller
    FLr = [r for r in recent(FW)]
    H = np.sum([g(r, 'comm', 'inter_read_hist_1ms') for r in FLr if g(r, 'comm', 'inter_read_hist_1ms')], 0)
    smp = bs.empirical_sampler(H)
    meas = {'reads_per_tick': q(S(FLr, 'reads_per_tick'), 50), 'per_joint_hz': q(S(FLr, 'per_joint_hz'), 50),
            'gap_p50': q([g(r, 'comm', 'same_joint_gap_ms', 'p50') for r in FLr], 50), 'gap_p95': q(S(FLr, 'gap_p95'), 50),
            'gap_max': q(S(FLr, 'gap_max'), 50), 'age_p50': q(S(FLr, 'age_p50'), 50), 'age_p95': q(S(FLr, 'age_p95'), 50),
            'write_wait_p50': q([g(r, 'comm', 'bus_summary', 'write_wait_ms (submit -> on the wire)', 'p50') for r in FLr], 50),
            'write_wait_p99': q(S(FLr, 'write_wait_p99'), 50), 'cpu_p50': q([g(r, 'timing', 'cpu_ms_tick', 'p50') for r in FLr], 50)}
    compute = (meas['cpu_p50'] if np.isfinite(meas['cpu_p50']) else 4.8, 1.0)
    # calibrate one read-time scale so the model's reads/tick equals the measured value
    lo_s, hi_s = 0.6, 1.4
    for _ in range(12):
        mid = (lo_s + hi_s) / 2
        b = bs.simulate_bus(8, 0, 1, seconds=40, sampler=smp, read_scale=mid, compute_ms=compute, seed=5)
        rpt = b['n_pos'] / b['ticks']
        lo_s, hi_s = (mid, hi_s) if rpt > meas['reads_per_tick'] else (lo_s, mid)
    scale = (lo_s + hi_s) / 2
    # calibrate the observation snapshot moment inside the tick (not logged) so the model's age p50 matches
    lo_m, hi_m = 0.0, compute[0]
    for _ in range(8):
        mid = (lo_m + hi_m) / 2
        b = bs.simulate_bus(8, 0, 1, seconds=40, sampler=smp, read_scale=scale, compute_ms=compute, seed=5, snap_ms=mid)
        a50 = float(np.nanpercentile(b['ages'], 50))
        lo_m, hi_m = (mid, hi_m) if a50 > meas['age_p50'] else (lo_m, mid)
    snap = (lo_m + hi_m) / 2
    rng0 = np.random.default_rng(0)
    pure_p50 = float(np.median([smp(rng0) for _ in range(20000)])) * scale
    fast_ms, fast_lo, fast_hi = 2.0, 1.6, 2.8
    scen_defs = [
        ('A  now: 1 bus x 8 servos, CH340', 1, 8, 1.0, 'measured baseline (model calibrated to it)'),
        ('B  2 buses x 4 servos (one adapter + controller per leg)', 2, 4, 1.0, 'same adapter type, same read time'),
        ('C  1 bus x 8, low-latency adapter', 1, 8, fast_ms / pure_p50, f'HYPOTHESIS: read {fast_ms} ms (range {fast_lo}-{fast_hi})'),
        ('D  2 buses x 4, low-latency adapters', 2, 4, fast_ms / pure_p50, 'HYPOTHESIS: B + C'),
        ('C- 1 bus x 8, low-latency, pessimistic', 1, 8, fast_hi / pure_p50, f'HYPOTHESIS: read {fast_hi} ms'),
        ('B+ 2 buses x 4, Pi stall +60 ms once', 2, 4, 1.0, 'see text: stall robustness is computed separately')]
    scen = []
    for name, nb, nps, sc, note in scen_defs[:5]:
        s = bs.scenario(name, nb, nps, sampler=smp, read_scale=scale * sc, compute_ms=compute, seconds=90, note=note, snap_ms=snap)
        s['read_ms_p50_model'] = round(pure_p50 * sc, 2)
        scen.append(s)
    base = scen[0]
    val_rows = [['reads per tick (all buses)', f(meas['reads_per_tick'], 2), f(base['reads_per_tick_total'], 2)],
                ['per-joint feedback Hz', f(meas['per_joint_hz'], 1), f(base['per_joint_hz'], 1)],
                ['same-joint gap p50 ms', f(meas['gap_p50'], 0), f(base['gap_ms']['p50'], 0)],
                ['same-joint gap p95 ms', f(meas['gap_p95'], 0), f(base['gap_ms']['p95'], 0)],
                ['largest gap per run ms (median run)', f(meas['gap_max'], 0), f(base['gap_ms']['max'], 0) + ' (whole 90 s)'],
                ['feedback age at command p50 ms', f(meas['age_p50'], 0), f(base['age_ms']['p50'], 0)],
                ['feedback age at command p95 ms', f(meas['age_p95'], 0), f(base['age_ms']['p95'], 0)],
                ['write wait p50 / p99 ms', f'{f(meas["write_wait_p50"], 1)} / {f(meas["write_wait_p99"], 1)}',
                 f'{f(base["write_wait_ms"]["p50"], 1)} / {f(base["write_wait_ms"]["p99"], 1)}'],
                ['one dropped reply -> stale stop', f'{err_to_stale}/{len(err_runs)} observed', f'{base["one_drop"]["p_stale"]:.0%} of simulated drops']]
    val_tab = table(val_rows, ['quantity', 'measured (floor, Dec 8 on, median run)', 'model A'])
    sc_rows = []
    for s in scen:
        sc_rows.append([s['name'], s['note'], f(s['read_ms_p50_model'], 1), f(s['reads_per_tick_total'], 2), f(s['per_joint_hz'], 1),
                        f(s['age_ms']['p50'], 0), f(s['age_ms']['p95'], 0), f(s['gap_ms']['p95'], 0), f(s['gap_ms']['max'], 0),
                        f(s['cmd_latency_ms']['mean'], 1), f(s['cmd_latency_ms']['max_servo_mean'], 1),
                        f"{s['one_drop']['p_stale']:.0%} (gap {f(s['one_drop']['gap_after_drop_ms_p50'], 0)} ms)"])
    sc_tab = table(sc_rows, ['scenario', 'basis', 'read ms', 'reads/tick', 'per-joint Hz', 'age p50 ms', 'age p95 ms', 'gap p95 ms',
                             'gap max ms', 'cmd latency mean ms', 'last servo cmd latency ms', 'one dropped reply -> stale'])
    # stall robustness: how long a Pi-side stall must be to push a NORMAL gap over the limit
    stall_rows = []
    for s in scen[:4]:
        stall_rows.append([s['name'][:2].strip(), f(STALE_MS - s['gap_ms']['p50'], 0), f(STALE_MS - s['gap_ms']['p95'], 0)])
    stall_tab = table(stall_rows, ['scenario', 'stall that trips 120 ms at a median gap (ms)', 'at a p95 gap (ms)'])
    # projected stale-stop rates
    proj = []
    for s in scen[:4]:
        reads_per_min = s['reads_per_tick_total'] * 50 * 60
        drops = rate_fl * reads_per_min
        proj.append([s['name'][:2].strip(), f(drops, 2), f(drops * s['one_drop']['p_stale'], 3)])
    proj_tab = table(proj, ['scenario', 'dropped replies per powered minute (at the floor error rate)', 'stale stops from them per minute'])
    # actuator response budget
    resp = {'Td_p50_ms': q([g(r['act'][j], 'lag_model', 'unity_gain', 'Td_ms') for r in FW for j in range(8) if r.get('act') and r['act'][j]], 50),
            'tau_p50_ms': q([g(r['act'][j], 'lag_model', 'unity_gain', 'tau_ms') for r in FW for j in range(8) if r.get('act') and r['act'][j]], 50),
            'delay_p50_ms': q([g(r['act'][j], 'delay_ms') for r in FW for j in range(8) if r.get('act') and r['act'][j]], 50)}
    data['bus_model'] = {'read_time_sampler': 'floor inter-read histogram (1 ms bins, < 9 ms), scaled to match measured reads/tick',
                         'scale': scale, 'snapshot_ms_after_tick': snap, 'pure_read_ms_p50': pure_p50, 'measured': meas, 'scenarios': scen,
                         'low_latency_adapter_read_ms_hypothesis': [fast_lo, fast_ms, fast_hi]}
    data['actuator_response_budget'] = resp

    # ============================================================ runs.csv
    keys = list(scalars(FW[0]).keys()) if FW else []
    with open(HERE / 'runs.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['file', 'mode', 'date', 'time', 'walker', 'family', 'stop_category', 'outcome_class', 'surface', 'assist'] + keys)
        for r in sorted(A, key=lambda r: r['file']):
            m = r['meta']
            w.writerow([r['file'], m['mode'], m.get('date'), m.get('time'), m.get('walker'), m.get('family'), m.get('stop_category'),
                        OUTCOME_CLASS.get(m.get('stop_category'), 'other'), r['surface'], r['assist']] +
                       [('' if r['S'].get(k) is None or (isinstance(r['S'].get(k), float) and not np.isfinite(r['S'][k]))
                         else (round(r['S'][k], 4) if isinstance(r['S'][k], float) else r['S'][k])) for k in keys])

    # ============================================================ history
    hist_p = HERE / 'history.jsonl'
    prev = None
    if hist_p.exists():
        lines = [ln for ln in hist_p.read_text().splitlines() if ln.strip()]
        prev = json.loads(lines[-1]) if lines else None
    files_now = sorted(r['file'] for r in A)
    new_files = sorted(set(files_now) - set(prev.get('files', []))) if prev else files_now
    rec = {'generated': t_build, 'data_through': latest, 'n_logs': len(files_now), 'floor_walked_2s': len(FW),
           'new_logs': len(new_files), 'new_floor_logs': [x for x in new_files if x.startswith('ppo_floor')][:50],
           'stale_stops': len(stale), 'floor_read_error_rate': rate_fl, 'files': files_now}
    if prev is None or new_files or prev.get('data_through') != latest:
        with open(hist_p, 'a') as fh:
            fh.write(json.dumps(rec) + '\n')
    hist = [json.loads(ln) for ln in hist_p.read_text().splitlines() if ln.strip()]

    # ============================================================ findings (reviewed text)
    fpath = HERE / 'findings.md'
    findings = fpath.read_text() if fpath.exists() else '_No reviewed findings yet._\n'
    mrev = re.search(r'reviewed-through:\s*(\d{8}_\d{6})', findings)
    stale_note = ''
    if mrev and mrev.group(1) < latest:
        newer = [x for x in files_now if re.search(r'_(\d{8}_\d{6})\.json$', x) and re.search(r'_(\d{8}_\d{6})\.json$', x).group(1) > mrev.group(1)]
        stale_note = (f'\n> **Review pending:** {len(newer)} log(s) newer than the last review ({mrev.group(1)}). All tables below '
                      'are already recomputed with them; the narrative findings above have not been re-checked yet.\n')

    # ============================================================ write REPORT.md
    surf_txt = ', '.join(f'{k}: {v}' for k, v in surf.most_common())
    asst_txt = ', '.join(f'{k}: {v}' for k, v in asst.most_common())
    md.append(f'# Blue-Bot hardware performance report\n')
    md.append(f'Generated {t_build} on the Pi from the walker logs (data through **{latest}**). Regenerate after every physical test with '
              '`python3 hardware_performance/update_report.py` (it refuses to run while a walker is running or the logs changed in '
              'the last 2 minutes). Machine-readable companion: `hwperf_model.json`; one row per run: `runs.csv`.\n')
    md.append('**Labels used throughout.** MEASURED = computed from logged data. MODEL = a calibrated simulation of measured behaviour. '
              'ESTIMATE = arithmetic from measured values plus a stated assumption. HYPOTHESIS = plausible but not tested by these logs. '
              'Correlations are Spearman ρ with bootstrap 95% CIs. "Within walker" compares runs of the SAME policy only, so policy '
              'differences cannot produce the association. Bold in the within-walker matrix = CI excludes 0.\n')
    md.append(findings.rstrip() + '\n' + stale_note)
    md.append('\n---\n\n## 1. Data\n')
    md.append(f'- Floor logs: {len(floor_all)} ({len(FL)} powered with tick data; **{len(FW)} stepped ≥ 2 s** and form the analysis set). '
              f'Torque-off rehearsals with tick data: {len(RH)}. Suspended (feet off the floor) powered runs: {len(SU)}.\n'
              f'- Powered floor time {pw_s / 60:.1f} min, of which stepping {gait_s / 60:.1f} min. Dates: {", ".join(dates)}.\n'
              f'- Walkers in the analysis set: {len(walkers)} ({", ".join(f"{k} {v}" for k, v in walkers.most_common(6))}, …). '
              f'Families: {", ".join(f"{k} {v}" for k, v in fams.most_common())}.\n'
              f'- **Surface** (annotations.json + trial notes): {surf_txt}. **Assistance**: {asst_txt}. Surface and assistance are '
              'mostly unrecorded, so they cannot be controlled statistically yet; the within-walker comparisons and the date '
              'breakdown are the available guards.\n'
              f'- Unreadable logs: {", ".join(broken) if broken else "none"} (empty or truncated JSON; not used).\n'
              '- Everything here is read from finished logs. No device was opened and nothing in the walker, its limits or its '
              'control loop was changed.\n')
    md.append('\n## 2. Communication (MEASURED)\n')
    b_ = data['communication']['bus']
    md.append(f'Bus: one half-duplex line, {b_["adapter"]}, {b_["baud"]} baud, 8 servos. Wire time of a position read (6-byte '
              f'request + 8-byte reply) = {b_["wire_ms_position_read"]:.2f} ms; a batch of 8 MOVE frames = {b_["wire_ms_batch_of_8_moves"]:.2f} ms. '
              'The walker writes one batch per 20 ms tick, one status read (temperature or voltage) every 0.1 s, and spends the rest '
              'of the bus time on round-robin position reads.\n\n')
    md.append(comm_tab + '\n\n')
    md.append(f'- A position read takes ~{f(q(S(recent(RH), "read_ms_p50"), 50), 1)} ms in torque-off rehearsals and '
              f'~{f(q(S(recent(FL), "read_ms_p50"), 50), 1)} ms on the floor, against {b_["wire_ms_position_read"]:.2f} ms on the wire. '
              'About 3 ms of every read is host/USB/adapter turnaround and servo reply delay, not data. (The floor figure also '
              'contains part of the write that is still on the wire; the pure-read mode of the inter-read histogram is the same in '
              'both, ~4.5 ms.)\n')
    md.append('- The bus is saturated by design (idle < 1%); per-joint feedback is therefore fixed by the read time: '
              f'~{f(q(S(FL, "per_joint_hz"), 50), 1)} Hz per joint, a new reading of a given joint every ~60 ms.\n\n')
    md.append('By date (communication has been stable; no degradation trend):\n\n' + date_tab + '\n\n')
    md.append('### 2.1 Read errors and stale-servo stops\n\n')
    md.append(f'- Floor: **{fl_err} failed servo replies in {fl_reads:,} reads** (1 per {fl_reads / max(fl_err, 1):,.0f}). '
              f'Torque-off rehearsals: {rh_err} in {rh_reads:,}. At the floor rate the rehearsals would have shown {exp_rh:.1f}; '
              f'seeing ≤ {rh_err} has Poisson p = {p_rh:.3f}. Read failures are associated with powered motion (MEASURED association; '
              'mechanism unknown: motor current noise on the bus, supply dips at the servo, or cable flexing are all HYPOTHESES).\n')
    md.append(f'- **{err_to_stale} of {len(err_runs)} floor runs with a failed reply ended in a stale-servo stop.** With one read of '
              'each joint per ~60 ms, a single lost reply leaves that joint ~120–150 ms without data and the 120 ms stale watchdog '
              'stops the run. The margin is exactly one packet.\n')
    md.append(f'- Stale-servo stops: **{len(stale)}** in {pw_s / 60:.1f} powered floor minutes = one per {1 / stale_per_min:.1f} min '
              f'({len(stale_drop)} dropped reply, {len(stale_sched)} with no read error = Pi-side scheduling stalls: GC before the '
              'Dec 8 fix, CPU load, the Dec 11 full-resolution camera still).\n\n')
    md.append(stale_tab + '\n\n')
    md.append('### 2.2 Does feedback staleness disturb the walk? (MEASURED, tick level)\n\n'
              'Feedback age at each tick is set by where the round robin happens to be. That is close to random with respect to '
              'the robot state, so it is a natural experiment. Each run\'s series is residualised against its own gait-phase mean, '
              'Spearman ρ(age at tick k, outcome at k + lag) is computed per run, and the runs are pooled (Fisher z, weighted).\n\n')
    md.append(tick_tab + '\n\n')
    md.append('Reading: within the observed range (age ~5–75 ms around a ~33 ms median), tick-to-tick staleness explains well under '
              '1% of the variation in torso rotation, pitch or tracking. This does NOT test the constant part of the loop latency '
              '(~33 ms feedback age + ~5 ms compute + the servo response below), which never varies on this hardware. Only a '
              'simulation can test that (§9).\n')

    md.append('\n## 3. Actuators (MEASURED)\n\n')
    md.append('Per joint and run, the commanded targets (the logged 50 Hz `q_cmd`) are compared with every measured position read '
              'at its own timestamp, while the robot steps. Two fits:\n'
              '1. pure delay + amplitude gain (the walker\'s own method): measured ≈ gain · cmd(t − delay);\n'
              '2. **lag model** for simulation: measured = LPF_τ(cmd interpolated linearly between ticks, delayed by Td), unity gain '
              '(a free gain k is also reported). The lag model explains the "gain < 1" and most of the "80 ms delay" together: '
              f'its residual is ~{f(q(S(FW, "resid_lag_model"), 50), 2)}° against ~{f(q(S(FW, "resid_delay_gain"), 50), 2)}° for delay + gain.\n\n')
    md.append('Floor runs (median [IQR] over runs):\n\n' + act_tab + '\n\n')
    md.append(f'Suspended run(s), feet off the floor (n = {len(SU)}; Dec 4, a single run, so indicative only):\n\n' + sus_tab + '\n\n')
    md.append('- The suspended delays and gains are about the same as on the floor. The servo lag is therefore mostly the servo\'s own '
              'response (its MOVE-time interpolation + internal position loop), not torque saturation under body weight '
              '(one suspended run only: moderate confidence).\n'
              f'- Bus share of the response (ESTIMATE): write wait p50 ~{f(meas["write_wait_p50"], 1)} ms + frame position 0.9–6.9 ms '
              '+ read-stamp offset ~2 ms ≈ 5–10 ms of a ~40 ms dead time and ~80 ms apparent delay.\n\n')
    md.append('Left vs right:\n\n' + lr_tab + '\n\n')
    md.append(f'Swing lift (kinematic proxy: how much shorter the swing leg is than the stance leg, from hip pitch and knee with '
              f'the MJCF segment lengths; ignores roll, torso tilt and sole geometry, so it is NOT true foot clearance): commanded '
              f'peak ~{f(lift_data["L_cmd_mm_p50"], 1)} mm (L) / {f(lift_data["R_cmd_mm_p50"], 1)} mm (R), measured '
              f'~{f(lift_data["L_meas_mm_p50"], 1)} / {f(lift_data["R_meas_mm_p50"], 1)} mm. Measured/commanded '
              f'{f(lift_data["ratio_meas_over_cmd_p50"], 2)}, of which the 16 Hz sampling alone accounts for a factor '
              f'{f(lift_data["sampling_only_ratio_p50"], 2)} (commanded joints re-sampled at the real read instants). Actuator-only '
              f'lift ≈ **{f(lift_data["actuator_ratio_corrected"], 2)}** of command (ESTIMATE).\n')

    md.append('\n## 4. Power delivery (MEASURED unless marked)\n\n')
    md.append(f'- Source: each servo\'s own Vin register, {data["power"]["sampling"]}.\n'
              f'- Rest voltage before arming (all 8 servos read back to back, torque off): {f(q(vr, 0), 2)}–{f(q(vr, 100), 2)} V, '
              f'median {f(q(vr, 50), 2)} V across runs. Supply refusals before walking: {data["power"]["supply_refusals"]["floor"]} '
              f'floor + {data["power"]["supply_refusals"]["rehearsal"]} rehearsal logs (battery disconnected or low).\n')
    if len(rest_off):
        md.append('- Per-servo offsets at rest (servo minus the 8-servo mean), stable across runs, so they are sensor/ADC offsets, not a '
                  'load effect: ' + ', '.join(f'{JOINTS[j]} {rest_off[:, j].mean():+.3f}±{rest_off[:, j].std():.3f} V' for j in range(8)) +
                  '. All drops below are against the same servo\'s own rest value.\n\n')
    md.append(st_tab + '\n\n')
    md.append('By gait moment (which leg carries the weight when the sample was taken):\n\n' + sw_tab + '\n\n')
    md.append('By position in the leg (each run\'s median while stepping, then the median over runs):\n\n' + chain_tab + '\n\n')
    if chain_data.get('runs', 0) >= 8:
        md.append(f'- Hip roll minus ankle: {chain_data["hip_minus_ankle_med_V"]:+.3f} V median; hip higher in '
                  f'{chain_data["frac_runs_hip_higher"]:.0%} of {chain_data["runs"]} runs (Wilcoxon p = {chain_data["wilcoxon_p"]:.1e}). '
                  'Servos further down each leg see a slightly larger drop. That fits series resistance along a daisy chain fed at the '
                  'hip, but the wiring order is ASSUMED, not documented.\n')
    md.append('- No difference between a leg\'s servos when that leg carries the body and when it swings. Within a step the drop is '
              'common to all servos (pack + shared wiring + controller), not a per-leg path effect that a per-leg split would remove.\n'
              '- Battery sag vs wiring/controller loss cannot be separated: there is no pack-terminal voltage and no current anywhere.\n\n')
    md.append('Supply voltage vs actuator performance:\n\n' + vin_tab + '\n\n')
    md.append('Servo temperature:\n\n' + tmp_tab + '\n\n')

    md.append('\n## 5. Physical performance vs hardware metrics\n\n')
    md.append(f'Runs that stepped ≥ 2 s (n = {len(FW)}). Pooled Spearman ρ across all runs:\n\n' + cor_tab_p + '\n\n')
    md.append('Within walker (same policy; ranks centred per walker with ≥ 4 runs; bold = 95% CI excludes 0):\n\n' + cor_tab_w + '\n\n')
    md.append('Caveats: run length biases the extremes (longer runs reach larger maxima), so only medians and p95s are used; '
              'battery, temperature and date move together within a session, and surface and assistance are unknown for most runs. '
              'These are associations, not causes.\n')

    md.append('\n## 6. How runs ended\n\n')
    md.append('All floor logs: ' + ', '.join(f'{k} {v}' for k, v in all_oc.most_common()) + '.\n\n')
    md.append(oc_tab + '\n\n' + oc_w_tab + '\n')

    md.append('\n## 7. Dual-controller configuration (MODEL + ESTIMATE)\n\n')
    md.append('Model (`hwperf_bussim.py`): a discrete-event copy of the walker\'s bus thread (write batch first, status read every 0.1 s, '
              'round-robin position reads), with read times drawn from the measured floor inter-read histogram. One time scale '
              f'({scale:.3f}) is calibrated so the model reproduces the measured reads/tick, and the (unlogged) moment inside the tick at '
              f'which the walker snapshots the feedback ({snap:.1f} ms after the tick) so it reproduces the measured median age; '
              'everything else below is a prediction. '
              f'Model pure-read median: {pure_p50:.2f} ms.\n\nValidation against the measured bus:\n\n' + val_tab + '\n\n')
    md.append('Scenarios (each bus = its own adapter, serial line and thread; the 50 Hz loop and its compute time are unchanged):\n\n' + sc_tab + '\n\n')
    md.append('Pi-side stall robustness (a stall adds directly to a joint\'s gap):\n\n' + stall_tab + '\n\n')
    md.append('Projected stale stops from dropped replies (floor error rate per read held constant; a second bus doubles reads, so '
              'twice as many drops, but each is harmless):\n\n' + proj_tab + '\n\n')
    md.append('**Power path (ESTIMATE).** A second controller lowers loss only on the part of the path that both legs share today '
              '(controller board, its connectors and the lead to it). Pack sag is set by the total current and the pack\'s internal '
              'resistance; it is the same with one or two controllers. To get any benefit, each controller must be fed by its own lead '
              'from the battery or a distribution block. Bound from the data: the common drop while walking is '
              f'{f(st_data.get("walking", {}).get("median"), 2, True)} V median and {f(st_data.get("walking", {}).get("p1"), 2, True)} V at the 1st '
              f'percentile (~{abs(st_data.get("walking", {}).get("median", 0)) / q(vr, 50) * 100:.1f}% and '
              f'~{abs(st_data.get("walking", {}).get("p1", 0)) / q(vr, 50) * 100:.0f}% of supply). Even removing ALL of it would raise '
              'available torque by about those percentages (DC-motor torque at a given speed scales roughly with voltage). By '
              f'comparison, rest voltage across runs ranges {f(q(vr, 0), 2)}–{f(q(vr, 100), 2)} V '
              f'(±{(q(vr, 100) - q(vr, 0)) / 2 / q(vr, 50) * 100:.0f}%): battery state of charge matters more than distribution loss.\n')

    md.append('\n## 8. Gaps in the measurements\n\n')
    md.append(MISSING)

    md.append('\n## 9. For the Mac simulations\n\n')
    md.append(MAC_TXT.format(Td=f(resp['Td_p50_ms'], 0), tau=f(resp['tau_p50_ms'], 0), delay=f(resp['delay_p50_ms'], 0),
                             age50=f(meas['age_p50'], 0), age95=f(meas['age_p95'], 0), hz=f(meas['per_joint_hz'], 1),
                             rate=f'{rate_fl:.2e}', hz2=f(scen[1]['per_joint_hz'], 1), age2=f(scen[1]['age_ms']['p50'], 0),
                             age2_95=f(scen[1]['age_ms']['p95'], 0), vlo=f(q(vr, 0), 1), vhi=f(q(vr, 100), 1),
                             dmed=f(st_data.get('walking', {}).get('median'), 2, True), dp1=f(st_data.get('walking', {}).get('p1'), 1, True)))

    md.append('\n## 10. Update log\n\n')
    md.append(table([[h['generated'], h['data_through'], h['n_logs'], h['floor_walked_2s'], h['new_logs'], h['stale_stops']]
                     for h in hist[-15:]], ['generated', 'data through', 'logs', 'floor runs ≥ 2 s', 'new since previous', 'stale stops']) + '\n')
    (HERE / 'REPORT.md').write_text('\n'.join(md))

    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating, float)):
            return None if not np.isfinite(o) else round(float(o), 5)
        if isinstance(o, np.integer):
            return int(o)
        return o
    data['simulation_guide'] = SIM_GUIDE
    (HERE / 'hwperf_model.json').write_text(json.dumps(clean(data), indent=1))
    return data, len(new_files)


MISSING = """Ranked by how much each would sharpen a hardware decision:

1. **Pack voltage and current, plus the voltage at each controller output** (e.g. INA226 shunt monitors on the pack lead and on each leg's
   feed, ≥ 500 Hz, logged by a SEPARATE process with its own timestamps, not in the walker loop). This is the only way to split battery
   sag from controller/connector/wiring loss and to size a dual-controller power split. Today only each servo's Vin is logged, one sample
   per servo every 1.6 s.
2. **Why a reply fails**: on a read error, record whether it was a timeout, a short reply or a bad checksum, plus the bytes received.
   This is a walker logging change that only runs on an error, so it adds nothing to the normal loop, but it touches the walker and needs
   your approval. An oscilloscope or logic-analyser capture of the bus line during a powered floor walk would show noise or droop directly.
3. **Per-servo current / load register** (if the servo model exposes one) read off-loop in a bench test: torque demand per joint during
   stance vs swing. It tells whether any joint runs near its torque limit (needed to judge a stronger or faster servo).
4. **Real foot clearance and walking speed**: a side camera at 60+ fps with a scale, or LiDAR distance-to-wall during the walk, logged by
   the hub with timestamps. The logs have no ground-truth speed, sideways travel or toe height; the lift numbers here are a kinematic proxy.
5. **Bench latency of a candidate adapter** (FTDI with latency_timer = 1 ms, or a Pi UART with a half-duplex buffer) using the existing
   read-only `bus_benchmark.py`, robot off the floor and the walker not running. Replaces the 2.0 ms HYPOTHESIS in scenario C/D with a number.
6. **A second suspended (feet off the floor) powered run** with the current walkers, to confirm that the servo lag is load-independent
   (only one, from Dec 4, exists).
7. **Trial context**: surface and assistance per run (fill in `annotations.json`, or pass `--note` / `--trial-note` when launching). Without
   it, surface and human help cannot be separated from hardware effects.
8. **Servo temperature at higher rate during long sessions** (the left ankle reaches 50–55 °C): one sample per servo every 1.6 s is enough for
   trends, but a cause (friction in the ankle linkage vs electrical load) needs a current measurement as in 1/3.
"""

MAC_TXT = """`hwperf_model.json` holds every number below with its spread. Suggested use:

- **Servo model (MEASURED, floor, all joints pooled):** dead time Td ≈ {Td} ms, then a first-order lag τ ≈ {tau} ms, unity gain, on the
  target interpolated linearly across each 20 ms tick. Per-joint values are in `actuators.joints_floor.<joint>.lag_model_unity_gain`
  (hip roll has the shortest Td and the longest τ). A pure-delay model needs ~{delay} ms plus an amplitude gain < 1 to fit as well. The
  deployed `sim_servo_model` (latency 0, action delay 0) is far faster than the hardware unless the robust-hardware randomisation covers
  it; please check that the randomisation range includes Td ≈ 25–50 ms and τ ≈ 40–130 ms.
- **Feedback (MEASURED):** each joint is refreshed at ~{hz} Hz (round robin), so the policy sees joint data that is {age50} ms old at the
  median and {age95} ms at p95 when the command is computed. Model it per joint as a sample-and-hold with the round-robin phase, not as a
  constant delay. A failed reply happens at ~{rate} per read on the floor (none in torque-off rehearsals).
- **Supply (MEASURED):** rest {vlo}–{vhi} V across sessions; walking adds a common drop of about {dmed} V median and {dp1} V at p1. Use the
  rest voltage as a session-level torque scale, if the servo model has one.
- **Dual controller to evaluate (MODEL):** per-joint feedback ~{hz2} Hz, age p50 ~{age2} ms / p95 ~{age2_95} ms, and command
  latency ~2–3 ms shorter for the last servos. The servo lag above does not change. Suggested experiment: evaluate the same policy with
  feedback (a) as now and (b) as scenario B, then train briefly under (b). The difference is the most a second controller can buy on the
  observation side. Also evaluate a servo with half the dead time and τ, as the upper bound of an actuator upgrade.
- **Safety coupling:** the walker's 120 ms stale-servo watchdog is unchanged. Under scenario B one lost reply no longer reaches it; under A
  it always does.
"""

SIM_GUIDE = {
    'servo_model_form': 'q_meas(t) = LPF_tau( interp_linear(q_cmd ticks)(t - Td) ); unity gain; per joint from actuators.joints_floor',
    'feedback_form': 'per-joint sample-and-hold, round robin over 8 joints, per-joint rate communication.floor_recent.per_joint_hz; observation age at command = communication.floor_recent.age_p50/age_p95',
    'dual_controller': 'bus_model.scenarios[1] (2 buses x 4); C/D are hypotheses about a faster adapter',
    'read_error_rate_per_read': 'communication.read_errors.floor_rate_per_read',
    'stale_watchdog_ms': 120,
}


if __name__ == '__main__':
    d, n_new = build()
    print(f"report written: {HERE / 'REPORT.md'} (data through {d['data_through']}, {n_new} new logs since the previous update)")
