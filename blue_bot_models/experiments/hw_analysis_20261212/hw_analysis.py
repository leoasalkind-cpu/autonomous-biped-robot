#!/usr/bin/env python3
"""Hardware / communication / power vs physical performance analysis of the REAL robot logs (read-only; never touches the Pi, the
training runs or the watchdogs). Re-run after every new physical test: it rescans every launcher log on the Mac.

    .venv/bin/python experiments/hw_analysis_20261212/hw_analysis.py [extra_dir ...]

Inputs: every ppo_floor_*.json / ppo_rehearsal_*.json under experiments/ and agent_test_1_using_real_data/ (+ extra dirs); logs recorded
with the fake bus (args.fake) are excluded. Floor = powered walk on the floor; rehearsal = the same controller with the robot hanging (servos
move, no ground load) = the no-load baseline.
Outputs (this folder): results/logs.json (per-log metrics), results/cycles.json (per-gait-cycle features of the floor walks),
results/correlations.json, REPORT_HW.md.

Per tick the launcher logs: commanded / measured joint angles (q_cmd / q_meas, rad), the stamp and age of each servo's newest position read,
the servo supply voltage and temperature last read by a status read (vin_v / temp_c, ~1 update per servo per second), the IMU gravity estimate
(complementary filter) -> pitch / roll / tilt, the gyro (rad/s), the gait phase, the heading error and the session state. Per bus cycle:
read8_ms (time to read all 8 positions), status_ms, write_ms. Summary: bus utilisation, per-joint feedback rate, read gaps, feedback age,
servo delay estimate (command -> measured lag that minimises the tracking error)."""
import glob
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
PKG = EXP.parent
OUT = HERE / 'results'
JOINTS = ['L_hip_roll', 'L_hip_pitch', 'L_knee', 'L_ankle', 'R_hip_roll', 'R_hip_pitch', 'R_knee', 'R_ankle']   # q_* order (physical: left first)
LOCO = ('walk', 'turn')
LAG_MAX = 10                                                                # ticks (200 ms) searched for the command -> measurement lag


def discover(extra=()):
    pats = [str(EXP / '**' / 'ppo_floor_*.json'), str(EXP / '**' / 'ppo_rehearsal_*.json'), str(PKG / 'agent_test_1_using_real_data' / '**' / 'ppo_*.json')]
    pats += [str(Path(d) / '**' / 'ppo_*.json') for d in extra]
    seen, out = set(), []
    for p in pats:
        for f in sorted(glob.glob(p, recursive=True)):
            n = Path(f).name
            if n in seen or 'preflight' in n:
                continue
            seen.add(n)
            out.append(f)
    return out


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    n = len(x)
    if n < 8 or np.std(x) == 0 or np.std(y) == 0:
        return None, None, n
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    r = float(np.corrcoef(rx, ry)[0, 1])
    t = r * math.sqrt(max(n - 2, 1) / max(1e-12, 1 - r * r))
    p = float(math.erfc(abs(t) / math.sqrt(2)))                            # normal approximation of the t test (n >= 8)
    return r, p, n


def state_of(tk):
    s = tk.get('stop')
    if isinstance(s, dict):
        return s.get('session_phase') or s.get('state') or 'walk'
    return 'walk'


def per_joint_gaps(stamps):
    """distinct read stamps per joint -> gaps between consecutive reads of the same servo (ms)"""
    S = np.asarray(stamps, float)
    out = []
    for j in range(S.shape[1]):
        u = np.unique(S[:, j])
        g = np.diff(u) * 1000.0
        out.append(g[(g > 0) & (g < 1000)])
    return out


def best_lag(qc, qm):
    """per joint: lag (ticks) minimising RMS(q_meas[t] - q_cmd[t - lag]) and that residual RMS (deg); raw RMS at lag 0"""
    res = []
    for j in range(qc.shape[1]):
        best = (None, 1e9)
        for L in range(0, LAG_MAX + 1):
            e = qm[L:, j] - qc[:len(qc) - L, j]
            r = float(np.sqrt(np.mean(e ** 2)))
            if r < best[1]:
                best = (L, r)
        res.append({'lag_ms': 20 * best[0], 'resid_deg': math.degrees(best[1]), 'raw_deg': math.degrees(float(np.sqrt(np.mean((qm[:, j] - qc[:, j]) ** 2))))})
    return res


def analyse(f):
    d = json.load(open(f))
    args = d.get('args') or {}
    if bool(d.get('fake') or args.get('fake')):
        return None, None
    T = d.get('ticks') or []
    if len(T) < 50:
        return None, None
    mode = 'floor' if d.get('mode') == 'ppo_floor' else 'rehearsal'
    S = d.get('summary') or {}
    B = S.get('bus') or {}
    t = np.array([x['t'] for x in T], float)
    st = [state_of(x) for x in T]
    loco = np.array([s in LOCO for s in st]) & (t >= 1.0)
    if loco.sum() < 25:
        loco = t >= 1.0
    qc = np.array([x['q_cmd'] for x in T], float)
    qm = np.array([x['q_meas'] for x in T], float)
    age = np.array([x['age_ms'] for x in T], float)
    vin = np.array([x.get('vin_v') or [np.nan] * 8 for x in T], float)
    temp = np.array([x.get('temp_c') or [np.nan] * 8 for x in T], float)
    pitch = np.array([x.get('pitch_deg', np.nan) for x in T], float)
    roll = np.array([x.get('roll_deg', np.nan) for x in T], float)
    tilt = np.array([x.get('tilt_deg', np.nan) for x in T], float)
    gyro = np.degrees(np.array([x.get('gyro') or [np.nan] * 3 for x in T], float))
    phase = np.array([x['phase'] if x.get('phase') is not None else np.nan for x in T], float)
    herr = np.array([x.get('heading_err_deg') if x.get('heading_err_deg') is not None else np.nan for x in T], float)
    stamps = [x['meas_stamp'] for x in T]
    gaps = per_joint_gaps(stamps)
    lag = best_lag(qc[loco], qm[loco])
    lagticks = [r['lag_ms'] // 20 for r in lag]
    pre = (d.get('precheck') or {}).get('temps_vin') or {}
    v_static = np.array([v[1] for k, v in sorted(pre.items(), key=lambda kv: -int(kv[0]))], float) if pre else None   # IDs 8..1 = L hip roll .. R ankle
    # distinct voltage samples per servo (status reads update each servo ~1 x per s)
    vs = []
    for j in range(8):
        col = vin[:, j]
        ch = np.r_[True, np.abs(np.diff(col)) > 1e-9]
        vs.append((t[ch], col[ch]))
    cyc_rows = d.get('cycles') or []
    read8 = np.array([c.get('read8_ms', np.nan) for c in cyc_rows], float)
    status_ms = np.array([c.get('status_ms', np.nan) for c in cyc_rows], float)
    # pitch-rate axis: the gyro axis that follows d(pitch)/dt
    dp = np.gradient(pitch, t)
    good = loco & np.isfinite(dp) & np.all(np.isfinite(gyro), axis=1)
    cors = [abs(np.corrcoef(dp[good], gyro[good, k])[0, 1]) if good.sum() > 20 else 0 for k in range(3)]
    kp = int(np.argmax(cors))
    prate = gyro[:, kp]
    yaw_rate = gyro[:, 2] if kp != 2 else gyro[:, 0]
    # gait cycles (phase wraps) during locomotion
    cyc = []
    idx = [i for i in range(1, len(t)) if np.isfinite(phase[i]) and np.isfinite(phase[i - 1]) and phase[i] < phase[i - 1] - 0.5]
    for a, b in zip(idx[:-1], idx[1:]):
        if not loco[a:b].all() or b - a < 10:
            continue
        sl = slice(a, b)
        rq = []
        for j in range(8):
            L = lagticks[j]
            ii = np.arange(max(a, L), b)
            rq.append(np.sqrt(np.mean((qm[ii, j] - qc[ii - L, j]) ** 2)))
        vmin = np.nanmin(vin[sl], axis=1)
        cyc.append({'log': Path(f).name, 'walker': args.get('walker'), 't': float(t[a]), 'dur_s': float(t[b] - t[a]), 'state': Counter(st[a:b]).most_common(1)[0][0],
                    'age_max_mean': float(np.mean(np.max(age[sl], axis=1))), 'age_max_p95': float(np.percentile(np.max(age[sl], axis=1), 95)),
                    'track_resid_deg': float(np.degrees(np.sqrt(np.mean(np.square(rq))))),
                    'track_hiproll_R_minus_L_deg': float(np.degrees(rq[4] - rq[0])),
                    'vin_min': float(np.nanmin(vmin)), 'vin_mean': float(np.nanmean(vin[sl])),
                    'pitch_mean': float(np.nanmean(pitch[sl])), 'pitch_std': float(np.nanstd(pitch[sl])), 'pitch_rate_max': float(np.nanmax(np.abs(prate[sl]))),
                    'roll_rms': float(np.sqrt(np.nanmean(roll[sl] ** 2))), 'yaw_rate_rms': float(np.sqrt(np.nanmean(yaw_rate[sl] ** 2))),
                    'heading_err_abs': float(np.nanmean(np.abs(herr[sl]))) if np.isfinite(herr[sl]).any() else None,
                    'cmd_motion_deg': float(np.degrees(np.sum(np.abs(np.diff(qc[sl], axis=0))))), 'tilt_max': float(np.nanmax(tilt[sl]))})
    for i in range(1, len(cyc)):
        if cyc[i]['log'] == cyc[i - 1]['log']:
            cyc[i]['pitch_change'] = abs(cyc[i]['pitch_mean'] - cyc[i - 1]['pitch_mean'])
    pc = [c['pitch_mean'] for c in cyc]
    sess = (d.get('session_outcome') or {}).get('text')
    faults = Counter(ff for x in T for ff in (x.get('faults') or []))
    m = {'file': str(Path(f).relative_to(PKG)), 'name': Path(f).name, 'mode': mode, 'walker': args.get('walker'), 'started': d.get('started'),
         'seconds_logged': float(t[-1] - t[0]), 'loco_s': float(loco.sum() * 0.02), 'script': args.get('script'), 'turn': args.get('turn'),
         'mass_kg': args.get('mass_kg'), 'stop_reason': d.get('stop_reason'), 'session': sess, 'faults': dict(faults),
         'comm': {'achieved_hz': S.get('achieved_hz'), 'period_ms_p99': S.get('period_ms_p99'), 'overruns': (S.get('gate') or {}).get('counters', {}).get('overruns') if isinstance((S.get('gate') or {}).get('counters'), dict) else None,
                  'reads_per_tick': B.get('reads_per_tick'), 'feedback_hz_per_joint_min': B.get('per_joint_feedback_hz_min'),
                  'feedback_hz_per_joint': B.get('per_joint_feedback_hz_measured'), 'same_joint_gap_ms': B.get('same_joint_read_gap_ms'),
                  'position_read_ms': B.get('position_read_ms'), 'bus_time_pct': B.get('bus_time_pct'), 'write_wait_ms': B.get('write_wait_ms (submit -> on the wire)'),
                  'servo_errors': B.get('servo_errors'), 'feedback_age_ms': S.get('feedback_age_at_tick_ms'),
                  'gap_ms_from_stamps': {'p50': float(np.median(np.concatenate(gaps))), 'p95': float(np.percentile(np.concatenate(gaps), 95)),
                                         'max': float(np.max(np.concatenate(gaps))), 'jitter_sd': float(np.std(np.concatenate(gaps)))},
                  'age_ms_loco': {'p50': float(np.median(age[loco])), 'p95': float(np.percentile(age[loco], 95)), 'max_tick_p95': float(np.percentile(np.max(age[loco], axis=1), 95)),
                                  'max': float(np.max(age[loco]))},
                  'read8_ms': {'p50': float(np.nanmedian(read8)), 'p95': float(np.nanpercentile(read8, 95)), 'max': float(np.nanmax(read8))} if len(read8) else None,
                  'status_ms_p50': float(np.nanmedian(status_ms)) if len(status_ms) else None},
         'tracking': {'per_joint': dict(zip(JOINTS, lag)), 'delay_estimate_launcher': S.get('servo_delay_estimate'),
                      'cmd_minus_meas_deg': S.get('cmd_minus_meas_deg (includes servo delay)'),
                      'resid_deg_mean': float(np.mean([r['resid_deg'] for r in lag])), 'lag_ms_mean': float(np.mean([r['lag_ms'] for r in lag]))},
         'imu': {'pitch_mean': float(np.nanmean(pitch[loco])), 'pitch_min': float(np.nanmin(pitch[loco])), 'pitch_max': float(np.nanmax(pitch[loco])),
                 'pitch_p5_p95': [float(np.nanpercentile(pitch[loco], 5)), float(np.nanpercentile(pitch[loco], 95))],
                 'roll_rms': float(np.sqrt(np.nanmean(roll[loco] ** 2))), 'tilt_max': float(np.nanmax(tilt[loco])),
                 'pitch_rate_axis': kp, 'pitch_rate_p95': float(np.nanpercentile(np.abs(prate[loco]), 95)), 'pitch_rate_max': float(np.nanmax(np.abs(prate[loco]))),
                 'yaw_rate_p95': float(np.nanpercentile(np.abs(yaw_rate[loco]), 95)),
                 'heading_err_abs_max': float(np.nanmax(np.abs(herr[loco]))) if np.isfinite(herr[loco]).any() else None,
                 'cycles': len(cyc), 'cycle_pitch_std': float(np.std(pc)) if len(pc) > 2 else None,
                 'cycle_pitch_change_mean': float(np.mean(np.abs(np.diff(pc)))) if len(pc) > 2 else None},
         'power': {'vin_static_mean': float(np.mean(v_static)) if v_static is not None else None,
                   'vin_static_per_servo': v_static.round(3).tolist() if v_static is not None else None,
                   'vin_loco_mean': float(np.nanmean(vin[loco])), 'vin_loco_min': float(np.nanmin(vin[loco])),
                   'vin_loco_per_servo_mean': np.nanmean(vin[loco], axis=0).round(3).tolist(), 'vin_loco_per_servo_min': np.nanmin(vin[loco], axis=0).round(3).tolist(),
                   'vin_samples_per_servo_per_s': float(np.mean([len(v[0]) for v in vs]) / max(t[-1] - t[0], 1e-6)),
                   'vin_sample_sd_within_servo': float(np.mean([np.std(v[1]) for v in vs])),
                   'temp_max': float(np.nanmax(temp)), 'temp_loco_mean': float(np.nanmean(temp[loco]))}}
    if m['power']['vin_static_mean'] is not None:
        m['power']['drop_static_to_loco_V'] = m['power']['vin_static_mean'] - m['power']['vin_loco_mean']
        m['power']['drop_static_to_loco_min_V'] = m['power']['vin_static_mean'] - m['power']['vin_loco_min']
    return m, (cyc if mode == 'floor' else [])


def pooled(cycles, a, b):
    """within-log percentile ranks pooled over all floor walks (removes between-walk offsets), Spearman on the pooled ranks"""
    X, Y = [], []
    per = []
    for lg in sorted({c['log'] for c in cycles}):
        C = [c for c in cycles if c['log'] == lg and c.get(a) is not None and c.get(b) is not None]
        if len(C) < 6:
            continue
        x = np.array([c[a] for c in C], float)
        y = np.array([c[b] for c in C], float)
        if np.std(x) == 0 or np.std(y) == 0:
            continue
        X += list(np.argsort(np.argsort(x)) / (len(x) - 1))
        Y += list(np.argsort(np.argsort(y)) / (len(y) - 1))
        r, _, n = spearman(x, y)
        if r is not None:
            per.append(round(r, 2))
    r, p, n = spearman(X, Y)
    return {'a': a, 'b': b, 'rho': r, 'p': p, 'n_cycles': n, 'per_walk_rho': per}


def main():
    extra = [x for x in sys.argv[1:] if not x.startswith('--')]
    files = discover(extra)
    logs, cycles, skipped = [], [], []
    for f in files:
        try:
            m, c = analyse(f)
        except Exception as ex:                                            # noqa: BLE001
            skipped.append((Path(f).name, repr(ex)[:160]))
            continue
        if m is None:
            skipped.append((Path(f).name, 'fake bus or too short'))
            continue
        logs.append(m)
        cycles += c
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'logs.json').write_text(json.dumps(logs, indent=1, default=float))
    (OUT / 'cycles.json').write_text(json.dumps(cycles, indent=1, default=float))
    pairs = [('age_max_mean', 'pitch_rate_max'), ('age_max_mean', 'track_resid_deg'), ('age_max_p95', 'pitch_std'), ('track_resid_deg', 'pitch_rate_max'),
             ('track_resid_deg', 'pitch_std'), ('track_resid_deg', 'pitch_change'), ('vin_min', 'track_resid_deg'), ('vin_min', 'pitch_rate_max'),
             ('vin_mean', 'pitch_change'), ('cmd_motion_deg', 'vin_min'), ('cmd_motion_deg', 'track_resid_deg'), ('age_max_mean', 'heading_err_abs'),
             ('track_resid_deg', 'heading_err_abs'), ('pitch_mean', 'pitch_rate_max'), ('pitch_mean', 'track_resid_deg'), ('cmd_motion_deg', 'pitch_rate_max')]
    C = {f'{a}~{b}': pooled(cycles, a, b) for a, b in pairs}
    # floor vs rehearsal (same controller, load vs no load)
    def agg(mode, fn):
        v = [fn(m) for m in logs if m['mode'] == mode]
        v = [x for x in v if x is not None]
        return {'n': len(v), 'median': float(np.median(v)) if v else None, 'min': float(np.min(v)) if v else None, 'max': float(np.max(v)) if v else None}
    FR = {k: {md: agg(md, fn) for md in ('floor', 'rehearsal')} for k, fn in {
        'feedback_hz_per_joint_min': lambda m: m['comm']['feedback_hz_per_joint_min'],
        'gap_p95_ms': lambda m: m['comm']['gap_ms_from_stamps']['p95'], 'gap_max_ms': lambda m: m['comm']['gap_ms_from_stamps']['max'],
        'age_p50_ms': lambda m: m['comm']['age_ms_loco']['p50'], 'age_tickmax_p95_ms': lambda m: m['comm']['age_ms_loco']['max_tick_p95'],
        'read8_p50_ms': lambda m: (m['comm']['read8_ms'] or {}).get('p50'), 'position_read_p50_ms': lambda m: (m['comm']['position_read_ms'] or {}).get('p50'),
        'bus_position_pct': lambda m: (m['comm']['bus_time_pct'] or {}).get('position'),
        'track_resid_deg': lambda m: m['tracking']['resid_deg_mean'], 'lag_ms': lambda m: m['tracking']['lag_ms_mean'],
        'vin_drop_V': lambda m: m['power'].get('drop_static_to_loco_V'), 'vin_drop_min_V': lambda m: m['power'].get('drop_static_to_loco_min_V'),
        'vin_loco_mean_V': lambda m: m['power']['vin_loco_mean'], 'temp_max_C': lambda m: m['power']['temp_max']}.items()}
    (OUT / 'correlations.json').write_text(json.dumps({'pooled_cycle_spearman': C, 'floor_vs_rehearsal': FR, 'skipped': skipped,
                                                       'generated': time.strftime('%Y-%m-%d %H:%M:%S')}, indent=1, default=float))
    print(json.dumps({'logs': len(logs), 'floor': sum(m['mode'] == 'floor' for m in logs), 'rehearsal': sum(m['mode'] == 'rehearsal' for m in logs),
                      'cycles': len(cycles), 'skipped': len(skipped)}))




# ---------------------------------------------------------------------------------------------------------------- auto-generated tables
def f_(x, nd=1):
    return '-' if x is None or (isinstance(x, float) and not np.isfinite(x)) else f'{x:.{nd}f}'


def write_tables():
    L = json.loads((OUT / 'logs.json').read_text())
    C = json.loads((OUT / 'correlations.json').read_text())
    F = sorted([m for m in L if m['mode'] == 'floor'], key=lambda m: m['started'] or '')
    R = [m for m in L if m['mode'] == 'rehearsal']
    out = ['# Hardware / communication / power tables (auto-generated by hw_analysis.py)', '', f"Generated {C['generated']}. {len(F)} real floor walks, "
           f"{len(R)} real rehearsals (motion DISABLED: commands computed, not sent; bus timing only), {len(C['skipped'])} logs skipped (fake bus / too short).", '',
           '## Floor walks (measured)', '',
           '| start | walker | walking s | feedback Hz/servo | age p50 / tick-max p95 ms | worst read gap ms | read 8 servos ms | track error deg (lag ms) | '
           'pitch mean [min, max] | pitch rate p95 / max deg/s | step-to-step pitch change deg | V static -> walking (min) | servo temp max C | end |',
           '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for m in F:
        c, tr, im, pw = m['comm'], m['tracking'], m['imu'], m['power']
        out.append(f"| {(m['started'] or '')[:16]} | {m['walker']} | {m['loco_s']:.1f} | {f_(c['feedback_hz_per_joint_min'])} | {f_(c['age_ms_loco']['p50'], 0)} / {f_(c['age_ms_loco']['max_tick_p95'], 0)} | "
                   f"{f_(c['gap_ms_from_stamps']['max'], 0)} | {f_((c['read8_ms'] or {}).get('p50'))} | {f_(tr['resid_deg_mean'], 2)} ({f_(tr['lag_ms_mean'], 0)}) | "
                   f"{f_(im['pitch_mean'])} [{f_(im['pitch_min'])}, {f_(im['pitch_max'])}] | {f_(im['pitch_rate_p95'], 0)} / {f_(im['pitch_rate_max'], 0)} | {f_(im['cycle_pitch_change_mean'], 2)} | "
                   f"{f_(pw['vin_static_mean'], 2)} -> {f_(pw['vin_loco_mean'], 2)} ({f_(pw['vin_loco_min'], 2)}) | {f_(pw['temp_max'], 0)} | {(m['stop_reason'] or '')[:58]} |")
    out += ['', '## Floor (moving, loaded) vs rehearsal (motion disabled): same controller, same bus', '', '| metric | floor median [range] | rehearsal median [range] |', '|---|---|---|']
    for k, v in C['floor_vs_rehearsal'].items():
        g = lambda x: '-' if x['median'] is None else f"{x['median']:.3g} [{x['min']:.3g}-{x['max']:.3g}] (n {x['n']})"  # noqa: E731
        out.append(f"| {k} | {g(v['floor'])} | {g(v['rehearsal'])} |")
    out += ['', 'Rehearsal tracking / voltage rows are NOT a no-load baseline (servos do not move); only the bus rows compare like with like.', '',
            '## Per joint (floor walks with > 3 s of walking, medians)', '', '| joint | tracking error at best lag deg | best lag ms | launcher delay estimate ms | '
            'voltage drop static -> walking V | worst dip below static V |', '|---|---|---|---|---|---|']
    W = [m for m in F if m['loco_s'] > 3]
    if W:
        dl = [m['tracking']['delay_estimate_launcher'] for m in W if m['tracking']['delay_estimate_launcher']]
        dk = list(dl[0].keys()) if dl else []
        for j, name in enumerate(JOINTS):
            res = np.median([m['tracking']['per_joint'][name]['resid_deg'] for m in W])
            lg = np.median([m['tracking']['per_joint'][name]['lag_ms'] for m in W])
            de = np.median([x[dk[j]]['delay_ms'] for x in dl]) if dk else None
            Vs = [m['power']['vin_static_per_servo'][j] - m['power']['vin_loco_per_servo_mean'][j] for m in W if m['power']['vin_static_per_servo']]
            Vd = [m['power']['vin_static_per_servo'][j] - m['power']['vin_loco_per_servo_min'][j] for m in W if m['power']['vin_static_per_servo']]
            out.append(f"| {name} | {res:.2f} | {lg:.0f} | {f_(de, 0)} | {f_(float(np.median(Vs)), 3)} | {f_(float(np.median(Vd)), 3)} |")
        rl = [m['tracking']['per_joint']['R_hip_roll']['resid_deg'] - m['tracking']['per_joint']['L_hip_roll']['resid_deg'] for m in W]
        out += ['', f"Right minus left hip-roll tracking error: positive in {sum(x > 0 for x in rl)} of {len(rl)} walks (median {np.median(rl):+.2f} deg)."]
    out += ['', '## Gait-cycle correlations within walks (Spearman on within-walk ranks, pooled over the floor walks)', '',
            '| pair | rho | p | cycles | per-walk rho |', '|---|---|---|---|---|']
    for k, v in C['pooled_cycle_spearman'].items():
        out.append(f"| {k.replace('~', ' vs ')} | {f_(v['rho'], 2)} | {('%.2g' % v['p']) if v['p'] is not None else '-'} | {v['n_cycles']} | {v['per_walk_rho']} |")
    (HERE / 'TABLES_HW.md').write_text('\n'.join(out) + '\n')


if __name__ == '__main__':
    if '--tables-only' not in sys.argv:
        sys.argv = [a for a in sys.argv if a != '--tables-only']
        main()
    write_tables()
