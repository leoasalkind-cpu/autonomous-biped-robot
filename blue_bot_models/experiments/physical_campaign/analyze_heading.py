#!/usr/bin/env python3
"""Heading analysis of three floor runs (Mac, reads the copied Pi logs in floor_logs/; writes analysis_heading/).

    /opt/anaconda3/bin/python3 -I experiments/physical_campaign/analyze_heading.py

Conventions (verified below, per run):
  * heading = logged heading_err_deg = wrap(yaw - heading_target); + = turned LEFT (counter-clockwise seen from above).
    yaw = gyro integrated about the measured up direction (yaw_source 'gyro'); the IMU frame check of 2026-12-04 read
    +169 deg for a hand-made LEFT turn. heading_target = the yaw at the first walking tick, so heading(0) should be 0.
  * Gait phase / support is ESTIMATED from the controller's gait clock (no foot-contact sensor on Blue Bot):
    left foot scheduled in the air for |phase - 0.25| < swing_frac/2 (-> estimated RIGHT single support),
    right foot for |phase - 0.75| < swing_frac/2 (-> estimated LEFT single support), otherwise estimated double support.
"""
import json
import math
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
LOGS = HERE / 'floor_logs'
OUT = HERE / 'analysis_heading'
OUT.mkdir(exist_ok=True)
RUNS = [('CL straight (12-05 15:49, completed)', 'ppo_floor_v13_cl_str_4000k_20261205_154930.json'),
        ('CL width (12-04 02:15, heading stop)', 'ppo_floor_v13_cl_wid_4000k_20261204_021552.json'),
        ('CL step-length (12-05 16:30, heading stop)', 'ppo_floor_v13_cl_stp_4000k_20261205_163057.json')]
COL = ['#257de0', '#f47230', '#00b894']
INK, MUT = '#191919', '#666666'
JOINTS = {'L hip roll': 0, 'L hip pitch': 1, 'L knee': 2, 'R hip roll': 4, 'R hip pitch': 5, 'R knee': 6}
SWING_FRAC = {}      # filled from each walker's deploy_config via the log? (not logged) -> from the Mac bundle
BUNDLES = HERE.parents[0] / 'walk_v13' / 'physical' / 'pi_controller_ism330' / 'artifacts' / 'walkers'


def wrap_deg(x):
    return (np.asarray(x) + 180.0) % 360.0 - 180.0


def phase_class(ph, sf):
    h = sf / 2
    d = lambda c: np.abs((ph - c + 0.5) % 1.0 - 0.5)
    return np.where(d(0.25) < h, 'R', np.where(d(0.75) < h, 'L', 'D'))     # support leg (estimated)


def lag_fit(tc, qc, tm, qm):
    """best delay (ms, 0..200) aligning the commanded series to the measured one; RMS error at that delay (deg)."""
    tm, idx = np.unique(tm, return_index=True)
    qm = qm[idx]
    best = min(range(0, 201, 5), key=lambda L: float(np.mean((np.interp(tm - L / 1000, tc, qc) - qm) ** 2)))
    rms = math.sqrt(np.mean((np.interp(tm - best / 1000, tc, qc) - qm) ** 2))          # inputs already in deg
    return best, rms, tm, qm


def analyze(label, fn):
    d = json.loads((LOGS / fn).read_text())
    T = d['ticks']
    walker = d['policy']['walker']
    cfg = json.loads((BUNDLES / walker / 'deploy_config.json').read_text())
    sf = float(cfg['reference_params']['swing_frac'])
    t = np.array([x['t'] for x in T])
    h = np.array([x['heading_err_deg'] for x in T])
    yaw = np.array([x['yaw'] for x in T])
    ph = np.array([x['phase'] for x in T])
    st = np.array([x['imu_stamp'] for x in T])
    gyro = np.array([x['gyro'] for x in T])
    up = -np.array([x['grav'] for x in T])
    up /= np.linalg.norm(up, axis=1, keepdims=True)
    rate_up = np.einsum('ij,ij->i', gyro, up)                 # rad/s about the measured up axis (+ = CCW)
    # ---- sign and zero checks -----------------------------------------------------------------------------------------
    rel = np.degrees(np.unwrap(yaw - yaw[0]))
    dt = np.diff(st)
    integ = np.concatenate([[0.0], np.cumsum(0.5 * (rate_up[1:] + rate_up[:-1]) * dt)])
    integ = np.degrees(integ)
    slope = float(np.polyfit(integ, rel, 1)[0]) if np.ptp(integ) > 1 else float('nan')
    corr = float(np.corrcoef(integ, rel)[0, 1]) if np.ptp(integ) > 1 else float('nan')
    checks = {'heading_at_first_walking_tick_deg': float(h[0]),
              'max |heading - wrap(yaw - yaw0)| deg': float(np.max(np.abs(wrap_deg(h - rel)))),
              'yaw vs gyro-about-up integral: slope': round(slope, 3), 'correlation': round(corr, 4),
              'yaw_source': d['policy'].get('yaw_source')}
    # ---- heading rates ------------------------------------------------------------------------------------------------
    dur = float(t[-1] - t[0])
    fit = float(np.polyfit(t, h, 1)[0])
    late = t >= 2.5
    fit_late = float(np.polyfit(t[late], h[late], 1)[0]) if late.sum() > 20 else float('nan')
    # ---- accumulation by estimated support (increment from tick k to k+1 assigned to the class at tick k) ---------------
    cls = phase_class(ph, sf)
    dh = wrap_deg(np.diff(h))
    dtt = np.diff(t)
    acc = {}
    for c, nm in (('L', 'left single support (est.)'), ('R', 'right single support (est.)'), ('D', 'double support (est.)')):
        m = cls[:-1] == c
        for part, mm in (('all', m), ('after_2.5s', m & (t[:-1] >= 2.5))):
            acc.setdefault(nm, {})[part] = {'deg': round(float(dh[mm].sum()), 2), 'seconds': round(float(dtt[mm].sum()), 2),
                                            'deg_per_s': round(float(dh[mm].sum() / max(dtt[mm].sum(), 1e-9)), 2)}
    # sensitivity: the clock may lead / lag true contact - shift the estimated phase and recompute the net per class
    sens = {}
    for sh in (-0.1, -0.05, 0.0, 0.05, 0.1):
        cs = phase_class((ph + sh) % 1.0, sf)[:-1]
        sens[f'{sh:+.2f}'] = {c: round(float(dh[cs == c].sum()), 1) for c in 'LRD'}
    # per gait cycle (cycle index from phase wraps): signed change in L-support, R-support, double
    cyc = np.concatenate([[0], np.cumsum(np.diff(ph) < -0.5)])
    per_cycle = []
    for k in range(int(cyc.max()) + 1):
        m = (cyc[:-1] == k)
        per_cycle.append({c: round(float(dh[m & (cls[:-1] == c)].sum()), 2) for c in 'LRD'})
    # ---- commanded vs measured hip / knee by side -----------------------------------------------------------------------
    tc = np.array([x['cmd_stamp'] for x in T])
    qc = np.degrees(np.array([x['q_cmd'] for x in T]))
    qm = np.degrees(np.array([x['q_meas'] for x in T]))
    tms = np.array([x['meas_stamp'] for x in T])
    joints = {}
    for nm, j in JOINTS.items():
        lag, rms, tmj, qmj = lag_fit(tc, qc[:, j], tms[:, j], qm[:, j])
        cmd_rng = float(np.percentile(qc[:, j], 95) - np.percentile(qc[:, j], 5))
        meas_rng = float(np.percentile(qmj, 95) - np.percentile(qmj, 5))
        off = float(np.mean(np.interp(tmj - lag / 1000, tc, qc[:, j]) - qmj))   # + = measured short of (below) command
        own = 'L' if nm.startswith('L') else 'R'
        aligned = np.interp(tms[:, j] - lag / 1000, tc, qc[:, j])   # command the servo was following (delay-aligned)
        err = aligned - qm[:, j]
        sup, swg = cls == own, cls == ('R' if own == 'L' else 'L')   # own single support / own swing (both estimated)
        stance_off = float(np.mean(err[sup])) if sup.any() else float('nan')
        swing_off = float(np.mean(err[swg])) if swg.any() else float('nan')
        joints[nm] = {'cmd_range_deg': round(cmd_rng, 2), 'meas_range_deg': round(meas_rng, 2),
                      'meas/cmd range': round(meas_rng / cmd_rng, 2) if cmd_rng > 0.1 else None, 'delay_ms': lag,
                      'rms_err_at_delay_deg': round(rms, 2), 'mean_cmd_minus_meas_deg': round(off, 2),
                      'cmd_minus_meas_in_own_support_deg (est.)': round(stance_off, 2),
                      'cmd_minus_meas_in_own_swing_deg (est.)': round(swing_off, 2)}
    # ---- timing gate, recomputed from the ticks (the launcher stores 'ppo' only when the loop ends normally) ---------------
    S = d.get('summary', {})
    ppo = d.get('ppo')
    per = np.diff(t) * 1000
    gate = {'logged_checks': S.get('gate', {}).get('checks'), 'logged_pass': S.get('gate', {}).get('pass'),
            'ppo_section_present': ppo is not None,
            'reads_per_tick': S.get('bus', {}).get('reads_per_tick'),
            'max_age_or_gap_ms': S.get('gate', {}).get('max_age_or_gap_ms'),
            'stale_fault_ticks_from_ticks': int(sum(any('stale' in f for f in x['faults']) for x in T)),
            'tick_period_ms_p50/p99/max': [round(float(np.percentile(per, 50)), 2), round(float(np.percentile(per, 99)), 2),
                                            round(float(per.max()), 2)],
            'late_ticks_gt_22ms': int((per > 22).sum()), 'cpu_ms_p99_total': None,
            'logged_ppo_overruns': None if ppo is None else ppo.get('overruns'),
            'logged_ppo_stale_fault_ticks': None if ppo is None else ppo.get('stale_fault_ticks')}
    cpu = np.array([sum(x['cpu_ms'].values()) for x in T])
    gate['cpu_ms_p99_total'] = round(float(np.percentile(cpu, 99)), 2)
    return {'label': label, 'file': fn, 'walker': walker, 'swing_frac': sf, 'stop_reason': d.get('stop_reason'),
            'walk_seconds': round(dur + 0.02, 2), 'ticks': len(T), 'fault_tick': d.get('fault_tick'),
            'checks': checks, 'heading_final_deg': round(float(h[-1]), 2), 'heading_min_max_deg': [round(float(h.min()), 2), round(float(h.max()), 2)],
            'rate_deg_per_s': {'final/duration': round(float(h[-1]) / max(dur, 1e-9), 2), 'linear_fit_all': round(fit, 2),
                               'linear_fit_after_2.5s': round(fit_late, 2)},
            'accumulation': acc, 'phase_shift_sensitivity_deg (L/R/D support, est.)': sens,
            'heading_min_at_s': round(float(t[int(np.argmin(h))]), 2), 'per_cycle': per_cycle,
            'floor_prerequisites': d.get('floor_prerequisites'), 'joints': joints, 'timing_gate': gate,
            'imu_continuity': d.get('imu_continuity'), 'start_voltage_v': [min(v for v in T[0]['vin_v'] if v), max(v for v in T[0]['vin_v'] if v)],
            '_series': {'t': t.tolist(), 'h': h.tolist(), 'cls': cls.tolist()}}


def plot(R):
    plt.rcParams.update({'font.size': 9, 'axes.edgecolor': MUT, 'axes.labelcolor': INK, 'xtick.color': MUT, 'ytick.color': MUT,
                         'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e6e6e6',
                         'grid.linewidth': 0.6, 'figure.facecolor': '#ffffff', 'axes.facecolor': '#ffffff'})
    # 1. signed heading over time
    fig, ax = plt.subplots(figsize=(9, 4.4))
    for r, c in zip(R, COL):
        s = r['_series']
        ax.plot(s['t'], s['h'], color=c, lw=2, label=r['label'])
        ax.annotate(f"{r['heading_final_deg']:+.1f}°", (s['t'][-1], s['h'][-1]), xytext=(4, 0), textcoords='offset points',
                    color=INK, fontsize=8, va='center')
    for y in (20, -20):
        ax.axhline(y, color=MUT, lw=1, ls='--')
    ax.text(0.05, 20.6, 'heading stop ±20°', color=MUT, fontsize=8)
    ax.axhline(0, color=MUT, lw=0.8)
    ax.set_xlabel('time since first walking tick [s]')
    ax.set_ylabel('heading [deg]  (+ = turned left)')
    ax.set_title('Signed heading during walking (IMU gyro yaw, zeroed at walk start)', loc='left', fontsize=10, color=INK)
    ax.set_ylim(-24, 24)
    ax.legend(frameon=False, fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=3)
    fig.tight_layout()
    fig.savefig(OUT / 'heading_over_time.png', dpi=130)
    # 2. heading change by estimated support, per run (small multiples, same y scale)
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
    cats = ['left single support (est.)', 'right single support (est.)', 'double support (est.)']
    short = ['left\nsupport', 'right\nsupport', 'double\nsupport']
    for ax, r, c in zip(axs, R, COL):
        v = [r['accumulation'][k]['all']['deg'] for k in cats]
        sens = r['phase_shift_sensitivity_deg (L/R/D support, est.)']
        lo = [min(x[k] for x in sens.values()) for k in 'LRD']
        hi = [max(x[k] for x in sens.values()) for k in 'LRD']
        ax.set_axisbelow(True)
        ax.bar(range(3), v, color=c, width=0.6)
        ax.errorbar(range(3), v, yerr=[np.maximum(np.subtract(v, lo), 0), np.maximum(np.subtract(hi, v), 0)], fmt='none', ecolor=INK, elinewidth=1, capsize=3)
        for i, x in enumerate(v):
            ax.annotate(f'{x:+.1f}°', (i + 0.32, x), xytext=(3, 0), textcoords='offset points', ha='left', va='center',
                        fontsize=8, color=INK)
        ax.axhline(0, color=MUT, lw=0.8)
        ax.set_xticks(range(3), short)
        ax.set_xlim(-0.5, 2.9)
        ax.set_title(f"{r['label']}\nnet {r['heading_final_deg']:+.1f}\u00b0 in {r['walk_seconds']:.1f} s", loc='left', fontsize=8.5, color=INK)
    axs[0].set_ylabel('heading change [deg]  (+ = left)')
    fig.suptitle('Heading change by support phase (ESTIMATED from the controller clock; no contact sensing)\n'
                 'Whiskers: range when the estimated phase is shifted by up to \u00b10.1 cycle',
                 fontsize=9.5, color=INK, x=0.01, ha='left')
    fig.tight_layout()
    fig.savefig(OUT / 'heading_by_support.png', dpi=130)


def main():
    R = [analyze(lb, fn) for lb, fn in RUNS]
    plot(R)
    out = [{k: v for k, v in r.items() if k != '_series'} for r in R]
    (OUT / 'heading_analysis.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
