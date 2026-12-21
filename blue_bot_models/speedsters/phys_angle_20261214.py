#!/usr/bin/env python3
"""Physical lean analysis of the 12-14 rug tests (READ-ONLY on logs copied from the Pi; nothing touches the robot).
The user held the robot on wires and pulled it up whenever it leaned back; the runs they rated best (V101 w1, V81 w2) show the lean
they want trained in. Per walk: IMU pitch (the Pi's own reading = the training's robot-equivalent / IMU-frame pitch) over the walk
after the 3 s launch, without the last 0.5 s before a safety stop; per-second timeline; backward dips; slow sway (pitch low-passed
below the gait frequency) vs the within-step swing.
    phys_angle_20261214.py [log_dir] -> results/phys_angle_20261214.json + printed tables"""
import glob
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LOGS = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / 'experiments' / 'physical_campaign' / 'floor_logs_20261214'
RATING = {  # the user's words, 12-14 ~19:40 / ~20:05
    'v19_sess_v80_final_g4_42905k': 'good, wanted to fall back a few times',
    'v19_sess_v80_w1_g3_9600k': 'even better on the rug, kept wanting to fall back',
    'v19_sess_v100_final_g6_40972k': 'fastest by far, falls',
    'v19_sess_v81_w1_g0_50800k': 'not able to walk',
    'v19_sess_v81_w2_g1_58000k': 'very good, stable forward and fast; pulled up a couple of times so it would not fall back',
    'v19_sess_v101_w2_g1_56000k': 'too unstable, fell forward often',
    'v19_sess_v101_w1_g0_48800k': 'very good: walked the full 2 m with a slight constant pull up so it does not swing',
}


def lowpass(x, fs, fc):
    """zero-phase 1st-order low-pass (forward + backward EMA), fc in Hz"""
    a = 1.0 - np.exp(-2.0 * np.pi * fc / fs)
    y = np.empty_like(x)
    acc = x[0]
    for i, v in enumerate(x):
        acc += a * (v - acc)
        y[i] = acc
    acc = y[-1]
    for i in range(len(y) - 1, -1, -1):
        acc += a * (y[i] - acc)
        y[i] = acc
    return y


def one(f):
    d = json.loads(Path(f).read_text())
    T = d.get('ticks') or []
    if len(T) < 250:                                                      # < 5 s of walking: aborted starts / rehearsal stubs
        return None
    t = np.array([x['t'] for x in T], float)
    p = np.array([x.get('pitch_deg', np.nan) for x in T], float)
    r = np.array([x.get('roll_deg', np.nan) for x in T], float)
    ph = np.array([x.get('phase', np.nan) for x in T], float)
    stop = d.get('stop_reason') or ''
    end = t[-1] - (0.5 if stop else 0.0)
    m = (t >= 3.0) & (t <= end)
    if m.sum() < 50:
        return None
    pw, rw, tw = p[m], r[m], t[m]
    slow = lowpass(pw, 50.0, 0.5)                                         # sway below ~0.5 Hz (gait ~2 Hz per leg cycle)
    fast = pw - slow
    # backward dips: contiguous spans with pitch below 6 deg (the Pi stops backward lean at 15 deg total tilt)
    dips, k = [], 0
    low = pw < 6.0
    while k < len(low):
        if low[k]:
            j = k
            while j < len(low) and low[j]:
                j += 1
            if j - k >= 5:
                dips.append({'t': round(float(tw[k]), 2), 'dur_s': round(0.02 * (j - k), 2), 'min': round(float(pw[k:j].min()), 1)})
            k = j
        else:
            k += 1
    sec = []
    for s in range(int(t[0]), int(t[-1]) + 1):
        q = (t >= s) & (t < s + 1)
        if q.sum() > 10:
            sec.append([s, round(float(np.nanmean(p[q])), 1), round(float(np.nanmin(p[q])), 1), round(float(np.nanmax(p[q])), 1)])
    ph_ok = np.isfinite(ph[m])
    by_phase = None
    if ph_ok.sum() > 100:                                                 # mean pitch per gait phase decile (within-step swing shape)
        bins = np.clip((ph[m][ph_ok] * 10).astype(int), 0, 9)
        by_phase = [round(float(np.mean(pw[ph_ok][bins == b])), 2) if np.any(bins == b) else None for b in range(10)]
    w = d['args']['walker']
    return {'file': Path(f).name, 'walker': w, 'rating': RATING.get(w, ''), 'started': d.get('started'), 'dur_s': round(float(t[-1]), 2),
            'stop': stop.replace('SAFETY STOP: ', '') or 'completed', 'static_pitch': (d.get('static_check') or {}).get('pitch_deg'),
            'n': int(m.sum()), 'pitch_mean': float(np.mean(pw)), 'pitch_median': float(np.median(pw)),
            'p5': float(np.percentile(pw, 5)), 'p25': float(np.percentile(pw, 25)), 'p75': float(np.percentile(pw, 75)), 'p95': float(np.percentile(pw, 95)),
            'pitch_min': float(pw.min()), 'pitch_max': float(pw.max()), 'share_below6': float(np.mean(pw < 6)), 'share_below8': float(np.mean(pw < 8)),
            'share_9_11': float(np.mean((pw >= 9) & (pw <= 11))), 'share_10_13': float(np.mean((pw >= 10) & (pw <= 13))),
            'slow_mean': float(np.mean(slow)), 'slow_p5': float(np.percentile(slow, 5)), 'slow_p95': float(np.percentile(slow, 95)),
            'sway_sd': float(np.std(slow)), 'swing_sd': float(np.std(fast)), 'roll_mean': float(np.mean(rw)), 'roll_sd': float(np.std(rw)),
            'dips_below6': dips, 'per_second': sec, 'pitch_by_phase_decile': by_phase}


def main():
    rows = [x for x in (one(f) for f in sorted(glob.glob(str(LOGS / 'ppo_floor_*.json')))) if x]
    out = HERE / 'results' / 'phys_angle_20261214.json'
    out.write_text(json.dumps(rows, indent=1, default=float))
    print(f"{'walker':32s} {'time':8s} {'dur':>5s} {'mean':>5s} {'med':>5s} {'p5':>5s} {'p95':>5s} {'slow p5-p95':>11s} {'sway':>4s} {'swing':>5s} {'<6':>4s} {'9-11':>4s}  stop")
    for x in rows:
        print(f"{x['walker'][9:41]:32s} {x['started'][11:19]:8s} {x['dur_s']:5.1f} {x['pitch_mean']:5.1f} {x['pitch_median']:5.1f} {x['p5']:5.1f} {x['p95']:5.1f} "
              f"{x['slow_p5']:5.1f}-{x['slow_p95']:5.1f} {x['sway_sd']:4.1f} {x['swing_sd']:5.1f} {x['share_below6']:4.2f} {x['share_9_11']:4.2f}  {x['stop'][:60]}")
    print('wrote', out)


if __name__ == '__main__':
    main()
