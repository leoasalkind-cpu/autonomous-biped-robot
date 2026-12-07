#!/usr/bin/env python3
"""Align a Pi floor-trial record with its video (Mac, read-only; for the forward-lean investigation, e.g. the mat record ending 3k5xym_3).

    .venv/bin/python experiments/walk_v11/v11/pi_lean_align.py --record <trial folder copied from the Pi> --out DIR \
        [--video-torque-off-s 12.43]          # the video time (s) at which the torque release is visible -> a video_t column

Reads the record's summary.json, policy_log.json, timeline.csv and events.csv (the floor launcher's trial_records format). Per walking
tick (t = 0 at the first walking tick): SIGNED pitch and roll as logged by the Pi, total tilt = acos(cos(pitch) cos(roll)), pitch rate
(gyro_y as logged, deg/s, and the finite difference of pitch), gait phase, the reference gait clock's scheduled swing progress per leg
(SteppingReference.swing_u; leg 0 = physical left) and from it the ESTIMATED stance foot and ESTIMATED touchdowns (the end of each
scheduled swing; the Pi has no foot-contact sensor, so every contact event here is an estimate from the gait clock, not a measurement),
measured joint angles, servo feedback timing (reads per tick, largest gap between consecutive servo reads, dropped writes if logged).
Marks: FIRST TRIP TICK (fault_tick), TORQUE RELEASE (events.csv TORQUE OFF), the last ESTIMATED supporting step before the trip.
Outputs: aligned.csv, marks.json, lean_trace.png. Offline replay shows only what happened up to the cutoff.
"""
import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def load(rec):
    rec = Path(rec)
    summ = json.loads((rec / 'summary.json').read_text())
    pol = json.loads((rec / 'policy_log.json').read_text())
    sig = defaultdict(list)
    with open(rec / 'timeline.csv') as fh:
        for r in csv.DictReader(fh):
            try:
                sig[(r['signal'], r['physical_joint'])].append((float(r['time_s']), float(r['value'])))
            except ValueError:
                continue
    ev = []
    if (rec / 'events.csv').exists():
        with open(rec / 'events.csv') as fh:
            ev = [(float(r['time_s']), r['event']) for r in csv.DictReader(fh)]
    return summ, pol, sig, ev


def plot(rows, t_trip, t_off, last_td, path, title):
    """three stacked panels (PIL only): pitch / roll / total tilt with the 15 deg limit; pitch rate; estimated swing per leg."""
    from PIL import Image, ImageDraw
    W, H, M = 1000, 230, 50
    t = np.array([r['t_s'] for r in rows], float)
    num = lambda k: np.array([r[k] if r[k] != '' else np.nan for r in rows], float)  # noqa: E731
    panels = [([('pitch_deg', (37, 99, 235)), ('roll_deg', (232, 89, 12)), ('tilt_deg', (20, 20, 20))], 'deg (pitch, roll signed as logged; total tilt black; limit 15 red)', 15.0),
              ([('pitch_rate_gyro_y_dps', (15, 138, 106)), ('pitch_rate_diff_dps', (147, 51, 234))], 'pitch rate deg/s (gyro_y green, d pitch/dt purple)', None),
              ([('swing_u_L_est', (37, 99, 235)), ('swing_u_R_est', (232, 89, 12))], 'scheduled swing progress (ESTIMATED from the gait clock): left blue, right orange', None)]
    im = Image.new('RGB', (W, H * 3 + 30), 'white')
    d = ImageDraw.Draw(im)
    d.text((M, 8), f'{title}: trip (red) / torque release (purple) / last estimated supporting step (green); x = s since the first walking tick', fill=(0, 0, 0))
    t0, t1 = float(np.nanmin(t)), float(np.nanmax([np.nanmax(t), t_off or -1e9]))
    X = lambda x: M + (x - t0) / max(t1 - t0, 1e-6) * (W - 2 * M)  # noqa: E731
    for k, (series, lab, lim) in enumerate(panels):
        y0 = 30 + k * H
        vals = np.concatenate([num(s) for s, _ in series] + ([np.array([lim])] if lim else []))
        lo, hi = float(np.nanmin(vals)), float(np.nanmax(vals))
        lo, hi = (lo - 1, hi + 1) if hi - lo < 1e-6 else (lo, hi)
        Y = lambda v: y0 + H - 25 - (v - lo) / (hi - lo) * (H - 45)  # noqa: E731
        d.rectangle([M, y0 + 10, W - M, y0 + H - 25], outline=(180, 180, 180))
        d.text((M + 4, y0 + 12), lab, fill=(60, 60, 60))
        d.text((4, Y(hi) - 5), f'{hi:.0f}', fill=(90, 90, 90))
        d.text((4, Y(lo) - 5), f'{lo:.0f}', fill=(90, 90, 90))
        if lim is not None:
            d.line([X(t0), Y(lim), X(t1), Y(lim)], fill=(220, 38, 38), width=1)
        for s, col in series:
            v = num(s)
            for i in range(1, len(t)):                          # break the line wherever a value is missing
                if np.isfinite(v[i]) and np.isfinite(v[i - 1]):
                    d.line([(X(t[i - 1]), Y(v[i - 1])), (X(t[i]), Y(v[i]))], fill=col, width=2)
        for x, col in ((t_trip, (220, 38, 38)), (t_off, (147, 51, 234)), (last_td['t_s'] if last_td else None, (22, 163, 74))):
            if x is not None:
                d.line([X(x), y0 + 10, X(x), y0 + H - 25], fill=col, width=3)
        d.text((M, y0 + H - 20), f'{t0:.2f} s', fill=(90, 90, 90))
        d.text((W - M - 40, y0 + H - 20), f'{t1:.2f} s', fill=(90, 90, 90))
    im.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--record', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--video-torque-off-s', type=float)
    a = ap.parse_args()
    summ, pol, sig, ev = load(a.record)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ser = lambda name: sorted(sig.get((name, ''), []))                         # noqa: E731
    pitch, roll = ser('pitch_deg'), ser('roll_deg')
    n = min(len(pitch), len(roll))
    phase = ser('gait_phase')
    gy = ser('gyro_y_rad_s')
    gn = ser('gyro_norm_rad_s')
    import common11 as C11
    from env_v11 import V11Env
    ref = V11Env(C11.cfg_d_for(C11.V9B, 'C1', C11.load_config(), clear_target=0.025)).env.reference
    rows = []
    for i in range(n):
        t, p = pitch[i]
        r = roll[i][1]
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, math.cos(math.radians(p)) * math.cos(math.radians(r))))))
        ph = phase[i][1] if i < len(phase) else float('nan')
        su = [ref.swing_u(ph, leg) if np.isfinite(ph) else None for leg in (0, 1)]
        rows.append({'tick': i, 't_s': round(t, 4), 'pitch_deg': p, 'roll_deg': r, 'tilt_deg': round(tilt, 2),
                     'pitch_rate_gyro_y_dps': round(math.degrees(gy[i][1]), 1) if i < len(gy) else '',
                     'pitch_rate_diff_dps': round((p - pitch[i - 1][1]) / max(t - pitch[i - 1][0], 1e-3), 1) if i else '',
                     'gyro_norm_rad_s': gn[i][1] if i < len(gn) else '', 'gait_phase': ph,
                     'swing_u_L_est': '' if su[0] is None else round(su[0], 3), 'swing_u_R_est': '' if su[1] is None else round(su[1], 3),
                     'stance_est': 'both' if su[0] is None and su[1] is None else 'R' if su[0] is not None else 'L', 'touchdown_est': ''})
    for i in range(1, len(rows)):
        for leg, k in ((0, 'swing_u_L_est'), (1, 'swing_u_R_est')):
            if rows[i - 1][k] != '' and rows[i][k] == '':
                rows[i]['touchdown_est'] = (rows[i]['touchdown_est'] + ' ' if rows[i]['touchdown_est'] else '') + ('L' if leg == 0 else 'R') + ' (estimated)'
    ft = pol.get('fault_tick') or {}
    fwt = pol.get('first_walking_tick') or {}
    t_trip = ft.get('t')
    t_off = None
    for t, e in ev:
        if e.startswith('TORQUE OFF'):
            t_off = t
    if t_off is None:
        for e in pol.get('events', []):
            if e.get('event') == 'TORQUE OFF' and fwt.get('monotonic'):
                t_off = e['t'] - fwt['monotonic']
    trip_i = max((r['tick'] for r in rows if t_trip is not None and r['t_s'] <= t_trip + 0.011), default=None)      # the last logged tick at the trip
    last_td = next((r for r in reversed(rows[:trip_i + 1 if trip_i is not None else len(rows)]) if r['touchdown_est']), None)
    ticks = pol.get('ticks', [])
    stamps = [s for tk in ticks[-100:] for s in (tk.get('meas_stamp') or [])]
    stamps.sort()
    gaps = np.diff(stamps) * 1000 if len(stamps) > 1 else np.array([0.0])
    fb = {'ticks_considered': min(100, len(ticks)), 'servo_reads': len(stamps), 'reads_per_tick': round(len(stamps) / max(1, min(100, len(ticks))), 2),
          'max_gap_ms': round(float(gaps.max()), 2), 'dropped_writes': summ.get('dropped_writes', pol.get('summary', {}).get('dropped_writes'))}
    off = (a.video_torque_off_s - t_off) if (a.video_torque_off_s is not None and t_off is not None) else None
    for r in rows:
        r['video_t_s'] = round(r['t_s'] + off, 3) if off is not None else ''
        r['mark'] = ('FIRST TRIP TICK ' if trip_i is not None and r['tick'] == trip_i else '') + ('LAST ESTIMATED SUPPORTING STEP' if last_td is not None and r is last_td else '')
    with open(out / 'aligned.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    marks = {'record': summ.get('id'), 'walker': summ.get('walker'), 'actor_sha256': summ.get('actor_sha256'), 'stop': summ.get('stop'), 'walking_ticks': summ.get('walking_ticks'),
             'first_trip_tick': {'tick': trip_i, 't_s': t_trip, 'faults': ft.get('faults'), 'imu_age_ms': ft.get('imu_age_ms'), 'phase': ft.get('phase')},
             'torque_release_t_s': t_off, 'trip_to_release_ms': round(1000 * (t_off - t_trip), 1) if (t_off is not None and t_trip is not None) else None,
             'last_estimated_supporting_step': {k: last_td[k] for k in ('tick', 't_s', 'touchdown_est', 'tilt_deg')} if last_td else None,
             'at_trip': {k: rows[trip_i][k] for k in ('pitch_deg', 'roll_deg', 'tilt_deg', 'pitch_rate_gyro_y_dps', 'pitch_rate_diff_dps', 'stance_est')} if trip_i is not None else None,
             'feedback_timing_last_100_ticks': fb, 'video_offset_s': off,
             'estimated': 'stance / touchdown columns come from the reference gait clock (gait_phase), not from contact sensing'}
    (out / 'marks.json').write_text(json.dumps(marks, indent=1, default=float) + '\n')
    plot(rows, t_trip, t_off, last_td, out / 'lean_trace.png', summ.get('id'))
    print(json.dumps(marks, indent=1, default=float))


if __name__ == '__main__':
    main()
