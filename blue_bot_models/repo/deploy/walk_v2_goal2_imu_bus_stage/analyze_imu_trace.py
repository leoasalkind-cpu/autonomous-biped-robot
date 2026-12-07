#!/usr/bin/env python3
"""IMU diagnosis of a ppo_suspended_test.py log (floor, suspended or rehearsal). READ-ONLY: reads a JSON log, prints.

    python3 analyze_imu_trace.py logs/ppo_rehearsal_YYYYMMDD_HHMMSS.json

1. Accepted-sample stream as the control loop saw it (every log with per-tick 'imu_stamp'): rate, gaps, held ticks.
2. Gravity-vs-gyro consistency of consecutive accepted samples: a gravity-direction step larger than the gyro allows
   (3 deg + 2 x |gyro perpendicular to gravity| x dt, the ImuFilter rule) is a sensor/fusion glitch, not motion.
3. With the per-attempt trace (logs written after 2026-11-21): attempts/s, outcome of every read, read durations,
   what happened inside the longest stretch without an accepted sample, and which explanation the data supports.
"""
import json
import math
import sys

import numpy as np

STALE_MS = 50.0          # deploy_config safety.imu_max_age_s (reported against, never changed here)


def consistency(ticks):
    st = np.array([t['imu_stamp'] for t in ticks])
    _, idx = np.unique(st, return_index=True)
    bad = []
    for a, b in zip(idx[:-1], idx[1:]):
        g0, g1 = np.asarray(ticks[a]['grav'], float), np.asarray(ticks[b]['grav'], float)
        g0, g1 = g0 / np.linalg.norm(g0), g1 / np.linalg.norm(g1)
        dt = st[b] - st[a]
        step = math.degrees(math.acos(float(np.clip(g0 @ g1, -1, 1))))
        w = np.asarray(ticks[b]['gyro'], float)
        w_perp = w - float(w @ g1) * g1
        allowed = 3.0 + 2.0 * math.degrees(float(np.linalg.norm(w_perp))) * dt
        allowed_old = 3.0 + 2.0 * math.degrees(float(np.linalg.norm(w))) * dt
        if step > allowed:
            bad.append((b, ticks[b]['t'], step, allowed, allowed_old))
    return bad


def main(path):
    d = json.load(open(path))
    T = d.get('ticks') or []
    print(f'{path}: mode {d.get("mode")}, {len(T)} logged ticks, events {[e.get("reason") for e in d.get("events", [])]}')
    if d.get('fault_tick'):
        print(f'  faulting tick (not in ticks): {d["fault_tick"]}')
    if T and 'imu_stamp' in T[0]:
        st = np.array([t['imu_stamp'] for t in T])
        cs = np.array([t['cmd_stamp'] for t in T])
        u = np.unique(st)
        gaps = np.diff(u) * 1000 if len(u) > 1 else np.array([np.nan])
        age = (cs - st) * 1000
        print('1. samples CONSUMED by the 50 Hz loop (at most one per tick, so <= 50 Hz by construction - the IMU '
              'thread\'s own rate is only in section 3):')
        print(f'   {len(u)} distinct in {u[-1] - u[0]:.2f} s = {len(u) / max(u[-1] - u[0], 1e-9):.1f} Hz; '
              f'gap p50 {np.nanmedian(gaps):.1f} / p95 {np.nanpercentile(gaps, 95):.1f} / max {np.nanmax(gaps):.1f} ms; '
              f'ticks re-using an old sample {int((np.diff(st) == 0).sum())}; max age at a logged tick {age.max():.1f} ms '
              f'(stale limit {STALE_MS:.0f} ms)')
        bad = consistency(T)
        print(f'2. gravity steps the gyro cannot explain: {len(bad)}')
        for b, t, step, allowed, old in bad:
            note = ' (ACCEPTED by the pre-2026-11-21 rule, which counted yaw rate)' if step <= old else ''
            print(f'   tick {b} t={t:.2f} s: step {step:.1f} deg > allowed {allowed:.1f} deg{note}')
    att = d.get('imu_attempts')
    if not att:
        print('3. no per-attempt IMU trace in this log (written before 2026-11-21): the reason for missing samples '
              '(read error / corrupted data / jump rejection / slow read) cannot be determined from it.')
        return
    inside = [a for a in att if a['t_start_ms'] >= 0]
    report_attempts(inside, [a for a in att if a['t_start_ms'] < 0])


INVALID = ('gravity_norm', 'non_finite', 'missing_field', 'gyro_range', 'heading_range')


def pct(v, q):
    v = [x for x in v if x is not None]
    return float(np.percentile(v, q)) if v else float('nan')


def report_attempts(inside, pre):
    """Per-attempt trace of the PPO window: every failure class separately, the accepted-sample gaps and whether
    a gravity-jump re-anchor chain (5 consistent samples) was what made the stale-IMU limit trip."""
    if not inside:
        print('3. trace present but no attempts inside the PPO window')
        return
    dur = (inside[-1]['t_end_ms'] - inside[0]['t_start_ms']) / 1000
    outc = {}
    for a in inside:
        outc[a['outcome']] = outc.get(a['outcome'], 0) + 1
    n = len(inside)
    cls = {'I2C communication failures (read_error)': sum(v for k, v in outc.items() if k.startswith('read_error')),
           'invalid sensor values (' + '/'.join(INVALID) + ')': sum(outc.get(k, 0) for k in INVALID),
           'single-bit corruption signatures (bit_error)': outc.get('bit_error', 0),
           'gravity-filter rejections (gravity_jump)': outc.get('gravity_jump', 0), 'accepted': outc.get('ok', 0)}
    print(f'3. IMU read attempts during PPO: {n} in {dur:.2f} s = {n / max(dur, 1e-9):.1f}/s (thread target 100/s)')
    for k, v in cls.items():
        print(f'   {k:62s} {v:5d}  ({100 * v / n:.1f} %)')
    rd = [a['read_ms'] for a in inside]
    late = [a.get('late_ms') for a in inside]
    parts = [a.get('parts_ms') for a in inside if a.get('parts_ms')]
    print(f'   read duration ms: p50 {pct(rd, 50):.1f} p95 {pct(rd, 95):.1f} max {max(rd):.1f}; slow reads (> 12 ms): '
          f'{sum(r > 12 for r in rd)}')
    print(f'   scheduler delay (IMU thread started late) ms: p50 {pct(late, 50):.1f} p95 {pct(late, 95):.1f} '
          f'max {pct(late, 100):.1f}; attempts > 5 ms late: {sum(1 for x in late if x is not None and x > 5)}')
    if parts:
        for i, nm in enumerate(('gravity', 'gyro', 'euler')):
            v = [p[i] for p in parts]
            print(f'   I2C transaction {nm:8s} ms: p50 {pct(v, 50):.2f} p95 {pct(v, 95):.2f} max {max(v):.2f}')
    # consecutive failed attempts
    runs, cur = [], []
    for a in inside:
        if a['outcome'] == 'ok':
            if cur:
                runs.append(cur)
            cur = []
        else:
            cur.append(a)
    if cur:
        runs.append(cur)
    longest = max(runs, key=len) if runs else []
    print(f'   consecutive failed attempts: {len(runs)} runs, longest {len(longest)} '
          f'({", ".join(sorted({a["outcome"] for a in longest})) or "-"})')
    # gaps between ACCEPTED measurements (measured at the end of each accepted read = its timestamp)
    ok_t = [a['t_end_ms'] for a in inside if a['outcome'] == 'ok']
    gaps = np.diff(ok_t) if len(ok_t) > 1 else np.array([np.nan])
    print(f'   MAX GAP BETWEEN ACCEPTED MEASUREMENTS: {np.nanmax(gaps):.1f} ms (p95 {np.nanpercentile(gaps, 95):.1f}); '
          f'gaps > {STALE_MS:.0f} ms (stale limit): {int(np.sum(gaps > STALE_MS))}')
    # re-anchor chains: >= 1 gravity_jump directly followed by an accepted sample flagged as re-anchor
    chains = [r for r in runs if r and all(a['outcome'] == 'gravity_jump' for a in r)]
    if chains:
        lens = [len(r) for r in chains]
        print(f'   gravity-jump chains: {len(chains)} (length {min(lens)}..{max(lens)}); chains of 4 (= a 5-sample '
              f're-anchor) {sum(1 for x in lens if x >= 4)}')
    if len(ok_t) > 1:
        i = int(np.argmax(gaps))
        lo, hi = ok_t[i], ok_t[i + 1]
        print(f'   inside the max gap (t={lo:.0f}..{hi:.0f} ms):')
        for a in inside:
            if lo < a['t_end_ms'] <= hi:
                print(f'     t={a["t_start_ms"]:7.1f}  read {a["read_ms"]:5.1f} ms  late {a.get("late_ms")}  '
                      f'{a["outcome"]:20s} consec {a.get("consec")} step {a.get("step_deg")} allowed {a.get("allowed_deg")} '
                      f'|g| {a.get("g_norm")}')
    if pre:
        po = {}
        for a in pre:
            po[a['outcome']] = po.get(a['outcome'], 0) + 1
        print(f'   reference, the 1 s BEFORE PPO (robot static): {len(pre)} attempts, outcomes {po}')
    verdict = []
    share = lambda v: v / n
    if share(cls['I2C communication failures (read_error)']) > 0.05:
        verdict.append('I2C COMMUNICATION FAILURES (bus noise / clock stretching / wiring)')
    if share(cls['invalid sensor values (' + '/'.join(INVALID) + ')']) > 0.02:
        verdict.append('INVALID VALUES (corrupted reads, typical of BNO055 clock stretching)')
    if chains and any(len(r) >= 4 for r in chains):
        verdict.append('GRAVITY-JUMP RE-ANCHOR CHAINS (fusion steps; the 5-sample rule can by itself exceed the 50 ms limit)')
    elif cls['gravity-filter rejections (gravity_jump)']:
        verdict.append('isolated gravity-jump rejections')
    if pct(late, 95) > 5:
        verdict.append('SCHEDULER DELAYS (IMU thread starts > 5 ms late: CPU / GIL contention)')
    if pct(rd, 95) > 12:
        verdict.append('SLOW I2C READS')
    print('VERDICT: ' + (' | '.join(verdict) if verdict else 'no dominant IMU failure mode in this window'))
    bad = cls['single-bit corruption signatures (bit_error)'] + cls['I2C communication failures (read_error)'] \
        + cls['invalid sensor values (' + '/'.join(INVALID) + ')']
    print(f'BUS QUALITY: {"PASS (zero corruption, zero read errors, zero invalid values)" if bad == 0 else f"FAIL ({bad} corrupted / failed / invalid reads)"}')


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
