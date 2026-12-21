#!/usr/bin/env python3
"""ImuFilterV1 (original) vs ImuFilter (v2, gyro-tracked) on IDENTICAL simulated BNO055 streams (numpy only, no hardware).

Stream: 100 Hz reads (10 ms +- 0.6 ms jitter), walking-like motion (roll 3 deg / pitch 1.5 deg oscillation, yaw rate up to
1.4 rad/s as measured on 2026-11-21), gravity noise 0.2 deg, gyro noise 0.01 rad/s. A 50 Hz consumer applies the
UNCHANGED safety rules: stale IMU if the newest accepted sample is > 50 ms old, tilt stop > 15 deg.
Per scenario and filter (200 seeded runs each): runs with a stale stop, longest gap between accepted samples, WRONG
ACCEPTS (an accepted reading > 3 deg from the true orientation), and for falls the detection delay of the tilt stop.

    python3 tests/test_imu_glitch.py
"""
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402

from bluebot_deploy.sensors import ImuFilter, ImuFilterV1  # noqa: E402

HW = {'imu': {'sensor_to_robot': np.eye(3).tolist(), 'gyro_units': 'rad/s', 'heading_units': 'deg', 'yaw_sign': -1}}
STALE, TILT, T = 0.05, 15.0, 2.0
OK = []


def check(name, cond, detail=''):
    OK.append(bool(cond))
    print(f'[{"PASS" if cond else "FAIL"}] {name} {detail}', flush=True)


def down_of(roll, pitch):
    """unit 'down' in the robot/sensor frame for roll (+ left side down -> gravity y > 0) and pitch (+ nose down)."""
    return np.array([math.sin(pitch), math.sin(roll) * math.cos(pitch), -math.cos(roll) * math.cos(pitch)])


def motion(t, fall_t=None):
    roll = math.radians(3.0) * math.sin(2 * math.pi * t / 0.514)
    pitch = math.radians(1.5) * math.sin(2 * math.pi * t / 0.257)
    rr = math.radians(3.0) * 2 * math.pi / 0.514 * math.cos(2 * math.pi * t / 0.514)
    pr = math.radians(1.5) * 2 * math.pi / 0.257 * math.cos(2 * math.pi * t / 0.257)
    yr = 1.4 * math.sin(2 * math.pi * t / 0.514)
    if fall_t is not None and t > fall_t:                 # falling forward: pitch accelerates at 12 rad/s^2
        dt = t - fall_t
        pitch += 0.5 * 12.0 * dt * dt
        pr += 12.0 * dt
    return roll, pitch, np.array([-rr, pr, yr])           # d(down)/dt = -w x down: roll toward +y needs w_x < 0


def stream(rng, scenario):
    """[(stamp, kind, gravity_sensor (m/s^2, pointing UP), gyro, true_down)] kind: 'ok' | 'glitch' | 'fail'"""
    out, t = [], 0.0
    fall_t = 1.0 if scenario == 'fall' else None
    g_at = rng.uniform(0.6, 1.4)                          # fault time
    k_glitch = {'glitch1': 1, 'glitch2': 2, 'glitch3': 3, 'glitch5': 5}.get(scenario, 0)
    n_fail = {'fail2': 2, 'fail3': 3, 'fail6': 6}.get(scenario, 0)
    fault_i = None
    i = 0
    while t < T:
        t += 0.010 + rng.uniform(-0.0006, 0.0006)
        roll, pitch, w = motion(t, fall_t)
        d = down_of(roll, pitch)
        noise = rng.normal(0, math.radians(0.2), 3)
        dn = d + np.cross(noise, d)
        dn /= np.linalg.norm(dn)
        wm = w + rng.normal(0, 0.01, 3)
        kind = 'ok'
        if fault_i is None and t >= g_at:
            fault_i = i
        j = i - fault_i if fault_i is not None else -1
        if scenario == 'sustained_fail' and fault_i is not None:
            kind = 'fail'
        elif 0 <= j < n_fail:
            kind = 'fail'
        elif 0 <= j < k_glitch:                           # random corrupted gravity, 8..40 deg off, valid norm
            ax = rng.normal(size=3)
            ax -= (ax @ dn) * dn
            ax /= np.linalg.norm(ax)
            a = math.radians(rng.uniform(8, 40))
            dn = dn * math.cos(a) + np.cross(ax, dn) * math.sin(a)
            kind = 'glitch'
        elif scenario == 'stuck_glitch' and 0 <= j < 3:   # the SAME corrupted register value returned 3 times
            if j == 0:
                ax = np.cross(dn, [1.0, 0, 0]); ax /= np.linalg.norm(ax)
                stuck = dn * math.cos(0.4) + np.cross(ax, dn) * math.sin(0.4)
                stuck_w = wm.copy()
            dn, wm, kind = stuck, stuck_w, 'glitch'
        elif scenario == 'frozen' and j >= 0:             # BNO055 output frozen: the last frame returned forever
            if j == 0:
                frozen = (dn.copy(), wm.copy())
            dn, wm = frozen[0], frozen[1]
        elif scenario == 'fusion_step' and j >= 0:        # BNO055 fusion re-alignment: persistent 6.5 deg offset
            ax = np.array([0.0, 1.0, 0.0])
            a = math.radians(-6.5)
            dn = dn * math.cos(a) + np.cross(ax, dn) * math.sin(a) + ax * (ax @ dn) * (1 - math.cos(a))
        elif scenario == 'glitch_in_fast_motion' and j == 0:   # a 4 deg glitch while the body turns fast
            wm = wm + np.array([1.5, 0.0, 0.0])
            ax = np.array([0.0, 1.0, 0.0])
            dn = dn * math.cos(math.radians(4)) + np.cross(ax, dn) * math.sin(math.radians(4))
            kind = 'glitch'
        out.append((t, kind, -9.81 * dn, wm, d))
        i += 1
    return out, fall_t


def run(filter_cls, seq, fall_t):
    f = filter_cls(HW)
    last_acc, last_down, wrong, max_gap, prev_acc = None, None, 0, 0.0, None
    tick = 0.0045
    stale_at = tilt_at = None
    k = 0
    for stamp, kind, g, w, true_d in seq:
        while tick < stamp and k < len(seq):              # consumer ticks before this sample arrives
            if last_acc is not None:
                if tick - last_acc > STALE and stale_at is None:
                    stale_at = tick
                tilt = math.degrees(math.acos(float(np.clip(-last_down[2], -1, 1))))
                if tilt > TILT and tilt_at is None:
                    tilt_at = tick
            tick += 0.020
        if kind == 'fail':
            continue
        r, why = f.accept(g.tolist(), w.tolist(), 100.0, stamp)
        if r is not None:
            d = np.asarray(r['gravity_robot'])
            if math.degrees(math.acos(float(np.clip(d @ true_d, -1, 1)))) > 3.0:
                wrong += 1
            if prev_acc is not None:
                max_gap = max(max_gap, stamp - prev_acc)
            prev_acc = last_acc = stamp
            last_down = d
        k += 1
    true_cross = None
    if fall_t is not None:
        tt = np.arange(fall_t, T, 0.0005)
        for t in tt:
            r_, p_, _ = motion(t, fall_t)
            if math.degrees(math.acos(math.cos(r_) * math.cos(p_))) > TILT:
                true_cross = t
                break
    return {'stale': stale_at is not None, 'wrong': wrong, 'max_gap_ms': 1000 * max_gap,
            'tilt_delay_ms': (1000 * (tilt_at - true_cross)) if (tilt_at is not None and true_cross is not None) else None,
            'stop_any': stale_at is not None or tilt_at is not None, 'stale_at': stale_at}


SCEN = ['clean', 'glitch1', 'glitch2', 'glitch3', 'glitch5', 'stuck_glitch', 'glitch_in_fast_motion', 'fail2', 'fail3', 'fail6',
        'fusion_step', 'fall', 'sustained_fail', 'frozen']


def main():
    res = {}
    print(f"{'scenario':22s} {'filter':4s} {'stale stops':>11s} {'wrong accepts':>13s} {'max gap ms (p95)':>16s} {'fall tilt-stop delay ms':>24s}")
    for sc in SCEN:
        for name, cls in (('V1', ImuFilterV1), ('V2', ImuFilter)):
            R = []
            for seed in range(200):
                seq, fall_t = stream(np.random.default_rng(seed), sc)
                R.append(run(cls, seq, fall_t))
            st = sum(r['stale'] for r in R)
            wr = sum(r['wrong'] for r in R)
            gp = float(np.percentile([r['max_gap_ms'] for r in R], 95))
            dl = [r['tilt_delay_ms'] for r in R if r['tilt_delay_ms'] is not None]
            res[(sc, name)] = {'stale': st, 'wrong': wr, 'gap95': gp, 'delay': (float(np.mean(dl)) if dl else None), 'n_delay': len(dl)}
            print(f"{sc:22s} {name:4s} {st:>7d}/200 {wr:>13d} {gp:>16.1f} "
                  f"{(f'{np.mean(dl):.0f} (max {max(dl):.0f}), detected {len(dl)}/200' if dl else '-'):>24s}")
    r = res
    check('clean walking: no stale stop and no wrong accept with V2', r[('clean', 'V2')]['stale'] == 0 and r[('clean', 'V2')]['wrong'] == 0)
    check('one isolated corrupted reading: V2 rejects it (no wrong accept) and never stops',
          r[('glitch1', 'V2')]['wrong'] == 0 and r[('glitch1', 'V2')]['stale'] == 0)
    check('two / three consecutive glitches: no wrong accept, no stop (V2)',
          all(r[(s, 'V2')]['wrong'] == 0 and r[(s, 'V2')]['stale'] == 0 for s in ('glitch2', 'glitch3')))
    check('five consecutive random glitches: never accepted by V2', r[('glitch5', 'V2')]['wrong'] == 0)
    check('the same corrupted value repeated 3 times (stuck register): never accepted by V2', r[('stuck_glitch', 'V2')]['wrong'] == 0)
    check('glitch during fast rotation: V2 rejects it (V1 may accept it)', r[('glitch_in_fast_motion', 'V2')]['wrong'] == 0,
          f"(V1 wrong accepts {r[('glitch_in_fast_motion', 'V1')]['wrong']}, V1 stale {r[('glitch_in_fast_motion', 'V1')]['stale']})")
    check('2-3 failed I2C reads: no stop (V2)', r[('fail2', 'V2')]['stale'] == 0 and r[('fail3', 'V2')]['stale'] == 0)
    check('6 failed I2C reads in a row (~70 ms without data): stale stop as often as V1 (whenever a 50 Hz tick falls past 50 ms)',
          r[('fail6', 'V2')]['stale'] == r[('fail6', 'V1')]['stale'] >= 195, f"(V1 {r[('fail6', 'V1')]['stale']}/200, V2 {r[('fail6', 'V2')]['stale']}/200)")
    check('sustained IMU failure: STALE STOP every time (V1 and V2)', r[('sustained_fail', 'V2')]['stale'] == 200 and r[('sustained_fail', 'V1')]['stale'] == 200)
    check('BNO055 fusion step (persistent 6.5 deg): V2 adopts it without a stale stop, V1 stops more often',
          r[('fusion_step', 'V2')]['stale'] == 0 and r[('fusion_step', 'V2')]['stale'] <= r[('fusion_step', 'V1')]['stale'],
          f"(V1 stale {r[('fusion_step', 'V1')]['stale']}/200, V2 {r[('fusion_step', 'V2')]['stale']}/200)")
    fv1, fv2 = r[('fall', 'V1')], r[('fall', 'V2')]
    check('genuine fall: tilt stop fires in every run with V2, no later than V1 (+5 ms)',
          fv2['n_delay'] == 200 and fv2['delay'] <= fv1['delay'] + 5.0, f"(V1 {fv1['delay']:.0f} ms, V2 {fv2['delay']:.0f} ms)")
    check('genuine fall: no stale stop (fast real rotation is accepted, not rejected)', fv2['stale'] == 0)
    check('FROZEN sensor (identical frames forever): V2 stops every time; V1 would keep accepting old data',
          r[('frozen', 'V2')]['stale'] == 200, f"(V1 stale stops {r[('frozen', 'V1')]['stale']}/200)")
    print(f'\n{sum(OK)}/{len(OK)} passed')
    sys.exit(0 if all(OK) else 1)


if __name__ == '__main__':
    main()
