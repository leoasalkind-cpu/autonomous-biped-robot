#!/usr/bin/env python3
"""BNO055 I2C bus check - READ-ONLY, IMU ONLY (never opens the servo port, nothing moves).

    python3 imu_bus_check.py --seconds 20                 # robot still
    python3 imu_bus_check.py --seconds 20 --label rotate  # while you GENTLY rotate the robot by hand (< ~60 deg/s)
    python3 imu_bus_check.py --fake --seconds 3           # Mac: simulated IMU, checks the tool itself

Reads the BNO055 exactly as the controller does (hardware_pi.IMUReader + sensors.ImuFilter, the 100 Hz IMU-thread
period) and reports, against the requirement of ZERO corruption:
  bus             which bus (i2c_bus.resolve_bus) and kernel driver serve the BNO055 (hardware 'i2c-bcm2835'/'brcmstb-i2c' vs software 'i2c-gpio') and
                  the hardware clock-frequency if present
  errors          I2C exceptions; invalid values; EXACT single-bit signatures on any gravity axis (deviation from the
                  gyro-predicted / previous value of +-1.28, +-2.56 or +-327.68 m/s^2, other axes unchanged) and on the
                  gyro (+-128/900, +-32768/900 rad/s jumps between consecutive reads)
  timing          accepted samples / s, read duration per transaction, scheduler lateness, longest gap between accepted
  orientation     agreement of each accepted gravity reading with the gyro-propagated reference (gentle rotation test)
Writes logs/imu_bus_check_<label>_<time>.json and prints PASS / FAIL.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402

BITS_G = (1.28, 2.56, 327.68)
BITS_W = (128 / 900.0, 32768 / 900.0)
PASS_RULES = {'read_errors': 0, 'invalid': 0, 'bit_signatures': 0, 'min_rate_hz': 90.0, 'max_gap_ms': 30.0, 'orient_err_p99_deg': 2.5}


def bus_info(bus=None):
    """kernel driver of the IMU's bus (i2c_bus.resolve_bus picks it; /dev/i2c-1 is not assumed)."""
    from bluebot_deploy.i2c_bus import adapter_info, resolve_bus
    if bus is None:
        return resolve_bus(HERE)[1]
    return adapter_info(bus)


def _event(t, why, g, w, detail):
    def r(v, n=3):
        try:
            return [round(float(x), n) for x in v]
        except (TypeError, ValueError):
            return None if v is None else str(v)
    gv = r(g)
    gn = round(math.sqrt(sum(x * x for x in gv)), 3) if isinstance(gv, list) and len(gv) == 3 else None
    return {'t_s': round(t, 4), 'why': why, 'g': gv, 'g_norm': gn, 'w': r(w, 4), 'detail': detail}


def is_bit(delta, bits, tol):
    a = int(np.argmax(np.abs(delta)))
    others = np.delete(np.abs(delta), a)
    return others.max() < tol and any(abs(abs(delta[a]) - b) < tol for b in bits), a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seconds', type=float, default=20.0)
    ap.add_argument('--label', default='still')
    ap.add_argument('--fake', action='store_true')
    a = ap.parse_args()
    from bluebot_deploy.sensors import ImuFilter
    hw = json.loads((HERE / 'hardware_config.json').read_text())
    if a.fake:
        from bluebot_deploy.fakes import FakeIMUReader
        imu = FakeIMUReader(read_ms=4.0)
    else:
        from bluebot_deploy.hardware_pi import IMUReader
        imu = IMUReader(int(hw['imu']['i2c_address'], 16))
    info = dict(imu.bus_info) if not a.fake else {'kind': 'fake', 'dev': 'fake'}
    print(f"IMU bus {info['dev']}: {info}", flush=True)
    f = ImuFilter(hw)
    # WARM-UP, the controller's own rule (hardware_pi warm_up: "the BNO055 often fails the first read after init",
    # 5 consecutive valid samples within 2 s). Its rejections are REPORTED, not scored: the controller never uses them.
    warm = {'reads': 0, 'reasons': {}, 'events': [], 'ok': False}
    t_w0, streak = time.monotonic(), 0
    while time.monotonic() - t_w0 < 2.0:
        try:
            g, w, e, _ = imu.read(with_calibration=False)
        except (OSError, RuntimeError, ValueError, TypeError) as ex:
            warm['reasons'][f'read_error:{type(ex).__name__}'] = warm['reasons'].get(f'read_error:{type(ex).__name__}', 0) + 1
            streak = 0
            time.sleep(0.01)
            continue
        warm['reads'] += 1
        t = time.monotonic()
        _, why = f.accept(g, w, (e[0] if e else f.last_heading or 0.0), t)
        if why == 'ok':
            streak += 1
        elif why != 'repeat':
            streak = 0
            warm['reasons'][why] = warm['reasons'].get(why, 0) + 1
            warm['events'].append(_event(t - t_w0, why, g, w, f.last_detail))
        if streak >= 5:
            warm['ok'] = True
            break
        time.sleep(0.01)
    print(f"warm-up (controller rule, not scored): {warm['reads']} reads, ok={warm['ok']}, rejected {warm['reasons'] or 'none'}", flush=True)
    rejects_before = dict(f.rejects)
    events = []                                   # every non-ok, non-repeat reading AND every re-anchor, with values
    t_start = time.monotonic()
    period, n_read = 0.010, 0
    stats = {'read_errors': 0, 'invalid': 0, 'repeat': 0, 'bit_g': 0, 'bit_w': 0, 'gravity_jump': 0, 'accepted': 0}
    reads, lates, parts, errs, acc_t, sig = [], [], [], [], [], []
    prev_ok_g, prev_w = None, None
    t_end = time.monotonic() + a.seconds
    due = None
    while time.monotonic() < t_end:
        t0 = time.monotonic()
        if due is not None:
            lates.append(max(t0 - due, 0.0))
        try:
            try:
                g, w, e, _ = imu.read(with_calibration=False, with_euler=n_read % 10 == 0)
            except TypeError:
                g, w, e, _ = imu.read(with_calibration=False)
        except (OSError, RuntimeError, ValueError, TypeError) as ex:
            stats['read_errors'] += 1
            sig.append({'t': round(t0, 4), 'type': f'read_error:{type(ex).__name__}'})
            due = time.monotonic() + 0.001
            time.sleep(0.001)
            continue
        t1 = time.monotonic()
        n_read += 1
        reads.append(t1 - t0)
        if getattr(imu, 'last_parts_ms', None):
            parts.append(imu.last_parts_ms)
        n_re = f.rejects.get('reanchored', 0) + f.rejects.get('reanchored_gap', 0)
        r, why = f.accept(g, w, (e[0] if e else f.last_heading or 0.0), t1)
        if why not in ('ok', 'repeat'):
            events.append(_event(t1 - t_start, why, g, w, f.last_detail))
        elif why == 'ok' and f.rejects.get('reanchored', 0) + f.rejects.get('reanchored_gap', 0) > n_re:
            events.append(_event(t1 - t_start, 'REANCHOR (new level adopted)', g, w, f.last_detail))
        if why == 'ok':
            stats['accepted'] += 1
            acc_t.append(t1)
            if f.last_detail and 'err_deg' in f.last_detail:
                errs.append(f.last_detail['err_deg'])
        elif why == 'repeat':
            stats['repeat'] += 1
        elif why == 'bit_error':
            stats['bit_g'] += 1
        elif why == 'gravity_jump':
            stats['gravity_jump'] += 1
        else:
            stats['invalid'] += 1
        try:
            gv, wv = np.asarray(g, float), np.asarray(w, float)
            if why in ('gravity_norm', 'gravity_jump') and prev_ok_g is not None:
                hit, ax = is_bit(gv - prev_ok_g, BITS_G, 0.30)
                if hit:
                    stats['bit_g'] += 1
                    sig.append({'t': round(t1, 4), 'type': 'gravity_bit', 'axis': 'xyz'[ax], 'delta': round(float((gv - prev_ok_g)[ax]), 2)})
            if prev_w is not None:
                hit, ax = is_bit(wv - prev_w, BITS_W, 0.02)
                if hit:
                    stats['bit_w'] += 1
                    sig.append({'t': round(t1, 4), 'type': 'gyro_bit', 'axis': 'xyz'[ax], 'delta': round(float((wv - prev_w)[ax]), 3)})
            if why == 'ok':
                prev_ok_g = gv
            prev_w = wv
        except (TypeError, ValueError):
            pass
        spare = period - (time.monotonic() - t0)
        due = time.monotonic() + max(spare, 0.0)
        if spare > 0:
            time.sleep(spare)
    gaps = np.diff(acc_t) * 1000 if len(acc_t) > 1 else np.array([float('nan')])
    rate = (len(acc_t) - 1) / (acc_t[-1] - acc_t[0]) if len(acc_t) > 2 else 0.0
    P = np.array(parts, float) if parts else None
    res = {'label': a.label, 'seconds': a.seconds, 'bus': info, 'counts': stats, 'reads': n_read,
           'accepted_rate_hz': rate, 'read_ms': {'p50': 1000 * float(np.median(reads)), 'p95': 1000 * float(np.percentile(reads, 95)),
                                                 'max': 1000 * float(np.max(reads))} if reads else None,
           'late_ms_p95': 1000 * float(np.percentile(lates, 95)) if lates else None,
           'transaction_ms_p95': {'gravity': float(np.nanpercentile(P[:, 0], 95)), 'gyro': float(np.nanpercentile(P[:, 1], 95))} if P is not None else None,
           'max_gap_ms': float(np.nanmax(gaps)), 'gap_p99_ms': float(np.nanpercentile(gaps, 99)),
           'orient_err_deg': {'p95': float(np.percentile(errs, 95)), 'p99': float(np.percentile(errs, 99)), 'max': float(np.max(errs))} if errs else None,
           'signatures': sig[:200], 'warmup': warm, 'events': events[:300],
           'filter_rejects_measured': {k: v - rejects_before.get(k, 0) for k, v in f.rejects.items() if v - rejects_before.get(k, 0)}}
    bit_total = stats['bit_g'] + stats['bit_w']
    checks = {'zero I2C read errors': stats['read_errors'] <= PASS_RULES['read_errors'],
              'zero invalid values': stats['invalid'] <= PASS_RULES['invalid'],
              'zero bit-corruption signatures': bit_total <= PASS_RULES['bit_signatures'],
              f'accepted rate >= {PASS_RULES["min_rate_hz"]:.0f} Hz': rate >= PASS_RULES['min_rate_hz'],
              f'max gap <= {PASS_RULES["max_gap_ms"]:.0f} ms': res['max_gap_ms'] <= PASS_RULES['max_gap_ms'],
              f'orientation agreement p99 <= {PASS_RULES["orient_err_p99_deg"]} deg': (res['orient_err_deg'] or {}).get('p99', 0) <= PASS_RULES['orient_err_p99_deg']}
    res['checks'] = checks
    res['pass'] = all(checks.values())
    (HERE / 'logs').mkdir(exist_ok=True)
    out = HERE / 'logs' / f'imu_bus_check_{a.label}_{time.strftime("%Y%m%d_%H%M%S")}.json'
    out.write_text(json.dumps(res, indent=1, default=float) + '\n')
    print(f"reads {n_read}, accepted {stats['accepted']} ({rate:.1f} Hz); read ms p50 {res['read_ms']['p50']:.1f} p95 {res['read_ms']['p95']:.1f} "
          f"max {res['read_ms']['max']:.1f}; scheduler late p95 {res['late_ms_p95'] or 0:.1f} ms; max gap {res['max_gap_ms']:.1f} ms")
    print(f"errors: read {stats['read_errors']}, invalid {stats['invalid']}, gravity bit signatures {stats['bit_g']}, gyro bit signatures "
          f"{stats['bit_w']}, other gravity jumps {stats['gravity_jump']}, repeats {stats['repeat']}")
    if res['orient_err_deg']:
        print(f"orientation agreement with the gyro: p95 {res['orient_err_deg']['p95']:.2f} p99 {res['orient_err_deg']['p99']:.2f} "
              f"max {res['orient_err_deg']['max']:.2f} deg")
    print(f"filter reasons (measured window): {res['filter_rejects_measured'] or 'none'}")
    for ev in events[:20]:
        print(f"  event t={ev['t_s']:7.3f} s  {ev['why']:28s} |g| {ev['g_norm']}  g {ev['g']}  w {ev['w']}  {ev['detail'] or ''}")
    if len(events) > 20:
        print(f"  ... {len(events) - 20} more in the log")
    for k, v in checks.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    print(f"BUS CHECK {'PASS' if res['pass'] else 'FAIL'}  -> {out}")
    sys.exit(0 if res['pass'] else 1)


if __name__ == '__main__':
    main()
