#!/usr/bin/env python3
"""READ-ONLY servo-bus latency benchmark + USB-serial driver diagnostic (Raspberry Pi).
Sends only the 24 verified read frames (position / temperature / voltage) through TransmitGuard. No motion,
torque or configuration command can be sent.

    python3 bus_benchmark.py                 # 100 sweeps with and without flush, plus driver info
    python3 bus_benchmark.py --sweeps 300

Reports per-transaction latency (p50/p95/max) per servo and command, the 8-servo position sweep time, the
theoretical wire time at 115200 baud, and whether the USB-serial driver has a latency setting at all.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from bluebot_deploy.hardware_pi import ServoReader  # noqa: E402

BAUD = 115200
WIRE_MS = {28: (6 + 8) * 10 / BAUD * 1000, 26: (6 + 7) * 10 / BAUD * 1000, 27: (6 + 8) * 10 / BAUD * 1000}


def driver_info(port='/dev/ttyUSB0'):
    """Which kernel driver serves the port, and whether it exposes a latency timer (ftdi_sio does; ch341 does not)."""
    name = os.path.basename(port)
    base = f'/sys/bus/usb-serial/devices/{name}'
    info = {'port': port, 'sysfs': base}
    try:
        info['driver'] = os.path.basename(os.path.realpath(f'{base}/driver'))
    except OSError:
        info['driver'] = None
    lt = f'{base}/latency_timer'
    info['latency_timer_file'] = os.path.exists(lt)
    if info['latency_timer_file']:
        try:
            info['latency_timer_ms'] = int(Path(lt).read_text().strip())
        except (OSError, ValueError):
            info['latency_timer_ms'] = None
    if info['driver'] == 'ch341':
        info['advice'] = ('CH340/CH341 (ch341 driver) has NO latency_timer: there is no host latency setting to change. '
                          'Per-transaction time is set by USB polling (~1 ms frames), the wire time and the servo reply delay.')
    elif info['latency_timer_file'] and info.get('latency_timer_ms', 1) > 1:
        info['advice'] = (f'driver {info["driver"]} has latency_timer = {info["latency_timer_ms"]} ms; it can be lowered '
                          f'(host-side only, no servo write): echo 1 | sudo tee {lt}')
    else:
        info['advice'] = 'no host latency setting to change'
    return info


def bench(reader, ids, sweeps):
    sweep_t, txn = [], {}
    for k in range(sweeps):
        t0 = time.perf_counter()
        for sid in ids:
            t = time.perf_counter()
            try:
                reader.position_counts(sid)
                txn.setdefault(('pos', sid), []).append(time.perf_counter() - t)
            except (OSError, RuntimeError):
                txn.setdefault(('pos_fail', sid), []).append(1)
        sweep_t.append(time.perf_counter() - t0)
        if k % 10 == 0:                          # a few status reads for their timing
            sid = ids[(k // 10) % len(ids)]
            for name, fn in (('temp', reader.temperature_c), ('vin', reader.voltage_v)):
                t = time.perf_counter()
                try:
                    fn(sid)
                    txn.setdefault((name, sid), []).append(time.perf_counter() - t)
                except (OSError, RuntimeError):
                    txn.setdefault((name + '_fail', sid), []).append(1)
    ms = lambda v: {'n': len(v), 'p50': float(np.percentile(v, 50) * 1000), 'p95': float(np.percentile(v, 95) * 1000),
                    'max': float(np.max(v) * 1000)}
    pos = [x for (k, _), v in txn.items() if k == 'pos' for x in v]
    return {'sweep_ms': ms(sweep_t), 'position_feedback_hz': 1.0 / float(np.mean(sweep_t)),
            'position_txn_ms_all': ms(pos),
            'per_servo_position_ms': {f'id{sid}': ms(v) for (k, sid), v in sorted(txn.items()) if k == 'pos'},
            'temperature_txn_ms': ms([x for (k, _), v in txn.items() if k == 'temp' for x in v]) if any(k == 'temp' for k, _ in txn) else None,
            'voltage_txn_ms': ms([x for (k, _), v in txn.items() if k == 'vin' for x in v]) if any(k == 'vin' for k, _ in txn) else None,
            'failures': {f'{k}_id{sid}': len(v) for (k, sid), v in txn.items() if k.endswith('_fail')}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sweeps', type=int, default=100)
    args = ap.parse_args()
    hw = json.loads((HERE / 'hardware_config.json').read_text())
    bus = hw['servo_bus']
    out = {'driver': driver_info(bus['port']), 'theoretical_wire_ms': {'position': WIRE_MS[28], 'temperature': WIRE_MS[26],
                                                                      'voltage': WIRE_MS[27]},
           'theoretical_8_position_sweep_ms': 8 * WIRE_MS[28]}
    print('driver:', json.dumps(out['driver'], indent=2))
    ids = list(range(1, 9))
    for flush in (True, False):
        r = ServoReader(bus['port'], bus['baud'], bus['timeout_s'], flush=flush)
        try:
            for _ in range(3):
                for sid in ids:
                    try:
                        r.position_counts(sid)
                    except (OSError, RuntimeError):
                        pass
            res = bench(r, ids, args.sweeps)
        finally:
            r.close()
        out[f'flush_{flush}'] = res
        print(f'\nflush after write = {flush}: position txn p50 {res["position_txn_ms_all"]["p50"]:.2f} ms p95 '
              f'{res["position_txn_ms_all"]["p95"]:.2f} ms (wire {WIRE_MS[28]:.2f} ms); 8-servo sweep p50 {res["sweep_ms"]["p50"]:.1f} ms '
              f'p95 {res["sweep_ms"]["p95"]:.1f} ms -> {res["position_feedback_hz"]:.1f} Hz; failures {res["failures"] or "none"}')
    best = min((False, True), key=lambda f: out[f'flush_{f}']['sweep_ms']['p95'])
    sw = out[f'flush_{best}']['sweep_ms']
    out['verdict'] = {'best_flush_setting': best, 'sweep_p95_ms': sw['p95'],
                      'meets_50hz_position_feedback': bool(sw['p95'] <= 20.0),
                      'note': ('8 sequential request/reply transactions fit in 20 ms' if sw['p95'] <= 20.0 else
                               f'8 sequential transactions need {sw["p95"]:.1f} ms (p95): the half-duplex bus CANNOT deliver all 8 '
                               f'positions at 50 Hz; position feedback is ~{1000 / sw["p50"]:.0f} Hz')}
    path = HERE / 'logs' / f'bus_benchmark_{time.strftime("%Y%m%d_%H%M%S")}.json'
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=2) + '\n')
    print('\nVERDICT:', json.dumps(out['verdict'], indent=2))
    print(f'saved {path}')


if __name__ == '__main__':
    main()
