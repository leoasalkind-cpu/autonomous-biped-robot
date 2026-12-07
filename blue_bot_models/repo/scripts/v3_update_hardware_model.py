#!/usr/bin/env python3
"""Update the Goal V3 hardware model from PHYSICAL test logs (ppo_suspended_*.json / ppo_floor_*.json) BEFORE training.
Never trains, never overwrites: writes a NEW models/hardware/<name>.json and prints every change.

    .venv/bin/python scripts/v3_update_hardware_model.py pi_floor_logs/ppo_*_2026112*.json --name hw_model_v3_2026xxxx
    .venv/bin/python scripts/v3_update_hardware_model.py <logs...> --dry-run        # measure and show, write nothing

What is measured (only from completed powered runs with >= 50 PPO ticks; rehearsals only contribute bus timing):
  bus timing      reads per tick, per-joint feedback rate, feedback age      -> bus.reads_per_tick range
  servo delay     command->measured delay (ppo_suspended_test.latency_estimate) -> bus.dead_ms range
                  (effective = dead time + 30-35 ms, tests/sim_delay_calibration.py)
  servo response  measured / commanded joint range (hip pitch, knee)          -> servo.kp_scale range (table from
                  tests/sim_fit_servo.py: kp x1.0 -> 0.90, x0.7 -> 0.81, x0.5 -> 0.71, x0.35 -> 0.58 of command)
  static pitch    IMU pitch while STANDING (floor logs only: static check / first 0.25 s; a suspended robot's pitch says
                  nothing about IMU bias)                                    -> sensors.imu_pitch_deg must cover it
  asymmetry       left vs right response ratio                               -> reported (per-servo kp spread covers it)
  backward falls  tilt stops with backward pitch                             -> reported (refit the fitted case with the
                                                                                 simulation check if they change)
The physical ankle floor (-19.8 deg) is never taken from logs.
"""
import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

DEPLOY = ROOT / 'deploy' / 'walk_v2_goal2_pi'           # read-only use of its analysis helpers
KP_TABLE = ((0.35, 0.58), (0.5, 0.71), (0.7, 0.81), (1.0, 0.90))   # (kp scale, measured/commanded range ratio)


def kp_for_ratio(r):
    ks, rs = [k for k, _ in KP_TABLE], [x for _, x in KP_TABLE]
    return float(np.interp(r, rs, ks, left=ks[0] * r / rs[0], right=ks[-1] * r / rs[-1]))


def measure(path):
    sys.path.insert(0, str(DEPLOY))
    from analyze_floor_log import analyze
    from ppo_suspended_test import latency_estimate
    from bluebot_deploy.servo_map import ServoMap
    log = json.loads(Path(path).read_text())
    cfg = json.loads((DEPLOY / 'artifacts' / 'deploy_config.json').read_text())
    T = log.get('ticks', [])
    out = {'file': str(path), 'mode': log.get('mode'), 'ticks': len(T),
           'stops': [e.get('reason') for e in log.get('events', []) if e.get('event') == 'STOPPED']}
    bus = log.get('summary', {}).get('bus', {})
    if bus.get('reads_per_tick'):
        out['reads_per_tick'] = float(bus['reads_per_tick'])
    ages = [a for t in T for a in t.get('age_ms', []) if a is not None]
    if ages:
        out['age_p95_ms'], out['age_max_ms'] = float(np.percentile(ages, 95)), float(max(ages))
    powered = log.get('mode') in ('ppo_suspended', 'ppo_floor') and len(T) >= 50
    if powered:
        est = latency_estimate(T, ServoMap(cfg))
        if est:
            out['delay_ms_median'] = float(np.median([v['delay_ms'] for v in est.values()]))
        r = analyze(log, cfg['reference_params']['period'], cfg['joint_order_physical'], verbose=False)
        ratios = r.get('joint_amp_ratio', {})
        hk = [ratios[k] for k in ('left_hip_pitch', 'left_knee', 'right_hip_pitch', 'right_knee') if k in ratios]
        if hk:
            out['response_ratio'] = float(np.mean(hk))
            out['response_ratio_left'] = float(np.mean([ratios['left_hip_pitch'], ratios['left_knee']]))
            out['response_ratio_right'] = float(np.mean([ratios['right_hip_pitch'], ratios['right_knee']]))
    if T and 'grav' in T[0] and log.get('mode') == 'ppo_floor':     # standing pitch only means something on the floor
        g = np.array([t['grav'] for t in T])
        pitch = np.degrees(np.arctan2(g[:, 0], -g[:, 2]))
        t = np.array([x['t'] for x in T])
        out['start_pitch_deg'] = float(pitch[t < 0.25].mean()) if (t < 0.25).any() else float(pitch[0])
        out['min_pitch_deg'] = float(pitch.min())
    sc = log.get('static_check')
    if sc:
        out['static_tilt_deg'] = float(sc.get('tilt_deg', float('nan')))
    out['backward_tilt_stop'] = any('tilt' in (s or '') for s in out['stops']) and out.get('min_pitch_deg', 0) < -10
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('logs', nargs='+')
    ap.add_argument('--base', default=str(ROOT / 'models' / 'hardware' / 'hw_model_v3_initial.json'))
    ap.add_argument('--name', default=f'hw_model_v3_{time.strftime("%Y%m%d_%H%M")}')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    base = json.loads(Path(a.base).read_text())
    new = copy.deepcopy(base)
    ms = [measure(p) for p in a.logs]
    print(f'{"log":42s} {"mode":14s} {"ticks":>5s} {"reads/t":>7s} {"age p95":>7s} {"delay":>6s} {"resp":>5s} {"L/R resp":>9s} '
          f'{"start pitch":>11s} {"static":>6s} stops')
    for m in ms:
        print(f'{Path(m["file"]).name[:42]:42s} {str(m["mode"]):14s} {m["ticks"]:5d} {m.get("reads_per_tick", float("nan")):7.2f} '
              f'{m.get("age_p95_ms", float("nan")):7.0f} {m.get("delay_ms_median", float("nan")):6.0f} {m.get("response_ratio", float("nan")):5.2f} '
              f'{m.get("response_ratio_left", float("nan")):4.2f}/{m.get("response_ratio_right", float("nan")):4.2f} '
              f'{m.get("start_pitch_deg", float("nan")):+11.1f} {m.get("static_tilt_deg", float("nan")):6.1f} {m["stops"] or ""}')
    changes = []

    def setv(path, value, why):
        d = new
        for k in path[:-1]:
            d = d[k]
        old = d[path[-1]]
        if old != value:
            d[path[-1]] = value
            changes.append({'field': '.'.join(path), 'old': old, 'new': value, 'why': why})

    rpt = [m['reads_per_tick'] for m in ms if 'reads_per_tick' in m]
    if rpt:
        lo, hi = max(2.0, min(rpt) - 0.15), min(3.5, max(rpt) + 0.15)
        setv(['bus', 'reads_per_tick'], [round(min(lo, base['bus']['reads_per_tick'][0]), 2), round(max(hi, base['bus']['reads_per_tick'][1]), 2)],
             f'measured reads/tick {min(rpt):.2f}-{max(rpt):.2f} (range kept at least as wide as before)')
    dl = [m['delay_ms_median'] for m in ms if 'delay_ms_median' in m]
    if dl:
        lo, hi = max(20.0, min(dl) - 35.0), min(90.0, max(dl) - 30.0)
        setv(['bus', 'dead_ms'], [round(min(lo, base['bus']['dead_ms'][0]), 1), round(max(hi, base['bus']['dead_ms'][1]), 1)],
             f'measured effective delay {min(dl):.0f}-{max(dl):.0f} ms -> dead time {lo:.0f}-{hi:.0f} ms (union with the previous range)')
    rr = [m[k] for m in ms for k in ('response_ratio_left', 'response_ratio_right') if k in m]
    if rr:
        lo, hi = max(0.3, 0.9 * kp_for_ratio(min(rr))), min(1.3, 1.1 * kp_for_ratio(max(rr)))
        setv(['servo', 'kp_scale'], [round(min(lo, base['servo']['kp_scale'][0]), 2), round(max(hi, base['servo']['kp_scale'][1]), 2)],
             f'measured response {min(rr):.2f}-{max(rr):.2f} of command -> kp x{lo:.2f}-{hi:.2f} (union with the previous range)')
    sp = [abs(m['start_pitch_deg']) for m in ms if 'start_pitch_deg' in m] + [abs(m['static_tilt_deg']) for m in ms if 'static_tilt_deg' in m and math.isfinite(m['static_tilt_deg'])]
    if sp:
        need = round(max(sp) + 0.5, 2)
        if need > base['sensors']['imu_pitch_deg'][1]:
            setv(['sensors', 'imu_pitch_deg'], [base['sensors']['imu_pitch_deg'][0], need],
                 f'standing IMU pitch up to {max(sp):.1f} deg observed - IMU-bias range widened to cover it')
    asym = [abs(m['response_ratio_left'] - m['response_ratio_right']) for m in ms if 'response_ratio_left' in m]
    falls = [Path(m['file']).name for m in ms if m['backward_tilt_stop']]
    notes = []
    if asym:
        notes.append(f'left/right response difference up to {max(asym):.2f} (per-servo kp spread in the model: '
                     f'x{new["servo"]["kp_scale"][0]}-{new["servo"]["kp_scale"][1]})')
    if falls:
        notes.append(f'backward tilt stops in {falls}: re-check the fitted backward-fall case (scripts/v2_goal_v2_checks.py) '
                     'against these traces before training')
    new['name'], new['created'] = a.name, time.strftime('%Y-%m-%d %H:%M')
    new['source'] = f'updated from {Path(a.base).name} with {len(ms)} physical logs'
    new['derived_from_logs'] = ms
    new['changes'] = changes
    new['limits_not_randomized'] = base['limits_not_randomized']        # physical limits are never changed here
    print('\nchanges:' if changes else '\nno parameter changes (measurements inside the current model)')
    for c in changes:
        print(f"  {c['field']}: {c['old']} -> {c['new']}   ({c['why']})")
    for n in notes:
        print('  note:', n)
    out = ROOT / 'models' / 'hardware' / f'{a.name}.json'
    if a.dry_run:
        print(f'DRY RUN: {out} not written')
        return
    if out.exists():
        sys.exit(f'{out} exists: choose a new --name (hardware models are never overwritten)')
    out.write_text(json.dumps(new, indent=2) + '\n')
    print(f'wrote {out}\nuse it with: --hardware-model {out.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
