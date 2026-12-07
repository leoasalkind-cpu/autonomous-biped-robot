#!/usr/bin/env python3
"""SUPPORTED (SUSPENDED) MOTOR TESTS for Blue Bot. Powered motion happens ONLY with --enable-motion, the env var
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK, a confirmed checklist and a typed code - asked again on every run.
Without --enable-motion the script only reads the servos and prints the plan.

    python3 motor_test.py --joint 4 --deg 3                  # PLAN ONLY: what would move, current readings
    BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 motor_test.py --joint 4 --deg 3 --enable-motion
    ... motor_test.py --home --enable-motion                  # slow transition to the trained home crouch, hold
    ... motor_test.py --alternate --amp-deg 6 --enable-motion # small alternating leg flexes around home
    python3 motor_test.py --joint 4 --deg 3 --fake --enable-motion   # simulated bus (no hardware), auto-answers

Every run ends with TORQUE OFF on all 8 servos (also on Ctrl+C, errors, watchdog or safety stops).
PPO on motors: ppo_suspended_test.py (robot suspended only; single-bus 50 Hz commands, ~17 Hz per-joint feedback).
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

from bluebot_deploy.motor import (ENV_KEY, ENV_VALUE, MotionWindows, MotorBus, Watchdog, arm,  # noqa: E402
                                  install_stop_handlers)
from bluebot_deploy.servo_map import ServoMap  # noqa: E402

MAX_JOINT_DEG, MAX_ALT_DEG, MAX_SPEED_DPS = 5.0, 8.0, 30.0
# stall / readback limits from the calibration dashboard (config.py): 25 counts lag for 0.6 s, 10 counts after settling
STALL_LAG_DEG, STALL_TIME_S, READBACK_ERR_DEG = 25 * 0.24, 0.6, 10 * 0.24
# temperature / supply limits: the stricter of deploy_config and the dashboard (refuse >= 50 C, release >= 55 C)
DASH_MAX_TEMP_C, DASH_RELEASE_C, MAX_VIN_V = 50.0, 55.0, 12.7
MEANING = {'hip_roll': ('leg swings toward the robot RIGHT', 'leg swings toward the robot LEFT'),
           'hip_pitch': ('thigh swings BACKWARD', 'thigh swings FORWARD'),
           'knee': ('knee BENDS more', 'knee STRAIGHTENS'),
           'ankle': ('toes go DOWN', 'toes go UP')}


def side_text(name):
    return 'physical LEFT leg (servo IDs 5-8)' if name.startswith('left') else 'physical RIGHT leg (servo IDs 1-4)'


def expected_motion(name, delta_rad):
    kind = name.split('_', 1)[1]
    plus, minus = MEANING[kind]
    return f'{side_text(name)}: {name.replace("_", " ")} - {plus if delta_rad > 0 else minus}'


class Run:
    def __init__(self, args):
        self.args = args
        self.cfg = json.loads((HERE / 'artifacts' / 'deploy_config.json').read_text())
        self.hw = json.loads((HERE / 'hardware_config.json').read_text())
        self.sm = ServoMap(self.cfg)
        self.win = MotionWindows(self.sm)
        self.home = np.array(self.cfg['home_rad'])
        raw = None
        if args.fake:
            from bluebot_deploy.fakes import FakeHiwonderPort
            q_start = self.home + 0.05
            if args.fake_limp:                                   # hanging limp: knees almost straight
                q_start = self.home.copy()
                q_start[[1, 5]], q_start[[2, 6]], q_start[[3, 7]] = 0.0, math.radians(3), 0.0
            start = {int(i): int(c) for i, c in zip(self.sm.ids, np.rint(self.sm.rad_to_counts(q_start)))}
            raw = FakeHiwonderPort(start, txn_ms=4.0, write_ms=1.0, blocked_ids=tuple(args.fake_blocked or ()))
            print('*** SIMULATED servo bus: no hardware is used ***')
        self.fake_port = raw
        self.bus = MotorBus(self.hw, self.sm, self.win, raw=raw)
        self.log = {'mode': None, 'cycles': [], 'events': [], 'started': time.strftime('%Y-%m-%dT%H:%M:%S'),
                    'fake': bool(args.fake), 'windows_counts': self.win.by_id}
        self.armed = False
        self.wd = None
        s = self.cfg['safety']
        self.temp_lim = {int(sid): (min(DASH_MAX_TEMP_C, s['temp_overrides'].get(str(int(sid)), {}).get('warn_c', s['temp_warn_c'])),
                                    min(DASH_RELEASE_C, s['temp_overrides'].get(str(int(sid)), {}).get('fault_c', s['temp_fault_c'])))
                         for sid in self.sm.ids}

    # ---------------------------------------------------------------- reading
    def q_now(self):
        c = self.bus.read_all()
        missing = [sid for sid, v in c.items() if v is None]
        if missing:
            raise RuntimeError(f'servos not answering: {missing}')
        counts = np.array([c[int(sid)] for sid in self.sm.ids], float)
        return self.sm.counts_to_rad(counts), c

    def precheck(self):
        q, c = self.q_now()
        temps = {}
        for sid in self.sm.ids:
            t, v = self.bus.status(int(sid))
            temps[int(sid)] = (t, v)
            warn, fault = self.temp_lim[int(sid)]
            if t >= warn:
                raise RuntimeError(f'servo {sid} at {t:.0f} C (limit {warn:.0f} C before motion): let it cool')
            if v < self.cfg['safety']['vin_min_v'] or v > MAX_VIN_V:
                raise RuntimeError(f'servo {sid} supply {v:.2f} V outside {self.cfg["safety"]["vin_min_v"]}..{MAX_VIN_V} V')
        print('current joints (deg):', ', '.join(f'{n}(ID{i}) {math.degrees(x):+.1f}' for n, i, x in zip(self.sm.names, self.sm.ids, q)))
        print('temperatures (C):', ', '.join(f'ID{k} {t:.0f}' for k, (t, _) in temps.items()))
        self.log['precheck'] = {'counts': c, 'temps_vin': temps}
        return q

    # ---------------------------------------------------------------- authorization
    def authorize(self):
        if self.args.fake:
            os.environ.setdefault(ENV_KEY, ENV_VALUE)
            ask = lambda prompt: prompt.split('code ')[1].split(' ')[0] if 'code ' in prompt else 'yes'
        else:
            ask = input
        self.armed = arm(self.args.enable_motion, ask=ask)
        return self.armed

    def stop(self, reason):
        if self.wd is not None and not self.wd.tripped:
            self.wd.tripped, self.wd.reason = True, reason
        res = self.bus.unload_all()
        self.log['events'].append({'t': time.monotonic(), 'event': 'TORQUE OFF', 'reason': reason, **res})
        on = [sid for sid, v in res['torque_on'].items() if v]
        unknown = [sid for sid, v in res['torque_on'].items() if v is None]
        print(f'TORQUE OFF ({reason}): MOVE_STOP + release sent to all 8; read back: '
              + ('all torque OFF' if not on and not unknown else f'STILL ON {on} / not reported {unknown}'))
        if on:
            print('!!! A servo still reports torque ON: CUT SERVO POWER with the physical switch now !!!')

    # ---------------------------------------------------------------- streaming execution
    def stream(self, active_idx, target_fn, duration, rate_hz=10.0, check=None, start_q=None):
        """Send targets for `active_idx` joints at rate_hz (each with move time = 1 cycle), read all 8 positions
        and one status per cycle, check tracking / comms / temperature, feed the watchdog.
        check(t, q_meas): optional per-cycle hook (homing: IMU / timeout); raises RuntimeError to abort.
        start_q: measured start pose - the velocity limit then applies from the FIRST command (no initial jump)."""
        period = 1.0 / rate_hz
        ms = max(20, int(1000 * period))
        prev_cmd = None if start_q is None else np.array(start_q, float)
        lag_since, bad_comm, k = np.full(8, np.nan), np.zeros(8, int), 0
        t0 = time.monotonic()
        max_step = math.radians(MAX_SPEED_DPS) * period
        while time.monotonic() - t0 < duration:
            tc = time.perf_counter()
            if self.wd.tripped:
                raise RuntimeError(self.wd.reason)
            want = target_fn(time.monotonic() - t0)
            q_cmd = want if prev_cmd is None else prev_cmd + np.clip(want - prev_cmd, -max_step, max_step)
            counts = self.sm.rad_to_counts(q_cmd)
            w0 = time.perf_counter()
            for i in active_idx:
                sid = int(self.sm.ids[i])
                lo, hi = self.win.by_id[sid]
                self.bus.move(sid, int(np.clip(round(counts[i]), lo, hi)), ms)
            w1 = time.perf_counter()
            meas = self.bus.read_all()
            r1 = time.perf_counter()
            sid_s = int(self.sm.ids[k % 8])
            try:
                temp, vin = self.bus.status(sid_s)
            except (OSError, RuntimeError):
                temp = vin = None
            s1 = time.perf_counter()
            q_meas = np.full(8, np.nan)
            for i, sid in enumerate(self.sm.ids):
                c = meas[int(sid)]
                bad_comm[i] = 0 if c is not None else bad_comm[i] + 1
                if c is not None:
                    q_meas[i] = self.sm.counts_to_rad(np.full(8, c))[i]
            if np.any(bad_comm >= 2):
                raise RuntimeError(f'servo(s) {[int(self.sm.ids[i]) for i in np.flatnonzero(bad_comm >= 2)]} not answering')
            if prev_cmd is not None:                      # dashboard stall rule: > 6 deg behind for >= 0.6 s
                err = np.degrees(np.abs(q_meas - prev_cmd))
                now = time.monotonic()
                for i in active_idx:
                    if err[i] > STALL_LAG_DEG:
                        lag_since[i] = now if np.isnan(lag_since[i]) else lag_since[i]
                        if now - lag_since[i] >= STALL_TIME_S:
                            raise RuntimeError(f'servo {int(self.sm.ids[i])} ({self.sm.names[i]}) is {err[i]:.1f} deg behind its '
                                               f'command for {STALL_TIME_S} s: blocked / collision?')
                    else:
                        lag_since[i] = np.nan
            if temp is not None and temp >= self.temp_lim[sid_s][1]:
                raise RuntimeError(f'servo {sid_s} temperature {temp:.0f} C >= {self.temp_lim[sid_s][1]:.0f} C')
            if vin is not None and not self.cfg['safety']['vin_min_v'] <= vin <= MAX_VIN_V:   # supply sag / disconnect
                raise RuntimeError(f'servo {sid_s} supply {vin:.2f} V outside {self.cfg["safety"]["vin_min_v"]}..{MAX_VIN_V} V')
            if check is not None:
                check(time.monotonic() - t0, q_meas)
            self.log['cycles'].append({'t': round(time.monotonic() - t0, 3), 'cmd_deg': np.round(np.degrees(q_cmd), 2).tolist(),
                                       'meas_deg': np.round(np.degrees(q_meas), 2).tolist(), 'write_ms': (w1 - w0) * 1000,
                                       'read8_ms': (r1 - w1) * 1000, 'status_ms': (s1 - r1) * 1000,
                                       'n_writes': len(active_idx), 'temp': [sid_s, temp]})
            prev_cmd = q_cmd
            k += 1
            self.wd.feed()
            spare = period - (time.perf_counter() - tc)
            if spare > 0:
                time.sleep(spare)
        return prev_cmd

    # ---------------------------------------------------------------- tests
    def joint_test(self, q0):
        sid = self.args.joint
        i = list(int(x) for x in self.sm.ids).index(sid)
        name = self.sm.names[i]
        mag = min(abs(self.args.deg), MAX_JOINT_DEG)
        sign = (1 if self.args.deg >= 0 else -1) if self.args.signed else self.safe_sign(name)
        d = sign * math.radians(mag)
        target = q0.copy()
        target[i] = q0[i] + d
        lo, hi = self.win.by_id[sid]
        tc = round(self.sm.rad_to_counts(target)[i])
        print(f'\nPLAN: servo {sid} = {name}, {math.degrees(d):+.1f} deg from {math.degrees(q0[i]):+.1f} deg '
              f'(counts {round(self.sm.rad_to_counts(q0)[i])} -> {tc}; window {lo}..{hi}), then back, then torque off.')
        print(f'EXPECTED MOTION: {expected_motion(name, d)}. Only this servo is powered; the others stay limp.')
        if not lo <= tc <= hi or not lo <= round(self.sm.rad_to_counts(q0)[i]) <= hi:
            raise RuntimeError('start or target outside this servo\'s motion window: move the joint by hand towards '
                               'its middle (servo unpowered) and re-run')
        self.log['plan'] = {'servo': sid, 'joint': name, 'delta_deg': math.degrees(d), 'expected': expected_motion(name, d)}
        if not self.authorize():
            return
        self.wd = Watchdog(lambda: self.stop(self.wd.reason or 'watchdog'), timeout_s=0.6)
        ramp = lambda frac: q0 + (target - q0) * min(max(frac, 0), 1)
        T = max(1.0, mag / 3.0)                           # <= 3 deg/s
        self.stream([i], lambda t: ramp(t / T), T + 0.5)
        time.sleep(0.25)                                  # settle, then dashboard read-back rule (<= 10 counts)
        self.wd.feed()
        c_now = self.bus.read_counts(sid)
        moved = math.degrees(self.sm.counts_to_rad(np.full(8, c_now))[i] - q0[i])
        if abs(c_now - tc) > 10:
            raise RuntimeError(f'servo {sid} read back {c_now} counts, {abs(c_now - tc)} from its target {tc} '
                               f'(> 10 counts = 2.4 deg): blocked or not following')
        self.stream([i], lambda t: ramp(1 - t / T), T + 0.5)
        self.stop('test complete')
        print(f'\nmeasured change at the target: {moved:+.1f} deg (commanded {math.degrees(d):+.1f} deg)')
        self.log['result'] = {'measured_change_deg': moved, 'commanded_deg': math.degrees(d),
                              'servo_followed_command': bool(abs(moved - math.degrees(d)) < 1.5)}
        if not self.args.fake:
            seen = input(f'What did you SEE move? Expected: "{expected_motion(name, d)}". '
                         'Type "match", or describe what moved: ').strip()
        else:
            seen = 'match'
        self.log['result']['operator_observation'] = seen
        ok = seen.lower() == 'match' and self.log['result']['servo_followed_command']
        print(f'JOINT TEST {"PASS" if ok else "NEEDS REVIEW"}: servo {sid} ({name})')

    @staticmethod
    def safe_sign(name):
        """Default direction for a tiny test: hip roll OUTWARD (away from the other leg), knee BEND, ankle toes
        DOWN (away from the dorsiflexion limit that overheated ID 1), hip pitch backward."""
        if name.endswith('hip_roll'):
            return 1 if name.startswith('right') else -1
        return 1

    def home_transition(self, q0, hold_s, then=None):
        """Shared safe homing (bluebot_deploy/homing.py: read-only plan with refusals, gradual verified move), hold, then
        optional alternating flexes, then torque off."""
        from bluebot_deploy.homing import execute_home, plan_home
        plan = plan_home(self, self.args.speed_dps)
        print(f'\nPLAN: safe homing of all 8 servos ({plan["largest_correction_deg"]:.0f} deg max, {plan["duration_s"]:.1f} s, '
              f'verified), hold {hold_s:.0f} s' + (', then alternating leg flexes' if then else '') + ', then torque off.')
        if not self.authorize():
            return
        self.wd = Watchdog(lambda: self.stop(self.wd.reason or 'watchdog'), timeout_s=0.6)
        allj = list(range(8))
        execute_home(self, plan)
        self.stream(allj, lambda t: self.home, hold_s)
        if then:
            then(allj)
        self.stop('test complete')
        print('HOME TRANSITION complete' + (' + alternating flexes' if then else ''))

    def alternate(self, allj):
        a = math.radians(min(self.args.amp_deg, MAX_ALT_DEG))
        P = max(self.args.period, 2.0)

        def target(t):
            q = self.home.copy()
            s = math.sin(2 * math.pi * t / P)
            for leg, base in ((0, 0), (1, 4)):
                lift = max(s if leg == 0 else -s, 0.0)          # left leg on the first half-cycle, right on the second
                q[base + 1] -= a * lift                         # hip forward
                q[base + 2] += 2 * a * lift                     # knee bends
                q[base + 3] -= a * lift                         # ankle keeps the sole parallel
            return np.clip(q, self.win.lo_rad, self.win.hi_rad)
        self.stream(allj, target, P * self.args.cycles)
        self.stream(allj, lambda t: self.home, 1.0)


def summarize(log):
    c = log['cycles']
    if not c:
        return {}
    f = lambda k: [x[k] for x in c]
    p = lambda v: {'p50': float(np.percentile(v, 50)), 'p95': float(np.percentile(v, 95)), 'max': float(np.max(v))}
    writes = [x['write_ms'] / max(x['n_writes'], 1) for x in c]
    out = {'cycles': len(c), 'write_ms_per_servo': p(writes), 'read_8_positions_ms': p(f('read8_ms')), 'status_ms': p(f('status_ms'))}
    w8 = out['write_ms_per_servo']['p95'] * 8
    out['estimated_full_cycle_ms (8 writes + 8 reads, p95)'] = w8 + out['read_8_positions_ms']['p95']
    out['estimated_max_full_state_rate_hz'] = 1000.0 / out['estimated_full_cycle_ms (8 writes + 8 reads, p95)']
    return out


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--joint', type=int, choices=range(1, 9), metavar='ID')
    g.add_argument('--home', action='store_true')
    g.add_argument('--alternate', action='store_true')
    ap.add_argument('--deg', type=float, default=3.0, help=f'joint test size, max {MAX_JOINT_DEG} deg')
    ap.add_argument('--signed', action='store_true', help='use the sign of --deg instead of the safe default direction')
    ap.add_argument('--speed-dps', type=float, default=15.0)
    ap.add_argument('--hold-s', type=float, default=3.0)
    ap.add_argument('--amp-deg', type=float, default=5.0)
    ap.add_argument('--period', type=float, default=3.0)
    ap.add_argument('--cycles', type=int, default=2)
    ap.add_argument('--enable-motion', action='store_true')
    ap.add_argument('--fake', action='store_true', help='simulated bus (no hardware)')
    ap.add_argument('--fake-blocked', type=int, nargs='*', help='fake: these servo IDs do not move (collision test)')
    ap.add_argument('--fake-limp', action='store_true', help='fake: start from a limp hanging pose (knees ~straight)')
    args = ap.parse_args()
    args.speed_dps = min(args.speed_dps, MAX_SPEED_DPS)
    r = Run(args)
    r.log['mode'] = 'joint' if args.joint else 'home' if args.home else 'alternate'
    r.log['args'] = vars(args)
    exit_code = 0
    try:
        install_stop_handlers(lambda why: r.stop(why) if r.armed else None)
        q0 = r.precheck()
        if args.joint:
            r.joint_test(q0)
        else:
            r.home_transition(q0, args.hold_s, then=r.alternate if args.alternate else None)
    except (RuntimeError, PermissionError, KeyboardInterrupt) as e:
        print(f'STOPPED: {e}')
        r.log['events'].append({'event': 'STOPPED', 'reason': str(e)})
        exit_code = 1
    finally:
        if r.armed:
            r.stop('end of run')
        if r.wd:
            r.wd.close()
        r.log['timing'] = summarize(r.log)
        r.log['commands_sent'] = {'moves': len(r.bus.write_s), 'armed': r.armed}
        if r.fake_port is not None:
            r.log['fake_frames'] = len(r.fake_port.written)
        out = HERE / 'logs' / f'motor_{r.log["mode"]}_{time.strftime("%Y%m%d_%H%M%S")}.json'
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps(r.log, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)) + '\n')
        if r.log['timing']:
            print('bus timing:', json.dumps(r.log['timing']))
        print(f'log: {out}')
        r.bus.close()
    sys.exit(exit_code)


if __name__ == '__main__':
    main()
