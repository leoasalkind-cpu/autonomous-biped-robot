#!/usr/bin/env python3
"""JOINT CHECK, one joint at a time (Blue Bot SUSPENDED, feet clear). 2026-12-10 (user request): find a joint whose screws need
tightening or loosening by comparing every left joint with its right partner.

    python3 joint_check.py                                                    # PLAN ONLY: readings + what would move
    BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 joint_check.py --enable-motion
    python3 joint_check.py --enable-motion --fake                             # simulated bus (no hardware), no Enter needed

Sequence: precheck (positions, temperatures, supply) -> the usual checklist + typed code -> safe verified homing (shared
bluebot_deploy/homing.py) -> hold the home crouch. Then, for each test, the robot HOLDS HOME until you press Enter, then moves
ONE joint out and back (all other joints held at home) and prints its numbers:
    1 right hip roll  OUT 20 deg        2 left hip roll  OUT 20 deg
    3 right thigh FORWARD 20 deg (hip pitch)      4 left thigh FORWARD 20 deg
    5 right knee BEND 20 deg           6 left knee BEND 20 deg
    7 right ankle 10 deg toes DOWN (foot turns toward the back of the leg)   8 left ankle 10 deg toes DOWN
Each move: linear ramp at --speed-dps (default 10 deg/s), hold --hold-s at the target, ramp back, hold at home.
Then home, TORQUE OFF, summary + log (logs/joint_check_<time>.json).

MEASURED (these Hiwonder bus servos report position, supply voltage and temperature; they have NO current / load reading):
  reach time      from the start of the ramp until the joint is within 1 deg of its target
  lag             how far the joint trails the commanded ramp (deg; max during the ramp and at the end of the ramp)
  hold error      measured - target, averaged over the last second of the hold (deg; - = stopped short of the target)
  overshoot       how far past the target it went (deg)
  supply dip      lowest supply voltage of THIS servo during the move vs its reading just before (effort proxy, coarse)
  temperature     this servo before / after
A joint that is too TIGHT: slow, large lag, may stop short. Too LOOSE / worn: overshoot, wobble, sags off target when holding.
A large left / right difference of the same joint is the thing to look for. Every protection of motor_test.py applies
(30 deg/s cap, stall rule 6 deg behind for 0.6 s, temperature / supply limits, watchdog, torque off on Ctrl+C / error / end)."""
import argparse
import json
import math
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import motor_test as MT  # noqa: E402
from bluebot_deploy.motor import Watchdog, install_stop_handlers  # noqa: E402

# (label, physical joint name, sign of the move in the joint's own convention, size key)
# conventions (motor_test.MEANING / robot.py): hip roll + = leg toward the robot RIGHT (right leg OUT, left leg IN);
# hip pitch + = thigh BACKWARD; knee + = BENDS; ankle + = toes DOWN
TESTS = [('right hip roll OUT', 'right_hip_roll', +1, 'roll'), ('left hip roll OUT', 'left_hip_roll', -1, 'roll'),
         ('right thigh FORWARD (hip pitch)', 'right_hip_pitch', -1, 'pitch'), ('left thigh FORWARD (hip pitch)', 'left_hip_pitch', -1, 'pitch'),
         ('right knee BEND', 'right_knee', +1, 'knee'), ('left knee BEND', 'left_knee', +1, 'knee'),
         ('right ankle toes DOWN (foot toward the back of the leg)', 'right_ankle', +1, 'ankle'),
         ('left ankle toes DOWN (foot toward the back of the leg)', 'left_ankle', +1, 'ankle')]
REACH_TOL_DEG = 1.0


class JointCheck(MT.Run):
    # ---------------------------------------------------------------- streaming with this servo's own supply readings
    def stream_track(self, active_idx, target_fn, duration, focus_i, rate_hz=10.0, start_q=None):
        """motor_test.Run.stream with one change: every other cycle reads the status (temperature + supply) of the joint
        under test, so its supply dip is sampled often; the other cycles keep the round robin over all 8 (safety)."""
        period = 1.0 / rate_hz
        ms = max(20, int(1000 * period))
        prev_cmd = None if start_q is None else np.array(start_q, float)
        lag_since, bad_comm, k = np.full(8, np.nan), np.zeros(8, int), 0
        t0 = time.monotonic()
        max_step = math.radians(MT.MAX_SPEED_DPS) * period
        rows = []
        while time.monotonic() - t0 < duration:
            tc = time.perf_counter()
            if self.wd.tripped:
                raise RuntimeError(self.wd.reason)
            want = target_fn(time.monotonic() - t0)
            q_cmd = want if prev_cmd is None else prev_cmd + np.clip(want - prev_cmd, -max_step, max_step)
            counts = self.sm.rad_to_counts(q_cmd)
            for i in active_idx:
                sid = int(self.sm.ids[i])
                lo, hi = self.win.by_id[sid]
                self.bus.move(sid, int(np.clip(round(counts[i]), lo, hi)), ms)
            meas = self.bus.read_all()
            sid_s = int(self.sm.ids[focus_i]) if k % 2 == 0 else int(self.sm.ids[(k // 2) % 8])
            try:
                temp, vin = self.bus.status(sid_s)
            except (OSError, RuntimeError):
                temp = vin = None
            q_meas = np.full(8, np.nan)
            for i, sid in enumerate(self.sm.ids):
                c = meas[int(sid)]
                bad_comm[i] = 0 if c is not None else bad_comm[i] + 1
                if c is not None:
                    q_meas[i] = self.sm.counts_to_rad(np.full(8, c))[i]
            if np.any(bad_comm >= 2):
                raise RuntimeError(f'servo(s) {[int(self.sm.ids[i]) for i in np.flatnonzero(bad_comm >= 2)]} not answering')
            if prev_cmd is not None:
                err = np.degrees(np.abs(q_meas - prev_cmd))
                now = time.monotonic()
                for i in active_idx:
                    if err[i] > MT.STALL_LAG_DEG:
                        lag_since[i] = now if np.isnan(lag_since[i]) else lag_since[i]
                        if now - lag_since[i] >= MT.STALL_TIME_S:
                            raise RuntimeError(f'servo {int(self.sm.ids[i])} ({self.sm.names[i]}) is {err[i]:.1f} deg behind its '
                                               f'command for {MT.STALL_TIME_S} s: blocked / collision / too tight?')
                    else:
                        lag_since[i] = np.nan
            if temp is not None and temp >= self.temp_lim[sid_s][1]:
                raise RuntimeError(f'servo {sid_s} temperature {temp:.0f} C >= {self.temp_lim[sid_s][1]:.0f} C')
            if vin is not None and not self.cfg['safety']['vin_min_v'] <= vin <= MT.MAX_VIN_V:
                raise RuntimeError(f'servo {sid_s} supply {vin:.2f} V outside {self.cfg["safety"]["vin_min_v"]}..{MT.MAX_VIN_V} V')
            t_rel = round(time.monotonic() - t0, 3)
            row = {'t': t_rel, 'cmd_deg': float(np.degrees(q_cmd[focus_i])), 'meas_deg': float(np.degrees(q_meas[focus_i])),
                   'status_sid': sid_s, 'temp': temp, 'vin': vin, 'focus_sid': int(self.sm.ids[focus_i])}
            rows.append(row)
            self.log['cycles'].append({'t': t_rel, 'cmd_deg': np.round(np.degrees(q_cmd), 2).tolist(), 'meas_deg': np.round(np.degrees(q_meas), 2).tolist(),
                                       'temp': [sid_s, temp], 'vin': [sid_s, vin], 'n_writes': len(active_idx), 'write_ms': 0.0, 'read8_ms': 0.0,
                                       'status_ms': 0.0})
            prev_cmd = q_cmd
            k += 1
            self.wd.feed()
            spare = period - (time.perf_counter() - tc)
            if spare > 0:
                time.sleep(spare)
        return prev_cmd, rows

    # ---------------------------------------------------------------- hold home until Enter
    def hold_until_enter(self, prompt, allj):
        if self.args.fake or self.args.auto:
            print(prompt + '  [auto]')
            self.stream_track(allj, lambda t: self.home, 0.6, 0)
            return True
        ev, ans = threading.Event(), {}

        def reader():
            try:
                ans['v'] = input(prompt)
            except EOFError:
                ans['v'] = None
            ev.set()
        threading.Thread(target=reader, daemon=True).start()
        t_start = time.monotonic()
        while not ev.is_set():
            self.stream_track(allj, lambda t: self.home, 0.5, 0)        # keeps every joint at home and the watchdog fed
            if time.monotonic() - t_start > self.args.wait_max_s:
                raise RuntimeError(f'no Enter within {self.args.wait_max_s:.0f} s: stopping (torque off)')
        if ans.get('v') is None:
            raise RuntimeError('input closed: stopping')
        return ans['v'].strip().lower() not in ('q', 'quit', 's', 'stop')

    # ---------------------------------------------------------------- one test
    def one_test(self, label, name, sign, size_deg, allj):
        i = list(self.sm.names).index(name)
        sid = int(self.sm.ids[i])
        d = sign * math.radians(size_deg)
        target = self.home.copy()
        target[i] += d
        lo, hi = self.win.by_id[sid]
        tc = round(self.sm.rad_to_counts(target)[i])
        if not lo <= tc <= hi:
            print(f'  SKIPPED {label}: target {math.degrees(target[i]):+.1f} deg is outside servo {sid}\'s motion window')
            return {'label': label, 'skipped': 'outside motion window'}
        Tm = max(1.0, size_deg / max(self.args.speed_dps, 1.0))
        H = self.args.hold_s

        def prof(t):
            if t < Tm:
                return t / Tm
            if t < Tm + H:
                return 1.0
            if t < 2 * Tm + H:
                return 1.0 - (t - Tm - H) / Tm
            return 0.0

        def tf(t):
            q = self.home.copy()
            q[i] += d * prof(t)
            return q
        st0 = self.bus.status(sid)
        _, rows = self.stream_track(allj, tf, 2 * (Tm + H), i, start_q=self.home)
        st1 = self.bus.status(sid)
        res = {'label': label, 'joint': name, 'servo_id': sid, 'commanded_deg': math.degrees(d), 'move_s': Tm, 'hold_s': H,
               'temp_before_c': st0[0], 'temp_after_c': st1[0], 'vin_before_v': st0[1], 'vin_after_v': st1[1], 'samples': rows}
        home_deg = math.degrees(self.home[i])
        for phase, t_a, tgt, dirn in (('out', 0.0, home_deg + math.degrees(d), 1.0), ('back', Tm + H, home_deg, -1.0)):
            ph = [r for r in rows if t_a <= r['t'] < t_a + Tm + H]
            ramp = [r for r in ph if r['t'] < t_a + Tm]
            hold_tail = [r for r in ph if r['t'] >= t_a + Tm + H - 1.0]
            s = np.sign(d) * dirn                                           # +1 = the direction of this motion
            reach = next((round(r['t'] - t_a, 2) for r in ph if not math.isnan(r['meas_deg']) and abs(r['meas_deg'] - tgt) <= REACH_TOL_DEG), None)
            lag = [s * (r['cmd_deg'] - r['meas_deg']) for r in ramp if not math.isnan(r['meas_deg'])]
            hold = [s * (r['meas_deg'] - tgt) for r in hold_tail if not math.isnan(r['meas_deg'])]
            over = [s * (r['meas_deg'] - tgt) for r in ph if r['t'] >= t_a + Tm * 0.5 and not math.isnan(r['meas_deg'])]
            vins = [r['vin'] for r in ph if r['status_sid'] == sid and r['vin'] is not None]
            res[phase] = {'target_deg': tgt, 'reach_s': reach, 'lag_max_deg': max(lag) if lag else None, 'lag_end_ramp_deg': lag[-1] if lag else None,
                          'hold_error_deg': float(np.mean(hold)) if hold else None, 'hold_wobble_deg': float(np.ptp(hold)) if hold else None,
                          'overshoot_deg': max(0.0, max(over)) if over else None,
                          'supply_min_v': min(vins) if vins else None, 'supply_dip_v': (st0[1] - min(vins)) if vins and st0[1] is not None else None}
        o, b = res['out'], res['back']
        f = lambda v, fmt: ('n/a' if v is None else format(v, fmt))  # noqa: E731
        print(f"  {label}: OUT reach {f(o['reach_s'], '.2f')} s, lag max {f(o['lag_max_deg'], '.1f')} deg, hold error {f(o['hold_error_deg'], '+.1f')} deg "
              f"(wobble {f(o['hold_wobble_deg'], '.1f')}), overshoot {f(o['overshoot_deg'], '.1f')} deg, supply dip {f(o['supply_dip_v'], '.2f')} V | "
              f"BACK reach {f(b['reach_s'], '.2f')} s, hold error {f(b['hold_error_deg'], '+.1f')} deg | temp {st0[0]:.0f}->{st1[0]:.0f} C", flush=True)
        return res


def compare(results):
    """left vs right of each joint type; flags for a joint to check."""
    by = {r['joint']: r for r in results if not r.get('skipped')}
    out, lines = [], []
    for kind in ('hip_roll', 'hip_pitch', 'knee', 'ankle'):
        R, Lf = by.get('right_' + kind), by.get('left_' + kind)
        if not R or not Lf:
            continue
        row = {'joint': kind}
        for side, r in (('right', R), ('left', Lf)):
            row[side] = {k: r['out'][k] for k in ('reach_s', 'lag_max_deg', 'hold_error_deg', 'hold_wobble_deg', 'overshoot_deg', 'supply_dip_v')}
            row[side]['back_hold_error_deg'] = r['back']['hold_error_deg']
            row[side]['temp_rise_c'] = (r['temp_after_c'] - r['temp_before_c']) if r['temp_after_c'] is not None and r['temp_before_c'] is not None else None
        flags = []
        for side in ('right', 'left'):
            x = row[side]
            if x['reach_s'] is None:
                flags.append(f'{side}: never got within {REACH_TOL_DEG} deg of the target (stopped short: tight / weak / blocked?)')
            if x['hold_error_deg'] is not None and abs(x['hold_error_deg']) > 1.5:
                flags.append(f"{side}: holds {x['hold_error_deg']:+.1f} deg off the target")
            if x['overshoot_deg'] is not None and x['overshoot_deg'] > 1.5:
                flags.append(f"{side}: overshoots {x['overshoot_deg']:.1f} deg (loose / play?)")
            if x['hold_wobble_deg'] is not None and x['hold_wobble_deg'] > 1.5:
                flags.append(f"{side}: wobbles {x['hold_wobble_deg']:.1f} deg while holding (loose / play?)")
        a, b = row['right'], row['left']
        if a['hold_error_deg'] is not None and b['hold_error_deg'] is not None and abs(a['hold_error_deg'] - b['hold_error_deg']) > 1.0:
            flags.append(f"left / right hold error differ by {abs(a['hold_error_deg'] - b['hold_error_deg']):.1f} deg")
        if a['reach_s'] and b['reach_s'] and max(a['reach_s'], b['reach_s']) > 1.4 * min(a['reach_s'], b['reach_s']):
            flags.append(f"left / right reach time {b['reach_s']:.2f} vs {a['reach_s']:.2f} s")
        if a['lag_max_deg'] is not None and b['lag_max_deg'] is not None and abs(a['lag_max_deg'] - b['lag_max_deg']) > 1.5:
            flags.append(f"left / right lag {b['lag_max_deg']:.1f} vs {a['lag_max_deg']:.1f} deg")
        row['flags'] = flags
        out.append(row)
        f = lambda v, fmt: ('  n/a' if v is None else format(v, fmt))  # noqa: E731
        lines.append(f"{kind:9s} | reach R {f(a['reach_s'], '5.2f')} L {f(b['reach_s'], '5.2f')} s | lag R {f(a['lag_max_deg'], '4.1f')} L {f(b['lag_max_deg'], '4.1f')} deg | "
                     f"hold err R {f(a['hold_error_deg'], '+5.1f')} L {f(b['hold_error_deg'], '+5.1f')} deg | overshoot R {f(a['overshoot_deg'], '4.1f')} L {f(b['overshoot_deg'], '4.1f')} | "
                     f"supply dip R {f(a['supply_dip_v'], '4.2f')} L {f(b['supply_dip_v'], '4.2f')} V" + ('' if not flags else '\n            CHECK: ' + '; '.join(flags)))
    return out, lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--enable-motion', action='store_true')
    ap.add_argument('--fake', action='store_true', help='simulated bus (no hardware), no Enter needed')
    ap.add_argument('--auto', action='store_true', help='do not wait for Enter (tests run back to back)')
    ap.add_argument('--roll-deg', type=float, default=20.0)
    ap.add_argument('--pitch-deg', type=float, default=20.0)
    ap.add_argument('--knee-deg', type=float, default=20.0)
    ap.add_argument('--ankle-deg', type=float, default=10.0)
    ap.add_argument('--speed-dps', type=float, default=10.0, help='ramp speed of each test move (max 30)')
    ap.add_argument('--hold-s', type=float, default=1.5)
    ap.add_argument('--wait-max-s', type=float, default=300.0, help='longest wait for Enter (holding home) before torque off')
    ap.add_argument('--only', nargs='*', help='run only these tests, by number 1..8')
    args = ap.parse_args()
    args.speed_dps = min(args.speed_dps, MT.MAX_SPEED_DPS)
    for k in ('roll_deg', 'pitch_deg', 'knee_deg', 'ankle_deg'):
        setattr(args, k, min(abs(getattr(args, k)), 25.0))
    args.fake_blocked, args.fake_limp = None, False
    sizes = {'roll': args.roll_deg, 'pitch': args.pitch_deg, 'knee': args.knee_deg, 'ankle': args.ankle_deg}
    r = JointCheck(args)
    r.log['mode'] = 'joint_check'
    r.log['args'] = vars(args)
    results, code = [], 0
    try:
        install_stop_handlers(lambda why: r.stop(why) if r.armed else None)
        q0 = r.precheck()
        from bluebot_deploy.homing import execute_home, plan_home
        plan = plan_home(r, 15.0)
        sel = [int(x) for x in (args.only or range(1, 9))]
        print('\nPLAN (robot SUSPENDED, feet clear): safe homing, then hold home; for each test press Enter: one joint moves out and back, '
              'the others hold home:')
        for n, (label, name, sign, key) in enumerate(TESTS, 1):
            if n in sel:
                print(f'   {n}. {label} {sizes[key]:.0f} deg')
        print('   then home, TORQUE OFF. Type q + Enter at any prompt to stop.')
        if not r.authorize():
            return
        r.wd = Watchdog(lambda: r.stop(r.wd.reason or 'watchdog'), timeout_s=0.6)
        allj = list(range(8))
        execute_home(r, plan)
        print('HOME reached and holding.')
        for n, (label, name, sign, key) in enumerate(TESTS, 1):
            if n not in sel:
                continue
            if not r.hold_until_enter(f'\nPress Enter for test {n}/8: {label} {sizes[key]:.0f} deg (q = stop) ', allj):
                print('stopped by operator')
                break
            results.append(r.one_test(label, name, sign, sizes[key], allj))
        r.stream_track(allj, lambda t: r.home, 1.0, 0)
        r.log['results'] = results
        cmp_, lines = compare(results)
        r.log['comparison'] = cmp_
        print('\nLEFT vs RIGHT (out move; hold error - = stopped short):')
        for ln in lines:
            print('  ' + ln)
        if not any(c['flags'] for c in cmp_):
            print('  no joint stands out (all within the thresholds)')
    except (RuntimeError, PermissionError, KeyboardInterrupt) as e:
        print(f'STOPPED: {e}')
        r.log['events'].append({'event': 'STOPPED', 'reason': str(e)})
        r.log['results'] = results
        code = 1
    finally:
        if r.armed:
            r.stop('end of run')
        if r.wd:
            r.wd.close()
        out = HERE / 'logs' / f'joint_check_{time.strftime("%Y%m%d_%H%M%S")}.json'
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps(r.log, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)) + '\n')
        print(f'log: {out}')
        r.bus.close()
    sys.exit(code)


if __name__ == '__main__':
    main()
