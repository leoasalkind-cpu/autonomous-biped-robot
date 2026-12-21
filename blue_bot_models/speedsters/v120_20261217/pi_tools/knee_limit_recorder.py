#!/usr/bin/env python3
"""READ-ONLY knee limit recorder with a live screen (left knee = servo ID 6, right knee = servo ID 2, read from the deployed
calibration). Sends ZERO motion commands. 12-17: the user wants the REAL maximum bend of each knee (the deployed limit 67.7 deg was
set conservatively) before teacher A7 / V122 (knee to ~86 deg in simulation) can be tried on the robot.

    cd ~/bluebot_walk_v13_ism330 && python3 knee_limit_recorder.py

Bus access, exactly as ankle_clearance_recorder.py: the existing exclusive ServoReader (one owner of the servo bus; refuses to start if
the launcher / dashboard holds it). Its write guard is REPLACED by a stricter TransmitGuard that accepts only the position / voltage /
temperature read requests and the torque-state READ (cmd 32). No move, stop, torque-write or configuration frame can be sent.
Torque of all 8 servos is read back at the start, after every recording and before saving: any servo ON or not answering -> exit,
nothing saved.

Live screen (both knees, ~15 reads per second each): the angle now, the most bent and the straightest seen, the recorded bend limit,
the deployed limits and where the servo's own command range ends. Angles are the deployed calibrated conversion
(bluebot_deploy.servo_map.ServoMap, the policy's convention: the same numbers as the Pi's knee limits, 0 to 67.7 deg today).
Keys:  L / R  record the LEFT / RIGHT knee bend limit (hold the knee fully bent and still; endpoint = median of fresh reads taken after
              the key; recording again replaces it, every recording is kept in the file)
       C      clear the 'seen' values          S  save and quit          Q  quit without saving (Ctrl+C too)
Output: logs/knee_limits/knee_limits_<date>_<time>.json (all samples, recordings, torque checks, the deployed limits read only, and a
proposed usable bend limit = recorded - margin, never past the servo's command range). The deployed configuration is only read.
"""
import argparse
import hashlib
import json
import math
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from bluebot_deploy.hardware_pi import ALLOWED_FRAMES as POSITION_READ_FRAMES  # noqa: E402
from bluebot_deploy.hardware_pi import ServoReader  # noqa: E402
from bluebot_deploy.motion_gate import TransmitGuard  # noqa: E402
from bluebot_deploy.servo_map import ServoMap  # noqa: E402

TORQUE_READ = 32
ALL_IDS = tuple(range(1, 9))
SIDES = ('left', 'right')
FRESH_READS = 5
FRESH_MIN_OK = 3
SERVO_RANGE = (0, 1000)                                    # Hiwonder bus servo position command range (counts)


def torque_read_frame(sid):
    body = bytes([sid, 3, TORQUE_READ])
    return b'\x55\x55' + body + bytes([(~sum(body)) & 0xFF])


ALLOWED = set(POSITION_READ_FRAMES) | {torque_read_frame(i) for i in ALL_IDS}


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class Recorder:
    def __init__(self, args, raw=None):
        self.args = args
        self.cfg_path = HERE / 'artifacts' / 'deploy_config.json'
        self.cfg = json.loads(self.cfg_path.read_text())
        self.hw = json.loads((HERE / 'hardware_config.json').read_text())
        self.sm = ServoMap(self.cfg)
        order = list(self.cfg['joint_order_physical'])
        self.knee = {}
        for side in SIDES:
            idx = order.index(f'{side}_knee')
            self.knee[side] = (int(self.cfg['servos'][idx]['servo_id']), idx)
        bus = self.hw['servo_bus']
        try:
            self.reader = ServoReader(bus['port'], bus['baud'], bus['timeout_s'], flush=bus.get('flush_after_write', False), raw=raw)
        except Exception as e:                                      # noqa: BLE001
            raise SystemExit(f'cannot open the servo bus exclusively ({e}): is the launcher, dashboard or another tool using it? Nothing recorded.')
        self.reader.bus = TransmitGuard(self.reader.raw, allow=lambda f: f in ALLOWED)   # read requests + torque READ only
        self.lock = threading.Lock()
        self.torque_checks = []
        self.recordings = []
        self.samples = {s: [] for s in SIDES}
        self.live = {s: {'deg': None, 'counts': None, 'max': None, 'min': None, 'fail': 0, 't': None} for s in SIDES}
        self.cleared_at = []
        self._stop = threading.Event()
        self._th = None

    # ------------------------------------------------------------------ bus (read only)
    def counts(self, sid):
        with self.lock:
            return self.reader.position_counts(sid)

    def torque_state(self, sid):
        """True = torque ON, False = OFF, None = no valid reply."""
        with self.lock:
            bus = self.reader.bus
            try:
                bus.reset_input_buffer()
                bus.write(torque_read_frame(sid))
                if self.reader.flush_after_write:
                    bus.flush()
                r = bus.read(7)
            except PermissionError:
                raise
            except Exception:                                       # noqa: BLE001
                return None
        if len(r) != 7 or r[:2] != b'\x55\x55' or r[2] != sid or r[3] != 4 or r[4] != TORQUE_READ or sum(r[2:]) % 256 != 255:
            return None
        return r[5] == 1

    def verify_torque_off(self, when):
        st = {}
        for sid in ALL_IDS:
            v = self.torque_state(sid)
            if v is None:                                           # one retry for a dropped reply
                v = self.torque_state(sid)
            st[sid] = v
        rec = {'when': when, 't_unix': time.time(), 'torque_on': {str(k): v for k, v in st.items()}}
        self.torque_checks.append(rec)
        on = [k for k, v in st.items() if v is True]
        unk = [k for k, v in st.items() if v is None]
        if on or unk:
            msg = (f'torque ON on servo(s) {on}' if on else '') + ('; ' if on and unk else '') + (f'torque state NOT VERIFIED for servo(s) {unk}' if unk else '')
            raise SystemExit(f'ABORT ({when}): {msg}. Turn servo torque off (or check the bus) and start again. Nothing saved.')
        return rec

    def deg(self, idx, counts):
        c = np.array(self.sm.neutral, float)
        c[idx] = counts
        return math.degrees(float(self.sm.counts_to_rad(c)[idx]))

    # ------------------------------------------------------------------ live sampling
    def _sampler(self):
        while not self._stop.is_set():
            for side in SIDES:
                sid, idx = self.knee[side]
                L = self.live[side]
                try:
                    c = int(self.counts(sid))
                    d = self.deg(idx, c)
                    t = time.time()
                    self.samples[side].append([round(t, 4), c, round(d, 3)])
                    L['deg'], L['counts'], L['t'] = d, c, t
                    L['max'] = d if L['max'] is None else max(L['max'], d)
                    L['min'] = d if L['min'] is None else min(L['min'], d)
                except (OSError, RuntimeError):
                    self.samples[side].append([round(time.time(), 4), None, None])
                    L['fail'] += 1
            time.sleep(self.args.sample_s)

    def start(self):
        self.verify_torque_off('start')
        self._th = threading.Thread(target=self._sampler, daemon=True)
        self._th.start()

    def stop(self):
        self._stop.set()
        if self._th is not None:
            self._th.join(timeout=1.0)

    def clear_seen(self):
        for side in SIDES:
            self.live[side]['max'] = self.live[side]['min'] = None
        self.cleared_at.append(round(time.time(), 4))

    # ------------------------------------------------------------------ one recording
    def fresh_endpoint(self, sid, idx):
        t_key = time.time()
        reads = []
        for _ in range(FRESH_READS):
            try:
                c = int(self.counts(sid))                            # requested after the key = fresh
                reads.append({'t_unix': round(time.time(), 4), 'counts': c})
            except (OSError, RuntimeError) as e:
                reads.append({'t_unix': round(time.time(), 4), 'counts': None, 'error': str(e)})
            time.sleep(0.01)
        ok = [r['counts'] for r in reads if r['counts'] is not None]
        if len(ok) < FRESH_MIN_OK:
            return {'t_key_unix': round(t_key, 4), 'fresh_reads': reads, 'ok': False,
                    'error': f'only {len(ok)} of {FRESH_READS} fresh position reads answered (need {FRESH_MIN_OK})'}
        med = int(np.median(ok))
        return {'t_key_unix': round(t_key, 4), 'fresh_reads': reads, 'ok': True, 'counts': med, 'deg': round(self.deg(idx, med), 3),
                'fresh_spread_counts': int(max(ok) - min(ok)), 'fresh_spread_deg': round((max(ok) - min(ok)) * self.sm.dpc, 3)}

    def mark(self, side):
        sid, idx = self.knee[side]
        end = self.fresh_endpoint(sid, idx)
        L = self.live[side]
        rec = {'n': len(self.recordings) + 1, 'side': side, 'servo_id': sid, 'what': 'bend limit (knee fully bent by hand, held still)',
               'endpoint': ({k: end[k] for k in ('counts', 'deg', 'fresh_spread_counts', 'fresh_spread_deg')} if end['ok'] else None),
               'endpoint_capture': end, 'most_bent_seen_deg': L['max'], 'straightest_seen_deg': L['min'],
               'outside_servo_range': bool(end['ok'] and not (SERVO_RANGE[0] <= end['counts'] <= SERVO_RANGE[1])),
               'status': 'ok' if end['ok'] else 'FAILED'}
        self.recordings.append(rec)
        self.verify_torque_off(f'after recording {rec["n"]} ({side} knee)')
        return rec

    def latest(self, side):
        r = [x for x in self.recordings if x['side'] == side and x['status'] == 'ok']
        return r[-1] if r else None

    # ------------------------------------------------------------------ limits, proposal, file
    def configured(self, side):
        sid, idx = self.knee[side]
        i = list(self.sm.ids).index(sid)
        cfg = self.cfg
        servo_end = sorted(round(self.deg(idx, c), 3) for c in SERVO_RANGE)
        return {'training_limits_deg': [round(math.degrees(x), 3) for x in cfg['training_limits_rad'][idx]],
                'controller_limits_deg': [round(math.degrees(x), 3) for x in cfg.get('controller_limits_rad', cfg['training_limits_rad'])[idx]],
                'permitted_counts': [int(x) for x in self.sm.perm_counts[i]], 'permitted_deg': sorted(round(self.deg(idx, c), 3) for c in self.sm.perm_counts[i]),
                'raw_limit_counts': [int(x) for x in self.sm.raw_counts[i]], 'raw_limit_deg': sorted(round(self.deg(idx, c), 3) for c in self.sm.raw_counts[i]),
                'servo_command_range_counts': list(SERVO_RANGE), 'servo_command_range_deg': servo_end,
                'home_deg': round(math.degrees(cfg['home_rad'][idx]), 3), 'neutral_counts': float(self.sm.neutral[i]),
                'direction_sign': float(self.sm.sign[i]), 'note': 'existing deployed limits, read only (unchanged)'}

    def propose(self, side):
        r = self.latest(side)
        lim = self.configured(side)
        if r is None:
            return {'valid': False, 'reason': 'no successful recording for this knee'}
        e = r['endpoint']['deg']
        home = lim['home_deg']
        bend_sign = 1.0 if e >= home else -1.0                  # bend direction as measured (not assumed)
        m = self.args.margin_deg
        with_margin = e - bend_sign * m
        end_range = max(lim['servo_command_range_deg']) if bend_sign > 0 else min(lim['servo_command_range_deg'])
        usable = min(with_margin, end_range) if bend_sign > 0 else max(with_margin, end_range)
        cur = lim['training_limits_deg'][1] if bend_sign > 0 else lim['training_limits_deg'][0]
        return {'valid': True, 'basis': 'latest successful recording of this knee (single measurement)', 'recorded_bend_deg': e,
                'bend_direction': 'larger angle' if bend_sign > 0 else 'smaller angle', 'margin_deg': m,
                'proposed_usable_bend_deg': round(usable, 3), 'proposed_usable_bend_rad': round(math.radians(usable), 6),
                'binding': 'servo command range' if usable != with_margin else 'recorded - margin',
                'deployed_bend_limit_deg': cur, 'gain_over_deployed_deg': round(bend_sign * (usable - cur), 3),
                'note': 'a PROPOSAL for the user; nothing on the Pi is changed by this tool'}

    def save(self):
        self.verify_torque_off('before saving')
        outd = Path(self.args.out_dir) if self.args.out_dir else HERE / 'logs' / 'knee_limits'
        outd.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime('%Y%m%d_%H%M%S')
        doc = {'tool': 'knee_limit_recorder.py (read-only, live screen)', 'tool_sha256': sha256(__file__), 'recorded': time.strftime('%Y-%m-%dT%H:%M:%S'),
               'conditions': {'torque': 'off (read back)', 'moved_by': 'hand', 'operator_declared': True},
               'calibration': {'degrees_per_count': self.sm.dpc, 'deploy_config': str(self.cfg_path), 'deploy_config_sha256': sha256(self.cfg_path),
                               'sign': 'the deployed calibration (MJCF / policy convention); not reinterpreted'},
               'knees': {}, 'recordings': self.recordings, 'torque_checks': self.torque_checks, 'seen_cleared_at_unix': self.cleared_at,
               'deployed_configuration_changed': False}
        for side in SIDES:
            sid, idx = self.knee[side]
            i = list(self.sm.ids).index(sid)
            good = [s for s in self.samples[side] if s[1] is not None]
            doc['knees'][side] = {'servo_id': sid, 'physical_joint': self.sm.names[i], 'mjcf_joint': self.cfg['servos'][i]['mjcf_joint'],
                                  'physical_index': idx, 'latest_recording': self.latest(side), 'configured_limits': self.configured(side),
                                  'proposal': self.propose(side), 'range_seen_whole_session_deg': [min(s[2] for s in good), max(s[2] for s in good)] if good else None,
                                  'samples_columns': ['t_unix', 'counts', 'deg'], 'samples': self.samples[side],
                                  'failed_reads': len(self.samples[side]) - len(good)}
        p = outd / f'knee_limits_{stamp}.json'
        p.write_text(json.dumps(doc, indent=1))
        return p, doc


# ---------------------------------------------------------------------- live screen
def _fmt(x, w=8):
    return f'{x:+{w}.1f}' if x is not None else ' ' * (w - 2) + '--'


def ui(stdscr, rec, a):
    import curses
    curses.curs_set(0)
    stdscr.nodelay(True)
    stdscr.timeout(100)
    try:
        curses.start_color()
        curses.use_default_colors()
        curses.init_pair(1, curses.COLOR_GREEN, -1)
        curses.init_pair(2, curses.COLOR_YELLOW, -1)
        curses.init_pair(3, curses.COLOR_RED, -1)
        G, Y, Rd = curses.color_pair(1), curses.color_pair(2), curses.color_pair(3)
    except curses.error:
        G = Y = Rd = 0
    msg, msg_attr = 'Torque read back: all 8 servos OFF. Bend ONE knee at a time.', G
    lims = {s: rec.configured(s) for s in SIDES}
    while True:
        stdscr.erase()
        H, W = stdscr.getmaxyx()

        def put(y, x, s, attr=0):
            if 0 <= y < H - 1 and x < W - 1:
                try:
                    stdscr.addstr(y, x, s[:max(0, W - 1 - x)], attr)
                except curses.error:
                    pass
        put(0, 0, 'BLUE BOT KNEE LIMIT RECORDER   read only: no servo can move (reads + torque-state reads only)', curses.A_BOLD)
        put(1, 0, f"torque OFF verified {time.strftime('%H:%M:%S', time.localtime(rec.torque_checks[-1]['t_unix']))}"
                  f"   angles in the Pi's own convention (today's knee limit {lims['left']['training_limits_deg'][1]:.1f} deg)")
        cx = (2, 34, 60)
        put(3, cx[1], 'LEFT KNEE (servo %d)' % rec.knee['left'][0], curses.A_BOLD)
        put(3, cx[2], 'RIGHT KNEE (servo %d)' % rec.knee['right'][0], curses.A_BOLD)
        rows = (('angle now (deg)', lambda s: _fmt(rec.live[s]['deg'])),
                ('most bent seen (deg)', lambda s: _fmt(rec.live[s]['max'])),
                ('straightest seen (deg)', lambda s: _fmt(rec.live[s]['min'])),
                ('RECORDED bend limit (deg)', lambda s: _fmt(rec.latest(s)['endpoint']['deg']) if rec.latest(s) else '      --  (press %s)' % s[0].upper()),
                ('Pi limit today (deg)', lambda s: _fmt(lims[s]['training_limits_deg'][1])),
                ('permitted counts end (deg)', lambda s: _fmt(lims[s]['permitted_deg'][1])),
                ('servo command range end (deg)', lambda s: _fmt(lims[s]['servo_command_range_deg'][1])),
                ('failed reads', lambda s: f"{rec.live[s]['fail']:8d}"))
        for k, (lab, f) in enumerate(rows):
            y = 5 + k
            put(y, cx[0], lab, curses.A_BOLD if k in (0, 3) else 0)
            for s, x in zip(SIDES, cx[1:]):
                attr = 0
                if k == 0 and rec.live[s]['deg'] is not None and rec.live[s]['deg'] > lims[s]['training_limits_deg'][1]:
                    attr = Y                                         # past today's limit: shown in yellow
                if k == 3 and rec.latest(s):
                    attr = G | curses.A_BOLD
                put(y, x, f(s), attr)
        # bars: 0 .. 130 deg
        for j, s in enumerate(SIDES):
            y = 14 + j
            d = rec.live[s]['deg']
            bw = max(10, min(60, W - 24))
            lo_, hi_ = -10.0, 130.0
            pos = lambda v: int(round((min(max(v, lo_), hi_) - lo_) / (hi_ - lo_) * (bw - 1)))   # noqa: E731
            bar = ['-'] * bw
            bar[pos(lims[s]['training_limits_deg'][1])] = '|'
            if rec.latest(s):
                bar[pos(rec.latest(s)['endpoint']['deg'])] = 'R'
            if d is not None:
                bar[pos(d)] = '#'
            put(y, 2, f"{s.upper():5s} [{''.join(bar)}]  -10..130 deg   | = Pi limit today, R = recorded, # = now")
        put(17, 0, 'HOW: robot supported, servo torque OFF. Bend ONE knee slowly by hand until it stops (parts touch or a cable tightens).')
        put(18, 0, '     Do not force it. Hold it there, still, and press the key:')
        put(20, 2, 'L = record LEFT knee bend limit    R = record RIGHT knee bend limit    (again = replace; all kept in the file)', curses.A_BOLD)
        put(21, 2, 'C = clear the "seen" values        S = save and quit                    Q = quit without saving')
        put(23, 0, msg, msg_attr)
        stdscr.refresh()
        ch = stdscr.getch()
        if ch in (-1, curses.KEY_RESIZE):
            continue
        k = chr(ch).lower() if 0 <= ch < 256 else ''
        if k in ('l', 'r'):
            side = 'left' if k == 'l' else 'right'
            put(23, 0, ' ' * (W - 2))
            put(23, 0, f'recording the {side.upper()} knee: hold still ...', Y)
            stdscr.refresh()
            r = rec.mark(side)
            if r['status'] == 'ok':
                e = r['endpoint']
                msg, msg_attr = (f"{side.upper()} knee bend limit RECORDED: {e['deg']:+.1f} deg ({e['counts']} counts, fresh reads spread "
                                 f"{e['fresh_spread_deg']:.1f} deg)" + ('  WARNING: outside the servo command range' if r['outside_servo_range'] else '')), G
            else:
                msg, msg_attr = f"{side.upper()} knee recording FAILED: {r['endpoint_capture']['error']}. Try again.", Rd
        elif k == 'c':
            rec.clear_seen()
            msg, msg_attr = 'cleared the "seen" values.', G
        elif k == 's':
            if not rec.recordings:
                msg, msg_attr = 'nothing recorded yet: press L or R first (or Q to quit without saving).', Y
                continue
            return 'save'
        elif k == 'q':
            return 'quit'


def main(argv=None, raw=None, keys=None):
    ap = argparse.ArgumentParser(description='read-only knee limit recorder with a live screen (bend each knee by hand, torque off)')
    ap.add_argument('--margin-deg', type=float, default=3.0, help='margin below the recorded bend for the proposed limit (default 3.0 deg)')
    ap.add_argument('--sample-s', type=float, default=0.03, help='pause between read rounds')
    ap.add_argument('--out-dir', default=None, help=argparse.SUPPRESS)                   # tests only
    a = ap.parse_args(argv)
    rec = Recorder(a, raw=raw)
    path = doc = None
    try:
        rec.start()
        if keys is not None:                                        # tests: scripted (side or 'save' / 'quit'), no screen
            what = 'quit'
            for k in keys:
                if callable(k):
                    k(rec)
                elif k in SIDES:
                    rec.mark(k)
                else:
                    what = k
                    break
        else:
            import curses
            what = curses.wrapper(ui, rec, a)
        rec.stop()
        if what == 'save':
            path, doc = rec.save()
    except KeyboardInterrupt:
        rec.stop()
        print('\nAborted by Ctrl+C: nothing saved.')
        return 1
    finally:
        rec.stop()
        try:
            rec.reader.close()
        except Exception:                                           # noqa: BLE001
            pass
    if path is None:
        print('Quit without saving. The deployed configuration was not changed (read only).')
        return 0
    print(f'\nSAVED: {path}')
    for side in SIDES:
        k = doc['knees'][side]
        p = k['proposal']
        r = k['latest_recording']
        if p.get('valid'):
            print(f"  {side.upper()} knee (servo {k['servo_id']}): recorded bend limit {r['endpoint']['deg']:+.1f} deg -> proposed usable "
                  f"{p['proposed_usable_bend_deg']:+.1f} deg (margin {p['margin_deg']:.1f}; binding: {p['binding']}); Pi limit today "
                  f"{p['deployed_bend_limit_deg']:+.1f} deg")
        else:
            print(f"  {side.upper()} knee (servo {k['servo_id']}): not recorded")
    failed = [x for x in doc['recordings'] if x['status'] != 'ok']
    if failed:
        print(f'  {len(failed)} recording(s) FAILED (kept in the file without an endpoint)')
    print('The deployed configuration was not changed (read only). Send this file to the Mac.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
