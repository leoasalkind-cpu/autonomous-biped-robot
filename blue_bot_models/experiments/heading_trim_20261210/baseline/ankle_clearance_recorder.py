#!/usr/bin/env python3
"""READ-ONLY ankle-clearance recorder (left ankle = servo ID 5, right ankle = servo ID 1). Sends ZERO motion commands.

    cd ~/bluebot_walk_v13_ism330 && python3 ankle_clearance_recorder.py

Bus access: the existing exclusive ServoReader (one owner of the servo bus; refuses to start if the launcher / dashboard holds it). Its write
guard is REPLACED by a stricter TransmitGuard that accepts exactly two kinds of frame: the existing position / voltage / temperature read
requests and the torque-state READ (SERVO_LOAD_OR_UNLOAD_READ, cmd 32). No move, stop, torque-write or configuration frame can be sent.
Angles: the deployed calibrated conversion (bluebot_deploy.servo_map.ServoMap from artifacts/deploy_config.json); the encoder sign is kept as
measured (no assumption about which way an angle moves).

Physical labels: FORWARD = lift the toes toward the front shin cover. BACK = point the toes away from the front shin cover.
Four guided recordings, in this order: LEFT FOOT BACK, LEFT FOOT FORWARD, RIGHT FOOT BACK, RIGHT FOOT FORWARD. For each (two Enters):
  Enter 1 (foot in a comfortable middle position): recording starts - timestamped raw encoder counts and calibrated angles of that ankle.
  Enter 2 (holding still at the last position with visible clearance): the endpoint = median of fresh position reads taken after this Enter;
          the recording ends and one summary is printed (start angle, endpoint angle, sample count). Recording is paused until the next Enter 1.
Only the current instruction is shown. Torque state of all 8 servos: read back before the first recording, after every recording, and at the
end; any servo ON or not answering -> exit without saving. If the fresh endpoint reads fail, that recording is reported as FAILED (by name) and
saved with no endpoint. Output: two JSON files (one per ankle, each with its BACK and FORWARD recording) in logs/ankle_clearance/. Each
endpoint is a SINGLE measurement (no repeat, so no repeatability estimate). The deployed configuration is only read, never changed.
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
ANKLES = {'left': (5, 3), 'right': (1, 7)}                 # side -> (servo id, physical-order index)
DESCRIBE = {'back': 'point the toes away from the front shin cover', 'forward': 'lift the toes toward the front shin cover'}
SEQUENCE = (('left', 'back'), ('left', 'forward'), ('right', 'back'), ('right', 'forward'))
FRESH_READS = 5
FRESH_MIN_OK = 3                                           # at least this many of the fresh reads must answer


def torque_read_frame(sid):
    body = bytes([sid, 3, TORQUE_READ])
    return b'\x55\x55' + body + bytes([(~sum(body)) & 0xFF])


ALLOWED = set(POSITION_READ_FRAMES) | {torque_read_frame(i) for i in ALL_IDS}


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class Recorder:
    def __init__(self, args, raw=None, out=None, ask=input):
        self.args, self.ask = args, ask
        self.out = out or (lambda *a: print(*a, flush=True))
        self.cfg_path = HERE / 'artifacts' / 'deploy_config.json'
        self.cfg = json.loads(self.cfg_path.read_text())
        self.hw = json.loads((HERE / 'hardware_config.json').read_text())
        self.sm = ServoMap(self.cfg)
        bus = self.hw['servo_bus']
        try:
            self.reader = ServoReader(bus['port'], bus['baud'], bus['timeout_s'], flush=bus.get('flush_after_write', False), raw=raw)
        except Exception as e:                                      # noqa: BLE001
            raise SystemExit(f'cannot open the servo bus exclusively ({e}): is the launcher, dashboard or another tool using it? Nothing recorded.')
        self.reader.bus = TransmitGuard(self.reader.raw, allow=lambda f: f in ALLOWED)   # read requests + torque READ only
        self.lock = threading.Lock()
        self.torque_checks = []
        self.recordings = []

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

    # ------------------------------------------------------------------ one recording
    def _sampler(self, sid, idx, samples, stop):
        while not stop.is_set():
            try:
                c = self.counts(sid)
                samples.append([round(time.time(), 4), int(c), round(self.deg(idx, c), 3)])
            except (OSError, RuntimeError):
                samples.append([round(time.time(), 4), None, None])       # failed read kept visible
            time.sleep(self.args.sample_s)

    def fresh_endpoint(self, sid, idx):
        t_enter = time.time()
        reads = []
        for _ in range(FRESH_READS):
            try:
                c = int(self.counts(sid))                            # requested after the Enter = fresh
                reads.append({'t_unix': round(time.time(), 4), 'counts': c})
            except (OSError, RuntimeError) as e:
                reads.append({'t_unix': round(time.time(), 4), 'counts': None, 'error': str(e)})
            time.sleep(0.01)
        ok = [r['counts'] for r in reads if r['counts'] is not None]
        if len(ok) < FRESH_MIN_OK:
            return {'t_enter_unix': round(t_enter, 4), 'fresh_reads': reads, 'ok': False,
                    'error': f'only {len(ok)} of {FRESH_READS} fresh position reads answered (need {FRESH_MIN_OK})'}
        med = int(np.median(ok))
        return {'t_enter_unix': round(t_enter, 4), 'fresh_reads': reads, 'ok': True, 'counts': med, 'deg': round(self.deg(idx, med), 3),
                'fresh_spread_counts': int(max(ok) - min(ok)), 'fresh_spread_deg': round((max(ok) - min(ok)) * self.sm.dpc, 3)}

    def record(self, n, side, direction):
        sid, idx = ANKLES[side]
        label = f'{side.upper()} FOOT {direction.upper()}'
        self.ask(f'\n{n}/4  {label} ONLY — {DESCRIBE[direction]}. Start in a comfortable middle position. Press Enter when ready. ')
        samples, stop = [], threading.Event()
        t_start = time.time()
        th = threading.Thread(target=self._sampler, args=(sid, idx, samples, stop), daemon=True)
        th.start()
        if self.args.fake_hand is not None:
            self.args.fake_hand(side, direction, self)
        self.ask(f'RECORDING {label}. Move slowly. At the last position with visible clearance, hold still and press Enter to finish. ')
        end = self.fresh_endpoint(sid, idx)
        stop.set()
        th.join(timeout=1.0)
        t_end = time.time()
        good = [s for s in samples if s[1] is not None]
        rec = {'order': n, 'side': side, 'servo_id': sid, 'direction': direction, 'label': label, 'physical_meaning': DESCRIBE[direction],
               'started_unix': round(t_start, 4), 'ended_unix': round(t_end, 4), 'samples_columns': ['t_unix', 'counts', 'deg'], 'samples': samples,
               'sample_count': len(good), 'failed_reads_during_recording': len(samples) - len(good),
               'start': {'counts': good[0][1], 'deg': good[0][2]} if good else None,
               'endpoint': ({'counts': end['counts'], 'deg': end['deg'], 'source': 'median of fresh reads after the second Enter',
                             'fresh_spread_counts': end['fresh_spread_counts'], 'fresh_spread_deg': end['fresh_spread_deg'], 'measurement': 'single'}
                            if end['ok'] else None),
               'endpoint_capture': end, 'status': 'ok' if end['ok'] else 'FAILED'}
        rng = [min(s[2] for s in good), max(s[2] for s in good)] if good else None
        rec['range_seen_deg'] = rng
        self.recordings.append(rec)
        if end['ok']:
            self.out(f"   {label}: start {rec['start']['deg']:+.2f} deg, ENDPOINT {end['deg']:+.2f} deg ({end['counts']} counts; fresh reads spread "
                     f"{end['fresh_spread_counts']} counts), {rec['sample_count']} samples.")
        else:
            self.out(f"   RECORDING {label} FAILED: {end['error']}. It is saved without an endpoint.")
        self.verify_torque_off(f'after {label}')
        return rec

    def session(self):
        self.out('READ-ONLY ankle clearance recorder: no motion command can be sent (write guard: position / voltage / temperature reads and '
                 'the torque-state READ only).')
        self.out('Blue Bot supported, feet unloaded, both covers fitted, servo torque OFF. FORWARD = toes toward the front shin cover; '
                 'BACK = toes away from it. Ctrl+C aborts without saving.')
        self.verify_torque_off('start')
        self.out('Torque read back: all 8 servos OFF.')
        for n, (side, direction) in enumerate(SEQUENCE, 1):
            self.record(n, side, direction)
        self.verify_torque_off('end')

    # ------------------------------------------------------------------ limits, files
    def configured_limits(self, idx, sid):
        import bluebot_deploy.motor as M
        sm, cfg = self.sm, self.cfg
        i = list(sm.ids).index(sid)
        win = M.MotionWindows(sm).by_id[sid]
        return {'training_limits_deg': [round(math.degrees(x), 3) for x in cfg['training_limits_rad'][idx]],
                'controller_limits_deg': [round(math.degrees(x), 3) for x in cfg.get('controller_limits_rad', cfg['training_limits_rad'])[idx]],
                'motion_window_counts': list(win), 'motion_window_deg': sorted(round(self.deg(idx, c), 3) for c in win),
                'permitted_counts': [int(x) for x in sm.perm_counts[i]], 'permitted_deg': sorted(round(self.deg(idx, c), 3) for c in sm.perm_counts[i]),
                'raw_limit_counts': [int(x) for x in sm.raw_counts[i]], 'raw_limit_deg': sorted(round(self.deg(idx, c), 3) for c in sm.raw_counts[i]),
                'ankle_min_deg_constant': M.ANKLE_MIN_DEG, 'home_deg': round(math.degrees(cfg['home_rad'][idx]), 3),
                'note': 'existing deployed limits, read only (unchanged)'}

    def propose(self, recs, lim):
        m = self.args.margin_deg
        eps = {r['direction']: r['endpoint']['deg'] for r in recs if r['endpoint']}
        if len(eps) < 2:
            return {'valid': False, 'reason': 'needs both a FORWARD and a BACK endpoint', 'endpoints_deg': eps}
        low_dir = min(eps, key=eps.get)
        high_dir = max(eps, key=eps.get)
        lo_m, hi_m = eps[low_dir] + m, eps[high_dir] - m
        cl = {'measured+margin': lo_m, 'controller': lim['controller_limits_deg'][0], 'permitted': lim['permitted_deg'][0]}
        ch = {'measured-margin': hi_m, 'controller': lim['controller_limits_deg'][1], 'permitted': lim['permitted_deg'][1]}
        lo, hi = max(cl.values()), min(ch.values())
        return {'basis': 'SINGLE measurement per direction (no repeats, no repeatability estimate)', 'margin_deg': m,
                'lower_endpoint': low_dir, 'upper_endpoint': high_dir, 'measured_clearance_interval_deg': [eps[low_dir], eps[high_dir]],
                'with_margin_deg': [round(lo_m, 3), round(hi_m, 3)], 'proposed_usable_deg': [round(lo, 3), round(hi, 3)],
                'proposed_usable_rad': [round(math.radians(lo), 6), round(math.radians(hi), 6)],
                'binding_lower': max(cl, key=cl.get), 'binding_upper': min(ch, key=ch.get), 'valid': hi > lo, 'width_deg': round(hi - lo, 3),
                'rule': 'lower = lower-angle endpoint + margin, upper = upper-angle endpoint - margin (sign as measured), intersected with the controller '
                        'limits and the permitted counts'}

    def save(self):
        outd = Path(self.args.out_dir) if self.args.out_dir else HERE / 'logs' / 'ankle_clearance'
        outd.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime('%Y%m%d_%H%M%S')
        paths, summ = [], []
        for side, (sid, idx) in ANKLES.items():
            recs = [r for r in self.recordings if r['side'] == side]
            lim = self.configured_limits(idx, sid)
            prop = self.propose(recs, lim)
            i = list(self.sm.ids).index(sid)
            ep = {r['direction']: r['endpoint'] for r in recs}
            doc = {'tool': 'ankle_clearance_recorder.py (read-only, four guided recordings)', 'tool_sha256': sha256(__file__),
                   'recorded': time.strftime('%Y-%m-%dT%H:%M:%S'), 'side': side, 'servo_id': sid, 'physical_joint': self.sm.names[i],
                   'physical_index': idx, 'mjcf_joint': self.cfg['servos'][i]['mjcf_joint'],
                   'labels': {'forward': DESCRIBE['forward'], 'back': DESCRIBE['back']},
                   'conditions': {'supported': True, 'feet_unloaded': True, 'covers': 'both', 'torque': 'off (read back)', 'moved_by': 'hand', 'operator_declared': True},
                   'calibration': {'neutral_counts': float(self.sm.neutral[i]), 'direction_sign': float(self.sm.sign[i]), 'degrees_per_count': self.sm.dpc,
                                   'sign': 'as measured by the deployed calibration (MJCF convention); not reinterpreted',
                                   'deploy_config': str(self.cfg_path), 'deploy_config_sha256': sha256(self.cfg_path)},
                   'endpoints': {'forward_toes_toward_shin_cover': ep.get('forward'), 'back_toes_away_from_shin_cover': ep.get('back')},
                   'measurement': 'single measurement per direction',
                   'recordings': {r['direction']: r for r in recs}, 'configured_limits': lim, 'proposed_interval': prop,
                   'torque_checks': self.torque_checks, 'deployed_configuration_changed': False}
            p = outd / f'ankle_clearance_{side}_id{sid}_{stamp}.json'
            p.write_text(json.dumps(doc, indent=1))
            paths.append(p)
            f = lambda e: 'FAILED (no endpoint)' if e is None else f"{e['deg']:+.2f} deg ({e['counts']} counts)"   # noqa: E731
            line = f"{side.upper()} ankle (ID {sid}): FORWARD endpoint {f(ep.get('forward'))}, BACK endpoint {f(ep.get('back'))} - single measurements"
            if prop.get('valid'):
                line += (f"; proposed usable [{prop['proposed_usable_deg'][0]:+.2f}, {prop['proposed_usable_deg'][1]:+.2f}] deg (margin {prop['margin_deg']:.1f} deg; "
                         f"binding: lower {prop['binding_lower']}, upper {prop['binding_upper']}; controller limits {lim['controller_limits_deg']})")
            else:
                line += f"; no interval proposed ({prop.get('reason', 'empty interval')})"
            summ.append(line)
        return paths, summ


def main(argv=None, raw=None, ask=input):
    ap = argparse.ArgumentParser(description='read-only ankle clearance recorder: four guided recordings (IDs 5 left, 1 right)')
    ap.add_argument('--margin-deg', type=float, default=3.0, help='inward margin for the proposed interval (default 3.0 deg)')
    ap.add_argument('--sample-s', type=float, default=0.02, help='pause between samples while recording')
    ap.add_argument('--out-dir', default=None, help=argparse.SUPPRESS)                   # tests only
    a = ap.parse_args(argv)
    a.fake_hand = getattr(main, 'fake_hand', None)
    r = Recorder(a, raw=raw, ask=ask)
    try:
        r.session()
        paths, summ = r.save()
    except KeyboardInterrupt:
        print('\nAborted by Ctrl+C: nothing saved.')
        return 1
    finally:
        try:
            r.reader.close()
        except Exception:                                           # noqa: BLE001
            pass
    print('\nSAVED (2 files):')
    for p in paths:
        print(f'  {p}')
    print('SUMMARY:')
    for s in summ:
        print('  ' + s)
    failed = [x['label'] for x in r.recordings if x['status'] != 'ok']
    if failed:
        print('FAILED recordings (no endpoint): ' + ', '.join(failed))
    print('The deployed configuration was not changed (read only).')
    return 0


if __name__ == '__main__':
    sys.exit(main())
