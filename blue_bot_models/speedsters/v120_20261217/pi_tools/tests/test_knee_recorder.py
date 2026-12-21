#!/usr/bin/env python3
"""knee_limit_recorder.py on a SIMULATED servo bus (Mac or Pi; nothing moves, no hardware):
write guard (read requests + torque READ only); torque ON / unverifiable -> exit, nothing saved; recordings (fresh reads after the key,
re-recording replaces, all kept); proposal = recorded - margin, capped at the servo command range; a failed endpoint is saved as FAILED;
every frame on the bus a read request; the deployed configuration unchanged; the live screen itself in a pseudo-terminal (L, R, S keys).
    python3 tests/test_knee_recorder.py"""
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import knee_limit_recorder as K  # noqa: E402
from bluebot_deploy.fakes import FakeHiwonderPort  # noqa: E402
from bluebot_deploy.servo_map import ServoMap  # noqa: E402

CFG_P = HERE / 'artifacts' / 'deploy_config.json'
CFG = json.loads(CFG_P.read_text())
SM = ServoMap(CFG)
R = []
LK, RK = 6, 2                                              # expected servo IDs (left / right knee)


def check(name, ok, detail=''):
    R.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f': {detail}' if detail else ''), flush=True)


def counts_for(sid, deg):
    i = list(SM.ids).index(sid)
    return float(SM.neutral[i] + SM.sign[i] * deg / SM.dpc)


class Port(FakeHiwonderPort):
    pos_dead = set()

    def _frame(self, frame):
        if frame[4] == 28 and frame[2] in self.pos_dead:
            self.written.append(bytes(frame))
            self.pending = b''
            return len(frame)
        return super()._frame(frame)


def fake_port(**kw):
    home = {int(sid): counts_for(int(sid), math.degrees(CFG['home_rad'][i])) for i, sid in enumerate(SM.ids)}
    p = Port(home, txn_ms=0.3, flush_ms=0.0, **kw)
    p.pos_dead = set()
    return p


def bend(sid, deg, steps=8):
    def f(rec):
        p = rec.reader.raw
        c0 = p.counts[sid]
        for k in range(1, steps + 1):
            p.counts[sid] = c0 + (counts_for(sid, deg) - c0) * k / steps
            time.sleep(0.01)
        time.sleep(0.05)
    return f


def only_reads(port):
    return all(bytes(f) in K.ALLOWED for f in port.written)


def main():
    sha0 = K.sha256(CFG_P)
    args = type('a', (), {'sample_s': 0.005, 'margin_deg': 3.0, 'out_dir': None})()
    # 1 knee IDs from the calibration + guard
    port = fake_port()
    rec = K.Recorder(args, raw=port)
    import bluebot_deploy.motor as M
    blocked = []
    for f in (M.move_frame(6, 600, 100), M.unload_frame(2), M.stop_frame(6), M.frame(2, 31, b'\x01'), M.frame(6, 13, b'\x00')):
        try:
            rec.reader.bus.write(f)
            blocked.append(False)
        except PermissionError:
            blocked.append(True)
    check('knee servo IDs from the deployed calibration (left 6, right 2)', rec.knee['left'][0] == LK and rec.knee['right'][0] == RK, str(rec.knee))
    check('write guard blocks move / unload / stop / torque-write / other frames; position + torque READ work',
          all(blocked) and rec.counts(LK) is not None and rec.torque_state(LK) is False, f'blocked {blocked}')
    rec.reader.close()
    # 2 torque ON / unverifiable
    for name, mk, want in (('torque ON on servo 3', lambda: (lambda p: (p.loaded.add(3), p)[1])(fake_port()), 'torque ON on servo(s) [3]'),
                           ('torque not verifiable (servo 1 silent)', lambda: fake_port(dead_ids=(1,)), 'NOT VERIFIED for servo(s) [1]')):
        with tempfile.TemporaryDirectory() as td:
            try:
                K.main(['--sample-s', '0.005', '--out-dir', td], raw=mk(), keys=['left', 'save'])
                ok, msg = False, 'no exit'
            except SystemExit as e:
                ok, msg = want in str(e), str(e)
            check(f'{name} -> exit at the start, nothing saved', ok and not list(Path(td).glob('*')), msg[:100])
    # 3 full scripted session: left 105 -> recorded, re-recorded at 103 (replaces), right 95; then save
    with tempfile.TemporaryDirectory() as td:
        port = fake_port()
        rc = K.main(['--sample-s', '0.005', '--out-dir', td], raw=port,
                    keys=[bend(LK, 105.0), 'left', bend(LK, 103.0), 'left', bend(RK, 95.0), 'right', bend(LK, 40.0), 'save'])
        files = list(Path(td).glob('knee_limits_*.json'))
        doc = json.loads(files[0].read_text()) if files else {}
        kl, kr = doc.get('knees', {}).get('left', {}), doc.get('knees', {}).get('right', {})
        check('session saved one file, exit 0', rc == 0 and len(files) == 1)
        check('LEFT: latest recording replaces (103), both kept', len([r for r in doc['recordings'] if r['side'] == 'left']) == 2
              and abs(kl['latest_recording']['endpoint']['deg'] - 103.0) < 0.3, str(kl['latest_recording']['endpoint']))
        check('RIGHT recorded 95', abs(kr['latest_recording']['endpoint']['deg'] - 95.0) < 0.3)
        check('proposal = recorded - 3 deg margin (left 100, right 92), Pi limit today 67.7 reported',
              abs(kl['proposal']['proposed_usable_bend_deg'] - 100.0) < 0.3 and abs(kr['proposal']['proposed_usable_bend_deg'] - 92.0) < 0.3
              and abs(kl['proposal']['deployed_bend_limit_deg'] - 67.7) < 0.1, f"{kl['proposal']['proposed_usable_bend_deg']} / {kr['proposal']['proposed_usable_bend_deg']}")
        check('most bent seen tracked (left >= 105) and samples saved', kl['range_seen_whole_session_deg'][1] >= 104.7 and len(kl['samples']) > 20)
        check('torque read back at start, after each recording, before saving (5 checks)', len(doc['torque_checks']) == 5)
        check('every frame on the bus is a read request', only_reads(port), f'{len(port.written)} frames')
    # 4 past the servo command range (left: count 1000 = 112.6 deg) -> flagged, proposal capped
    with tempfile.TemporaryDirectory() as td:
        port = fake_port()
        K.main(['--sample-s', '0.005', '--out-dir', td], raw=port, keys=[bend(LK, 118.0), 'left', 'save'])
        doc = json.loads(next(Path(td).glob('*.json')).read_text())
        p = doc['knees']['left']['proposal']
        end = (1000 - SM.neutral[list(SM.ids).index(LK)]) * SM.dpc
        check('bend past the servo command range: flagged, proposal capped at the range end',
              doc['recordings'][0]['outside_servo_range'] and p['binding'] == 'servo command range' and abs(p['proposed_usable_bend_deg'] - end) < 0.01,
              f"{p['proposed_usable_bend_deg']} (range end {end:.2f})")
    # 5 failed endpoint reads -> FAILED recording, saved without endpoint
    with tempfile.TemporaryDirectory() as td:
        port = fake_port()

        def kill(rec):
            port.pos_dead.add(RK)
        rc = K.main(['--sample-s', '0.005', '--out-dir', td], raw=port, keys=[bend(LK, 90.0), 'left', kill, 'right', 'save'])
        doc = json.loads(next(Path(td).glob('*.json')).read_text())
        st = [(r['side'], r['status']) for r in doc['recordings']]
        check('a recording whose fresh reads fail is FAILED and kept without an endpoint', st == [('left', 'ok'), ('right', 'FAILED')]
              and doc['recordings'][1]['endpoint'] is None and not doc['knees']['right']['proposal']['valid'], str(st))
    # 6 live screen in a pseudo-terminal: L, R, S
    import pty
    import select
    with tempfile.TemporaryDirectory() as td:
        pid, fd = pty.fork()
        if pid == 0:
            os.environ['TERM'] = 'xterm-256color'
            port = fake_port()
            port.counts[LK] = counts_for(LK, 101.0)
            port.counts[RK] = counts_for(RK, 97.0)
            try:
                code = K.main(['--sample-s', '0.005', '--out-dir', td], raw=port)
            except BaseException:                               # noqa: BLE001
                import traceback
                traceback.print_exc()
                code = 3
            os._exit(code)
        out = b''

        def pump(t):
            nonlocal out
            t_end = time.time() + t
            while time.time() < t_end:
                r, _, _ = select.select([fd], [], [], 0.05)
                if r:
                    try:
                        out += os.read(fd, 65536)
                    except OSError:
                        return
        pump(1.5)
        for key in (b'l', b'r', b's'):
            os.write(fd, key)
            pump(0.8)
        pump(1.0)
        _, status = os.waitpid(pid, 0)
        files = list(Path(td).glob('*.json'))
        doc = json.loads(files[0].read_text()) if files else {}
        txt = out.decode('utf-8', 'replace')
        ok = (os.WEXITSTATUS(status) == 0 and len(files) == 1 and 'KNEE LIMIT RECORDER' in txt
              and abs(doc['knees']['left']['latest_recording']['endpoint']['deg'] - 101.0) < 0.3
              and abs(doc['knees']['right']['latest_recording']['endpoint']['deg'] - 97.0) < 0.3)
        check('live screen in a terminal: L, R, S record both knees and save', ok, f'exit {os.WEXITSTATUS(status)}, files {len(files)}'
              + ('' if ok else ' | ' + txt[-400:].replace('\n', ' ')))
    check('deployed configuration unchanged', K.sha256(CFG_P) == sha0)
    print(f'\n{sum(R)}/{len(R)} PASS')
    return 0 if all(R) else 1


if __name__ == '__main__':
    sys.exit(main())
