#!/usr/bin/env python3
"""ankle_clearance_recorder.py (four guided recordings) on a SIMULATED servo bus (Mac or Pi; nothing moves, no hardware):
write guard (read requests + torque READ only); torque ON / unverifiable -> exit, nothing saved; the eight prompts in order (only the current
instruction); recording only between each recording's two Enters; endpoint = position held at the second Enter (sign as measured, including an
ankle that moves the 'unusual' way); a recording whose fresh endpoint reads fail is named FAILED and saved without an endpoint; two files with
labeled single-measurement endpoints; every frame on the bus a read request.
    python3 tests/test_ankle_recorder.py"""
import json
import math
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import ankle_clearance_recorder as A  # noqa: E402
from bluebot_deploy.fakes import FakeHiwonderPort  # noqa: E402
from bluebot_deploy.servo_map import ServoMap  # noqa: E402

CFG = json.loads((HERE / 'artifacts' / 'deploy_config.json').read_text())
SM = ServoMap(CFG)
R = []


def check(name, ok, detail=''):
    R.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f': {detail}' if detail else ''), flush=True)


def counts_for(sid, deg):
    i = list(SM.ids).index(sid)
    return float(SM.neutral[i] + SM.sign[i] * deg / SM.dpc)


class Port(FakeHiwonderPort):
    """fake bus whose POSITION reads of chosen servos can be silenced (torque reads still answer)."""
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


def run(port, hand=None, out=None, ask=lambda prompt: ''):
    A.main.fake_hand = hand
    try:
        return A.main(['--sample-s', '0.005', '--out-dir', str(out)], raw=port, ask=ask)
    finally:
        A.main.fake_hand = None


# endpoints per (side, direction): the LEFT ankle deliberately moves 'the other way' (forward = larger angle) to check no sign assumption
ENDS = {('left', 'back'): -24.0, ('left', 'forward'): 15.0, ('right', 'back'): 16.0, ('right', 'forward'): -25.0}
MID = -12.0


def main():
    # 1 guard
    port = fake_port()
    rec = A.Recorder(type('a', (), {'sample_s': 0.01, 'margin_deg': 3.0, 'fake_hand': None, 'out_dir': None})(), raw=port)
    import bluebot_deploy.motor as M
    blocked = []
    for f in (M.move_frame(5, 600, 100), M.unload_frame(1), M.stop_frame(5), M.frame(1, 31, b'\x01'), M.frame(5, 13, b'\x00')):
        try:
            rec.reader.bus.write(f)
            blocked.append(False)
        except PermissionError:
            blocked.append(True)
    check('write guard blocks move / stop / torque-write / other frames; position reads and the torque READ work',
          all(blocked) and rec.counts(5) is not None and rec.torque_state(5) is False, f'blocked {blocked}')
    # 2 torque ON / 3 unverifiable
    for name, mk, want in (('torque ON on servo 3', lambda: (lambda p: (p.loaded.add(3), p)[1])(fake_port()), 'torque ON on servo(s) [3]'),
                           ('torque not verifiable (servo 1 silent)', lambda: fake_port(dead_ids=(1,)), 'NOT VERIFIED for servo(s) [1]')):
        with tempfile.TemporaryDirectory() as td:
            prompts = []
            try:
                run(mk(), out=td, ask=lambda p: prompts.append(p))
                ok, msg = False, 'no exit'
            except SystemExit as e:
                ok, msg = want in str(e), str(e)
            check(f'{name} -> exit before any recording, nothing saved', ok and not prompts and not list(Path(td).glob('*')), msg[:110])
    # 4 full session (+ a failed endpoint on RIGHT FOOT FORWARD in a second run)
    for fail in (False, True):
        prompts, outputs = [], []

        def hand(side, direction, rec):
            sid = A.ANKLES[side][0]
            p = rec.reader.raw
            for k in range(1, 11):                                   # slow move from the middle to the end, then hold
                p.counts[sid] = counts_for(sid, MID + (ENDS[(side, direction)] - MID) * k / 10)
                time.sleep(0.01)
            time.sleep(0.05)

        def ask(prompt):
            prompts.append(prompt.strip())
            if fail and prompt.startswith('RECORDING RIGHT FOOT FORWARD'):
                port.pos_dead.add(1)                                 # the fresh endpoint reads of this recording fail
            return ''
        with tempfile.TemporaryDirectory() as td:
            port = fake_port()
            import contextlib
            import io

            class Tee(io.StringIO):
                def write(self, x):
                    sys.__stdout__.write(x)
                    return super().write(x)
            buf = Tee()
            with contextlib.redirect_stdout(buf):
                rc = run(port, hand=hand, out=td, ask=ask)
            outputs.extend(buf.getvalue().splitlines())
            files = sorted(Path(td).glob('*.json'))
            D = {json.loads(f.read_text())['side']: json.loads(f.read_text()) for f in files}
            if not fail:
                exp = []
                for side, d in A.SEQUENCE:
                    lab = f'{side.upper()} FOOT {d.upper()}'
                    exp.append(f'{lab} ONLY — {A.DESCRIBE[d]}. Start in a comfortable middle position. Press Enter when ready.')
                    exp.append(f'RECORDING {lab}. Move slowly. At the last position with visible clearance, hold still and press Enter to finish.')
                got = [p.split('  ', 1)[-1] for p in prompts]
                check('eight prompts, in order LEFT BACK, LEFT FORWARD, RIGHT BACK, RIGHT FORWARD, with the exact instructions', got == exp and len(prompts) == 8,
                      json.dumps(prompts[:2]))
                check('two files (left ID 5, right ID 1), each with its BACK and FORWARD recording', rc == 0 and len(files) == 2
                      and all(set(d['recordings']) == {'back', 'forward'} for d in D.values()), str([f.name for f in files]))
                okend = all(abs(D[s]['recordings'][d]['endpoint']['deg'] - ENDS[(s, d)]) < 0.25 for s, d in ENDS)
                check('endpoint = the position held at the second Enter, sign as measured (left FORWARD = larger angle here, kept)', okend,
                      json.dumps({s: {d: D[s]['recordings'][d]['endpoint']['deg'] for d in ('back', 'forward')} for s in D}))
                inside = True
                recs = [r for d in D.values() for r in d['recordings'].values()]
                for r in recs:
                    ts = [s[0] for s in r['samples']]
                    inside &= bool(ts) and r['started_unix'] - 0.05 <= min(ts) and max(ts) <= r['ended_unix'] + 0.05
                order = sorted(recs, key=lambda r: r['order'])
                gaps = all(a['ended_unix'] <= b['started_unix'] for a, b in zip(order, order[1:]))
                check('samples only between the two Enters of each recording (paused between recordings)', inside and gaps,
                      str([(r['label'], r['sample_count']) for r in order]))
                s1 = [o for o in outputs if 'ENDPOINT' in o]
                check('one summary per recording: start angle, endpoint angle, sample count', len(s1) == 4 and all('start' in o and 'samples' in o for o in s1), s1[0][:120] if s1 else '')
                lab = all(d['measurement'] == 'single measurement per direction' and 'forward_toes_toward_shin_cover' in d['endpoints']
                          and d['proposed_interval']['basis'].startswith('SINGLE') for d in D.values())
                check('endpoints clearly labeled (forward = toes toward the front shin cover, back = away); reported as single measurements', lab)
                bad = [f.hex() for f in port.written if f not in A.ALLOWED]
                check('every frame sent was a read request or the torque READ', not bad, f'{len(port.written)} frames, non-read {bad[:2]}')
                P = D['left']['proposed_interval']
                exp_lo = max(-24.0 + 3.0, D['left']['configured_limits']['controller_limits_deg'][0], D['left']['configured_limits']['permitted_deg'][0])
                exp_hi = min(15.0 - 3.0, D['left']['configured_limits']['controller_limits_deg'][1], D['left']['configured_limits']['permitted_deg'][1])
                check('proposed interval (single measurements) = endpoints -/+ margin intersected with the existing limits; limits unchanged',
                      abs(P['proposed_usable_deg'][0] - exp_lo) < 0.25 and abs(P['proposed_usable_deg'][1] - exp_hi) < 0.25
                      and all(d['calibration']['deploy_config_sha256'] == A.sha256(HERE / 'artifacts' / 'deploy_config.json') for d in D.values()),
                      json.dumps(P['proposed_usable_deg']))
            else:
                r = D.get('right', {}).get('recordings', {}).get('forward', {})
                named = any('RECORDING RIGHT FOOT FORWARD FAILED' in o for o in outputs) and any('FAILED recordings (no endpoint): RIGHT FOOT FORWARD' in o for o in outputs)
                check('fresh endpoint reads unavailable -> that recording is named FAILED, saved without an endpoint; the others are kept',
                      rc == 0 and named and r.get('status') == 'FAILED' and r.get('endpoint') is None and D['right']['recordings']['back']['endpoint'] is not None
                      and D['right']['proposed_interval']['valid'] is False, [o for o in outputs if 'FAILED' in o][:1])
    n = sum(R)
    print(f'\n{n}/{len(R)} passed: ' + ('ALL ANKLE-RECORDER TESTS PASSED' if n == len(R) else 'FAILURES'))
    return 0 if n == len(R) else 1


if __name__ == '__main__':
    sys.exit(main())
