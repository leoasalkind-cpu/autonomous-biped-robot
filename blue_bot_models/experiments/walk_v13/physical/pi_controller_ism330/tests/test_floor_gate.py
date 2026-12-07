#!/usr/bin/env python3
"""Floor-trial gate (2026-12-04 rule): eligible iff this walker's LATEST motion-disabled rehearsal passed its gate; a powered
suspended run is optional (reported, not required). No hardware, nothing moves: the launcher's gate function is evaluated
against throw-away logs in a temporary folder (the real logs/ is never read or written here).

    python3 tests/test_floor_gate.py
"""
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.argv = [sys.argv[0]]
import ppo_suspended_test as P  # noqa: E402

W, SHA = 'v13_cl_wid_4000k', 'a' * 64
RESULTS = []


def log(d, mode, walker, sha, stamp, gate, events=(), fake=None):
    rec = {'policy': {'actor_sha256': sha}, 'summary': {'gate': {'pass': gate}}, 'events': list(events)}
    if fake is not None:
        rec['fake'] = fake
    (d / f'{mode}_{walker}_{stamp}.json').write_text(json.dumps(rec))


def case(name, setup, want):
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        (root / 'logs').mkdir()
        setup(root / 'logs')
        P.HERE = root
        ok, req, info = P.floor_prerequisites(W, SHA)
    good = ok == want
    RESULTS.append(good)
    print(f"[{'PASS' if good else 'FAIL'}] {name}: eligible={ok} (expected {want}) | required: {[w for _, w in req]} | {info}")


real_here = P.HERE
case('passing rehearsal, no suspended run -> eligible',
     lambda d: log(d, 'ppo_rehearsal', W, SHA, '20261204_010000', True), True)
case('latest rehearsal FAILED (earlier one passed) -> blocked',
     lambda d: (log(d, 'ppo_rehearsal', W, SHA, '20261204_010000', True), log(d, 'ppo_rehearsal', W, SHA, '20261204_020000', False)), False)
case('no rehearsal at all -> blocked', lambda d: None, False)
case("rehearsal passed for a DIFFERENT walker hash -> blocked",
     lambda d: log(d, 'ppo_rehearsal', W, 'b' * 64, '20261204_010000', True), False)
case('passing rehearsal + suspended run that failed its gate (overrun, as the CL parent) -> eligible, failure still reported',
     lambda d: (log(d, 'ppo_rehearsal', W, SHA, '20261204_010000', True),
                log(d, 'ppo_suspended', W, SHA, '20261204_014139', False, [{'event': 'TORQUE OFF', 'reason': 'test complete'}])), True)
case('only a PASSING --fake rehearsal (simulated bus) -> blocked: a simulation never opens the floor',
     lambda d: log(d, 'ppo_rehearsal', W, SHA, '20261204_010000', True, fake=True), False)
case('real rehearsal FAILED, newer --fake rehearsal passed -> blocked',
     lambda d: (log(d, 'ppo_rehearsal', W, SHA, '20261204_010000', False, fake=False),
                log(d, 'ppo_rehearsal', W, SHA, '20261204_020000', True, fake=True)), False)
case('real rehearsal passed, newer --fake rehearsal (test suite) failed -> eligible: the real latest rehearsal decides',
     lambda d: (log(d, 'ppo_rehearsal', W, SHA, '20261204_010000', True, fake=False),
                log(d, 'ppo_rehearsal', W, SHA, '20261204_020000', False, fake=True)), True)
P.HERE = real_here
print('ALL FLOOR-GATE TESTS PASSED' if all(RESULTS) else 'SOME FLOOR-GATE TESTS FAILED')
sys.exit(0 if all(RESULTS) else 1)
