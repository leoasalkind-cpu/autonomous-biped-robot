#!/usr/bin/env python3
"""Live Stop_and_Stand() checks (Mac and Pi; NOTHING MOVES: synthetic sensors and the --fake simulated bus only).

    python3 tests/test_live_stop.py

  1. controller: live-only mode (no --stop-at) walks bit-identically to the timer controller before any request; an agent request at 4.5 s is
     latched at the next observation (<= 1 tick) with source 'agent' and the brake acts on that tick; a request in the first 3 s waits until 3 s
     (flagged); with --stop-at 6 and a keyboard request at 5 s the keyboard request wins; later requests are ignored and logged
  2. command handler: Stop_and_Stand() from the keyboard / agent sources and unknown commands; FIFO round trip (bluebot_command.py path)
  3. launcher (--fake rehearsal): --live-stop with an agent Stop_and_Stand() sent through the FIFO mid-run -> 'STOP received (agent)', braking,
     standing printed live, the log records the source; refusals: --live-stop on a walking-only bundle, on a turn bundle, run too short; the
     timer path (--stop-at) unchanged
"""
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from bluebot_deploy.commands import CommandHandler, FifoListener, send  # noqa: E402
from bluebot_deploy.stop import StopComposite, StopWalkController, is_stop_bundle  # noqa: E402

W = HERE / 'artifacts' / 'walkers'
STOPS = sorted(p.name for p in W.glob('v1[2-9]_*') if is_stop_bundle(p))
WK = 'v17_stop_hres_3500k' if 'v17_stop_hres_3500k' in STOPS else STOPS[0]
R = []


def check(name, ok, detail=''):
    R.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f': {detail}' if detail else ''))


def run_ctl(stop_at, requests=(), seconds=9.0):
    """requests: list of (t, source): request_stop(source) is called between ticks once ctl.t >= t."""
    cfg = json.loads((W / WK / 'deploy_config.json').read_text())
    home = np.array(cfg['home_rad'])
    grav, gyro, q, qd = np.array([0, 0, -1.0]), np.zeros(3), home.copy(), np.zeros(8)
    ctl = StopWalkController(cfg, StopComposite(W / WK), stop_at)
    ctl.start(grav, gyro, q, qd, 0.0, 0.0)
    v, rows, pend = 0.0, [], list(requests)
    for k in range(int(round(seconds / ctl.dt))):
        tgt, info = ctl.act()
        rows.append({'t': ctl.t, 'cmd': ctl.cmd, 'target': tgt, 'state': info['stop']['state']})
        v = min(0.025, v + 0.01 * ctl.dt)
        ctl.set_command(v)
        ctl.advance(grav, gyro, q, qd, 0.0)
        while pend and ctl.t >= pend[0][0] - 1e-9:
            ctl.request_stop(pend.pop(0)[1])
    return ctl, rows


def main():
    # 1 controller
    a, ra = run_ctl(None, [(4.5, 'agent')])
    b, rb = run_ctl(4.52)
    pre = [i for i, r in enumerate(ra) if r['t'] < 4.5 - 1e-9]
    check('live-only mode walks identically before the request', all(np.array_equal(ra[i]['target'], rb[i]['target']) for i in pre), f'{len(pre)} ticks')
    L = a.stop_log
    check("agent request latched at the next observation, source 'agent'", L['source'] == 'agent' and L['request_t'] is not None and
          abs(L['request_t'] - L['received_t']) <= a.dt + 1e-9, f"received {L['received_t']} latched {L['request_t']} receipt->braking {L['receipt_to_braking_s']} s")
    k = next(i for i, r in enumerate(ra) if r['state'] != 'walk')
    check('the brake acts on the latch tick', ra[k]['cmd'] < ra[k - 1]['cmd'] and abs(ra[k]['t'] - L['request_t']) < 1e-9, f"cmd {ra[k - 1]['cmd']:.4f} -> {ra[k]['cmd']:.4f}")
    check('standing reached after a live stop (still sensors)', L['standing_t'] is not None, f"settle {L['settle_s']} s")
    c, _ = run_ctl(None, [(1.0, 'keyboard')])
    check('a request in the first 3 s waits until 3 s', c.stop_log['deferred_to_min_walk'] and abs(c.stop_log['request_t'] - 3.0) < c.dt + 1e-9,
          f"received {c.stop_log['received_t']} latched {c.stop_log['request_t']}")
    d, _ = run_ctl(6.0, [(5.0, 'keyboard'), (5.5, 'agent'), (7.0, 'keyboard')])
    check('timer + earlier keyboard request: keyboard wins, later requests ignored and logged', d.stop_log['source'] == 'keyboard' and len(d.stop_log['ignored_requests']) == 2,
          f"source {d.stop_log['source']} ignored {d.stop_log['ignored_requests']}")
    e, _ = run_ctl(6.0)
    check("timer only: source 'timer', latched at 6 s (unchanged path)", e.stop_log['source'] == 'timer' and abs(e.stop_log['request_t'] - 6.0) < e.dt + 1e-9)
    # 2 handler + FIFO
    f, _ = run_ctl(None, [], seconds=4.0)
    msgs = []
    h = CommandHandler(f, echo=lambda *x, **k: msgs.append(x[0]))
    check('handler: unknown command ignored', h.dispatch('Walk_Forward(0.025)', 'agent') is False and f._pending is None)
    check("handler: Stop_and_Stand() from the keyboard accepted", h.Stop_and_Stand(source='keyboard') and f._pending[0] == 'keyboard', msgs[-1])
    check('handler: a second request is ignored', h.Stop_and_Stand(source='agent') is False)
    g, _ = run_ctl(None, [], seconds=4.0)
    with tempfile.TemporaryDirectory() as td:
        fifo = Path(td) / 'cmd.fifo'
        h2 = CommandHandler(g, echo=lambda *x, **k: None)
        with FifoListener(h2, fifo):
            send('Stop_and_Stand', fifo)
            t0 = time.time()
            while g._pending is None and time.time() - t0 < 2.0:
                time.sleep(0.01)
        check("FIFO round trip: Stop_and_Stand reaches the controller as source 'agent'", g._pending is not None and g._pending[0] == 'agent',
              f'{1000 * (time.time() - t0):.0f} ms')
        try:
            send('Stop_and_Stand', fifo)
            ok = False
        except OSError:
            ok = True
        check('client refuses when no live trial is listening', ok)
    # 3 launcher (--fake rehearsal)
    py = sys.executable
    with tempfile.TemporaryDirectory() as td:
        fifo = Path(td) / 'cmd.fifo'
        env = dict(os.environ, BLUEBOT_CMD_FIFO=str(fifo), PYTHONDONTWRITEBYTECODE='1')
        p = subprocess.Popen([py, str(HERE / 'ppo_suspended_test.py'), '--fake', '--walker', WK, '--seconds', '8', '--command', '0.025', '--live-stop'],
                             cwd=str(HERE), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, stdin=subprocess.DEVNULL)
        out = []

        def reader():
            for line in p.stdout:
                out.append(line)
        th = threading.Thread(target=reader, daemon=True)
        th.start()
        t0 = time.time()
        sent = False
        while p.poll() is None and time.time() - t0 < 180:
            if not sent and any('LIVE STOP armed' in x for x in out):
                time.sleep(4.0)
                r = subprocess.run([py, str(HERE / 'bluebot_command.py'), 'Stop_and_Stand'], cwd=str(HERE), env=env, capture_output=True, text=True)
                sent = r.returncode == 0
            time.sleep(0.1)
        p.wait(timeout=30)
        th.join(timeout=5)
        txt = ''.join(out)
        check('launcher --live-stop (fake rehearsal): agent command accepted', sent and 'STOP received (agent)' in txt, txt[-300:] if not sent else '')
        check('launcher shows braking and standing live', 'braking at t =' in txt and 'standing at t =' in txt)
        check('launcher run ended normally', p.returncode == 0, f'exit {p.returncode}')
    for args, why in ((['--walker', 'v13_cl_str_4000k', '--seconds', '6', '--command', '0.025', '--live-stop'], 'walking-only bundle'),
                      (['--walker', 'v17_turn_k3_2500k', '--seconds', '8', '--command', '0.025', '--turn', 'left', '--live-stop'], 'turn bundle'),
                      (['--walker', WK, '--seconds', '4', '--command', '0.025', '--live-stop'], 'run too short')):
        if not (W / args[1]).exists():
            continue
        r = subprocess.run([py, str(HERE / 'ppo_suspended_test.py'), '--fake', *args], cwd=str(HERE), capture_output=True, text=True, timeout=120,
                           env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
        check(f'launcher refuses --live-stop: {why}', r.returncode != 0 and 'live-stop' in (r.stdout + r.stderr), (r.stdout + r.stderr).strip().splitlines()[-1][:160])
    n = sum(R)
    print(f'\n{n}/{len(R)} passed: ' + ('ALL LIVE-STOP TESTS PASSED' if n == len(R) else 'FAILURES'))
    sys.exit(0 if n == len(R) else 1)


if __name__ == '__main__':
    main()
