#!/usr/bin/env python3
"""V19 SESSION checks (Mac and Pi; NOTHING MOVES: synthetic sensors and the --fake simulated bus only).

    python3 tests/test_session.py [--walker v19_sess_v3late] [--quick]

  1 bundle: every v19_session bundle loads; its residuals replay their recorded test vectors; base / startup / walk residual of the selected
    bundle are byte-identical to the deployed v13_cl_clr_3500k bundle; stop residual to v17_stop_hres_3500k
  2 BEFORE STOP the session walker reproduces the V13 clearance walker exactly (targets of v13_cl_clr_3500k's WalkController, same sensors)
  3 controller: STOP from the keyboard / agent / timer sources latched at the next observation, the brake acts on that tick; a Walk / Turn
    before standing is refused; a Stop during a turn is refused (the turn stops itself); soft restart = t 0, phase 0, history = copies of the
    newest frame, gyro filter kept, actions / residual filter 0, command ramp from 0; Walk_Forward walks on the current heading;
    Turn_Left / Turn_Right anchor the plan at the restart heading; the walk after a turn holds the commanded final heading; the watchdog
    reference is the segment heading while walking and the clock-anchored plan / final heading in a turn
  4 launcher (--fake rehearsal): a full scripted session (timer) + a REAL keyboard 's' through a pseudo-terminal + an agent command through
    the FIFO, live transitions printed, the session record and outcome in the log; Ctrl+C aborts with the normal STOPPED path; refusals
"""
import json
import math
import os
import pty
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from bluebot_deploy.commands import CommandHandler  # noqa: E402
from bluebot_deploy.composite import CompositeActor  # noqa: E402
from bluebot_deploy.controller import WalkController  # noqa: E402
from bluebot_deploy.heading_watchdog import heading_check  # noqa: E402
from bluebot_deploy.session import SessionComposite, SessionController, is_session_bundle  # noqa: E402

W = HERE / 'artifacts' / 'walkers'
SESS = sorted(p.name for p in W.glob('v19_sess_*') if is_session_bundle(p))
WK = next((a.split('=')[1] for a in sys.argv[1:] if a.startswith('--walker=')), 'v19_sess_v3late')
QUICK = '--quick' in sys.argv
R = []


def check(name, ok, detail=''):
    R.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f': {detail}' if detail else ''), flush=True)


def sha(p):
    import hashlib
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class Still:
    """synthetic still sensors; yaw can be set (a rotating robot for turn checks)"""
    def __init__(self, cfg):
        self.home = np.array(cfg['home_rad'])
        self.yaw = 0.3

    def __call__(self):
        return np.array([0, 0, -1.0]), np.zeros(3), self.home.copy(), np.zeros(8), self.yaw


def run(ctl, sens, seconds, events=(), on_tick=None):
    """events: list of (session_t, fn) called before advance once session_t >= t."""
    ev = sorted(events, key=lambda x: x[0])
    rows = []
    for _ in range(int(round(seconds / ctl.dt))):
        tgt, info = ctl.act()
        rows.append({'t': ctl.session_t, 'target': tgt, 'phase': ctl.phase_name, 'seg': len(ctl.segments) - 1, 'cmd': ctl.cmd,
                     'net': ctl.actor.last.get('mode'), 'wd': ctl.watchdog_heading(), 'ht': ctl.heading_target})
        if on_tick:
            on_tick(ctl)
        ctl.set_command(0.0)
        while ev and ctl.session_t >= ev[0][0] - 1e-9:
            ev.pop(0)[1]()
        ctl.advance(*sens())
    return rows


def main():
    check('V19 session bundles installed', WK in SESS, str(SESS))
    # 1 bundles
    for wk in SESS:
        a = SessionComposite(W / wk)
        z = np.load(W / wk / 'test_vectors.npz')
        worst = 0.0
        for k, net in (('walk', a.res_walk), ('stop', a.res_stop), ('turn', a.res_turn)):
            X, E = z[f'x_{k}'], z[f'e_{k}']
            for x, e in zip(X, E):
                worst = max(worst, float(np.abs(np.clip(net(x), -1, 1) - e).max()))
        check(f'{wk}: residuals replay their test vectors', worst < 1e-12, f'max {worst:.1e}; bundle {a.bundle_sha256[:12]}')
    ref, stp = W / 'v13_cl_clr_3500k', W / 'v17_stop_hres_3500k'
    same = all(sha(W / WK / f) == sha(ref / f) for f in ('base_norm.npz', 'base_actor.npz', 'startup_actor.npz')) and \
        sha(W / WK / 'walk_residual_actor.npz') == sha(ref / 'residual_actor.npz') and sha(W / WK / 'stop_residual_actor.npz') == sha(stp / 'residual_actor.npz')
    check(f'{WK}: base / startup / walk residual = v13_cl_clr_3500k files, stop residual = v17_stop_hres_3500k file', same)
    # 2 pre-STOP identity with V13 clearance
    cfg = json.loads((W / WK / 'deploy_config.json').read_text())
    cfg13 = json.loads((ref / 'deploy_config.json').read_text())
    rng = np.random.default_rng(7)
    home = np.array(cfg['home_rad'])
    seqs = [(np.array([0.02, -0.01, -1.0]) / np.linalg.norm([0.02, -0.01, -1.0]), rng.normal(0, 0.05, 3), home + rng.normal(0, 0.03, 8), rng.normal(0, 0.3, 8),
             0.2 + 0.01 * i) for i in range(400)]
    s_ctl, v_ctl = SessionController(cfg, SessionComposite(W / WK)), WalkController(cfg13, CompositeActor(ref))
    s_ctl.start(*seqs[0], command_mps=0.0)
    v_ctl.start(*seqs[0], command_mps=0.0)
    d, v = 0.0, 0.0
    for i in range(1, 400):
        ta, _ = s_ctl.act()
        tb, _ = v_ctl.act()
        d = max(d, float(np.abs(ta - tb).max()))
        v = min(0.025, v + 0.01 * 0.02)
        s_ctl.set_command(v)
        v_ctl.set_command(v)
        s_ctl.advance(*seqs[i])
        v_ctl.advance(*seqs[i])
    check('before STOP the session walker = the V13 clearance walker (joint targets, 8 s of varied sensors)', d == 0.0, f'max |diff| {d:.1e} rad')
    # 3 controller transitions
    for src in ('keyboard', 'agent', 'timer'):
        ctl = SessionController(cfg, SessionComposite(W / WK))
        S = Still(cfg)
        ctl.start(*S(), command_mps=0.0)
        H = CommandHandler(ctl, echo=lambda *a, **k: None)
        rows = run(ctl, S, 9.0, [(4.5, lambda H=H, src=src: H.dispatch('Stop_and_Stand', src))])
        L = ctl.segments and ctl.seg.stop_log
        k = next(i for i, r in enumerate(rows) if r['phase'] != 'walk')
        check(f'STOP from {src}: latched at the next observation, brake on that tick, standing reached', L['source'] == src and L['receipt_to_braking_s'] <= 0.02 + 1e-9
              and rows[k]['cmd'] < rows[k - 1]['cmd'] and L['standing_t'] is not None,
              f"received {L['received_t']} latched {L['request_t']} standing {L['standing_t']} first braking tick t {rows[k]['t']:.2f}")
    # full transition chain on one controller
    ctl = SessionController(cfg, SessionComposite(W / WK))
    S = Still(cfg)
    ctl.start(*S(), command_mps=0.0)
    H = CommandHandler(ctl, echo=lambda *a, **k: None)
    log = {}
    rows = run(ctl, S, 4.0)
    log['walk_before_stop_refused'] = not H.dispatch('Walk_Forward', 'agent')
    log['turn_while_walking_refused'] = not H.dispatch('Turn_Left', 'keyboard')
    H.dispatch('Stop_and_Stand', 'keyboard')
    rows += run(ctl, S, 0.3)
    log['walk_before_standing_refused'] = not H.dispatch('Walk_Forward', 'agent')
    rows += run(ctl, S, 3.0)
    gf0 = np.array(ctl.seg.gyro_f)
    S.yaw = 0.5
    log['walk_accepted'] = H.dispatch('Walk_Forward', 'agent')
    T_off0 = ctl.session_t
    rows += run(ctl, S, 0.02)
    seg = ctl.seg
    log['restart'] = (len(ctl.segments) == 2 and seg.t == 0.0 and abs(seg.heading_target - 0.5) < 1e-12 and all(np.array_equal(f, seg.sensor_buf[-1]) for f in seg.sensor_buf)
                      and np.allclose(seg.gyro_f, gf0) and ctl.cmd == 0.0 and not np.any(seg.res_f) and not np.any(np.array(seg.action_buf))
                      and seg.phase == 0.0 and abs(ctl.session_t - (T_off0 + 0.02)) < 1e-9)
    rows += run(ctl, S, 4.0)
    H.dispatch('Stop_and_Stand', 'timer')
    rows += run(ctl, S, 3.5)
    S.yaw = 0.6
    log['turn_accepted'] = H.dispatch('Turn_Left', 'keyboard')
    rows += run(ctl, S, 0.06)
    TL = ctl.seg.turn_log
    log['turn_anchor'] = abs(math.radians(TL['h_cmd_deg']) - 0.6) < 1e-4 and abs(math.radians(TL['h_final_deg']) - (0.6 + math.pi / 2)) < 1e-4 and TL['command_t'] == 0.02
    log['stop_in_turn_refused'] = not H.dispatch('Stop_and_Stand', 'keyboard')
    prof = ctl.spec['turn']['profile_T_s']
    pos = []

    def follow(c):                                       # a robot that follows the plan exactly: the watchdog error stays 0, the finish brakes
        if c.seg_kind.startswith('turn') and c.seg.plan is not None:
            S.yaw = c.seg.watchdog_heading()
        pos.append(abs(heading_check(c, 20.0)[0]))
    rows += run(ctl, S, prof + 7.0, on_tick=follow)
    log['turn_finished_standing'] = ctl.seg.standing and ctl.seg.turn_log['brake_t'] is not None and not ctl.seg.turn_log['brake_timeout']
    log['watchdog_err_max_when_following_plan_deg'] = round(max(pos), 4)
    hf = float(ctl.seg.tr['h_final'])
    log['walk_after_turn_accepted'] = H.dispatch('Walk_Forward', 'agent')
    rows += run(ctl, S, 0.5)
    log['walk_after_turn_heading'] = abs(ctl.heading_target - hf) < 1e-9 and ctl.heading_reference()['kind'] == 'segment heading target'
    S.yaw = hf + math.radians(21)
    run(ctl, S, 0.02)                                   # the controller reads the new yaw on its next tick
    err, kind, fault = heading_check(ctl, 20.0)
    log['watchdog_after_turn_measures_new_heading'] = fault is not None and abs(err - 21) < 1e-6
    for k_, v_ in log.items():
        check(f'transition: {k_}', bool(v_) if not isinstance(v_, float) else v_ < 0.5, str(v_) + (' deg (one tick of plan motion: sensors are read before the clock advances)' if isinstance(v_, float) else ''))
    nets = [r['net'] for r in rows]
    check('networks per phase: walk residual walking, stop residual after STOP, turn residual in the turn (K1: also its stop)',
          {'walk', 'stop', 'turn'} <= set(nets), str(sorted(set(nets))))
    if QUICK:
        return finish()
    # 4 launcher (--fake)
    py = sys.executable
    with tempfile.TemporaryDirectory() as td:
        fifo = Path(td) / 'cmd.fifo'
        env = dict(os.environ, BLUEBOT_CMD_FIFO=str(fifo), PYTHONDONTWRITEBYTECODE='1')
        m, s = pty.openpty()
        p = subprocess.Popen([py, str(HERE / 'ppo_suspended_test.py'), '--fake', '--walker', WK, '--seconds', '40', '--command', '0.025',
                              '--script', '9:Walk_Forward,14.5:Stop_and_Stand,18:Turn_Right'],
                             cwd=str(HERE), env=env, stdin=s, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        os.close(s)
        out = []
        th = threading.Thread(target=lambda: [out.append(x) for x in p.stdout], daemon=True)
        th.start()
        t0, sent_s, sent_agent = time.time(), False, False
        while p.poll() is None and time.time() - t0 < 400:
            txt = ''.join(out)
            if not sent_s and 'LIVE COMMANDS armed' in txt:
                time.sleep(4.5)
                os.write(m, b's')                            # the REAL keyboard path: one key, no Enter
                sent_s = True
            if sent_s and not sent_agent and '[turn_right] turn' in txt:
                r_ = subprocess.run([py, str(HERE / 'bluebot_command.py'), 'Stop_and_Stand'], cwd=str(HERE), env=env, capture_output=True, text=True)
                sent_agent = r_.returncode == 0
            time.sleep(0.1)
        p.wait(timeout=60)
        th.join(timeout=5)
        os.close(m)
        txt = ''.join(out)
        logp = next((ln.split('log: ', 1)[1].strip() for ln in txt.splitlines() if ln.startswith('log: ')), None)
        L = json.loads(Path(logp).read_text()) if logp else {}
        cm = (L.get('session') or {}).get('commands', [])
        check('launcher (fake rehearsal): keyboard s through a terminal -> STOP received (keyboard)', 'Stop_and_Stand received' in txt or 'STOP received (keyboard)' in txt,
              next((x for x in txt.splitlines() if 'STOP received' in x), '')[:120])
        check('launcher: scripted Walk_Forward / Stop / Turn_Right accepted in order (timer)',
              [(c['command'], c['source'], c['accepted']) for c in cm if c['accepted']][:4] == [('Stop_and_Stand', 'keyboard', True), ('Walk_Forward', 'timer', True),
                                                                                              ('Stop_and_Stand', 'timer', True), ('Turn_Right', 'timer', True)],
              str([(c['command'], c['source'], c['accepted']) for c in cm]))
        check('launcher: agent Stop during the turn reached the same handler and was refused (the turn stops by itself)',
              sent_agent and any(c['command'] == 'Stop_and_Stand' and c['source'] == 'agent' and not c['accepted'] for c in cm))
        check('launcher: live transitions printed', all(x in txt for x in ('[walk] braking', '[walk] standing', '[turn_right] turn')))
        segs = (L.get('session_outcome') or {}).get('segments', [])
        check('launcher: session record + outcome in the log (segments, sources, times)', len(segs) == 3 and segs[0]['stop_source'] == 'keyboard'
              and 'SESSION:' in txt, (L.get('session_outcome') or {}).get('text', '')[:300])
        tk = L.get('ticks', [])
        check('launcher: per-tick log has segment, phase, planned and measured heading', bool(tk) and all(k in (tk[-1].get('stop') or {}) for k in
                                                                                              ('segment', 'session_phase', 'planned_deg', 'measured_deg', 'track_err_deg')))
        check('launcher: run ended normally at the session time', p.returncode == 0, f'exit {p.returncode}')
    # Ctrl+C
    p = subprocess.Popen([py, str(HERE / 'ppo_suspended_test.py'), '--fake', '--walker', WK, '--seconds', '20', '--command', '0.025'], cwd=str(HERE),
                         env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, stdin=subprocess.DEVNULL)
    out = []
    th = threading.Thread(target=lambda: [out.append(x) for x in p.stdout], daemon=True)
    th.start()
    t0 = time.time()
    while 'LIVE COMMANDS armed' not in ''.join(out) and time.time() - t0 < 120:
        time.sleep(0.1)
    time.sleep(3.0)
    p.send_signal(signal.SIGINT)
    p.wait(timeout=60)
    th.join(timeout=5)
    txt = ''.join(out)
    check('Ctrl+C during a session aborts through the normal STOPPED path (exit 1, log written)', p.returncode == 1 and 'STOPPED' in txt and 'log: ' in txt,
          next((x for x in txt.splitlines() if 'STOPPED' in x), '')[:120])
    for args, why in ((['--walker', WK, '--seconds', '4', '--command', '0.025'], 'rehearsal shorter than 5 s'),
                      (['--walker', WK, '--seconds', '20', '--command', '0.025', '--turn', 'left'], '--turn with a session walker'),
                      (['--walker', WK, '--seconds', '20', '--command', '0.025', '--script', '5:Jump'], 'unknown scripted command'),
                      (['--walker', 'v13_cl_clr_3500k', '--seconds', '6', '--command', '0.025', '--script', '4:Stop_and_Stand'], '--script on a walking-only bundle')):
        r_ = subprocess.run([py, str(HERE / 'ppo_suspended_test.py'), '--fake', *args], cwd=str(HERE), capture_output=True, text=True, timeout=120,
                            env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
        check(f'launcher refuses: {why}', r_.returncode != 0, (r_.stdout + r_.stderr).strip().splitlines()[-1][:150])
    return finish()


def finish():
    n = sum(R)
    print(f'\n{n}/{len(R)} passed: ' + ('ALL SESSION TESTS PASSED' if n == len(R) else 'FAILURES'))
    sys.exit(0 if n == len(R) else 1)


if __name__ == '__main__':
    main()
