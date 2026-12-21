"""Floor tilt rule + stop plot, end to end (2026-12-08). NOTHING MOVES: --fake simulated bus and IMU, powered floor mode
(--enable-motion with the env var, simulated only), run in a TEMPORARY COPY of the walker (its own logs/; the real logs/ that
the floor gate reads is never written).

A lean is injected at the fake IMU reader (gravity and gyro consistent, so the reader's own filter accepts it; it keeps
leaning for 0.3 s after torque-off, then holds = "caught"), starting 1.0 s into walking, toward a chosen direction:
  forward (0 deg)  -> stop by the shared rule at boundary 15.5 (the old rule stopped at 15.0)
  left roll (90)   -> boundary 15.0
  backward (180)   -> boundary 15.0
  diagonal (45)    -> boundary 15.25
For every run: the stop reason, the per-tick boundary in the log, the three events on one clock (decision <= sent <=
confirmed), ~1 s of passive IMU kept after torque-off, the plot written beside the JSON (and its stop label / verdict), and
the launch line printing the active rule. Controller types: V13 composite, V17 stop, V17 turn, V19 session. One normal
completion (no lean) checks the "normal completion" label and the post-stop samples after the return to home.
Offline: plots for the two reference logs (tilt stop 19:53:22, normal completion 18:39:43) from COPIES; originals unchanged.

Run: python3 tests/test_floor_plot.py"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
RES = []
FLOOR = ['--floor', '--floor-speed', '0.025', '--cover', 'both', '--mass-kg', '1.76', '--hold-for-lowering', '--enable-motion']


def check(name, ok, detail=''):
    RES.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f' | {detail}' if detail else ''), flush=True)


CHILD = r'''
import json, math, os, runpy, sys, time
import numpy as np
sys.path.insert(0, os.getcwd())
AZ = os.environ.get('T_LEAN_AZ')
import bluebot_deploy.fakes as F
import bluebot_deploy.single_bus as SB
T0 = [None]
_sb = SB.SingleBusSensors.start_bus
def start_bus(self):
    T0[0] = time.monotonic()
    return _sb(self)
SB.SingleBusSensors.start_bus = start_bus
if AZ is not None:
    az = math.radians(float(AZ))
    R = np.array(json.load(open('hardware_config.json'))['imu']['sensor_to_robot'])
    _read = F.FakeIMUReader.read
    T_LEAN, ALPHA, T_STOP = 1.0, 48.0, [None]          # lean from 1.0 s of walking, 48 deg/s^2
    def read(self, *a, **k):
        g, w, e, c = _read(self, k.get('with_calibration', True))
        if T0[0] is None:
            return g, w, e, c
        tau = time.monotonic() - T0[0] - T_LEAN
        if tau <= 0:
            return g, w, e, c
        th, rate = 0.5 * ALPHA * tau * tau, ALPHA * tau
        if th > 15.0 and T_STOP[0] is None:
            T_STOP[0] = tau
        if T_STOP[0] is not None and tau > T_STOP[0] + 0.9:      # passive lean continues past the stop, then held ("caught")
            hold = T_STOP[0] + 0.9
            th, rate = 0.5 * ALPHA * hold * hold, 0.0
        t, r_ = math.radians(th), math.radians(rate)
        d = np.array([math.sin(t) * math.cos(az), math.sin(t) * math.sin(az), -math.cos(t)])
        om = r_ * np.array([-math.sin(az), math.cos(az), 0.0])
        gs = -(R.T @ d) * 9.81 + np.array(g) - np.array([0, 0, 9.81])
        ws = R.T @ om + np.array(w)
        return tuple(float(x) for x in gs), tuple(float(x) for x in ws), e, c
    F.FakeIMUReader.read = read
sys.argv = ['ppo_suspended_test.py'] + sys.argv[1:]
runpy.run_path('ppo_suspended_test.py', run_name='__main__')
'''


def shadow_copy(tmp):
    d = Path(tmp) / 'walker'
    d.mkdir()
    for f in list(HERE.glob('*.py')) + list(HERE.glob('*.json')):
        shutil.copy2(f, d / f.name)
    shutil.copytree(HERE / 'bluebot_deploy', d / 'bluebot_deploy', ignore=shutil.ignore_patterns('__pycache__'))
    (d / 'artifacts').symlink_to(HERE / 'artifacts')
    (d / 'logs').mkdir()
    (d / 'run').mkdir()
    return d


def run(d, argv, az=None):
    env = dict(os.environ, XDG_RUNTIME_DIR=str(d / 'run'), BLUEBOT_CMD_FIFO=str(d / 'run' / 'cmd.fifo'), PYTHONDONTWRITEBYTECODE='1',
               BLUEBOT_MOTION_ENABLE='I_ACCEPT_THE_RISK')
    for k in ('BLUEBOT_AGENT_STATUS', 'BLUEBOT_SERVO_STATUS', 'T_LEAN_AZ'):
        env.pop(k, None)
    if az is not None:
        env['T_LEAN_AZ'] = str(az)
    before = set((d / 'logs').glob('*.json'))
    p = subprocess.run([sys.executable, '-c', CHILD, '--fake', *argv, *FLOOR], cwd=str(d), env=env, stdin=subprocess.DEVNULL,
                       capture_output=True, text=True, timeout=400)
    new = sorted(set((d / 'logs').glob('*.json')) - before)
    return p.stdout + p.stderr, (json.loads(new[-1].read_text()) if new else {}), (new[-1] if new else None), p.returncode


def common(name, out, L, path, kind):
    from bluebot_deploy.floor_plot import analyse
    an = analyse(L)
    ev = an['events']
    t = [ev[k]['t'] for k in ('decision', 'sent', 'confirmed')]
    post = L.get('imu_post_stop') or {}
    svg = path.with_suffix('.svg') if path else None
    svg_txt = svg.read_text() if svg and svg.exists() else ''
    check(f'{name}: active tilt rule printed at launch', 'FLOOR TILT RULE (active)' in out and '15.5 deg for pure forward pitch' in out)
    check(f'{name}: stop labelled "{kind}"', ev['kind'] == kind and kind.upper() in svg_txt, f"{ev['kind']} / {L.get('stop_reason')}")
    check(f'{name}: decision, torque-off sent and confirmed all recorded, in order, one monotonic clock',
          None not in t and t[0] <= t[1] <= t[2],
          'decision -> sent {:.1f} ms, sent -> confirmed {:.1f} ms'.format(1000 * (t[1] - t[0]), 1000 * (t[2] - t[1])) if None not in t else str(t))
    ok_post = [s for s in post.get('samples', []) if s['outcome'] == 'ok' and s['t'] > (t[2] or 0)]
    cover = (max(s['t'] for s in ok_post) - t[2]) if ok_post and t[2] else 0
    check(f'{name}: ~1 s of passive IMU kept after torque-off', post.get('status') == 'complete' and cover >= 0.9 and an['have_post'],
          f"status {post.get('status')}, {len(ok_post)} samples, {cover:.2f} s after the read-back, max gap {an.get('post_max_gap_ms')} ms")
    check(f'{name}: plot written beside the JSON after shutdown, verdict printed', bool(svg_txt) and 'FLOOR STOP PLOT:' in out
          and 'plot: ' in out and 'Before or after release?' in svg_txt, an['verdict'])
    return an, t


def main():
    from bluebot_deploy.floor_plot import write_plot
    tmp = tempfile.mkdtemp(prefix='bluebot_floor_plot_')
    real = sorted(p.name for p in (HERE / 'logs').glob('*.json'))
    real_svg = set(p.name for p in (HERE / 'logs').glob('*.svg'))
    try:
        d = shadow_copy(tmp)
        W = ['--walker', 'v13_cl_str_4000k', '--floor-seconds', '4']
        for az, label, bnd in ((0, 'forward', 15.5), (90, 'left roll', 15.0), (180, 'backward', 15.0), (45, 'diagonal 45', 15.25)):
            out, L, path, rc = run(d, W, az)
            name = f'V13 lean {label}'
            ft = L.get('fault_tick') or {}
            check(f'{name}: tilt stop at the {bnd:g} deg boundary (shared rule; tick boundary logged)',
                  'floor: tilt' in str(L.get('stop_reason')) and abs(ft.get('tilt_boundary_deg', 0) - bnd) < 0.02
                  and bnd < ft.get('tilt_deg', 0) < bnd + 0.6 and all('tilt_boundary_deg' in x for x in L.get('ticks', [])),
                  f"{L.get('stop_reason')} (fault tick tilt {ft.get('tilt_deg')}, boundary {ft.get('tilt_boundary_deg')}); exit {rc}"
                  + ('' if L else ' | ' + out[-600:]))
            an, _ = common(name, out, L, path, 'tilt stop')
            if az == 0:
                check(f'{name}: lean accelerating before the stop -> "tipping forward faster BEFORE release"',
                      an['verdict'].startswith('tipping forward faster BEFORE release'), an['verdict'] + ' | ' + ' / '.join(an['lines']))
                check(f'{name}: held after 0.9 s ("caught") -> the assistance auto-check flags the arrest', an.get('arrest') is not None,
                      str(an.get('arrest')))
        for name, argv in (('V17 stop', ['--walker', 'v17_stop_hres_3500k', '--floor-seconds', '8', '--stop-at', '4']),
                           ('V17 turn', ['--walker', 'v17_turn_k3_2500k', '--floor-seconds', '30', '--turn', 'left']),
                           ('V19 session', ['--walker', 'v19_sess_t17p50', '--floor-seconds', '15'])):
            out, L, path, rc = run(d, argv, 0)
            ft = L.get('fault_tick') or {}
            check(f'{name} lean forward: same shared rule stops at 15.5', 'floor: tilt' in str(L.get('stop_reason'))
                  and abs(ft.get('tilt_boundary_deg', 0) - 15.5) < 0.02, f"{L.get('stop_reason')}; exit {rc}" + ('' if L else ' | ' + out[-600:]))
            common(name, out, L, path, 'tilt stop')
        out, L, path, rc = run(d, W + ['--floor-seconds', '3'])
        check('V13 no lean: run completes, exit 0', rc == 0 and L.get('stop_reason') == 'test complete', f"{L.get('stop_reason')}; exit {rc}")
        an, t = common('V13 normal completion', out, L, path, 'normal completion')
        check('V13 normal completion: return-to-home covered by IMU samples (no gap between the loop end and torque-off)',
              not an['verdict'].startswith('order unresolved: no IMU samples'), an['verdict'])
        # offline: the two reference logs, from copies; the originals must not change
        for ref, kind in (('ppo_floor_v13_cl_str_4000k_20261208_195322.json', 'tilt stop'),
                          ('ppo_floor_v13_cl_str_4000k_20261208_183943.json', 'normal completion')):
            src = HERE / 'logs' / ref
            if not src.exists():
                check(f'offline {ref}: present', False)
                continue
            h0 = hashlib.sha256(src.read_bytes()).hexdigest()
            cp = Path(tmp) / ref
            shutil.copy2(src, cp)
            svg, an = write_plot(cp)
            txt = svg.read_text()
            check(f'offline {ref}: plot from the old log, "{kind}", missing events / post-stop data shown as such',
                  an['events']['kind'] == kind and 'NOT RECORDED' in txt and 'UNKNOWN' in txt and 'old uniform 15 deg' in txt, an['verdict'])
            check(f'offline {ref}: original JSON unchanged', hashlib.sha256(src.read_bytes()).hexdigest() == h0
                  and hashlib.sha256(cp.read_bytes()).hexdigest() == h0)
        added = sorted(set(p.name for p in (HERE / 'logs').glob('*.json')) - set(real))
        fake_added = [n for n in added if json.loads((HERE / 'logs' / n).read_text()).get('fake') is not False]
        svg_added = sorted(set(p.name for p in (HERE / 'logs').glob('*.svg')) - real_svg)
        check('the real logs/ folder (floor gate input) got no log or plot from this test', not fake_added and not svg_added,
              (f'new real-robot logs written meanwhile by the operator (not this test): {added}' if added and not fake_added else '')
              + (f' FAKE logs: {fake_added}' if fake_added else '') + (f' plots: {svg_added}' if svg_added else ''))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    n, ok = len(RES), sum(RES)
    print(f"\n{ok}/{n} passed: {'ALL FLOOR-PLOT TESTS PASSED' if ok == n else 'FAILURES'}")
    sys.exit(0 if ok == n else 1)


if __name__ == '__main__':
    main()
