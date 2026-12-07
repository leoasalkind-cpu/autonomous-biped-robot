#!/usr/bin/env python3
"""Stop_and_Stand() adapter checks (Mac and Pi; NOTHING MOVES, no hardware is opened except by the --fake launcher runs = simulated bus).

    python3 tests/test_stop_adapter.py

  1. every v15_stop bundle: the NumPy residual replays its recorded test vectors (exported on the Mac from the checkpoint)
  2. controller timeline on still synthetic sensors: request latched at stop_at in the observation, brake 0.025 -> 0 in 3 ticks,
     operator command ignored after the request, blend done at +0.40 s, fade at +0.46 s, handoff at +0.80 s, lambda -> k_post by +1.10 s,
     standing reached on still sensors, walking ticks identical to the plain composite walker
  3. launcher refusals (--fake): missing --stop-at, too early, too late (rehearsal: < 1.5 s before the end; powered: < 4 s), no walking
     command, --stop-at on a walking-only bundle
"""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from bluebot_deploy.composite import CompositeActor  # noqa: E402
from bluebot_deploy.controller import WalkController  # noqa: E402
from bluebot_deploy.stop import StopComposite, StopWalkController, is_stop_bundle  # noqa: E402

W = HERE / 'artifacts' / 'walkers'
STOPS = sorted(p.name for p in W.glob('v1[2-9]_*') if is_stop_bundle(p))
R = []


def check(name, ok, detail=''):
    R.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f': {detail}' if detail else ''))


def still(ctl_cls, walker, stop_at=4.0, seconds=8.0, extra=None):
    cfg = json.loads((W / walker / 'deploy_config.json').read_text())
    home = np.array(cfg['home_rad'])
    grav, gyro, q, qd = np.array([0, 0, -1.0]), np.zeros(3), home.copy(), np.zeros(8)
    if ctl_cls is StopWalkController:
        ctl = StopWalkController(cfg, StopComposite(W / walker), stop_at)
    else:
        ctl = WalkController(cfg, extra)
    ctl.start(grav, gyro, q, qd, 0.0, 0.0)
    v, rows = 0.0, []
    for k in range(int(round(seconds / ctl.dt))):
        tgt, info = ctl.act()
        rows.append({'t': ctl.t, 'cmd': ctl.cmd, 'target': tgt, 'stop': info.get('stop'), 'lam': getattr(ctl, 'lam', 1.0)})
        v = min(0.025, v + 0.01 * ctl.dt)
        ctl.set_command(v)
        ctl.advance(grav, gyro, q, qd, 0.0)
    return ctl, rows


def main():
    check('at least one v15_stop bundle is installed', len(STOPS) > 0, str(STOPS))
    for wk in STOPS:
        a = StopComposite(W / wk)
        z = np.load(W / wk / 'test_vectors.npz')
        d = max(float(np.abs(np.clip(a.res(x), -1, 1) - e).max()) for x, e in zip(z['x'], z['e']))
        check(f'{wk}: residual replays {len(z["x"])} recorded vectors', d < 1e-9, f'max diff {d:.1e}')
        ctl, rows = still(StopWalkController, wk)
        L, HO = ctl.stop_log, a.spec.get('handoff')
        check(f'{wk}: request at stop_at (4.00 s)', L['request_t'] is not None and abs(L['request_t'] - 4.0) < 1e-6, str(L['request_t']))
        after = [r for r in rows if r['t'] >= 4.0 - 1e-9]
        cmds = [round(r['cmd'], 6) for r in after[:4]]
        check(f'{wk}: brake 0.025 -> 0 at 0.5 m/s^2 and the operator ramp is ignored afterwards', cmds == [0.015, 0.005, 0.0, 0.0]
              and all(r['cmd'] == 0.0 for r in after[3:]), str(cmds))
        check(f'{wk}: blend done +0.40 s, fade done +0.46 s', abs(L['blend_done_t'] - 4.40) < 1e-6 and abs(L['fade_done_t'] - 4.46) < 1e-6,
              f"{L['blend_done_t']} / {L['fade_done_t']}")
        if HO:
            lam_end = [r['lam'] for r in rows if r['t'] >= 4.0 + HO['delay_s'] + HO['handoff_s'] + 1e-6]
            check(f'{wk}: handoff at +{HO["delay_s"]:g} s, lambda -> {HO["k_post"]:g} after {HO["handoff_s"]:g} s',
                  abs(L['handoff_t'] - 4.0 - HO['delay_s']) < 1e-6 and lam_end and max(abs(x - HO['k_post']) for x in lam_end) < 1e-12,
                  f"handoff {L['handoff_t']}, lambda after {lam_end[0] if lam_end else None}")
        else:
            check(f'{wk}: no handoff, lambda stays 1', L['handoff_t'] is None and all(r['lam'] == 1.0 for r in rows))
        check(f'{wk}: standing reached on still sensors after fade + blend + 0.5 s window + 0.5 s hold',
              L['standing_t'] is not None and L['standing_t'] >= 4.46 + 0.5, str(L['standing_t']))
        # walking ticks identical to the plain composite walker of the same networks (feats 0, lambda 1 = the trained walker inputs)
        class _Plain(CompositeActor):
            def __init__(self, f):
                self.inner = StopComposite(f)
                self.needs_time = True
            def __call__(self, obs, t):
                self.inner.feats, self.inner.lam = np.zeros(5), 1.0
                return self.inner(obs, t)
        _, plain = still(WalkController, wk, seconds=3.9, extra=_Plain(W / wk))
        d = max(float(np.abs(p['target'] - r['target']).max()) for p, r in zip(plain, rows))
        check(f'{wk}: walking ticks before the request = the plain walker pipeline', d == 0.0, f'max diff {d:.1e}')
    if STOPS:
        wk = STOPS[0]
        py = sys.executable
        cases = [(['--walker', wk, '--seconds', '10', '--command', '0.025'], 'give --stop-at'),
                 (['--walker', wk, '--seconds', '10', '--command', '0.025', '--stop-at', '2'], 'refused'),
                 (['--walker', wk, '--seconds', '5', '--command', '0.025', '--stop-at', '4'], 'refused'),
                 (['--walker', wk, '--enable-motion', '--floor', '--floor-seconds', '15', '--hold-for-lowering', '--cover', 'both',
                   '--mass-kg', '1.76', '--stop-at', '12'], 'so standing can be reached and held'),
                 (['--walker', wk, '--seconds', '10', '--stop-at', '4'], 'give a walking command'),
                 (['--walker', 'v13_cl_str_4000k', '--seconds', '5', '--command', '0.025', '--stop-at', '4'], 'only for Stop_and_Stand')]
        for args, want in cases:
            p = subprocess.run([py, str(HERE / 'ppo_suspended_test.py'), '--fake', *args], capture_output=True, text=True, timeout=120,
                               env={**__import__('os').environ, 'PYTHONDONTWRITEBYTECODE': '1'})
            check(f"launcher refuses {' '.join(args[2:])}", p.returncode != 0 and want in (p.stdout + p.stderr), (p.stdout + p.stderr).strip()[-120:])
    n = sum(R)
    print(f'\n{n}/{len(R)} passed: ' + ('ALL STOP-ADAPTER TESTS PASSED' if n == len(R) else 'FAILURES'))
    return 0 if n == len(R) else 1


if __name__ == '__main__':
    sys.exit(main())
