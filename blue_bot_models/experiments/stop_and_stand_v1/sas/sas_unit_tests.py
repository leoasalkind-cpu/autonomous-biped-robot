#!/usr/bin/env python3
"""stop_and_stand_v1 controller unit tests (NumPy only, no simulator): command semantics + walker parity.

    python3 -I experiments/stop_and_stand_v1/sas/sas_unit_tests.py
1. WALKER PARITY: while walking, the controller's action equals the recorded SB3 action of the frozen V06-B3-A 300K controller
   (portable/v06b3a_300k/test_vectors.npz, 500 ticks at 0.070 m/s) and its command equals the trained 0.014 m/s^2 ramp.
2. COMMAND SEMANTICS on recorded / quiet observations: duplicate ids, repeated stops, silence, the cancelled goal's timers,
   queued restart, invalid distances, emergency stop latch, control-loop watchdog.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from sas_controller import StopAndStandV1, WALKER_DIR, I_GYRO, I_QD  # noqa: E402

RES = []


def check(name, ok, detail=''):
    RES.append({'test': name, 'pass': bool(ok), 'detail': detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


def quiet(obs):
    o = np.array(obs, float)
    o[I_GYRO] = 0.0
    o[I_QD] = 0.0
    return o


class Clock:
    """observations whose gait clock advances like the real one (period 0.6 s)."""
    def __init__(self, base):
        self.base, self.ph = np.array(base, float), 0.0

    def __call__(self, dt=0.02):
        o = self.base.copy()
        o[93], o[94] = np.sin(2 * np.pi * self.ph), np.cos(2 * np.pi * self.ph)
        self.ph = (self.ph + dt / 0.6) % 1.0
        return o


def main():
    z = np.load(WALKER_DIR / 'test_vectors.npz')
    dt = 0.02
    # ------------------------------------------------------------------ 1. walker parity
    c = StopAndStandV1()
    c.begin(z['obs'][0], 0.0)
    c.move_forward(1.0, command_id='A')
    dmax, vs = 0.0, []
    for k, (o, t, a_rec) in enumerate(zip(z['obs'], z['t'], z['action_sb3'])):
        req = c.pre_tick(dt)
        out = c.tick(o, 0.0, dt)
        dmax = max(dmax, float(np.abs(out['action'] - a_rec).max()))
        vs.append(out['cmd'])
    v_ref = np.minimum(0.07, 0.014 * dt * np.arange(1, len(vs) + 1))
    check('walker parity: actions == recorded V06-B3-A SB3 actions', dmax < 1e-4, f'{len(vs)} ticks, max |diff| {dmax:.2e}')
    check('walker parity: command ramp == trained 0.014 m/s^2 to 0.070', float(np.abs(np.array(vs) - v_ref).max()) < 1e-12,
          f'final cmd {vs[-1]:.4f} m/s; t_walk-aligned startup window (w = 1 to 1.5 s)')
    # ------------------------------------------------------------------ 2. semantics
    o_walk = z['obs'][300]
    qc = Clock(quiet(z['obs'][0]))
    c = StopAndStandV1()
    c.begin(qc(), 0.0)
    check('initial status is standing', c.status() == 'standing')
    r = c.move_forward(1.0, command_id='A')
    check('move_forward accepted from standing', r['accepted'] and c.status() == 'walking')
    for _ in range(50):
        c.pre_tick(dt); c.tick(o_walk, 0.0, dt)
    r = c.stop_and_stand(command_id='S1')
    check('stop_and_stand cancels the active goal immediately', r['accepted'] and c.status() == 'stopping' and 'A' in c.cancelled and c.goal is None)
    out = c.tick(o_walk, 0.0, dt)
    check('stopping reported during the transition', out['status'] == 'stopping')
    r = c.stop_and_stand(command_id='S2')
    check('repeated stop during the transition: no change', r['accepted'] and c.status() == 'stopping' and 'no change' in r['why'])
    r = c.move_forward(1.0, command_id='A')
    check('re-delivered cancelled walk command (same id) ignored', not r['accepted'] and c.pending is None)
    n = 0
    while c.status() != 'standing' and n < 1000:
        c.pre_tick(dt); c.tick(qc(), 0.0, dt); n += 1
    check('standing reported once settled', c.status() == 'standing', f'{n} ticks after the transition began')
    amps, cmds, modes = [], [], set()
    for k in range(int(120 / dt)):                     # 120 s of silence: outlasts every timer of the cancelled 1 m goal
        if k == 100:
            c.stop_and_stand(command_id='S3')
            c.stop_and_stand(command_id='S1')          # duplicate id
            c.move_forward(1.0, command_id='A')        # duplicate of the cancelled walk
        req = c.pre_tick(dt)
        out = c.tick(qc(), 0.0, dt)
        amps.append(out['amp']); cmds.append(out['cmd']); modes.add(out['status'])
        if req['reset_clock']:
            modes.add('RESTARTED')
    check('silence / timers / repeated + duplicate commands leave it standing (120 s)',
          modes == {'standing'} and max(amps) == 0.0 and max(cmds) == 0.0, f'modes seen {sorted(modes)}')
    r = c.move_forward(0.25, command_id='B')
    req = c.pre_tick(dt)
    out = c.tick(qc(), 0.0, dt)
    check('fresh move_forward restarts cleanly (clock reset, startup window from t = 0)',
          r['accepted'] and req['reset_clock'] and c.status() == 'walking' and abs(c.t_walk - dt) < 1e-12)
    for bad in (0.0, -0.5, 7.0, float('nan')):
        c2 = StopAndStandV1(); c2.begin(qc(), 0.0)
        r = c2.move_forward(bad)
        check(f'invalid distance {bad} rejected', not r['accepted'] and c2.status() == 'standing')
    # queued restart: fresh command while stopping starts only after standing
    c3 = StopAndStandV1(); c3.begin(qc(), 0.0); c3.move_forward(1.0, command_id='A')
    for _ in range(20):
        c3.pre_tick(dt); c3.tick(o_walk, 0.0, dt)
    c3.stop_and_stand(command_id='S')
    r = c3.move_forward(0.5, command_id='C')
    started_early = False
    for _ in range(400):
        req = c3.pre_tick(dt)
        if req['reset_clock'] and c3.status() == 'walking' and not any(e.get('kind') == 'standing' for e in c3.events):
            started_early = True
        c3.tick(qc(), 0.0, dt)
    ks = [e.get('kind') for e in c3.events]
    check('fresh command during stopping is queued until standing', r['accepted'] and not started_early and
          ks.index('standing') < len(ks) - 1 - ks[::-1].index('walk_start'))
    # a stop cancels a queued command
    c4 = StopAndStandV1(); c4.begin(qc(), 0.0); c4.move_forward(1.0, command_id='A')
    c4.pre_tick(dt); c4.tick(o_walk, 0.0, dt)
    c4.stop_and_stand(command_id='S'); c4.move_forward(0.5, command_id='C'); c4.stop_and_stand(command_id='S9')
    check('a later stop cancels a queued move', c4.pending is None and 'C' in c4.cancelled)
    # emergency stop latch
    c5 = StopAndStandV1(); c5.begin(qc(), 0.0); c5.move_forward(1.0)
    c5.pre_tick(dt); c5.tick(o_walk, 0.0, dt)
    c5.emergency_stop()
    out = c5.tick(o_walk, 0.0, dt)
    r = c5.move_forward(0.5)
    check('emergency stop latches (torque-off request, new commands refused)', out['torque_off'] and not r['accepted'] and c5.status() == 'estop')
    # watchdog: a missed tick (controller time jumps) trips the latch
    c6 = StopAndStandV1(); c6.begin(qc(), 0.0)
    c6.tick(qc(), 0.0, dt)
    c6.t += 0.25                                         # 250 ms without a tick
    out = c6.tick(qc(), 0.0, dt)
    check('control-loop watchdog (>100 ms between ticks) -> emergency stop', c6.watchdog_tripped and out['torque_off'])
    # goal completion: odometry braking ends in standing, goal marked completed
    c7 = StopAndStandV1({'odo_gain': 1.0, 'stop_time_s': 0.5}); c7.begin(qc(), 0.0); c7.move_forward(0.05, command_id='G')
    for _ in range(1500):
        c7.pre_tick(dt); c7.tick(qc() if c7.status() != 'walking' else o_walk, 0.0, dt)
    check('move_forward goal brakes on odometry and completes standing', 'G' in c7.completed and c7.status() == 'standing')
    out = HERE.parent / 'results' / 'unit_tests.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(RES, indent=1))
    ok = all(r['pass'] for r in RES)
    print(f"UNIT TESTS {'OK' if ok else 'FAILED'}: {sum(r['pass'] for r in RES)}/{len(RES)}")
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
