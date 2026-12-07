#!/usr/bin/env python3
"""turn_in_place_v1 unit tests (NumPy only, no simulator).

    .venv/bin/python experiments/turn_in_place_v1/tip/tip_unit_tests.py
U1 turn reference = the walking reference bit-for-bit when no turn is commanded (random phases / speeds / times / amplitudes);
U2 walker parity through the turn controller (forward walking via move_forward = the recorded SB3 V06-B3-A actions);
U3 command semantics: turn_left/turn_right signs, duplicates, invalid angles, turns only from HOLD_HOME, forward only from
   HOLD_HOME, stop during a turn, e-stop latch, watchdog;
U4 the heading-guard command: monotonic in the turn direction, never beyond the target, never more than lead_max ahead;
U5 mirror symmetry of the learned residual (random weights): policy(mirror(x)) == mirror(policy(x)); zero output layer -> 0;
U6 the feature mirror map matches the controller: a left-turn state and the mirrored right-turn state give mirrored features.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE))
import tip_controller as TC  # noqa: E402
import tip_policy as TP  # noqa: E402
from sas_controller import WALKER_DIR, I_GYRO, I_QD  # noqa: E402

RES = []


def check(name, ok, detail=''):
    RES.append({'test': name, 'pass': bool(ok), 'detail': detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


def quiet(obs):
    o = np.array(obs, float)
    o[I_GYRO] = 0.0
    o[I_QD] = 0.0
    return o


def main():
    z = np.load(WALKER_DIR / 'test_vectors.npz')
    dt = 0.02
    # ------------------------------------------------------------------ U1
    sys.path.insert(0, str(TC.PKG / 'repo'))
    from blue_bot_rl.v2.reference import ReferenceParams, SteppingReference
    from tip_reference import TurnReference
    cfg = json.loads((TC.PKG / 'calibration' / 'deploy_config.json').read_text())
    lim = np.array(cfg['training_limits_rad'], float)
    base = SteppingReference(ReferenceParams.from_dict(cfg['reference_params']), cfg['home_rad'], lim[:, 0], lim[:, 1], cfg['roll_out_sign'])
    tr = TurnReference(base)
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(3000):
        ph, v, t, a = rng.uniform(), rng.uniform(-0.02, 0.08), rng.uniform(0, 3), rng.uniform(0, 1)
        worst = max(worst, float(np.abs(tr.targets(ph, v, t, a) - base.targets(ph, v, t, a)).max()))
    check('U1 turn reference == walking reference without a turn', worst == 0.0, f'max |diff| {worst:.1e} rad over 3000 samples')
    tr.foot_off = np.array([0.01, -0.01])
    q = tr.targets(0.3, 0.0, 5.0, 0.0)
    check('U1b pivot offsets act while standing (amplitude 0)', float(np.abs(q - base.targets(0.3, 0.0, 5.0, 0.0)).max()) > 0.01,
          f'{np.degrees(q - base.home).round(2).tolist()} deg')
    # ------------------------------------------------------------------ U2
    c = TC.TurnInPlaceV1()
    c.begin(z['obs'][0], 0.0)
    e = c.move_forward(1.0, command_id='A')
    dmax = 0.0
    for o, a_rec in zip(z['obs'], z['action_sb3']):
        c.pre_tick(dt)
        out = c.tick(o, 0.0, dt)
        dmax = max(dmax, float(np.abs(out['action'] - a_rec).max()))
    check('U2 forward walking through turn_in_place_v1 = recorded V06-B3-A actions', e['accepted'] and dmax < 1e-5, f'max |diff| {dmax:.2e}')
    # ------------------------------------------------------------------ U3
    o0 = quiet(z['obs'][0])
    c = TC.TurnInPlaceV1()
    c.begin(o0, 0.0)
    r1 = c.turn_left(15.0, command_id='L1')
    sgn = c.turn['target'] > 0
    r2 = c.turn_right(15.0, command_id='R1')                     # busy
    r3 = c.turn_left(15.0, command_id='L1')                      # duplicate
    r4 = c.move_forward(0.5, command_id='F1')                    # forward only from HOLD_HOME
    check('U3a turn_left accepted from HOLD_HOME, signed +', r1['accepted'] and sgn and c.status() == 'turning', r1['why'])
    check('U3b second turn while turning rejected', not r2['accepted'], r2['why'])
    check('U3c duplicate command id rejected', not r3['accepted'], r3['why'])
    check('U3d move_forward while turning rejected (no walking)', not r4['accepted'] and c.sas.status() == 'standing', r4['why'])
    s1 = c.stop_and_stand(command_id='S1')
    check('U3e stop_and_stand during a turn: no further pivots, settles to HOLD_HOME',
          s1['accepted'] and c.turn['abort'] and c.turn['target'] == c.turn['progress'], s1['why'])
    for k in range(600):
        c.pre_tick(dt)
        c.tick(o0, 0.0, dt)
        if c.status() == 'hold_home':
            break
    check('U3f aborted turn reaches HOLD_HOME on quiet sensors', c.status() == 'hold_home', f'after {k * dt:.2f} s, status {c.status()}')
    c2 = TC.TurnInPlaceV1()
    c2.begin(o0, 0.0)
    rr = c2.turn_right(30.0, command_id='R1')
    check('U3g turn_right = the same command with a negative signed angle', rr['accepted'] and abs(c2.turn['target'] + math.radians(30)) < 1e-12, '')
    c3 = TC.TurnInPlaceV1()
    c3.begin(o0, 0.0)
    bad = [c3.turn_left(a, command_id=f'B{i}')['accepted'] for i, a in enumerate((0.0, 720.0, float('nan'), float('inf')))]
    check('U3h invalid angles rejected (0, 720, nan, inf)', not any(bad), str(bad))
    c3.move_forward(0.5, command_id='F')
    rw = c3.turn_left(15.0, command_id='W')
    check('U3i turn while walking rejected (turns start only from settled HOLD_HOME)', not rw['accepted'] and c3.status() == 'walking', rw['why'])
    c4 = TC.TurnInPlaceV1()
    c4.begin(o0, 0.0)
    c4.emergency_stop()
    re_ = c4.turn_left(15.0, command_id='E')
    out = c4.tick(o0, 0.0, dt)
    check('U3j e-stop latches (turn refused, torque off)', not re_['accepted'] and out['torque_off'] and c4.status() == 'estop', re_['why'])
    c5 = TC.TurnInPlaceV1()
    c5.begin(o0, 0.0)
    c5.turn_left(15.0, command_id='L')
    c5.tick(o0, 0.0, dt)
    c5.t += 0.5                                                 # a stalled control loop
    out = c5.tick(o0, 0.0, dt)
    check('U3k watchdog: a 0.5 s gap trips the e-stop', out['torque_off'] and c5.status() == 'estop', '')
    # ------------------------------------------------------------------ U4
    c6 = TC.TurnInPlaceV1()
    c6.begin(o0, 0.0)
    c6.turn_left(45.0, command_id='L')
    hs, ok, prog = [], True, 0.0
    lead = math.radians(c6.p['lead_max_deg'])
    for k in range(2000):
        prog = min(prog + rng.uniform(-0.002, 0.004), math.radians(46))          # noisy, slow, sometimes backwards
        c6.pre_tick(dt)
        out = c6.tick(o0, prog, dt)
        h = out['heading_rel']
        if h is None:
            break
        if hs and h < hs[-1] - 1e-12:
            ok = False
        if h > math.radians(45) + 1e-12 or (c6.turn is not None and c6.turn['sub'] != 'settle' and h > max(prog, max(hs) if hs else 0) + lead + 1e-9):
            ok = False
        hs.append(h)
    check('U4 heading-guard command: monotonic, <= target, <= lead ahead of the measured turn', ok and len(hs) > 100,
          f'{len(hs)} ticks, final {math.degrees(hs[-1]):.1f} deg')
    # ------------------------------------------------------------------ U5
    from bluebot_portable import Controller
    w = Controller(WALKER_DIR)
    perm, sign, aperm, asign = TP.mirror_maps(w)
    npz = EXP / 'results' / '_unit_random_policy.npz'
    Ws = [rng.normal(0, 0.3, (64, TP.N_ACTOR)), rng.normal(0, 0.3, (64, 64)), rng.normal(0, 0.3, (8, 64))]
    np.savez(npz, n_layers=3, activation='tanh', W0=Ws[0], b0=rng.normal(0, .1, 64), W1=Ws[1], b1=rng.normal(0, .1, 64), W2=Ws[2], b2=rng.normal(0, .1, 8))
    pol = TP.NumpyTurnPolicy(npz, w)
    err = 0.0
    for _ in range(200):
        x = rng.normal(0, 1, TP.N_ACTOR)
        err = max(err, float(np.abs(pol.mean(x[perm] * sign) - pol.mean(x)[aperm] * asign).max()))
    check('U5 learned residual is mirror-symmetric: pi(Mx) = M pi(x)', err < 1e-12, f'max |diff| {err:.1e}')
    np.savez(npz, n_layers=3, activation='tanh', W0=Ws[0], b0=np.zeros(64), W1=Ws[1], b1=np.zeros(64), W2=np.zeros((8, 64)), b2=np.zeros(8))
    zp = TP.NumpyTurnPolicy(npz, w)
    check('U5b zero output layer -> exactly the scripted baseline', float(np.abs(zp(z['obs'][0], np.ones(14), np.ones(8))).max()) == 0.0, '')
    npz.unlink()
    # ------------------------------------------------------------------ U6
    cl, cr = TC.TurnInPlaceV1(walker=w), TC.TurnInPlaceV1(walker=w)
    for c_, sg in ((cl, 1), (cr, -1)):
        c_.begin(o0, 0.0)
        (c_.turn_left if sg > 0 else c_.turn_right)(30.0, command_id='X')
        T = c_.turn
        T.update(progress=sg * 0.1, h_cmd=sg * 0.15, stroke=sg * 0.012, off=np.array([sg * 0.012, -sg * 0.012]) if sg > 0 else np.array([-0.012, 0.012]),
                 sub='reset', t_sub=0.4, amp=0.6, beta=0.2, k=0.47)
    fl, fr = cl.features(), cr.features()
    mf = fl[TP.FEAT_PERM] * np.array(TP.FEAT_SIGN)
    check('U6 left-turn features mirrored == right-turn features', float(np.abs(mf - fr).max()) < 1e-12, f'{np.round(fl, 3).tolist()}')
    (EXP / 'results' / 'unit_tests.json').write_text(json.dumps(RES, indent=1))
    n_fail = sum(not r['pass'] for r in RES)
    print(f'{len(RES) - n_fail}/{len(RES)} passed')
    sys.exit(1 if n_fail else 0)


if __name__ == '__main__':
    main()
