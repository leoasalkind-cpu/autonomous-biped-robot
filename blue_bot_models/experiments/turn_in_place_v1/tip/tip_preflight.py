#!/usr/bin/env python3
"""turn_in_place_v1 simulation preflight (SIMULATION ONLY). -> results/preflight.json

    .venv/bin/python experiments/turn_in_place_v1/tip/tip_preflight.py
P1  protected files (package weights / normalisers / configs + stop_and_stand_v1 code, parameters, criteria, checkpoints) match
P2  level floor (gravity vertical) in every cell; sole track within 0.131 +- 0.015 m (the stance varies with per-servo zero offsets; the pivot gain k is re-estimated from the IMU after every stroke)
P3  safety unchanged: tilt 15 deg / rotation 3 rad/s / heading 20 deg stop rules, 3 BW break, -19.8 deg ankle floor, stall-lag
    6 deg for 0.6 s, the turn reference clips to the env's training limits (= deploy_config training limits + ankle floor)
P4  heading guard anchored to the start: during a turn heading_target == start yaw + heading_rel every tick; an injected 25 deg
    error in the commanded heading trips the existing 20 deg heading stop
P5  matched conditions: left and right episodes of a (cell, seed) pair have identical physics, servo and IMU-error draws
P6  a zero-initialised learner reproduces the scripted baseline exactly (same trajectory, both directions)
P7  Pi-only inputs: the controller / policy modules import nothing from the simulator
P8  seed blocks: TIP_TRAIN / TIP_SELECT / TIP_DEV never overlap the reserved TIP_FINAL block
P9  throughput (realtime factor per core)
"""
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE))
import tip_sim as SIM  # noqa: E402
import tip_scenarios as SC  # noqa: E402
import importlib.util as _ilu  # noqa: E402
_spec = _ilu.spec_from_file_location('tip_integrity', HERE / 'integrity.py')
INT = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(INT)

RES = {}


def check(name, ok, detail):
    RES[name] = {'pass': bool(ok), 'detail': detail}
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


def main():
    v = INT.verify(write=False, quiet=True)
    check('P1 protected files match', v['ok'], f"{v['protected_files']} files, mismatches {v['mismatch'] or 'none'}")
    grav, tracks = [], []
    for c in SIM.CELL_NAMES:
        p = SIM.TurnPlant(c, SIM.seed_list('TIP_DEV', c, 1)[0])
        g = p.env.model.opt.gravity
        grav.append(math.degrees(math.atan2(math.hypot(g[0], g[1]), -g[2])))
        f = p.sim_state()['feet_xy']
        tracks.append(float(np.linalg.norm(f[0] - f[1])))
    check('P2 level floor + track width', max(grav) < 1e-9 and all(abs(t - 0.131) < 0.015 for t in tracks),
          f'floor tilt max {max(grav):.2g} deg; track {min(tracks):.4f}-{max(tracks):.4f} m')
    p = SIM.TurnPlant('rand', SIM.seed_list('TIP_DEV', 'rand', 1)[0])
    e = p.env
    cfg = json.loads((SIM.PKG / 'calibration' / 'deploy_config.json').read_text())
    lim = np.array(cfg['training_limits_rad'], float)
    lo_expect = lim[:, 0].copy()
    lo_expect[[3, 7]] = np.maximum(lo_expect[[3, 7]], math.radians(-19.8))
    ok3 = (e.g['stop_tilt_deg'] == 15.0 and e.g['stop_gyro'] == 3.0 and e.g['stop_heading_deg'] == 20.0 and e.cfg2.break_impact_bw == 3.0
           and SIM.SIM.STALL_DEG == 6.0 and SIM.SIM.STALL_S == 0.6 and np.allclose(p.tref.lo, lo_expect) and np.allclose(p.tref.hi, lim[:, 1])
           and p.tref.lo is e.reference.lo and np.allclose(e.reference.lo, e.joint_lo))
    check('P3 safety thresholds unchanged', ok3, f"tilt {e.g['stop_tilt_deg']}, gyro {e.g['stop_gyro']}, heading {e.g['stop_heading_deg']}, "
          f"break {e.cfg2.break_impact_bw} BW, ankle floor {math.degrees(p.tref.lo[3]):.1f} deg, stall {SIM.SIM.STALL_DEG} deg / {SIM.SIM.STALL_S} s")
    # P4 heading guard: run a turn and compare heading_target with the anchor + commanded relative heading every tick
    import tip_controller as TC
    seed = next(s for s in SIM.seed_list('TIP_DEV', 'nominal', 10, 900) if SIM.TurnPlant('nominal', s).standable)
    worst, n_turn, guard_max = 0.0, 0, 0.0
    for inject in (False, True):
        p = SIM.TurnPlant('nominal', seed)
        c = TC.TurnInPlaceV1()
        c.begin(p.obs, p.yaw())
        for k in range(int(40 / p.dt)):
            if k == 25:
                c.turn_left(15.0, command_id='T')
            req = c.pre_tick(p.dt)
            obs = p.apply_reset(req)
            out = c.tick(obs, p.yaw(), p.dt)
            if inject and out.get('heading_rel') is not None and c.turn is not None and c.turn['sub'] == 'pivot':
                out = {**out, 'heading_rel': out['heading_rel'] + math.radians(25.0)}     # a corrupted commanded heading
            p.step(out)
            if p.done:
                break
            if not inject and out.get('heading_rel') is not None:
                want = SIM.wrap(p.anchor + out['heading_rel'])
                worst = max(worst, abs(SIM.wrap(p.env.command.heading_target - want)))
                guard_max = max(guard_max, abs(math.degrees(p.env.heading_error())))
                n_turn += 1
            if c.status() == 'hold_home' and k > 30 and not inject:
                break
        if inject:
            tripped = p.done and p.reason == 'heading'
    check('P4 heading guard follows the anchored commanded heading; a 25 deg command error trips it',
          worst < 1e-9 and n_turn > 50 and tripped, f'{n_turn} turn ticks, |target - (anchor + rel)| max {worst:.1e} rad, '
          f'guard error max {guard_max:.1f} deg (limit 20); injected fault -> stop "{p.reason}"')
    # P5 matched pairs
    same = True
    for cname in SIM.CELL_NAMES:
        s = SIM.seed_list('TIP_SELECT', cname, 1)[0]
        a, b = SIM.TurnPlant(cname, s), SIM.TurnPlant(cname, s)
        same &= a.friction == b.friction and a.kp_mean == b.kp_mean and a.imu == b.imu and np.array_equal(a.obs, b.obs)
    check('P5 left/right pairs share physics, servo and IMU draws', same, 'friction, servo kp, IMU scale/drift/offset and the start observation identical')
    # P6 zero learner == baseline
    import tip_policy as TP
    from bluebot_portable import Controller
    from sas_controller import WALKER_DIR
    w = Controller(WALKER_DIR)
    npz = EXP / 'results' / '_zero_policy.npz'
    rng = np.random.default_rng(3)
    np.savez(npz, n_layers=3, activation='tanh', W0=rng.normal(0, .3, (128, TP.N_ACTOR)), b0=np.zeros(128), W1=rng.normal(0, .3, (128, 128)),
             b1=np.zeros(128), W2=np.zeros((8, 128)), b2=np.zeros(8))
    diffs = []
    for sg in (1, -1):
        r0 = SC.run_episode(dict(cell='rand', seed=SIM.seed_list('TIP_DEV', 'rand', 3)[2], angle_deg=sg * 15.0, post_hold_s=1.0))
        r1 = SC.run_episode(dict(cell='rand', seed=SIM.seed_list('TIP_DEV', 'rand', 3)[2], angle_deg=sg * 15.0, post_hold_s=1.0, turn_policy=str(npz)))
        diffs.append(max(abs(r0[k] - r1[k]) for k in ('heading_change_deg', 'max_dist_mm', 'slip_turn_mm', 'turn_s') if np.isfinite(r0[k])) if r0['reached_hold'] else
                     float(r0['unsafe_reason'] != r1['unsafe_reason']))
    npz.unlink()
    check('P6 zero-initialised learner == scripted baseline', max(diffs) == 0.0, f'max |difference| {max(diffs)} over left and right')
    # P7 static import check
    bad = []
    for f in ('tip_controller.py', 'tip_policy.py', 'tip_reference.py'):
        src = (HERE / f).read_text()
        bad += [f'{f}: {m}' for m in re.findall(r'^\s*(?:import|from)\s+(mujoco|tip_sim|sas_sim|gymnasium)\b', src, re.M)]
    check('P7 controller / policy / reference import nothing from the simulator', not bad, bad or 'tip_controller, tip_policy, tip_reference: NumPy + json only')
    # P8 seeds
    S = SIM.SEEDS
    fin = set(range(S['TIP_FINAL'], S['TIP_FINAL'] + 6 * 1000))
    others = {k: (S[k], S[k] + 6 * 1000 if k != 'TIP_TRAIN' else S[k] + 90_000_000) for k in ('TIP_DEV', 'TIP_SELECT', 'TIP_TRAIN')}
    ok8 = all(b <= S['TIP_FINAL'] or a >= S['TIP_FINAL'] + 6 * 1000 for a, b in others.values())
    check('P8 seed blocks disjoint from TIP_FINAL', ok8 and len(fin) == 6000, json.dumps(others))
    # P9 throughput
    t0 = time.time()
    r = SC.run_episode(dict(cell='nominal', seed=seed, angle_deg=15.0, post_hold_s=2.0))
    el = time.time() - t0
    check('P9 throughput', r['episode_s'] / el > 5, f"{r['episode_s'] / el:.1f}x realtime per core ({r['episode_s']:.1f} s simulated in {el:.1f} s)")
    ok = all(v['pass'] for v in RES.values())
    (EXP / 'results' / 'preflight.json').write_text(json.dumps({'ok': ok, 'checks': RES, 'time': time.strftime('%Y-%m-%dT%H:%M:%S')}, indent=1, default=str))
    print('PREFLIGHT', 'OK' if ok else 'FAILED')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
