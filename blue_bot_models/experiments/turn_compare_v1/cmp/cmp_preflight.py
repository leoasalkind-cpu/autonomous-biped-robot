#!/usr/bin/env python3
"""turn_compare_v1 simulation preflight for B1 / C1 (SIMULATION ONLY). -> results/preflight.json

    .venv/bin/python experiments/turn_compare_v1/cmp/cmp_preflight.py
Q1  protected files match (package, stop_and_stand_v1, turn_in_place_v1 incl. every Pilot A checkpoint); arc criteria frozen
Q2  safety unchanged: tilt 15 deg / rotation 3 rad/s / heading 20 deg stops, 3 BW break, -19.8 deg ankle floor, stall-lag 6 deg / 0.6 s
Q3  heading guard anchored to the start: heading_target == start yaw + heading_rel every arc tick; an injected 25 deg error trips it
Q4  B and C differ only in the radius: same scripted parameters, same policy shapes / features / mirror maps, same reward and PPO config
Q5  arc_policy is exactly mirror-symmetric (random weights: delta(mirror x) == mirror delta(x)); feature mirror map is an involution
Q6  a zero-initialised learner reproduces the scripted arc exactly (both radii, both directions)
Q7  Pi-only inputs: arc_controller / arc_policy import nothing from the simulator; the learner's actor input is the 126 Pi features
Q8  command handling (turn_commands scenario): re-delivered / stop / invalid commands never move it, walking only on move_forward
Q9  seed blocks: CMP_DEV / CMP_SELECT / ARC_TRAIN never overlap CMP_FINAL nor any earlier experiment's block
Q10 one scripted episode per radius runs end to end with every metric finite (heading, arc deviation, endpoint, swept area)
"""
import importlib.util as _ilu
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
import cmp_sim as CS  # noqa: E402
import cmp_scenarios as SC  # noqa: E402
_spec = _ilu.spec_from_file_location('cmp_integrity', HERE / 'integrity.py')
INT = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(INT)

RES = {}


def check(name, ok, detail):
    RES[name] = {'pass': bool(ok), 'detail': detail}
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


def first_standable(cell, block='CMP_DEV', offset=500):
    return next(s for s in CS.seed_list(block, cell, 20, offset) if CS.TurnPlant(cell, s).standable)


def main():
    import arc_criteria as AC
    import arc_policy as AP
    import arc_controller as ACTL
    import arc_train as ATR
    v = INT.verify(write=False, quiet=True)
    AC.check_frozen()
    check('Q1 protected files match; arc criteria frozen', v['ok'], f"{v['protected_files']} files, mismatches {v['mismatch'] or 'none'}")
    p = CS.TurnPlant('rand', first_standable('rand'))
    e = p.env
    cfg = json.loads((CS.PKG / 'calibration' / 'deploy_config.json').read_text())
    lim = np.array(cfg['training_limits_rad'], float)
    lo = lim[:, 0].copy()
    lo[[3, 7]] = np.maximum(lo[[3, 7]], math.radians(-19.8))
    ok = (e.g['stop_tilt_deg'] == 15.0 and e.g['stop_gyro'] == 3.0 and e.g['stop_heading_deg'] == 20.0 and e.cfg2.break_impact_bw == 3.0
          and CS.TSIM.SIM.STALL_DEG == 6.0 and CS.TSIM.SIM.STALL_S == 0.6 and np.allclose(e.reference.lo, lo) and np.allclose(e.reference.hi, lim[:, 1]))
    check('Q2 safety thresholds unchanged', ok, f"tilt {e.g['stop_tilt_deg']}, gyro {e.g['stop_gyro']}, heading {e.g['stop_heading_deg']}, "
          f"break {e.cfg2.break_impact_bw} BW, ankle floor {math.degrees(e.reference.lo[3]):.1f} deg, stall {CS.TSIM.SIM.STALL_DEG} deg / {CS.TSIM.SIM.STALL_S} s")
    # Q3 guard
    seed = first_standable('nominal')
    worst, n_turn, tripped = 0.0, 0, False
    for inject in (False, True):
        p = CS.TurnPlant('nominal', seed)
        c = ACTL.ArcTurnV1(0.20)
        c.begin(p.obs, p.yaw())
        for k in range(int(20 / p.dt)):
            if k == 25:
                c.turn_left(45.0, command_id='T')
            req = c.pre_tick(p.dt)
            obs = p.apply_reset(req)
            out = c.tick(obs, p.yaw(), p.dt)
            if inject and out.get('heading_rel') is not None and k > 60:
                out = {**out, 'heading_rel': out['heading_rel'] + math.radians(25.0)}
            p.step(out)
            if p.done:
                break
            if not inject and out.get('heading_rel') is not None:
                worst = max(worst, abs(CS.wrap(p.env.command.heading_target - CS.wrap(p.anchor + out['heading_rel']))))
                n_turn += 1
            if c.status() == 'hold_home' and k > 30 and not inject:
                break
        if inject:
            tripped = p.done and p.reason == 'heading'
    check('Q3 heading guard anchored; a 25 deg command error trips it', worst < 1e-9 and n_turn > 50 and tripped,
          f'{n_turn} arc ticks, |target - (anchor + rel)| max {worst:.1e} rad; injected fault -> stop "{p.reason}"')
    # Q4 B vs C identical apart from the radius
    from bluebot_portable import Controller
    from sas_controller import WALKER_DIR
    w = Controller(WALKER_DIR)
    cB, cC = ACTL.ArcTurnV1(CS.RADII['B'], walker=w), ACTL.ArcTurnV1(CS.RADII['C'], walker=w)
    same = cB.p == cC.p and cB.sas.p == cC.sas.p
    src = (HERE / 'arc_train.py').read_text()
    radius_uses = set(re.findall(r'RADII\[([^\]]*)\]', src))
    check('Q4 B and C differ only in the radius', same and radius_uses == {'a.branch'} and set(CS.RADII) == {'B', 'C'},
          f"scripted params identical: {same}; arc_train reads the radius only from --branch; PPO / reward / gate / features shared; radii {CS.RADII}")
    # Q5 mirror symmetry
    rng = np.random.default_rng(5)
    npz = EXP / 'results' / '_rand_arc_policy.npz'
    np.savez(npz, n_layers=3, activation='tanh', W0=rng.normal(0, .2, (128, AP.N_ACTOR)), b0=rng.normal(0, .1, 128), W1=rng.normal(0, .2, (128, 128)),
             b1=rng.normal(0, .1, 128), W2=rng.normal(0, .5, (AP.N_ACT, 128)), b2=rng.normal(0, .1, AP.N_ACT))
    pol = AP.NumpyArcPolicy(npz, w)
    errs = []
    for _ in range(50):
        x = rng.normal(0, 1, AP.N_ACTOR)
        m1 = pol.mean(x)
        m2 = pol.mean(x[pol.perm] * pol.sign)
        errs.append(float(np.abs(m2 - m1[pol.aperm] * pol.asign).max()))
    perm, sign = pol.perm, pol.sign
    invol = np.array_equal(perm[perm], np.arange(AP.N_ACTOR)) and np.allclose(sign * sign[perm], 1.0)
    npz.unlink()
    check('Q5 arc policy exactly mirror-symmetric', max(errs) < 1e-12 and invol, f'max |mirror error| {max(errs):.1e} over 50 random inputs; mirror map involution {invol}')
    # Q6 zero learner == scripted
    npz = EXP / 'results' / '_zero_arc_policy.npz'
    np.savez(npz, n_layers=3, activation='tanh', W0=rng.normal(0, .3, (128, AP.N_ACTOR)), b0=np.zeros(128), W1=rng.normal(0, .3, (128, 128)),
             b1=np.zeros(128), W2=np.zeros((AP.N_ACT, 128)), b2=np.zeros(AP.N_ACT))
    diffs = []
    for br in ('B', 'C'):
        for sg in (1, -1):
            base = dict(cell='rand', seed=first_standable('rand'), angle_deg=sg * 15.0, post_hold_s=1.0, sweep=False)
            r0 = SC.run_episode({**base, 'cand': {'name': br, 'kind': 'arc', 'radius': CS.RADII[br]}})
            r1 = SC.run_episode({**base, 'cand': {'name': br, 'kind': 'arc', 'radius': CS.RADII[br], 'policy': str(npz)}})
            keys = ('heading_err_deg', 'end_err_mm', 'arc_dev_max_mm', 'turn_s', 'max_dist_mm')
            diffs.append(max(abs(r0[k] - r1[k]) for k in keys if np.isfinite(r0[k])) if r0['completed'] else float(r0['unsafe_reason'] != r1['unsafe_reason']))
    npz.unlink()
    check('Q6 zero-initialised learner == scripted arc', max(diffs) == 0.0, f'max |difference| {max(diffs)} over B/C x left/right')
    # Q7 imports + actor width
    bad = []
    for f in ('arc_controller.py', 'arc_policy.py'):
        s = (HERE / f).read_text()
        bad += [f'{f}: {m}' for m in re.findall(r'^\s*(?:import|from)\s+(mujoco|tip_sim|sas_sim|cmp_sim|gymnasium)\b', s, re.M)]
    check('Q7 Pi-only inputs', not bad and AP.N_ACTOR == 126, bad or f'arc_controller / arc_policy: NumPy + stop_and_stand_v1 controller only; actor inputs {AP.N_ACTOR}')
    # Q8 commands
    rows = [SC.run_episode(dict(cand={'name': br, 'kind': 'arc', 'radius': CS.RADII[br]}, cell='nominal', seed=seed, angle_deg=15.0,
                                scenario='turn_commands', sweep=False)) for br in ('B', 'C')]
    ok8 = all(r['reached_hold'] and r['stayed_hold'] and r.get('forward_accepted') and r.get('forward_ok') and r['walk_starts'] == 1 for r in rows)
    check('Q8 command handling', ok8, [{k: r.get(k) for k in ('cand', 'reached_hold', 'stayed_hold', 'forward_accepted', 'forward_ok', 'walk_starts', 'motion_starts')} for r in rows])
    # Q9 seeds
    try:
        rng9 = ATR.assert_seeds()
        dev = (CS.SEEDS['CMP_DEV'], CS.SEEDS['CMP_DEV'] + 6000 + 100_000)
        ok9 = dev[1] <= rng9['final'][0] or rng9['final'][1] <= dev[0]
        check('Q9 seed blocks disjoint', ok9, json.dumps({**rng9, 'dev': dev}))
    except AssertionError as ex:
        check('Q9 seed blocks disjoint', False, str(ex))
    # Q10 end to end with metrics
    t0 = time.time()
    rr = [SC.run_episode(dict(cand={'name': br, 'kind': 'arc', 'radius': CS.RADII[br]}, cell='nominal', seed=seed, angle_deg=15.0, post_hold_s=2.0))
          for br in ('B', 'C')]
    keys = ('heading_err_deg', 'overshoot_deg', 'arc_dev_max_mm', 'end_err_mm', 'swept_area_cm2', 'clearance_radius_mm', 'hold_drift_mm')
    ok10 = all(r['completed'] and all(np.isfinite(r[k]) for k in keys) for r in rr)
    check('Q10 end-to-end episode with every metric', ok10, [{'cand': r['cand'], **{k: round(r[k], 1) for k in keys}} for r in rr] + [f'{time.time() - t0:.1f} s'])
    ok = all(v['pass'] for v in RES.values())
    (EXP / 'results' / 'preflight.json').write_text(json.dumps({'ok': ok, 'checks': RES, 'time': time.strftime('%Y-%m-%dT%H:%M:%S')}, indent=1, default=str))
    print('PREFLIGHT', 'OK' if ok else 'FAILED')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
