#!/usr/bin/env python3
"""stop_and_stand_v1 preflight (SIMULATION ONLY, evaluation-only): everything that must hold before evaluation / training.

    .venv/bin/python experiments/stop_and_stand_v1/sas/sas_preflight.py
P1 protected package files match integrity/protected_before.json (weights, VecNormalize pickles, configs)
P2 pass criteria frozen (results/PASS_CRITERIA.json == sas_criteria.CRITERIA)
P3 controller unit tests (command semantics, walker parity with the recorded SB3 actions)
P4 closed-loop: plant + controller move_forward(1.0) on the recorded episode (nominal, robot start, 0.070) reproduces the recorded
   V06-B3-A observations / actions (portable/v06b3a_300k/test_vectors.npz) - i.e. the wrapper adds nothing while walking
P5 every evaluation cell builds, the robot stands in its home pose (settle check) and the stop rules are armed
P6 one stop episode per cell runs end to end; throughput (simulated s per wall s, per core)
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE))
import integrity as INT  # noqa: E402
import sas_scenarios as SC  # noqa: E402
import sas_sim as SIM  # noqa: E402
from sas_controller import StopAndStandV1, WALKER_DIR  # noqa: E402

R = {}


def check(name, ok, detail=''):
    R[name] = {'pass': bool(ok), 'detail': detail}
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


def main():
    v = INT.verify(write=False)
    check('P1 protected files unchanged', not v['protected_mismatch'], f"{v['protected_files']} files; package changed {len(v['package_changed'])}, "
          f"added {v['package_added']}")
    f = json.loads((EXP / 'results' / 'PASS_CRITERIA.json').read_text())
    import sas_criteria as K
    check('P2 pass criteria frozen', f['criteria'] == K.CRITERIA, f"frozen {f['frozen_at']}")
    r = subprocess.run([sys.executable, '-I', str(HERE / 'sas_unit_tests.py')], capture_output=True, text=True)
    check('P3 controller unit tests', r.returncode == 0, r.stdout.strip().splitlines()[-1] if r.stdout else r.stderr[-300:])
    # P4 closed loop vs the recorded episode
    z = np.load(WALKER_DIR / 'test_vectors.npz')
    plant = SIM.SimPlant('nominal', 0)
    ctl = StopAndStandV1()
    ctl.begin(plant.obs, plant.yaw())
    ctl.move_forward(1.0, command_id='A')
    omax, dmax, n = 0.0, 0.0, 0
    for o_rec, a_rec in zip(z['obs'], z['action_sb3']):
        omax = max(omax, float(np.abs(plant.obs - o_rec).max()))
        req = ctl.pre_tick(plant.dt)
        obs = plant.apply_reset(req)
        out = ctl.tick(obs, plant.yaw(), plant.dt)
        dmax = max(dmax, float(np.abs(out['action'] - a_rec).max()))
        plant.step(out)
        n += 1
        if plant.done:
            break
    check('P4 closed-loop walking == recorded V06-B3-A episode', n == len(z['t']) and not plant.done and dmax < 1e-4,
          f'{n} ticks, max |action - recorded SB3 action| {dmax:.2e}, max |obs - recorded obs| {omax:.1e} (NumPy vs torch float32 rounding '
          f'fed back through the action history; package verifier tolerance 1e-4)')
    # P5 / P6
    t0 = time.time()
    sim_s, rows = 0.0, []
    for c in SIM.CELLS:
        p = SIM.SimPlant(c, SIM.SEEDS['SAS_DEV'] + 999)
        g = p.env.g
        armed = (g['stop_tilt_deg'], g['stop_gyro'], g['stop_heading_deg']) == (15.0, 3.0, 20.0)
        rows.append((c, bool(p.standable), armed))
    check('P5 cells build, stop rules armed (15 deg / 3 rad/s / 20 deg); standability recorded', all(a for _, s, a in rows),
          ', '.join(f'{c}: standable {s}' for c, s, _ in rows) + ' (non-standable starts are excluded from scoring, as in V06 reviews)')
    t0 = time.time()
    res = [SC.run_episode(dict(scenario='stop_steady', cell=c, seed=SIM.SEEDS['SAS_DEV'] + 998)) for c in SIM.CELLS]
    el = time.time() - t0
    sim_s = sum(r['episode_s'] for r in res)
    check('P6 one stop episode per cell runs end to end', all('error' not in r for r in res),
          f"{len(res)} episodes, {sim_s:.0f} simulated s in {el:.0f} s wall = x{sim_s / el:.2f} real time per core; "
          f"standing reported {sum(r['settle_s'] is not None for r in res)}/{len(res)}; unsafe "
          f"{[r['unsafe_reason'] for r in res if r['unsafe_reason']]}")
    R['throughput'] = {'sim_s': sim_s, 'wall_s': el, 'realtime_factor_per_core': sim_s / el, 'ticks_per_s_per_core': sim_s / 0.02 / el}
    try:
        import torch  # noqa: F401
        import stable_baselines3  # noqa: F401
        R['torch_available'] = True
    except ImportError:
        R['torch_available'] = False
    ok = all(v['pass'] for k, v in R.items() if isinstance(v, dict) and 'pass' in v)
    (EXP / 'results' / 'preflight.json').write_text(json.dumps({**R, 'ok': ok, 'time': time.strftime('%Y-%m-%d %H:%M:%S')}, indent=1))
    print(f"PREFLIGHT {'OK' if ok else 'FAILED'}")
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
