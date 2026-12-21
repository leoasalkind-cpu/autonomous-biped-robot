#!/usr/bin/env python3
"""User 12-10 22:05: train v36 and v37 in parallel, half / half compute (replaces the one-at-a-time queue_v35.py).
Each arm keeps its own arm_run.py runner with 10 envs (unchanged PPO settings; the two share the 10 cores). Every time an arm reaches the
next point of the 2M grid (13.6M + 2M*i), compare_v35.evaluate runs (DEV x32 per robot, nominal + weakR) -> COMPARE_V35.md.
    pair_run.py DEADLINE('YYYY-mm-dd HH:MM') ARM ARM ...      log pair_run.log"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEADLINE_S, ARMS = sys.argv[1], sys.argv[2:]
sys.argv = ['queue_v35.py', DEADLINE_S]                   # queue_v35 reads its deadline from argv at import
sys.path.insert(0, str(HERE))
import queue_v35 as Q  # noqa: E402
CV = Q.CV
Q.LOG = HERE / 'pair_run.log'
DEADLINE = time.mktime(time.strptime(DEADLINE_S, '%Y-%m-%d %H:%M'))


def done_ks(arm):
    res = json.loads(CV.OUT.read_text())
    return sorted(int(k) for k, P in res['points'].items() if arm in P and int(k) >= Q.GRID0)


Q.log(f'pair start {ARMS}, deadline {DEADLINE_S}')
for arm in ARMS:
    Q.start(arm)
while time.time() < DEADLINE + 1800:
    did = False
    for arm in ARMS:
        ks = done_ks(arm)
        n = Q.steps(arm) or 0
        k = (max(ks) + Q.STEP) if ks else Q.GRID0 + Q.STEP * max(0, -(-((n // 1000) - Q.GRID0) // Q.STEP))
        z = Q.RUNS / arm / 'checkpoints' / f'ln_{k}k'
        if Path(str(z) + '.zip').exists() and Path(str(z) + '_vecnormalize.pkl').exists():
            time.sleep(20)
            CV.evaluate([k])
            P = json.loads(CV.OUT.read_text())['points'][str(k)][arm]
            Q.log(f"{arm} check {k / 1000:.1f}M: drift nominal {P['nominal']['drift_cm_per_m_med']:.1f} / weakR {P['weakR']['drift_cm_per_m_med']:.1f} cm per m, "
                  f"completed {[P['nominal']['completed'], P['weakR']['completed']]}, nose {P['nominal']['nose_med']:+.1f} / {P['weakR']['nose_med']:+.1f}, "
                  f"crab {P['nominal']['crab_med']:+.1f} / {P['weakR']['crab_med']:+.1f}, foot yaw {P['nominal']['foot_yaw_abs_med']:.1f} / {P['weakR']['foot_yaw_abs_med']:.1f}, "
                  f">13 deg {P['nominal']['above13_mean_s']:.2f} / {P['weakR']['above13_mean_s']:.2f}")
            did = True
    if not did:
        if time.time() > DEADLINE and not any(Q.runner_pid(a) for a in ARMS):
            break
        time.sleep(30)
Q.log('pair done')
