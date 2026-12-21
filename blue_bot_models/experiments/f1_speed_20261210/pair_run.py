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
DEADLINE_S, ARMS = (sys.argv[1], sys.argv[2:]) if len(sys.argv) > 1 else ('2026-12-11 04:00', [])
sys.argv = ['queue_v35.py', DEADLINE_S]                   # queue_v35 reads its deadline from argv at import
sys.path.insert(0, str(HERE))
import queue_v35 as Q  # noqa: E402
CV = Q.CV
Q.LOG = HERE / 'pair_run.log'
DEADLINE = time.mktime(time.strptime(DEADLINE_S, '%Y-%m-%d %H:%M'))


EVERY = int(Q.os.environ.get('PAIR_EVERY_K', '4000'))   # 22:15 user: "increase the next eval to 4 million each" (was 2M grid)


def up400(k):
    return -(-int(k) // 400) * 400


def evaluated(arm, k):
    res = json.loads(CV.OUT.read_text())
    return arm in res['points'].get(str(int(k)), {})


def report(arm, k):
    P = json.loads(CV.OUT.read_text())['points'][str(k)][arm]
    Q.log(f"{arm} check {k / 1000:.1f}M: drift nominal {P['nominal']['drift_cm_per_m_med']:.1f} / weakR {P['weakR']['drift_cm_per_m_med']:.1f} cm per m, "
          f"completed {[P['nominal']['completed'], P['weakR']['completed']]}, nose {P['nominal']['nose_med']:+.1f} / {P['weakR']['nose_med']:+.1f}, "
          f"crab {P['nominal']['crab_med']:+.1f} / {P['weakR']['crab_med']:+.1f}, foot yaw {P['nominal']['foot_yaw_abs_med']:.1f} / {P['weakR']['foot_yaw_abs_med']:.1f}, "
          f">13 deg {P['nominal']['above13_mean_s']:.2f} / {P['weakR']['above13_mean_s']:.2f}, "
          f"stops {P['nominal'].get('stops_by')} / {P['weakR'].get('stops_by')}, in first 10 cm {P['nominal'].get('launch_stops_by')} / {P['weakR'].get('launch_stops_by')}")


def main():
    nxt = {a: up400((Q.steps(a) or 0) // 1000 + EVERY) for a in ARMS}   # each arm: its next check EVERY steps from now (400k checkpoint grid)
    for kv in filter(None, Q.os.environ.get('PAIR_NEXT', '').split(',')):  # e.g. PAIR_NEXT=v36:20400,v38:22800 (resume pending checks)
        a, k = kv.split(':')
        nxt[a] = int(k)
    Q.log(f'pair start {ARMS}, deadline {DEADLINE_S}, checks every {EVERY / 1000:.0f}M: next {nxt}')
    for arm in ARMS:
        Q.start(arm)
    while time.time() < DEADLINE + 1800:
        did = False
        for arm in ARMS:
            k = nxt[arm]
            z = Q.RUNS / arm / 'checkpoints' / f'ln_{k}k'
            if Path(str(z) + '.zip').exists() and Path(str(z) + '_vecnormalize.pkl').exists():
                time.sleep(20)
                CV.evaluate([k])
                report(arm, k)
                nxt[arm] = k + EVERY
                did = True
        if not did:
            if time.time() > DEADLINE and not any(Q.runner_pid(a) or Q.trainer_pid(a) for a in ARMS):
                break
            if time.time() < DEADLINE - 600:                  # 00:35: a runner whose own (older) deadline passed is restarted to this deadline
                for arm in ARMS:
                    if not Q.runner_pid(arm) and not Q.trainer_pid(arm):
                        Q.log(f'{arm}: runner gone before the deadline -> restart')
                        Q.start(arm)
            time.sleep(30)
    final = Q.os.environ.get('PAIR_FINAL')                    # 00:35 user: eval + videos ready by 2 pm -> final_1211.py after the deadline
    if final:
        Q.log(f'pair: running {final}')
        __import__('subprocess').run([str(Q.ROOT / '.venv/bin/python'), str(HERE / final)], cwd=str(Q.ROOT),
                                     env=dict(Q.os.environ, PYTHONDONTWRITEBYTECODE='1'))
    Q.log('pair done')


if __name__ == '__main__':                               # 23:30 fix: spawn eval workers re-ran this script's top level
    main()
