#!/usr/bin/env python3
"""User 12-10 23:00: "yes [reset it], i dont mind the robot falling more initially to learn improved walking form ... since we are breaking
the crabbing the robot now needs to learn how to actually walk and thus is falling more."
The tuner backs the straightness weight wd off (x0.8 per 200k steps) while walks completed < ref - 0.12. ref (0.682) was set at 0.3M steps
of v32's lineage and carried through every fork, so v38 (completed ~0.49 under the stronger direction penalty) backed off 4.8 -> 0.26.
For each arm: stop it cleanly (final checkpoint), set ref.completed to the mean of its last 6 tuner windows (speed ref kept), v38 also
gets its fork weight back (wd 4.8), restart it (resumes from the stop checkpoint). pair_run.py keeps scheduling the checks."""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.argv = ['queue_v35.py', '2026-12-11 04:00']
sys.path.insert(0, str(HERE))
import queue_v35 as Q  # noqa: E402
Q.LOG = HERE / 'pair_run.log'
WD = {'v38': 4.8}

for arm in ('v36', 'v38'):
    Q.stop(arm)
    f = Q.RUNS / arm / 'train_state.json'
    st = json.loads(f.read_text())
    D = st['dir']
    recent = [u['completed'] for u in D['updates'][-6:]]
    old = dict(D['ref'])
    D['ref'] = {'completed': sum(recent) / len(recent), 'speed': old['speed'], 'steps': st['history'][-1]['steps'],
                'reset': time.strftime('%Y-%m-%d %H:%M:%S'), 'previous': old}
    wd_old = D['wd']
    if arm in WD:
        D['wd'] = WD[arm]
    D['updates'].append({'steps': st['history'][-1]['steps'], 'at': time.strftime('%H:%M:%S'), 'wd_old': wd_old, 'wd': D['wd'],
                         'why': f"user 23:00: ref completed {old['completed']:.3f} -> {D['ref']['completed']:.3f} (mean of last 6 windows)"})
    f.write_text(json.dumps(st, indent=1, default=float))
    (Q.RUNS / arm / 'dir_weight.json').write_text(json.dumps({'wd': D['wd']}))
    Q.log(f"{arm}: tuner ref completed {old['completed']:.3f} -> {D['ref']['completed']:.3f}, wd {wd_old:.3f} -> {D['wd']:.3f}")
    Q.start(arm)
