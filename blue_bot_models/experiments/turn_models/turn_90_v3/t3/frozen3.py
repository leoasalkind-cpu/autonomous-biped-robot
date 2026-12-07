#!/usr/bin/env python3
"""Step 1, frozen weights (SIMULATION ONLY): V17 T_signed 2500k + K3 (hybrid stop, 0.8 s handoff) at 100 / 75 / 50 % of the V17 angular speed, the
physical plan watchdog, DEV seeds (block 24100000), matched left / right episodes, hold 5 s for every profile.
Selection rule (fixed before running): the profile with the highest WEAKER-direction strict success rate; ties -> fewer protective stops,
then the faster profile. Writes results/frozen_dev_rows.json, results/frozen_dev_summary.json, results/frozen_dev_selection.json.

    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python experiments/turn_models/turn_90_v3/t3/frozen3.py [--seeds 12] [--workers 8]
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common3 as C3  # noqa: E402
import eval3 as E  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, default=12)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    C3.verify_parents()
    cands = {n: {'zip': C3.T_ZIP, 'scale': s, 'stop': 'hybrid'} for n, s in C3.PROFILES.items()}
    T = E.tasks(cands, 'DEV', a.seeds)
    t0 = time.time()
    rows = E.pool_run(T, a.workers)
    C3.RESULTS.mkdir(exist_ok=True)
    (C3.RESULTS / 'frozen_dev_rows.json').write_text(json.dumps(rows, default=float))
    S = E.summarize(rows)
    (C3.RESULTS / 'frozen_dev_summary.json').write_text(json.dumps(S, indent=1, default=float))
    prot = lambda n: sum(v for k, v in S[n]['both']['classes'].items() if k.startswith('protective') or k == 'fall')
    order = sorted(S, key=lambda n: (-S[n]['weaker_rate'], prot(n), -C3.PROFILES[n]))
    sel = {'rule': 'highest weaker-direction strict success; ties: fewer protective stops / falls, then the faster profile', 'selected': order[0],
           'scale': C3.PROFILES[order[0]], 'ranking': order, 'seconds': time.time() - t0, 'n_per_profile': S[order[0]]['both']['n'],
           'block': 'DEV', 'seeds': a.seeds}
    (C3.RESULTS / 'frozen_dev_selection.json').write_text(json.dumps(sel, indent=1) + '\n')
    for n in C3.PROFILES:
        L, R = S[n]['left'], S[n]['right']
        print(f"{n}: left {L['success']}/{L['n']} {L['classes']} | right {R['success']}/{R['n']} {R['classes']} | settle p50 {S[n]['both']['settle_s_p50_p90']} "
              f"| plan err p50/p95 {S[n]['both']['plan_err_max_p50_p95']}", flush=True)
    print('SELECTED', json.dumps(sel), flush=True)


if __name__ == '__main__':
    main()
