#!/usr/bin/env python3
"""Preflight probes for the turn (PROBE seeds only):
  1 watchdog: scripted baseline +-90 deg turns -> heading stops vs the trajectory-anchored rule; when a rule anchored to the heading at the command
    would have tripped; fault injection (reference jumps 25 deg mid-turn) must trip the watchdog.
  2 turn rate: scripted baseline (parent residual + heading-target profile + v1 stop) at several rates -> the rate the training uses.
Writes results/probe_turn.json."""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common17 as C17  # noqa: E402
import eval17 as E17  # noqa: E402


def main():
    nw = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    rates = [float(x) for x in (sys.argv[2].split(',') if len(sys.argv) > 2 else ['12', '18', '24'])]
    n_seeds = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    cfg_path = str(C17.CONFIG)
    cfg = C17.load_config(cfg_path)
    pz = str(C17.PKG / cfg['parents']['T']) + '.zip'
    pol = {'BASE': {'zip': pz, 'mode': 'parent', 'kind': 'baseline'}}
    P = E17.pool(nw)
    out = {'rates': {}, 'started': time.strftime('%Y-%m-%d %H:%M:%S')}
    for rate in rates:
        T = E17.turn_tasks(pol, cfg, 'PROBE', n_seeds, cfg_path=cfg_path, overrides={'turn_rate_dps': rate})
        t0 = time.time()
        rows = P.map(E17.run_turn, T, chunksize=1)
        s = E17.summarize_turn(rows, 'BASE')
        slim = [{k: v for k, v in r.items() if k not in ('trace', 'pitch_trace', 'pen')} for r in rows]
        out['rates'][str(rate)] = {'summary': s, 'rows': slim, 'seconds': time.time() - t0}
        b = s['both']
        print(f"rate {rate:4.0f} dps: success {b['success']['k']}/{b['n']} (L {s['left']['success']['k']} R {s['right']['success']['k']}) | protective {b['protective']['k']} "
              f"{b['protective_by_reason']} | final err med {b['final_err_deg']['median']:+.1f} p05 {b['final_err_deg']['p05']:+.1f} p95 {b['final_err_deg']['p95']:+.1f} | "
              f"max dev from trajectory p95 {b['max_dev_ref_deg']['p95']:.1f} | anchored-rule would trip {b['anchored_rule_would_trip']}/{b['n']} | failed {b['failed_checks']} "
              f"| {time.time() - t0:.0f}s", flush=True)
    # fault injection on the middle rate
    rate = rates[len(rates) // 2]
    T = E17.turn_tasks(pol, cfg, 'PROBE', 2, cfg_path=cfg_path, overrides={'turn_rate_dps': rate})
    for t in T:
        t['inject'] = {'t_after_cmd': 2.0, 'offset_deg': 25.0}
    rows = P.map(E17.run_turn, T, chunksize=1)
    trips = [r['protective_stop'] for r in rows]
    out['fault_injection'] = {'rate': rate, 'n': len(rows), 'stops': trips, 'heading_stops': sum(1 for x in trips if x == 'heading')}
    print(f"fault injection (reference +25 deg at 2 s): heading stops {out['fault_injection']['heading_stops']}/{len(rows)} {trips}", flush=True)
    P.close()
    C17.RESULTS.mkdir(parents=True, exist_ok=True)
    (C17.RESULTS / 'probe_turn.json').write_text(json.dumps(out, indent=1, default=float) + '\n')


if __name__ == '__main__':
    main()
