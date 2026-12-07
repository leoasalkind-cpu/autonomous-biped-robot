"""DEV diagnostic (SIMULATION ONLY): per-episode scripted-arc rows on the CMP_SELECT gate pairs (why the gate fails).

    .venv/bin/python experiments/turn_compare_v1/cmp/dev_probes/gate_rows.py [--radius 0.2] [--angle 15] [--n 2] [--workers 7] [--one]
--one runs a single episode in-process (no worker pool) as a quick check.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cmp_scenarios as SC  # noqa: E402


def show(r):
    if 'error' in r:
        print(r['cell'], r['angle_deg'], 'ERROR', r['error'])
        return
    if not r['standable']:
        print(r['cell'], r['seed'], 'not standable')
        return
    print(f"{r['cell']:10s} {r['seed']} {r['angle_deg']:+5.0f}  err {r['heading_err_deg']:+6.1f} deg  end {r['end_err_mm']:5.0f} mm  "
          f"dev {r['arc_dev_max_mm']:4.0f} mm  hold: slide {r['hold_foot_slide_mm']:4.1f} mm  tilt {r['hold_tilt_deg']:4.1f} deg  "
          f"drift {r['hold_drift_mm']:4.1f} mm  yaw {r['hold_yaw_drift_deg']:+5.2f} deg  liftoffs {r['hold_liftoffs']}  {r['unsafe_reason']}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--radius', type=float, default=0.2)
    ap.add_argument('--angle', type=float, default=15.0)
    ap.add_argument('--n', type=int, default=2)
    ap.add_argument('--workers', type=int, default=7)
    ap.add_argument('--one', action='store_true')
    a = ap.parse_args()
    cand = {'name': 'scripted', 'kind': 'arc', 'radius': a.radius}
    tasks = SC.matched_tasks(cand, 'CMP_SELECT', a.n, a.angle, post_hold_s=5.0, sweep=False)
    if a.one:
        show(SC._safe_run(tasks[0]))
        return
    for r in sorted(SC.run_many(tasks, a.workers), key=lambda r: (r['cell'], r['seed'], r['angle_deg'])):
        show(r)


if __name__ == '__main__':
    main()
