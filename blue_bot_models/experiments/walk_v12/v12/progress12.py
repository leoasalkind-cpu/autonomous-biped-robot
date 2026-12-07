#!/usr/bin/env python3
"""V12 progress (read-only).   .venv/bin/python experiments/walk_v12/v12/progress12.py --run <RUN_ID>"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common12 as C12  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    a = ap.parse_args()
    root = C12.RUNS / a.run
    if not root.exists():
        raise SystemExit(f'{root}: no such run (not launched yet?)')
    bud = json.loads((root / 'budget.json').read_text())['steps'] if (root / 'budget.json').exists() else None
    ps = subprocess.run(['pgrep', '-fl', f'(train12|final12|run_v12).*{a.run}'], capture_output=True, text=True).stdout.strip().splitlines()
    print(f"run {a.run} | {len(ps)} V12 processes running | budget {bud:,} steps per arm" if bud else f'run {a.run}')
    rates = []
    for arm in C12.ARMS:
        d = root / arm
        st = json.loads((d / 'v12_state.json').read_text()) if (d / 'v12_state.json').exists() else None
        done = (d / 'DONE.json').exists()
        steps = 0
        logf = root / f'{arm}.log'
        last = ''
        if logf.exists():
            lines = [x for x in logf.read_text(errors='ignore').splitlines() if x.strip()]
            last = lines[-1][:220] if lines else ''
            for x in reversed(lines):
                if x.startswith('|') and 'total_timesteps' in x:
                    steps = int(x.split('|')[2].strip())
                    break
        steps = max(steps, st['steps'] if st else 0)
        info = sorted(d.glob('run_info_*.json'))
        if info and not done and steps:
            t0 = info[-1].stat().st_mtime
            n0 = json.loads(info[-1].read_text()).get('resumed') and 0
            r = steps / max(time.time() - t0, 1) if not n0 else None
            if r:
                rates.append((arm, r, steps))
        ck = st['checkpoints'][-1] if st and st['checkpoints'] else None
        print(f"\nV12-{arm}: {'DONE' if done else 'running' if steps else 'starting'} | {steps:,} / {bud:,} steps ({100 * steps / bud:.0f} %)" if bud else f'V12-{arm}')
        if st:
            c = st.get('controller_now', {})
            print(f"  stage: H {1000 * c.get('H_m', 0):.0f} mm, swing lift {1000 * c.get('ff_m_applied', 0):.1f} mm | stages {[(round(1000 * s['H']), round(1000 * s['ff_m'])) for s in st['stages']]}"
                  f" | best {st.get('best')}")
        if ck:
            print(f"  last monitor {ck['checkpoint']}: {ck['verdict']} score12 {ck['score']:.3f} (parent {ck['score_parent']:.3f})"
                  + ''.join(f" | {g}: weak hit20 {ck[g]['cand']['weak_hit20']:.2f} clear L/R {ck[g]['cand']['clear_med_mm_L']:.0f}/{ck[g]['cand']['clear_med_mm_R']:.0f} "
                            f"lean L/R {ck[g]['cand']['lean_dev_deg_L']:.1f}/{ck[g]['cand']['lean_dev_deg_R']:.1f} cm {ck[g]['cand']['cm_lean_mean_deg']:.1f} "
                            f"width {ck[g]['cand']['width_ratio_L']:.2f}/{ck[g]['cand']['width_ratio_R']:.2f} slip {ck[g]['cand']['slip_rate']:.1f} stops {ck[g]['cand']['stopped']:.2f}"
                            for g in ('low', 'normal')))
        if last:
            print(f'  log: {last}')
    if rates and bud:
        left = max((bud - s) / r for _, r, s in rates)
        print(f"\ntraining ETA ~{left / 3600:.1f} h (+ ~0.5 h held-out final and videos)")
    if (root / 'final' / 'report.md').exists():
        print(f"\nFINAL REPORT: {root / 'final' / 'report.md'}")


if __name__ == '__main__':
    main()
