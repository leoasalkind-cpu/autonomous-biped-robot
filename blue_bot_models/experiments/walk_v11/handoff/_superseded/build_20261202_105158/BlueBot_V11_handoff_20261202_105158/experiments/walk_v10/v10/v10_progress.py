#!/usr/bin/env python3
"""One-shot V10 progress: per branch status, steps, rate, ETA, last monitor checkpoint vs V9-D, chosen (best) checkpoint.

    .venv/bin/python experiments/walk_v10/v10/v10_progress.py [--runs experiments/walk_v10/runs]
"""
import argparse
import json
import re
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', default=str(HERE.parent / 'runs'))
    a = ap.parse_args()
    runs = Path(a.runs)
    alive = subprocess.run(['pgrep', '-f', 'walk_v10/v10/v10_|walk_v10/run_v10.sh'], capture_output=True, text=True).stdout.split()
    print(f"V10 progress {time.strftime('%Y-%m-%d %H:%M:%S')} | V10 processes running: {len(alive)}")
    left_total, rate_seen = 0.0, None
    for b in 'ABCDE':
        d = runs / f'v10_{b}'
        if not d.exists():
            print(f'  V10-{b}: not started')
            continue
        done = json.loads((d / 'DONE.json').read_text()) if (d / 'DONE.json').exists() else None
        st = json.loads((d / 'v10_state.json').read_text()) if (d / 'v10_state.json').exists() else {}
        cks = sorted((d / 'checkpoints').glob('checkpoint_*k.zip'), key=lambda p: int(re.findall(r'(\d+)k', p.name)[-1])) if (d / 'checkpoints').exists() else []
        info = sorted(d.glob('run_info_*.json'))
        mx = None
        if info:
            argv = json.loads(info[-1].read_text()).get('argv', [])
            mx = int(argv[argv.index('--max-steps') + 1]) if '--max-steps' in argv else None
        steps = int(re.findall(r'(\d+)k', cks[-1].name)[-1]) * 1000 if cks else 0
        line = f"  V10-{b}: {'DONE (' + str(done.get('stop_kind')) + ')' if done else 'running/paused'} | {steps:,}" + (f' / {mx:,} steps' if mx else ' steps')
        if len(cks) >= 2 and not done:
            s0 = int(re.findall(r'(\d+)k', cks[0].name)[-1]) * 1000
            rate = (steps - s0) / max(cks[-1].stat().st_mtime - cks[0].stat().st_mtime, 1)
            rate_seen = rate
            if mx:
                left = (mx - steps) / max(rate, 1e-6) / 3600
                left_total += left
                line += f' | {rate:.0f} steps/s incl. monitor | branch ETA {left:.1f} h'
        c = (st.get('checkpoints') or [None])[-1]
        if c:
            n_ = c['normal']
            line += (f" | last {c['checkpoint']} {c['verdict']}: score10 {c['score']:.3f} (V9-D {c['score_base']:.3f}); normal grip travel "
                     f"{1000 * n_['cand']['travel_m']:.0f} mm ({1000 * n_['base']['travel_m']:.0f}), cross-track end {1000 * n_['cand']['xt_final_abs_m']:.0f} mm "
                     f"({1000 * n_['base']['xt_final_abs_m']:.0f}), gap L/R {n_['cand']['gap_med_mm_L']:.0f}/{n_['cand']['gap_med_mm_R']:.0f} mm, step-through weaker foot "
                     f"{min(n_['cand']['through_rate_L'], n_['cand']['through_rate_R']):.2f}")
        bs = st.get('best') or (done or {}).get('best')
        line += f" | chosen: {bs['checkpoint'] + ' (' + format(bs['score'], '.3f') + ')' if bs else 'none yet'}"
        print(line)
    n_wait = sum(1 for b in 'ABCDE' if not (runs / f'v10_{b}').exists())
    if rate_seen and n_wait:
        mx_any = None
        for b in 'ABCDE':
            info = sorted((runs / f'v10_{b}').glob('run_info_*.json')) if (runs / f'v10_{b}').exists() else []
            if info:
                argv = json.loads(info[-1].read_text()).get('argv', [])
                mx_any = int(argv[argv.index('--max-steps') + 1])
        if mx_any:
            left_total += n_wait * mx_any / rate_seen / 3600
    fin = runs / 'final' / 'final.json'
    print(f"  final: {'parquet ranking first -> ' + str(json.loads(fin.read_text())['ranking']['first']) if fin.exists() else 'not yet'}"
          + (f' | remaining training ~{left_total:.1f} h (+ ~25 min final + videos)' if left_total else ''))
    seq = runs / 'v10_sequence.log'
    if seq.exists():
        tail = [l for l in seq.read_text(errors='ignore').splitlines() if l.startswith('[V10')][-3:]
        print('  log: ' + '\n       '.join(tail))


if __name__ == '__main__':
    main()
