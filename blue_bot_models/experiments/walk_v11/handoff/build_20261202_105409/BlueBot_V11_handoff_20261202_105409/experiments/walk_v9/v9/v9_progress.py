#!/usr/bin/env python3
"""One-shot V9 progress: per branch status, steps, rate, ETA, last monitor checkpoint vs V8-C, chosen (best) checkpoint.

    .venv/bin/python experiments/walk_v9/v9/v9_progress.py [--runs experiments/walk_v9/runs]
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
    alive = subprocess.run(['pgrep', '-f', 'walk_v9/v9/v9_|walk_v9/run_v9.sh'], capture_output=True, text=True).stdout.split()
    print(f"V9 progress {time.strftime('%Y-%m-%d %H:%M:%S')} | V9 processes running: {len(alive)}")
    left_total, rate_seen = 0.0, None
    for b in 'ABCDE':
        d = runs / f'v9_{b}'
        if not d.exists():
            print(f'  V9-{b}: not started')
            continue
        done = json.loads((d / 'DONE.json').read_text()) if (d / 'DONE.json').exists() else None
        st = json.loads((d / 'v9_state.json').read_text()) if (d / 'v9_state.json').exists() else {}
        cks = sorted((d / 'checkpoints').glob('checkpoint_*k.zip'), key=lambda p: int(re.findall(r'(\d+)k', p.name)[-1])) if (d / 'checkpoints').exists() else []
        info = sorted(d.glob('run_info_*.json'))
        mx = None
        if info:
            argv = json.loads(info[-1].read_text()).get('argv', [])
            mx = int(argv[argv.index('--max-steps') + 1]) if '--max-steps' in argv else None
        steps = int(re.findall(r'(\d+)k', cks[-1].name)[-1]) * 1000 if cks else 0
        line = f"  V9-{b}: {'DONE (' + str(done.get('stop_kind')) + ')' if done else 'running/paused'} | {steps:,}" + (f' / {mx:,} steps' if mx else ' steps')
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
            line += (f" | last {c['checkpoint']} {c['verdict']}: walk_score9 {c['score']:.3f} (V8-C {c['score_base']:.3f}); low grip travel "
                     f"{1000 * c['low']['cand']['travel_m']:.0f} mm ({1000 * c['low']['base']['travel_m']:.0f}), slide {c['low']['cand']['slide_rate']:.0f} mm/s "
                     f"({c['low']['base']['slide_rate']:.0f}), loops {c['low']['cand']['loop_frac']:.2f} ({c['low']['base']['loop_frac']:.2f}), first two "
                     f"{c['low']['cand']['first_two']:.2f} ({c['low']['base']['first_two']:.2f})")
        bs = st.get('best') or (done or {}).get('best')
        line += f" | chosen: {bs['checkpoint'] + ' (' + format(bs['score'], '.3f') + ')' if bs else 'none yet'}"
        print(line)
    n_wait = sum(1 for b in 'ABCDE' if not (runs / f'v9_{b}').exists())
    if rate_seen and n_wait:
        mx_any = None
        for b in 'ABCDE':
            info = sorted((runs / f'v9_{b}').glob('run_info_*.json')) if (runs / f'v9_{b}').exists() else []
            if info:
                argv = json.loads(info[-1].read_text()).get('argv', [])
                mx_any = int(argv[argv.index('--max-steps') + 1])
        if mx_any:
            left_total += n_wait * mx_any / rate_seen / 3600
    fin = runs / 'final' / 'final.json'
    print(f"  final: {'test first -> ' + str(json.loads(fin.read_text())['draft_recommendation']['test_first']) if fin.exists() else 'not yet'}"
          + (f' | remaining training ~{left_total:.1f} h (+ ~30 min final + videos)' if left_total else ''))
    seq = runs / 'v9_sequence.log'
    if seq.exists():
        tail = [l for l in seq.read_text(errors='ignore').splitlines() if l.startswith('[V9')][-3:]
        print('  log: ' + '\n       '.join(tail))


if __name__ == '__main__':
    main()
