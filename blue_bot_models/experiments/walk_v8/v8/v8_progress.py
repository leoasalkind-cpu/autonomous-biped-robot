#!/usr/bin/env python3
"""One-shot V8 progress: per branch status, steps, last monitor checkpoint vs parent, best SAFE checkpoint, rate and ETA.

    .venv/bin/python experiments/walk_v8/v8/v8_progress.py [--runs experiments/walk_v8/runs]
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
    alive = subprocess.run(['pgrep', '-f', 'walk_v8/v8/v8_train.py|walk_v8/v8/v8_final.py|walk_v8/run_v8.sh'], capture_output=True, text=True).stdout.split()
    print(f"V8 progress {time.strftime('%Y-%m-%d %H:%M:%S')} | processes running: {len(alive)}")
    total_left = 0.0
    for b in 'ABC':
        d = runs / f'v8_{b}'
        if not d.exists():
            print(f'  V8-{b}: not started')
            continue
        done = json.loads((d / 'DONE.json').read_text()) if (d / 'DONE.json').exists() else None
        st = json.loads((d / 'v8_state.json').read_text()) if (d / 'v8_state.json').exists() else {}
        cks = sorted((d / 'checkpoints').glob('checkpoint_*k.zip'), key=lambda p: int(re.findall(r'(\d+)k', p.name)[-1])) if (d / 'checkpoints').exists() else []
        info = sorted(d.glob('run_info_*.json'))
        mx = None
        if info:
            argv = json.loads(info[-1].read_text()).get('argv', [])
            mx = int(argv[argv.index('--max-steps') + 1]) if '--max-steps' in argv else None
        steps = int(re.findall(r'(\d+)k', cks[-1].name)[-1]) * 1000 if cks else 0
        line = f"  V8-{b}: {'DONE (' + str(done.get('stop_kind')) + ')' if done else 'running/paused'} | {steps:,}" + (f' / {mx:,} steps' if mx else ' steps')
        if len(cks) >= 2 and not done:
            t1, t0 = cks[-1].stat().st_mtime, cks[0].stat().st_mtime
            s1, s0 = steps, int(re.findall(r'(\d+)k', cks[0].name)[-1]) * 1000
            rate = (s1 - s0) / max(t1 - t0, 1)
            if mx:
                left = (mx - s1) / max(rate, 1e-6) / 3600
                total_left += left
                line += f' | {rate:.0f} steps/s incl. monitor | branch ETA {left:.1f} h'
        c = (st.get('checkpoints') or [None])[-1]
        if c:
            line += (f" | last {c['checkpoint']} {c['verdict']}: low-grip score {c['low']:.2f} (parent {c['low_parent']:.2f}), "
                     f"A travel {1000 * c['pi_A']['cand']['travel_m']:.0f} mm ({1000 * c['pi_A']['parent']['travel_m']:.0f}), "
                     f"A slide {c['pi_A']['cand']['slide_rate']:.0f} mm/s ({c['pi_A']['parent']['slide_rate']:.0f}), "
                     f"normal score {c['pi_N']['cand']['walk_score']:.2f} ({c['pi_N']['parent']['walk_score']:.2f}), "
                     f"return {c['ret_success']:.2f} ({c['ret_success_parent']:.2f})")
        bs = st.get('best_safe') or (done or {}).get('best_safe')
        line += f" | best SAFE: {bs['checkpoint'] + ' (low ' + format(bs['low'], '.2f') + ')' if bs else 'none yet'}"
        print(line)
    fin = runs / 'final' / 'WINNER.json'
    print(f"  final: {json.loads(fin.read_text())['decision'] if fin.exists() else 'not yet'}" + (f' | remaining training ~{total_left:.1f} h (+ later branches)' if total_left else ''))
    seq = sorted(runs.glob('v8_sequence*.log'))
    if seq:
        tail = [l for l in seq[-1].read_text(errors='ignore').splitlines() if l.startswith('[V8')][-3:]
        print('  log: ' + '\n       '.join(tail))


if __name__ == '__main__':
    main()
