#!/usr/bin/env python3
"""V11 progress (read-only):  .venv/bin/python experiments/walk_v11/v11/v11_progress.py --run <tag>"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common11 as C11  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--fixture', action='store_true')
    a = ap.parse_args()
    root = C11.run_root(a.run, fixture=a.fixture)
    cfg = C11.load_config(root / 'config_used.json')
    bud = json.loads((root / 'budget.json').read_text())['steps'] if (root / 'budget.json').exists() else cfg['budgets']
    ps = subprocess.run(['ps', '-axo', 'command='], capture_output=True, text=True).stdout
    running = [l for l in ps.splitlines() if 'walk_v11/' in l and ('v11_train.py' in l or 'run_v11.sh' in l or 'v11_final.py' in l or 'v11_select.py' in l or 'v11_overnight.py' in l or 'run_overnight.sh' in l)]
    par = C11.load_parent(root)
    print(f"V11 run '{a.run}' {time.strftime('%Y-%m-%d %H:%M:%S')} | parent {par['label']} ({par['stem']}, {par['zip_sha256'][:12]}) | V11 processes {len(running)}")
    rem = 0.0
    for br in C11.BRANCHES:
        d = root / br
        B = bud[C11.STAGE_OF[br]]
        if not d.exists():
            print(f'  {br}: not started (budget {B / 1e6:.1f}M)')
            rem += B
            continue
        st = json.loads((d / 'v11_state.json').read_text()) if (d / 'v11_state.json').exists() else {'checkpoints': []}
        lin = json.loads((d / 'lineage.json').read_text()) if (d / 'lineage.json').exists() else {}
        done = (d / 'DONE.json').exists()
        steps = 0
        f = d / 'episodes_train.csv'
        if f.exists():
            with open(f, 'rb') as fh:
                fh.seek(0, 2)
                fh.seek(max(0, fh.tell() - 2048))
                for line in reversed(fh.read().decode(errors='ignore').strip().splitlines()):
                    try:
                        steps = int(line.split(',')[0])
                        break
                    except ValueError:
                        continue
        best = st.get('best')
        last = st['checkpoints'][-1] if st['checkpoints'] else None
        if not done:
            rem += max(0, B - steps)
        print(f"  {br}: {'DONE' if done else 'running/paused'} | {steps:,} / {B:,} steps | init {lin.get('init_how', '?')} | target {1000 * lin.get('clear_target_m', 0):.0f} mm"
              + (f" | last {last['checkpoint']} {last['verdict']} score11 {last['score']:.3f} (init {last['score_init']:.3f})" if last else '')
              + (f" | best {best['checkpoint']} {best['score']:.3f}" if best else ''))
    for f in ('select_A.json', 'select_B.json'):
        p = root / f
        print(f"  {f}: {json.loads(p.read_text()) if p.exists() else 'not frozen'}" if not p.exists() else f"  {f}: {json.dumps({k: v for k, v in json.loads(p.read_text()).items() if k in ('choice', 'checkpoint', 'clear_target_m', 'source', 'B1', 'B2')})[:240]}")
    rate = json.loads((C11.RESULTS / 'budget.json').read_text())['steps_per_s_incl_monitor'] if (C11.RESULTS / 'budget.json').exists() else 1100.0
    print(f'  remaining training (all branches) ~{rem / rate / 3600:.1f} h at {rate:.0f} steps/s incl. monitors; final ~0.3 h')


if __name__ == '__main__':
    main()
