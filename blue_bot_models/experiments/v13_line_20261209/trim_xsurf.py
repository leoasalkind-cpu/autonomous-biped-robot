#!/usr/bin/env python3
"""Heading-trim cross-surface check (SIMULATION ONLY): trim measured on the OTHER surface (same model, seed, placement; trim_test pass 1)
applied here, i.e. one Pi trim for both floors. Reads results/trim_rows.json, writes results/trim_xsurf_rows.json and appends to REPORT_TRIM.md."""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import line as L  # noqa: E402
import trim_test as T  # noqa: E402


def main():
    rows = json.loads((L.RES / 'trim_rows.json').read_text())
    b = {(r['label'], r['surface'], r['placement'], r['seed']): r for r in rows if r['kind'] == 'none'}
    other = {'parquet': 'rug', 'rug': 'parquet'}
    TT = []
    for (lab, sf, pl, sd), r in b.items():
        o = b.get((lab, other[sf], pl, sd), {}).get('slope_signed_deg')
        if o is not None and r.get('slope_signed_deg') is not None:
            TT.append(dict({k: r[k] for k in ('label', 'zip', 'family', 'seed', 'surface', 'placement', 'cond', 'set', 'mass')}, trim_deg=-o, kind='other surface'))
    X = T.run(TT)
    (L.RES / 'trim_xsurf_rows.json').write_text(L.dumps(X))
    lines = ['', f'## Cross-surface trim ({time.strftime("%Y-%m-%d %H:%M")}): trim measured on the other surface, same robot build and placement', '',
             '| model | surface | trim | completed | stops | travel angle median deg | p90 | walks within 2 deg | path median cm | path p95 cm | end abs cm | speed m/s | nose angle at end deg |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for lab, _ in T.MODELS:
        for sf in ('parquet', 'rug'):
            R = [r for r in X if r['label'] == lab and r['surface'] == sf]
            if R:
                s = T.summ(R)
                lines.append(f"| {lab} | {sf} | other surface | {s['completed']}/{s['n']} | {json.dumps(s['stops'])} | {s['slope_abs_med']:.2f} | {s['slope_abs_p90']:.2f} | "
                             f"{s['within2deg']}/{s['n_sl']} | {s['path_med_cm']:.2f} | {s['path_p95_cm']:.2f} | {s['end_abs_med_cm']:.1f} | {(s['speed'] or float('nan')):.4f} | {s['head_end_med_deg']:.1f} |")
    with open(HERE / 'REPORT_TRIM.md', 'a') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines), flush=True)
    import numpy as np
    for lab, _ in T.MODELS:
        pairs = [(b[(lab, 'parquet', pl, sd)]['slope_signed_deg'], b[(lab, 'rug', pl, sd)]['slope_signed_deg']) for (l2, sf, pl, sd) in b
                 if l2 == lab and sf == 'parquet' and (lab, 'rug', pl, sd) in b and b[(lab, 'parquet', pl, sd)].get('slope_signed_deg') is not None
                 and b[(lab, 'rug', pl, sd)].get('slope_signed_deg') is not None]
        a = np.array(pairs)
        print(lab, 'parquet vs rug drift angle: corr', round(float(np.corrcoef(a[:, 0], a[:, 1])[0, 1]), 2), 'same side', int((np.sign(a[:, 0]) == np.sign(a[:, 1])).sum()), '/', len(a), flush=True)


if __name__ == '__main__':
    main()
