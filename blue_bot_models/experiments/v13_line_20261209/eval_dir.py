#!/usr/bin/env python3
"""Quick check of the 1 h 'dir' run (SIMULATION ONLY): each dir arm's starting model (the pick it started from) vs its 800k checkpoints and
final, on the DEV starts (seeds 30100000.., 8 x 2 placements x parquet + rug = 32 walks per model, 30 s walks), with eval_line's harness and
summary (path error, fitted path slope, time above 13 deg est, speed, completions, watchdog causes). Writes results/dir_dev_rows.json and
REPORT_DIR.md. Selection / held-out comparison come later (tonight's run), so this is a progress check, not a pick."""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import line as L  # noqa: E402
import eval_line as EL  # noqa: E402


def models():
    out = []
    for arm in L.ACTIVE_DIR:
        out.append((f'{arm}:start', L.ARMS[arm]['init'] + '.zip'))
        out += [(m[0], m[1]) for m in EL.ckpts(arm)]
    return out


def main():
    M = models()
    rows = EL.run(EL.tasks(M, L.SEEDS['DEV'], EL.N_DEV))
    (L.RES / 'dir_dev_rows.json').write_text(L.dumps(rows))
    S = {lab: EL.summ([r for r in rows if r['label'] == lab]) for lab, _ in M}
    (L.RES / 'dir_dev_summary.json').write_text(L.dumps(S))
    lines = [f'# V13 direction-cost run - 1 h check (SIMULATION ONLY)', '', f'Generated {time.strftime("%Y-%m-%d %H:%M")}. DEV starts, 32 walks per model '
             '(8 seeds x 2 placements x parquet + rug), 30 s walks. Start = the pick each arm started from.', '']
    for arm in L.ACTIVE_DIR:
        st = json.loads((L.RUNS / arm / 'train_state.json').read_text())
        lines += [f'## {arm} (from {Path(L.ARMS[arm]["init"]).name})', '', 'Weight updates (auto-tuned): ' +
                  ', '.join(f"{u['steps'] // 1000}k {u['wd_old']:.3f}->{u['wd']:.3f} (slope {u['walk_slope_mean']:.1f})" for u in st.get('dir', {}).get('updates', [])), '',
                  '| model | surface | completed | watchdog | slope median deg | slope p95 | path median cm | path p95 cm | speed m/s | >13 deg s/walk | walks >13 | heading at end deg |',
                  '|---|---|---|---|---|---|---|---|---|---|---|---|']
        for lab, _ in M:
            if not lab.startswith(arm):
                continue
            for sf in EL.SURFS:
                s = S[lab].get(sf)
                if not s:
                    continue
                lines.append(f"| {lab} | {sf} | {s['completed']}/{s['n']} | {s['watchdog']} {json.dumps(s['watchdog_by_cause'])} | {s['slope_med_deg']:.2f} | {s['slope_p95_deg']:.2f} | "
                             f"{s['path_med_cm']:.2f} | {s['path_p95_cm']:.2f} | {(s['speed_mps'] or float('nan')):.4f} | {s['above13_s_mean']:.2f} | {s['walks_above13']} | {s['head_end_abs_med_deg']:.1f} |")
        lines.append('')
    (HERE / 'REPORT_DIR.md').write_text('\n'.join(lines) + '\n')
    print('dir eval done', flush=True)


if __name__ == '__main__':
    main()
