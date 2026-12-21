#!/usr/bin/env python3
"""V131 corrected end-of-run ranking (SIMULATION ONLY, 12-20 08:05).

orchestrate_v131.py ranked only the parent and the three finals: with 3 envs per run the checkpoint state stores steps like 4000002,
so its filter `steps % 4_000_000 == 0` never matched. This script adds the 4M checkpoints (4/8/.../28M, nearest-multiple test) with
the SAME tests, seeds and score, and leaves every earlier result untouched:
  * waits for the first orchestrator (results/final.done);
  * ranking seeds 12,000,000: the 4M checkpoints only, tags rka_* (parent + finals reused from rk_*; per-checkpoint results are
    seed-determined, independent of batch);
  * best per run (same speed-floor rule + 'below_speed_floor' fallback) -> results/final_selection_all.md / .json;
  * fresh seeds 13,000,000: any best not already in cf_* -> tags cfa_*; merged table -> results/confirm_fresh_all.md / .json;
  * results/final_all.done.
    orchestrate_v131_all.py [--now]"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import orchestrate_v131 as O   # noqa: E402  (functions only; its main() is not run)

EVERY = 4_000_000


def ckpts_4m(run):
    out = []
    for z in sorted((HERE / 'runs' / run / 'checkpoints').glob('*.zip')):
        stem = str(z)[:-4]
        if '_final_' in z.name or not (Path(stem + '_vecnormalize.pkl').exists() and Path(stem + '_state.json').exists()):
            continue
        n = int(json.loads(Path(stem + '_state.json').read_text())['steps'])
        if n >= EVERY and abs(n - round(n / EVERY) * EVERY) < 1000:
            out.append((n, stem))
    return [s for _, s in sorted(out)]


def finals(run):
    return [s for s in O.ckpts(run) if '_final_' in Path(s).name]


def main():
    O.log(f'orchestrator_all start pid {__import__("os").getpid()} (adds the 4M checkpoints the first ranking missed)')
    if '--now' not in sys.argv:
        while not (HERE / 'results' / 'final.done').exists():
            time.sleep(30)
    parent = json.loads((HERE / 'results' / 'parent_choice.json').read_text())['parent']
    pname = Path(parent).name
    old = list(dict.fromkeys([parent] + [s for r in O.ARMS for s in finals(r)]))
    new = [s for r in O.ARMS for s in ckpts_4m(r)]
    O.log(f'rka: {len(new)} extra checkpoints: {[Path(s).name for s in new]}')
    rows = O.suite(old, 'rk', 96) + O.suite(new, 'rka', 96)
    order = {Path(s).name: i for i, s in enumerate([parent] + [s for r in O.ARMS for s in ckpts_4m(r) + finals(r)])}
    rows.sort(key=lambda r: order.get(r['stem'], 1e9))
    sel = {}
    md = ['# V131 final selection, ALL checkpoints (ranking seeds 12,000,000; trained lead, self pace)', '',
          'Corrected ranking (08:05): the first one (`final_selection.md`) only covered the finals. Same tests and score: '
          '0.25 hard-floor clean + 0.35 soft floors + 0.10 weak hip + 0.30 disturbance test (full-run shares), among checkpoints with '
          f'hard-floor end speed >= {O.V_FLOOR} m/s sim. Soft floors: soft_mild (solref 0.03 s, 2 mm) at mu 1.5, rug_soft (0.05 s, 4 mm) at mu 1.6, '
          'rug_thick (0.06 s, 6 mm, 6 mm pile) at mu 2.0. The 02:25 shared change (fewer soft-floor episodes, mu 0.9-2.0) applied at 11.4M: '
          '4000k and 8000k are from before it.', '']
    for run in O.ARMS:
        rr = [r for r in rows if r['stem'].startswith(run + '_') or r['stem'] == pname]
        ok = [r for r in rr if r['stem'] != pname and r['v_end'] == r['v_end'] and r['v_end'] >= O.V_FLOOR]
        slow = False
        if not ok:
            ok = [r for r in rr if r['stem'] != pname]
            slow = bool(ok)
        best = max(ok, key=lambda r: r['score']) if ok else None
        sel[run] = {'parent': pname, 'best': best, 'rows': rr, 'below_speed_floor': slow}
        md += [f'## {run} (parent `{pname}`)', ''] + (['**No checkpoint reached the speed floor; best by score shown (slower than the floor).**', '']
                                                      if slow else []) + O.table(rr, pname, best['stem'] if best else None) + ['']
    (HERE / 'results' / 'final_selection_all.md').write_text('\n'.join(md))
    (HERE / 'results' / 'final_selection_all.json').write_text(json.dumps(sel, indent=1, default=float))
    done = set(old)
    extra = [sel[r]['best']['path'] for r in O.ARMS if sel[r]['best'] and sel[r]['best']['path'] not in done]
    extra = list(dict.fromkeys(extra))
    O.log(f'cfa: fresh-seed confirmation of new bests: {[Path(s).name for s in extra]}')
    crow = O.suite(old, 'cf', 192, seed0=13_000_000) + (O.suite(extra, 'cfa', 192, seed0=13_000_000) if extra else [])
    corder = [pname] + [x for r in O.ARMS for x in ([Path(sel[r]['best']['path']).name] if sel[r]['best'] else []) + [Path(s).name for s in finals(r)]]
    corder = list(dict.fromkeys(corder))
    crow = sorted({r['stem']: r for r in crow}.values(), key=lambda r: corder.index(r['stem']) if r['stem'] in corder else 99)
    cm = ['# V131 confirmation on FRESH seeds (13,000,000 + 101 k): parent vs each run\'s best (all checkpoints) and final', ''] + O.table(crow, pname, None, 192)
    (HERE / 'results' / 'confirm_fresh_all.md').write_text('\n'.join(cm) + '\n')
    (HERE / 'results' / 'confirm_fresh_all.json').write_text(json.dumps(crow, indent=1, default=float))
    (HERE / 'results' / 'final_all.done').write_text(time.strftime('%Y-%m-%d %H:%M:%S') + '\n')
    O.log('corrected evaluation done -> results/final_all.done')


if __name__ == '__main__':
    main()
