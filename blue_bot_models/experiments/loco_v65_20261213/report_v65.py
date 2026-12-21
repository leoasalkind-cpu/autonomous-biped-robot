#!/usr/bin/env python3
"""V65 morning report (SIMULATION ONLY): rebuilds REPORT_V65.md from results/cycleK.json, results/bundles_v65.json, the probes and
NOTES (the decisions written by the controlling session). Run after every cycle (prep_v65.py then report_v65.py)."""
import json
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / 'results'
NOTES = RES / 'notes_v65.json'          # {'top': [...lines...], 'findings': [...], 'recommend': [...], 'next': [...]}


def f2(v):
    return '-' if v is None else f'{float(v):.2f}'


def surf_cells(s, surfs):
    return ', '.join(f"{sf} {f2((s.get(sf) or {}).get('ok'))}" for sf in surfs if s.get(sf))


def main():
    notes = json.loads(NOTES.read_text()) if NOTES.exists() else {}
    reg = json.loads((RES / 'bundles_v65.json').read_text()) if (RES / 'bundles_v65.json').exists() else {}
    cyc = sorted((int(p.stem[5:]), json.loads(p.read_text())) for p in RES.glob('cycle*.json') if p.stem[5:].isdigit())
    L = ['# V65 overnight: turning and stopping (12-13, simulation only)', '',
         f'Written for: the BlueBot team, for the morning physical session. Updated {time.strftime("%Y-%m-%d %H:%M")}. Nothing was sent to the Pi '
         'or the robot; every number is from simulation (1.839 kg, measured Pi servo bus timing, the Pi tilt rule, from standing after a real '
         'V60.2 walk + Stop_and_Stand).', '']
    if notes.get('top'):
        L += ['## Summary', ''] + [f'- {x}' for x in notes['top']] + ['']
    if notes.get('recommend'):
        L += ['## Recommended physical tests (in order)', ''] + [f'{i + 1}. {x}' for i, x in enumerate(notes['recommend'])] + ['',
              'Commands for every bundle: COMMANDS_V65.md (rehearsal, single turns, stop / restart, full sequence; script times follow each '
              "bundle's turn profile). Zip: ~/Desktop/BlueBot_v65_turn_stop_20261213.zip (+ .sha256).", '']
    if notes.get('findings'):
        L += ['## What the night showed', ''] + [f'- {x}' for x in notes['findings']] + ['']
    L += ['## Cycles (1 h of training per track, then every 15-min checkpoint vs its parent on the same new seeds)', '',
          'Score = (2 x rug + parquet + friction 8) / 4 success share of the track\'s own test (joint tracks: mean of left and right; the stop '
          'track on its own surfaces). Differences under about 0.07 are within the evaluation noise.', '',
          '| cycle | profile | track | idea | best | score | parent | per surface (best) | decision afterwards |', '|---|---|---|---|---|---|---|---|---|']
    for k, d in cyc:
        spec = d['spec']
        dec = (notes.get('decisions') or {}).get(str(k), '')
        for t, b in d['best'].items():
            tr = spec['tracks'][t]
            tests = list(tr.get('eval_tests') or {'L': ['L'], 'R': ['R'], 'S': ['S']}.get(t, ['L', 'R']))
            s = (d['summary'].get(f"{t}|{b['name']}") or {})
            per = '; '.join(f"{te}: {surf_cells(s.get(te) or {}, [x for x in (s.get(te) or {}) if x not in ('all', 'errors')])}" for te in tests)
            L.append(f"| {k} | {tr['config'].get('profile', spec.get('profile'))} | {t} | {tr.get('idea', '')} | {b['name']} | {b['score']:.3f} | "
                     f"{b['parent_score']:.3f} | {per} | {dec if t == list(d['best'])[0] else ''} |")
    L += ['', '## Full target sequence per cycle (walk, stop, Turn_Left, Turn_Right, walk, stop)', '',
          '| cycle | pair | completed | rug | parquet | friction 8 | first failures |', '|---|---|---|---|---|---|---|']
    for k, d in cyc:
        for nm, v in d['full'].items():
            fl = v['FULL']
            L.append(f"| {k} | {nm} | {f2(fl['all']['ok'])} | {f2((fl.get('rug') or {}).get('ok'))} | {f2((fl.get('parquet') or {}).get('ok'))} | "
                     f"{f2((fl.get('fric8') or {}).get('ok'))} | {fl['all']['fails']} |")
    L += ['', '## Bundles (all exported, parity-checked; standing rule: every finished model)', '',
          '| bundle | profile | turn network | stop network | sim: left / right / full (rug) | sha256 |', '|---|---|---|---|---|---|']
    for n, e in sorted(reg.items(), key=lambda kv: (kv[1].get('cycle', 0), kv[0])):
        sim = e.get('sim') or {}
        g = lambda te: f2((sim.get(te) or {}).get('rug'))  # noqa: E731
        L.append(f"| {n} | {e.get('profile', '')} | {e.get('turn', '')} | {e.get('stop', '')} | {g('L')} / {g('R')} / {g('FULL')} | {str(e.get('bundle_sha256', ''))[:12]} |")
    if notes.get('next'):
        L += ['', '## Next', ''] + [f'- {x}' for x in notes['next']]
    (HERE / 'REPORT_V65.md').write_text('\n'.join(L) + '\n')
    print('REPORT_V65.md', len(L), 'lines')


if __name__ == '__main__':
    main()
