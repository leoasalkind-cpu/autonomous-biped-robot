#!/usr/bin/env python3
"""Freeze the V12 decision rules for a run BEFORE training: runs/<run>/rules_frozen.json (+ .md). Refuses to overwrite."""
import argparse
import json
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
    out = root / 'rules_frozen.json'
    if out.exists():
        print(f'already frozen: {out}')
        return
    cfg = C12.load_config(root / 'config_used.json')
    feas = json.loads((root / 'feasibility.json').read_text())
    lad = {arm: ([(1000 * cfg['curriculum']['al_target_m'], 0)] if not A['curriculum'] else [(round(1000 * H), round(1000 * C12.ff_for(feas, H))) for H in C12.milestones(cfg, feas)])
           for arm, A in cfg['arms'].items()}
    R = {'frozen': time.strftime('%Y-%m-%dT%H:%M:%S'), 'run': a.run, 'parent': cfg['parent'], 'controls': cfg['controls'], 'arms': cfg['arms'],
         'ladders_mm (H, swing lift)': lad, 'graduation': cfg['curriculum']['graduate'], 'curriculum': {k: v for k, v in cfg['curriculum'].items() if k != 'graduate'},
         'feasibility_rule': cfg['feasibility'], 'feasibility_diagnosis': feas['diagnosis'], 'selection': cfg['select'], 'score12': cfg['score12'],
         'alignment_v12': cfg['width_v12'], 'alignment_v11': cfg['width_v11'], 'swing_lift': cfg['swing_ff'], 'budget_steps_per_arm': json.loads((root / 'budget.json').read_text()),
         'seeds': cfg['eval']['seeds'], 'final': {'seeds': cfg['eval']['final_seeds'], 'seconds': cfg['eval']['final_seconds'], 'grips': cfg['eval']['grips'],
                                                  'placements': [p for p, _ in C12.EVAL_PLACEMENTS], 'mass_kg': C12.EVAL_KG},
         'hardware_note': 'Pi speed cap, 5 s floor limit, 15.0 deg tilt and every protection unchanged; the swing lift exists only in simulation.'}
    out.write_text(json.dumps(R, indent=1, default=float) + '\n')
    md = ['# V12 rules (frozen before training)', '', f"Run `{a.run}`, frozen {R['frozen']}.", '', '## Ladders (H mm, swing lift mm)', '']
    md += [f'- {k}: {v}' for k, v in lad.items()]
    md += ['', '## Graduation (DEV, every grip)', '', '```json', json.dumps(cfg['curriculum']['graduate'], indent=1), '```', '', '## Feasibility diagnosis', '', feas['diagnosis'], '',
           '## Selection', '', cfg['select']['_doc'], '', '## score12', '', cfg['score12']['_doc']]
    (root / 'rules_frozen.md').write_text('\n'.join(md) + '\n')
    print(f'frozen -> {out}; ladders {lad}')


if __name__ == '__main__':
    main()
