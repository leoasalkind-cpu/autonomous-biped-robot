#!/usr/bin/env python3
"""Record the V10 physical-screen trials from the Pi's own trial records (Mac; reads only the copied logs).

    .venv/bin/python experiments/walk_v10/physical/v10_trial_record.py --export experiments/walk_v10/physical/export_<stamp> \
        --records ~/Desktop/BlueBot_V10_bus_<time>.tar.gz          # or a folder containing trial_records/

For every V10 trial in the archive (walker v10_*): prints and appends to <export>/trial_log_recorded.csv the walker, the model sha256 the Pi
logged (vs the export's expected sha256), surface label, trial ID, walking ticks, walking duration (ticks / policy rate), the exact stop
reason and the attempt kind: 'walk' (walking ticks > 0) or 'BLOCKED' (zero walking ticks: a blocked start, not a trial).
The surface printed by the launcher is the --surface argument; match it to the video before using it (see V9-B's tracking note).
"""
import argparse
import csv
import json
import tarfile
import tempfile
from pathlib import Path


def load_records(src):
    src = Path(src).expanduser()
    if src.is_dir():
        root = src
    else:
        tmp = Path(tempfile.mkdtemp(prefix='v10_records_'))
        with tarfile.open(src) as tf:
            members = [m for m in tf.getmembers() if m.isfile() and 'trial_records/' in m.name and m.name.endswith(('summary.json', 'metadata.json', 'policy_log.json'))
                       and '..' not in m.name and not m.name.startswith('/')]
            tf.extractall(tmp, members=members)
        root = tmp
    out = []
    for s in sorted(root.rglob('trial_records/*/summary.json')):
        d = s.parent
        summ = json.loads(s.read_text())
        meta = json.loads((d / 'metadata.json').read_text()) if (d / 'metadata.json').exists() else {}
        pol = {}
        if (d / 'policy_log.json').exists():
            try:
                pol = json.loads((d / 'policy_log.json').read_text()).get('policy', {})
            except (json.JSONDecodeError, AttributeError):
                pol = {}
        out.append({'dir': d.name, 'summary': summ, 'meta': meta, 'policy': pol})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--export', required=True)
    ap.add_argument('--records', required=True)
    a = ap.parse_args()
    exp = Path(a.export)
    man = json.loads((exp / 'MANIFEST.json').read_text())
    expect = {w: v['model_sha256 (Pi logs this as policy.model_sha256)'] for w, v in man['walkers'].items()}
    recs = [r for r in load_records(a.records) if str(r['summary'].get('walker', '')).startswith('v10_')]
    rows = []
    for r in sorted(recs, key=lambda r: r['summary'].get('start', '')):
        s, p = r['summary'], r['policy']
        ticks = int(s.get('walking_ticks') or 0)
        hz = float(s.get('policy_hz') or 50.0)
        logged = p.get('model_sha256', '')
        w = s.get('walker', '')
        row = {'walker': w, 'mode': s.get('mode', ''), 'surface': s.get('surface', ''), 'trial_id': s.get('id', r['dir']), 'start': s.get('start', ''),
               'walking_ticks': ticks, 'walking_s': round(ticks / hz, 2), 'stop_reason': s.get('stop', ''),
               'attempt_kind': 'walk' if ticks > 0 else 'BLOCKED (zero walking ticks)',
               'model_sha256_logged': logged, 'model_sha256_matches_export': (logged == expect.get(w)) if logged else 'not logged',
               'source_run': p.get('source_run', ''), 'peak_pitch_walk_deg': (s.get('peak_pitch_walk') or {}).get('value', '')}
        rows.append(row)
        print(f"{row['trial_id']} | {w} | {row['mode']} | surface {row['surface']} | {ticks} ticks = {row['walking_s']} s | {row['attempt_kind']} | "
              f"stop: {row['stop_reason']} | sha {str(logged)[:12]} match={row['model_sha256_matches_export']}")
    if not rows:
        print('no v10_* trial records found')
        return
    f = exp / 'trial_log_recorded.csv'
    new = not f.exists()
    seen = set()
    if not new:
        with open(f) as fh:
            seen = {r['trial_id'] for r in csv.DictReader(fh)}
    with open(f, 'a', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        if new:
            w.writeheader()
        for r in rows:
            if r['trial_id'] not in seen:
                w.writerow(r)
    print(f'-> {f}')


if __name__ == '__main__':
    main()
