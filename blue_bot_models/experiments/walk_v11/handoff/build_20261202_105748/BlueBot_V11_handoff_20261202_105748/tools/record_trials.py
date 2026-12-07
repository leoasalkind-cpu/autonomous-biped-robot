#!/usr/bin/env python3
"""Record V11 floor trials from the Pi's own trial records and pair them with your videos (MacBook; reads copied logs only).

    .venv/bin/python tools/record_trials.py --records ~/Desktop/BlueBot_V11_trials_<time>.tar.gz [--videos ~/Desktop/V11_videos] [--tolerance 180]

--records: the archive (or a folder) holding the Pi's trial_records/ (see pi/TRIAL_PLAN.md, "Retrieve the logs").
For every trial of a walker in pi/walkers.json: walker, mode, surface label (the --surface argument), trial ID, start, walking ticks and
seconds, stop reason, attempt kind ('walk' or 'BLOCKED' = zero walking ticks), the model sha256 the Pi logged vs the expected one, peak
walking pitch. --videos: each video is paired with the trial whose start is closest to the video's recording time (QuickTime / iPhone
creation_time metadata, else file modification time) within --tolerance seconds; check the pairing against the slow-motion footage.
Appends to pi/trial_log_recorded.csv (one row per trial ID).
"""
import argparse
import csv
import datetime as dt
import json
import re
import subprocess
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VID = ('.mov', '.mp4', '.m4v')


def load_records(src):
    src = Path(src).expanduser()
    if src.is_dir():
        root = src
    else:
        root = Path(tempfile.mkdtemp(prefix='v11_records_'))
        with tarfile.open(src) as tf:
            keep = [m for m in tf.getmembers() if m.isfile() and 'trial_records/' in m.name and m.name.endswith(('summary.json', 'metadata.json', 'policy_log.json'))]
            tf.extractall(root, members=keep, filter='data')
    out = []
    for s in sorted(root.rglob('trial_records/*/summary.json')):
        d = s.parent
        pol = {}
        if (d / 'policy_log.json').exists():
            try:
                pol = json.loads((d / 'policy_log.json').read_text()).get('policy', {}) or {}
            except (json.JSONDecodeError, AttributeError):
                pol = {}
        out.append({'dir': d.name, 'summary': json.loads(s.read_text()), 'policy': pol})
    return out


def video_time(p):
    ff = None
    try:
        import imageio_ffmpeg
        ff = imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        pass
    if ff:
        r = subprocess.run([ff, '-hide_banner', '-i', str(p)], capture_output=True, text=True)
        m = re.search(r'creation_time\s*:\s*(\S+)', r.stderr)
        if m:
            try:
                t = dt.datetime.fromisoformat(m.group(1).replace('Z', '+00:00'))
                return t.astimezone().replace(tzinfo=None), 'creation_time'
            except ValueError:
                pass
    return dt.datetime.fromtimestamp(p.stat().st_mtime), 'file mtime'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--records', required=True)
    ap.add_argument('--videos')
    ap.add_argument('--tolerance', type=float, default=180.0)
    ap.add_argument('--out', default=str(ROOT / 'pi' / 'trial_log_recorded.csv'))
    a = ap.parse_args()
    pim = json.loads((ROOT / 'pi' / 'walkers.json').read_text())
    expect = {w: v['model_sha256 (Pi logs this as policy.model_sha256)'] for w, v in pim['walkers'].items()}
    recs = [r for r in load_records(a.records) if str(r['summary'].get('walker', '')) in expect]
    vids = []
    if a.videos:
        vids = [(p, *video_time(p)) for p in sorted(Path(a.videos).expanduser().iterdir()) if p.suffix.lower() in VID]
    rows = []
    for r in sorted(recs, key=lambda r: r['summary'].get('start', '')):
        s, p = r['summary'], r['policy']
        ticks = int(s.get('walking_ticks') or 0)
        hz = float(s.get('policy_hz') or 50.0)
        w = s.get('walker', '')
        logged = p.get('model_sha256', '')
        row = {'walker': w, 'mode': s.get('mode', ''), 'surface': s.get('surface', ''), 'trial_id': s.get('id', r['dir']), 'start': s.get('start', ''),
               'walking_ticks': ticks, 'walking_s': round(ticks / hz, 2), 'stop_reason': s.get('stop', ''),
               'attempt_kind': 'walk' if ticks > 0 else 'BLOCKED (zero walking ticks)', 'model_sha256_logged': logged,
               'model_sha256_matches_export': (logged == expect.get(w)) if logged else 'not logged', 'actor_sha256': s.get('actor_sha256', ''),
               'peak_pitch_walk_deg': (s.get('peak_pitch_walk') or {}).get('value', ''), 'video_file': '', 'video_time_source': '', 'video_offset_s': ''}
        if vids and row['start']:
            t0 = dt.datetime.fromisoformat(row['start'])
            best = min(vids, key=lambda v: abs((v[1] - t0).total_seconds()))
            off = (best[1] - t0).total_seconds()
            if abs(off) <= a.tolerance:
                row.update(video_file=best[0].name, video_time_source=best[2], video_offset_s=round(off, 1))
        rows.append(row)
        print(f"{row['trial_id']} | {w} | {row['mode']} | {row['surface']} | {ticks} ticks = {row['walking_s']} s | {row['attempt_kind']} | stop: {row['stop_reason']} | "
              f"sha {str(logged)[:12]} match={row['model_sha256_matches_export']} | video {row['video_file'] or '-'} {row['video_offset_s']}")
    if not rows:
        print('no V11 trial records found (walkers in pi/walkers.json)')
        return
    f = Path(a.out)
    seen = set()
    new = not f.exists() or f.stat().st_size == 0
    if not new:
        with open(f) as fh:
            seen = {r['trial_id'] for r in csv.DictReader(fh)}
    with open(f, 'a', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        if new:
            wr.writeheader()
        for r in rows:
            if r['trial_id'] not in seen:
                wr.writerow(r)
    print(f'-> {f}')


if __name__ == '__main__':
    main()
