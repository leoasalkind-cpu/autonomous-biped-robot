#!/usr/bin/env python3
"""SPEEDSTERS walking videos (SIMULATION ONLY), the usual layout (experiments/videos_20261209/straight_line_videos.py):
per model a 3D view from behind locked to the green start line with L/R footprints, FRONT + SIDE views, the top-down map (start line,
torso path, every footprint), live stats, and the slow-motion 5 s LAUNCH section (torso pitch / roll + every joint target vs measured).
User 12-14: "create the videos so i can see them walking similar to the previous videos: top view with step tracking, side view, front view".

Pitch is the robot-equivalent pitch of the final report (sim + 3.2 + cal_eval 2.24); the torso plot shows the 9-11 deg band (green) and
the live map text shows the share of steady walking (after 3 s) inside 9-11.

Starts come from the FINAL held-out evaluation (results/final.jsonl, seeds 80500000+, same harness: bus A, nominal robot, 1.839 kg, 30 s):
a TYPICAL start, no cherry-picking: among the starts where the V80 final and V60.2 both complete, the one whose V80 sideways offset is
closest to its median (V100 walks what that start gives it; its outcome on that start is reported, as is its completion rate).
  speedsters_rug          V60.2 | V80 final | V100 final, simulated rug (the user's test surface; an ESTIMATE)
  speedsters_parquet      V60.2 | V80 final | V100 final, harness parquet (mu 0.40-0.50, an ESTIMATE)
  speedsters_v80_rug      V80 window 1 | V80 window 3 | V80 final, same rug start as speedsters_rug
    videos_speed.py [test] [--only name ...]"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent / 'experiments'
VID = EXP / 'videos_20261209'
DC = EXP / 'dual_controller_20261211'
for p in (str(VID), str(DC), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import straight_line_videos as S  # noqa: E402
import friction_study as FS  # noqa: E402

PAR, V80, V100 = 'V60.2 (parent)', 'V80 final g4_42905k', 'V100 final g6_40972k'
V80W1, V80W3 = 'V80 w1 g3_9600k', 'V80 w3 g4_31600k'
ROLE = {PAR: 'physical ~5 cm/s walker', V80: 'pitch 10 + lift floor + speed', V100: 'runner: speed + no falls',
        V80W1: 'window 1, best final score', V80W3: 'window 3'}
SURF = {'rug': 'simulated rug (ESTIMATE)', 'parquet': 'parquet mu 0.40-0.50 (ESTIMATE)'}


def pick(R, surface, need, ref):
    """typical start: all `need` models complete it; `ref`'s sideways offset AND share of steady walking in 9-11 deg closest to its medians
    over those starts (each distance in units of its spread). None if no start is completed by all of `need`."""
    by = {(r['model'], r['seed']): r for r in R if r['surface'] == surface and float(r.get('walk_s', 30)) == 30.0}
    seeds = sorted({s for (m, s) in by if all((mm, s) in by for mm in need)})
    ok = [s for s in seeds if all(by[(m, s)]['completed'] for m in need)]
    if not ok:
        return None, by
    lat = np.array([by[(ref, s)]['lat_mean_abs_cm'] for s in ok])
    pin = np.array([by[(ref, s)].get('p_in1') or 0.0 for s in ok])
    d = np.abs(lat - np.median(lat)) / (np.std(lat) + 1e-6) + np.abs(pin - np.median(pin)) / (np.std(pin) + 1e-6)
    return ok[int(np.argmin(d))], by


def outcome(r):
    return {'completed': r['completed'], 'stop': r['stop'], 'stop_t': r.get('stop_t'), 'dist_m': round(r['dist_m'], 2),
            'v_ss_cm_s': round(100 * (r.get('v_ss') or 0), 1), 'lat_end_cm': round(r['lat_end_cm'], 1), 'p_in1': r.get('p_in1')}


def main():
    test = 'test' in sys.argv[1:]
    only = sys.argv[sys.argv.index('--only') + 1:] if '--only' in sys.argv else None
    R = [json.loads(l) for l in (HERE / 'results' / 'final.jsonl').read_text().splitlines() if l.strip()]
    zipf = {r['model']: r['zip'] for r in R}                               # relative to experiments/ (as the harness ran them)
    cal = float(np.median([r['cal_eval'] for r in R if r.get('cal_eval') is not None]))
    off = S.OFFSET + cal
    rate = {(m, s): np.mean([r['completed'] for r in R if r['model'] == m and r['surface'] == s and float(r.get('walk_s', 30)) == 30.0])
            for m in (PAR, V80, V100, V80W1, V80W3) for s in ('rug', 'parquet')}
    jobs = []
    rug_seed = pick(R, 'rug', [PAR, V80, V100, V80W1, V80W3], V80)[0] or pick(R, 'rug', [PAR, V80, V100], V80)[0]
    for surface, models, nm in (('rug', [PAR, V80, V100], 'speedsters_rug'), ('parquet', [PAR, V80, V100], 'speedsters_parquet'),
                                ('rug', [V80W1, V80W3, V80], 'speedsters_v80_rug')):
        seed, by = pick(R, surface, [PAR, V80], V80)                      # parquet: V100 walks the start typical for V80 (no cherry-pick)
        if surface == 'rug':
            seed = rug_seed
        jobs.append((nm, surface, models, int(seed), {m: outcome(by[(m, seed)]) for m in models}))
    if only:
        jobs = [j for j in jobs if j[0] in only]
    if test:
        jobs = jobs[:1]
    names, picks = [], {}
    for nm, surface, models, seed, outc in jobs:
        if test:
            nm += '_test'
        cols = []
        for m in models:
            cols.append((m, f"{ROLE[m]}, {100 * rate[(m, surface)]:.0f} % of {surface} starts done", zipf[m], 0.0, 'A'))
        S.VIDEOS.append({'surf': FS.surf_spec(surface), 'name': nm,
                         'title': f'SPEEDSTERS - {SURF[surface]}, typical held-out start {seed}',
                         'family': 'v13', 'seed': seed, 'placement': 'v7_cad', 'surface': 'parquet', 'models': cols,
                         'walk_s': 6.0 if test else 30.0, 'launch': True, 'bus': 'A', 'pitch_offset': off, 'band': (9.0, 11.0), 'role_bus': False,
                         'pitch_note': f'Pitch = robot-equivalent (sim + {off:.2f}); green 9-11 deg, red 15 deg.'})
        names.append(nm)
        picks[nm] = {'seed': seed, 'surface': surface, 'final_eval_outcome': outc}
        print(nm, seed, json.dumps(outc), flush=True)
    sys.argv = ['straight_line_videos.py', '--only'] + names + ['--workers', '9']
    S.main()
    for nm in names:
        for d in (S.OUT / nm).glob('*_npy'):
            shutil.rmtree(d, ignore_errors=True)
    vids = {}
    for nm in names:
        Mt = [json.loads(p.read_text()) for p in sorted((S.OUT / nm).glob('*.json'))]
        vids[nm] = {'mp4': str(S.OUT / f'{nm}.mp4'), 'video_run': [{'label': m['label'], 'stop': m['stop'], 'dist_m': m['dist_m']} for m in Mt]}
    out = HERE / 'results' / ('videos_test.json' if test else 'videos.json')
    out.write_text(json.dumps({'videos': vids, 'picks': picks, 'pitch_offset': off}, indent=1, default=str))
    print(json.dumps(vids, indent=1, default=str))


if __name__ == '__main__':
    main()
