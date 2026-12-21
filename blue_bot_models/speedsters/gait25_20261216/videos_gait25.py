#!/usr/bin/env python3
"""GAIT25 walking videos (SIMULATION ONLY), the usual layout (experiments/videos_20261209/straight_line_videos.py):
per model a 3D view from behind locked to the green start line with L/R footprints, FRONT + SIDE views, the top-down map, live stats,
and the slow-motion 5 s LAUNCH section (torso pitch / roll + every joint target vs measured).

One video per arm, 4 columns: parent V107 | window 1 | window 2 | final, all on the SAME rug start from the FINAL held-out evaluation
(results/final.jsonl, seeds 85500000+, bus A, nominal robot, 1.839 kg, 30 s, no push). TYPICAL start, no cherry-picking: among the rug
starts both V107 parents complete, the one whose V107 w2 sideways offset and 9-11 deg share are closest to their medians. Every model
walks what that start gives it; its outcome there and its rug completion rate are in the subtitle / videos.json.
  gait25_v109s_rug  V107 w1 | V109S w1 | V109S w2 | V109S final
  gait25_v109r_rug  V107 w1 | V109R w1 | V109R w2 | V109R final
  gait25_v110s_rug  V107 w2 | V110S w1 | V110S w2 | V110S final
  gait25_v110r_rug  V107 w2 | V110R w1 | V110R w2 | V110R final
    --3col: the launch section's side + front views fit at most 3 columns, so: gait25_parents_rug (V107 w1 | V107 w2) and
            gait25_<arm>_3ckpt_rug (w1 | w2 | final) on the same start
    videos_gait25.py [test] [--3col] [--only name ...]"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent.parent / 'experiments'
VID = EXP / 'videos_20261209'
DC = EXP / 'dual_controller_20261211'
for p in (str(VID), str(DC), str(HERE.parent)):
    if p not in sys.path:
        sys.path.insert(0, p)
import straight_line_videos as S  # noqa: E402
import friction_study as FS  # noqa: E402

P1, P2 = 'V107 w1 g0_70000k (ref)', 'V107 w2 g0_72696k (ref)'
ARMS = {'v109s': (P1, 'V109S', 'longer steps'), 'v109r': (P1, 'V109R', 'running'),
        'v110s': (P2, 'V110S', 'longer steps'), 'v110r': (P2, 'V110R', 'running')}


def is_rug30(r):
    return r['surface'] == 'rug' and float(r.get('walk_s', 30)) == 30.0 and not r.get('push')


def pick(R):
    by = {(r['model'], r['seed']): r for r in R if is_rug30(r)}
    seeds = sorted({s for (m, s) in by})
    ok = [s for s in seeds if all((m, s) in by and by[(m, s)]['completed'] for m in (P1, P2))]
    lat = np.array([by[(P2, s)]['lat_mean_abs_cm'] for s in ok])
    pin = np.array([by[(P2, s)].get('p_in1') or 0.0 for s in ok])
    d = np.abs(lat - np.median(lat)) / (np.std(lat) + 1e-6) + np.abs(pin - np.median(pin)) / (np.std(pin) + 1e-6)
    return ok[int(np.argmin(d))], by, len(ok), len(seeds)


def outcome(r):
    return {'completed': r['completed'], 'stop': r['stop'], 'stop_t': r.get('stop_t'), 'dist_m': round(r['dist_m'], 2),
            'v_ss_cm_s': round(100 * (r.get('v_ss') or 0), 1), 'su_p_max': r.get('su_p_max'), 'fall_dir': r.get('fall_dir')}


def main():
    test = 'test' in sys.argv[1:]
    only = sys.argv[sys.argv.index('--only') + 1:] if '--only' in sys.argv else None
    R = [json.loads(l) for l in (HERE / 'results' / 'final.jsonl').read_text().splitlines() if l.strip()]
    zipf = {r['model']: r['zip'] for r in R}                               # relative to experiments/ (as the harness ran them)
    cal = float(np.median([r['cal_eval'] for r in R if r.get('cal_eval') is not None]))
    off = S.OFFSET + cal
    rate = {m: np.mean([r['completed'] for r in R if r['model'] == m and is_rug30(r)]) for m in zipf}
    seed, by, n_ok, n_all = pick(R)
    print(f'rug start {seed} (typical of the {n_ok} of {n_all} rug starts both V107 parents complete)', flush=True)
    jobs = []
    three = '--3col' in sys.argv[1:]                                       # 12-16 10:00: the launch section fits <= 3 columns
    if three:
        jobs.append(('gait25_parents_rug', None, [P1, P2], 'parent'))
    for arm, (par, up, flav) in ARMS.items():
        ms = sorted([m for m in zipf if m.startswith(up + ' ')], key=lambda m: (' final ' in m, m))   # w1, w2, final
        jobs.append((f'gait25_{arm}_3ckpt_rug' if three else f'gait25_{arm}_rug', None if three else par, ms, flav))
    if only:
        jobs = [j for j in jobs if j[0] in only]
    if test:
        jobs = jobs[:1]
    names, picks = [], {}
    for nm, par, ms, flav in jobs:
        if test:
            nm += '_test'
        models = ([par] if par else []) + ms
        cols = []
        for m in models:
            role = ('parent' if m == par else flav) + f', {100 * rate[m]:.0f} % of rug starts done'
            cols.append((m.replace(' (ref)', ' (parent)'), role, zipf[m], 0.0, 'A'))
        ttl = (f'GAIT25 parents V107 w1 / w2' if flav == 'parent' else
               f'GAIT25 {ms[0].split()[0]} ({flav}) ' + ('vs parent' if par else 'window 1 / window 2 / final'))
        S.VIDEOS.append({'surf': FS.surf_spec('rug'), 'name': nm,
                         'title': f'{ttl} - simulated rug (ESTIMATE), typical held-out start {seed}',
                         'family': 'v13', 'seed': int(seed), 'placement': 'v7_cad', 'surface': 'parquet', 'models': cols,
                         'walk_s': 6.0 if test else 30.0, 'launch': True, 'bus': 'A', 'pitch_offset': off, 'band': (9.0, 11.0),
                         'role_bus': False, 'pitch_note': f'Pitch = robot-equivalent (sim + {off:.2f}); green 9-11 deg, red 15 deg.'})
        names.append(nm)
        picks[nm] = {'seed': int(seed), 'final_eval_outcome': {m: outcome(by[(m, seed)]) for m in models}}
        print(nm, json.dumps(picks[nm]['final_eval_outcome']), flush=True)
    sys.argv = ['straight_line_videos.py', '--only'] + names + ['--workers', '8']
    S.main()
    for nm in names:
        for d in (S.OUT / nm).glob('*_npy'):
            shutil.rmtree(d, ignore_errors=True)
    vids = {}
    for nm in names:
        Mt = [json.loads(p.read_text()) for p in sorted((S.OUT / nm).glob('*.json'))]
        vids[nm] = {'mp4': str(S.OUT / f'{nm}.mp4'), 'video_run': [{'label': m['label'], 'stop': m['stop'], 'dist_m': m['dist_m']} for m in Mt]}
    out = HERE / 'results' / ('videos_test.json' if test else ('videos_3col.json' if three else 'videos.json'))
    out.write_text(json.dumps({'videos': vids, 'picks': picks, 'pitch_offset': off}, indent=1, default=str))
    print(json.dumps(vids, indent=1, default=str))


if __name__ == '__main__':
    main()
