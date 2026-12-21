#!/usr/bin/env python3
"""12-11 final evaluation for the user's 2 pm review (SIMULATION ONLY): v36 vs v38 vs v40 at the SAME training step K (the largest 400k
checkpoint all three have), then the videos like the 12-10 ones, then a report.
  1. fair check at K: DEV x32 per robot (nominal + weakR), 30 s walks, Pi command 0.025 m/s, with stops by reason  -> COMPARE_V35.md
  2. all-walks video (path_overlay.py: every test walk's path, red X = stop)          -> videos_20261209/out/final_<K>k_all_walks.mp4
  3. single-start videos, normal + weak-right robot, with the direction-vector section -> videos_20261209/out/final_<K>k_{nominal,weakR}_parquet.mp4
  4. REPORT_OVERNIGHT_1211.md: every check of the night, stops eliminated vs the baseline (v36 22.4M, the checkpoint v39 / v40 descend from)
    final_1211.py [K]"""
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
PY = str(ROOT / '.venv/bin/python')
RUNS = HERE.parent / 'v13_line_20261209' / 'runs'
VID = HERE.parent / 'videos_20261209'
ARMS = ('v36', 'v38', 'v40')
ROLE = {'v36': 'foot / torso direction x weight', 'v38': 'v37 + stronger direction', 'v40': 'v36 + stop charge, launch limits, twist > 1 rad/s'}
TWIST = ('gyro', 'heading')


def ks(arm):
    return sorted(int(p.stem.split('_')[1][:-1]) for p in (RUNS / arm / 'checkpoints').glob('ln_*k.zip')
                  if int(p.stem.split('_')[1][:-1]) % 400 == 0 and Path(str(p)[:-4] + '_vecnormalize.pkl').exists())


def log(m):
    with open(HERE / 'pair_run.log', 'a') as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} final: {m}\n")


def stops(s, key='stops_by', only=None):
    d = s.get(key) or {}
    return sum(v for k, v in d.items() if only is None or k in only)


def report(K):
    import compare_v35 as CV
    res = json.loads(CV.OUT.read_text())['points']
    base = res.get('22400', {}).get('v36')
    L = ['# Overnight 12-10 / 12-11: v36 vs v38 vs v40 (SIMULATION ONLY)', '',
         f'Written {time.strftime("%Y-%m-%d %H:%M")}. Every check: the same 32 starts per robot (normal robot + weak-right robot = right hip roll x0.45, '
         'like the real robot), 30 s walks, Pi command 0.025 m/s, Pi protections on. Drift = |sideways at 30 s| / distance, median of the completed walks.', '',
         '- v36 = v35 with the foot / torso direction terms x the automatic weight', '- v38 = v37 (v36 + distance 3d + 0.2d^2) + stronger direction terms',
         '- v40 = v36 (22.4M) + stop charge (capped 5000) + launch limits (first 10 cm: tilt > 11 deg, spin > 1.5 rad/s, heading > 8 deg) + twist > 1 rad/s', '',
         f'## Final, all three at the same step: {K / 1000:.1f}M', '',
         '| model | robot | completed | drift cm per m | sideways 30 s cm | foot direction deg | crab deg | >13 deg s/walk | stops (gyro / heading / tilt / other) | stopped in first 10 cm |',
         '|---|---|---|---|---|---|---|---|---|---|']
    rows = [('v36 22.4M (baseline of v40)', base)] if base else []
    rows += [(f'{a} {K / 1000:.1f}M', res.get(str(K), {}).get(a)) for a in ARMS]
    for lab, S in rows:
        if not S:
            continue
        for rb in ('nominal', 'weakR'):
            s = S[rb]
            d = s.get('stops_by') or {}
            other = sum(v for k, v in d.items() if k not in ('gyro', 'heading', 'tilt (Pi rule)'))
            L.append(f"| {lab} | {'normal' if rb == 'nominal' else 'weak-right'} | {s['completed']}/{s['n']} | {s['drift_cm_per_m_med']:.1f} | {s['lat_end_abs_med_cm']:.1f} | "
                     f"{s.get('foot_yaw_abs_med', float('nan')):.1f} | {s['crab_med']:+.1f} | {s['above13_mean_s']:.2f} | "
                     f"{d.get('gyro', 0)} / {d.get('heading', 0)} / {d.get('tilt (Pi rule)', 0)} / {other} | {stops(s, 'launch_stops_by')} |")
    L += ['', '## Stops eliminated (both robots, 64 walks)', '', '| model | all stops | twist stops (gyro + heading) | tilt stops | stopped in first 10 cm |', '|---|---|---|---|---|']
    for lab, S in rows:
        if not S or 'stops_by' not in S['nominal']:
            continue
        tot = sum(stops(S[rb]) for rb in S)
        tw = sum(stops(S[rb], only=TWIST) for rb in S)
        ti = sum(stops(S[rb], only=('tilt (Pi rule)',)) for rb in S)
        la = sum(stops(S[rb], 'launch_stops_by') for rb in S)
        L.append(f'| {lab} | {tot} | {tw} | {ti} | {la} |')
    L += ['', '## Every check of the night (steps, drift normal / weak-right, completed, >13 deg s/walk)', '',
          '| steps | model | drift cm per m | completed | >13 deg | stops |', '|---|---|---|---|---|---|']
    for k in sorted(res, key=int):
        if int(k) < 15600:
            continue
        for a in ARMS + ('v37', 'v39'):
            S = res[k].get(a)
            if S:
                L.append(f"| {int(k) / 1000:.1f}M | {a} | {S['nominal']['drift_cm_per_m_med']:.1f} / {S['weakR']['drift_cm_per_m_med']:.1f} | "
                         f"{S['nominal']['completed']} / {S['weakR']['completed']} of 32 | {S['nominal']['above13_mean_s']:.2f} / {S['weakR']['above13_mean_s']:.2f} | "
                         f"{(stops(S['nominal']) + stops(S['weakR'])) if 'stops_by' in S['nominal'] else '-'} |")
    L += ['', '## Videos', '', f'- all 32 test walks per robot, paths: experiments/videos_20261209/out/final_{K}k_all_walks.mp4',
          f'- one start, normal robot (views, map, direction arrows, slow-motion launch): experiments/videos_20261209/out/final_{K}k_nominal_parquet.mp4',
          f'- one start, weak-right robot: experiments/videos_20261209/out/final_{K}k_weakR_parquet.mp4', '']
    (HERE / 'REPORT_OVERNIGHT_1211.md').write_text('\n'.join(L))


def main():
    K = int(sys.argv[1]) if len(sys.argv) > 1 else min(ks(a)[-1] for a in ARMS)
    log(f'K = {K}k')
    sys.path.insert(0, str(HERE))
    import compare_v35 as CV
    full = CV.ARMS
    CV.ARMS = ARMS
    CV.evaluate([K])
    CV.ARMS = full
    CV.table(json.loads(CV.OUT.read_text()))
    log('fair check done')
    z = {a: str(RUNS / a / 'checkpoints' / f'ln_{K}k.zip') for a in ARMS}
    subprocess.run([PY, str(VID / 'path_overlay.py'), f'final_{K}k_all_walks'] + [f'{a} {K / 1000:.1f}M={z[a]}' for a in ARMS], cwd=str(ROOT),
                   env={**__import__('os').environ, 'PYTHONDONTWRITEBYTECODE': '1'})
    log('all-walks video done')
    subprocess.run([PY, str(HERE / 'final_videos_1211.py'), str(K)], cwd=str(ROOT), env={**__import__('os').environ, 'PYTHONDONTWRITEBYTECODE': '1'})
    log('single-start videos done')
    report(K)
    log('report written')
    vids = [VID / 'out' / f'final_{K}k_{n}.mp4' for n in ('all_walks', 'nominal_parquet', 'weakR_parquet')]
    have = [str(v) for v in vids if v.exists()]
    if have:
        subprocess.run(['open'] + have)
    log(f'done, videos {[Path(v).name for v in have]}')


if __name__ == '__main__':
    main()
