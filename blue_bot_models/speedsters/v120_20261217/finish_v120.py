#!/usr/bin/env python3
"""V120 morning wrap-up (SIMULATION ONLY): waits for the overnight trainer (results/v120_train.done), then
  1. progress chart from logs/train_v120.log (results/{RUN}_progress.png);
  2. evaluates checkpoints across the night (20 attempts each from random points of the cycle, deterministic policy, the Pi's
     tilt 30 deg / gyro 3 rad/s stops ON): full 10 s runs, speed, distance, flight steps matched, joint error, Pi step-limit ticks;
  3. a student video (best of 6) for 4 of them, and copies every video to ~/Desktop/BlueBot_V120_run_imitation_<date>/;
  4. REPORT_V120.md.
    finish_v120.py [--no-wait]"""
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RUN = sys.argv[sys.argv.index('--run') + 1] if '--run' in sys.argv else 'v120'
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
PY = str(HERE.parent.parent / '.venv' / 'bin' / 'python')


def rows():
    out = []
    for ln in (HERE / 'logs' / f'train_{RUN}.log').read_text().splitlines():
        try:
            d = json.loads(ln)
        except Exception:                                                  # noqa: BLE001
            continue
        out.append(d)
    return out


def progress_png(R):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    P = [r for r in R if 'completed' in r]
    if not P:
        return None
    s = np.array([r['steps'] for r in P]) / 1e6
    fig, ax = plt.subplots(2, 3, figsize=(15, 7.5))
    def series(k, scale=1.0):
        return np.array([(r.get(k) if r.get(k) is not None else np.nan) * scale for r in P], float)
    def sm(y, n=9):
        y = np.asarray(y, float)
        k = np.ones(n) / n
        yp = np.pad(y, (n // 2, n - 1 - n // 2), mode='edge')
        return np.convolve(np.nan_to_num(yp, nan=np.nanmean(y) if np.isfinite(y).any() else 0.0), k, mode='valid')
    for a, (k, lab, sc) in zip(ax.ravel(), (('completed', 'episodes running the full 10 s', 1), ('len_s', 'episode length (s)', 1),
                                            ('v', 'forward speed, s >= 1 (cm/s)', 100), ('flight_match', 'expert flight ticks with both feet up', 1),
                                            ('pose_rms_deg', 'joint error vs expert (deg rms)', 1), ('step_over_share', 'ticks over the Pi 0.12 rad step', 1))):
        y = series(k, sc)
        a.plot(s, y, color='0.75', lw=0.8)
        a.plot(s, sm(y), color='#2b6cd9', lw=2)
        if k == 'v':
            a.plot(s, series('v_tgt', 100), 'k--', lw=1.2, label='speed target')
            a.legend(fontsize=8)
        a.set_title(lab, fontsize=10); a.set_xlabel('million steps', fontsize=8)
    for r in R:
        if r.get('event') == 'curriculum':
            for a in ax.ravel():
                a.axvline(r['steps'] / 1e6, color='#d9822b', lw=0.6, alpha=0.6)
    fig.suptitle('V120 run imitation, overnight training (orange lines: curriculum steps - gyro stop tightened / speed target raised)')
    fig.tight_layout()
    out = HERE / 'results' / f'{RUN}_progress.png'
    fig.savefig(out, dpi=110)
    return out


def evaluate(stem, n=20):
    import imit120 as I
    import student_video_v120 as SV
    m, vn, st = SV.load_policy(stem)
    v_tgt = float(st.get('v_tgt', 0.2))
    R = []
    for k in range(n):
        e, rec, im, x0, h = SV.run_attempt(m, vn, 5_100_000 + 101 * k, v_tgt)
        R.append(im)
    f = lambda k: [r[k] for r in R if r.get(k) is not None]
    comp = [r for r in R if r.get('completed')]
    return {'stem': stem, 'attempts': n, 'completed': len(comp) / n, 'len_s': float(np.mean(f('len_s'))),
            'v_completed': float(np.mean([r['v'] for r in comp])) if comp else None, 'v_all': float(np.mean(f('v'))) if f('v') else None,
            'dist_m': float(np.mean(f('dist_m'))), 'flight_match': float(np.mean(f('flight_match'))) if f('flight_match') else None,
            'both_off_share': float(np.mean(f('both_off_share'))), 'pose_rms_deg': float(np.mean(f('pose_rms_deg'))),
            'step_over_share': float(np.mean(f('step_over_share'))), 'stops': {s: sum(1 for r in R if r.get('stop') == s) for s in set(r.get('stop') for r in R) if s},
            'v_tgt': v_tgt, 'gyro_stop_trained': st.get('gyro')}


def main():
    if '--no-wait' not in sys.argv:
        while not (HERE / 'results' / f'{RUN}_train.done').exists():
            time.sleep(60)
        time.sleep(20)
    R = rows()
    png = progress_png(R)
    ck = sorted((HERE / 'runs' / RUN / 'checkpoints').glob(f'{RUN}_*k.zip'), key=lambda p: int(p.stem.split('_')[-1][:-1]))
    stems = [str(p)[:-4] for p in ck]
    if not stems:
        print('no checkpoints'); return
    pick = sorted(set([stems[min(len(stems) - 1, int(round(i * (len(stems) - 1) / 7)))] for i in range(8)]), key=lambda s: int(Path(s).name.split('_')[-1][:-1]))
    EV = [evaluate(s) for s in pick]
    (HERE / 'results' / f'{RUN}_eval.json').write_text(json.dumps(EV, indent=1, default=float))
    best = max(EV, key=lambda r: (r['completed'], r['dist_m']))
    vids = []
    vpick = sorted(set([pick[0], pick[len(pick) // 3], pick[2 * len(pick) // 3], best['stem'], pick[-1]]), key=lambda s: int(Path(s).name.split('_')[-1][:-1]))
    for s in vpick:
        nm = Path(s).name
        out = HERE / 'videos' / f'student_{nm}.mp4'
        p = subprocess.run([PY, str(HERE / 'student_video_v120.py'), s, '--tries', '6', '--out', str(out), '--label', nm.replace(f'{RUN}_', '')],
                           capture_output=True, text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PATH='/opt/homebrew/bin:/usr/bin:/bin'))
        if out.exists():
            vids.append(out)
    meta = json.loads((HERE / 'runs' / RUN / 'meta.json').read_text())
    XP = json.loads(Path(meta['expert']).read_text())
    L = [f'# {RUN.upper()} run imitation: overnight result (simulation only)', '',
         f"Teacher {Path(meta['expert']).stem} (built from the Muybridge photo): {meta['expert_speed'] * 100:.1f} cm/s, {XP['period_s']:.2f} s cycle, "
         f"{1000 * XP['flight_s_per_step']:.0f} ms flight per step. The student copies it on the realistic simulator (servo delay + Pi bus), "
         'reward = imitation + speed (the speed target rises while the student keeps up).', '',
         '| checkpoint | full 10 s runs | speed (completed runs) | distance | flight steps matched | both feet up | joint error | ticks over Pi step limit | stops |',
         '|---|---|---|---|---|---|---|---|---|']
    for r in EV:
        L.append(f"| {Path(r['stem']).name} | {r['completed'] * 100:.0f} % | {('%.1f cm/s' % (100 * r['v_completed'])) if r['v_completed'] else '-'} | "
                 f"{100 * r['dist_m']:.0f} cm | {('%.0f %%' % (100 * r['flight_match'])) if r['flight_match'] is not None else '-'} | {100 * r['both_off_share']:.1f} % | "
                 f"{r['pose_rms_deg']:.1f} deg | {100 * r['step_over_share']:.2f} % | {r['stops']} |")
    ev_ = [r for r in R if r.get('event') == 'curriculum']
    L += ['', 'Curriculum events: ' + ('; '.join(f"{e['steps'] / 1e6:.1f}M {e['what']}" for e in ev_) if ev_ else 'none'), '',
          f"Progress chart: results/{RUN}_progress.png. Videos: {', '.join(v.name for v in vids)} (+ videos/expert_v120.mp4).", '']
    (HERE / f'REPORT_{RUN.upper()}.md').write_text('\n'.join(L) + '\n')
    dst = Path.home() / 'Desktop' / f"BlueBot_{RUN.upper()}_run_imitation_{time.strftime('%Y%m%d')}"
    if dst.exists():
        dst = dst.with_name(dst.name + time.strftime('_%H%M'))
    dst.mkdir(parents=True)
    for f in [*vids, HERE / f'REPORT_{RUN.upper()}.md', HERE / 'results' / 'expert_v120_fit.png', png]:
        if f and Path(f).exists():
            shutil.copy2(f, dst / Path(f).name)
    (HERE / 'results' / f'{RUN}_finish.done').write_text(time.strftime('%Y-%m-%d %H:%M:%S') + f' {dst}\n')
    print('done', dst)


if __name__ == '__main__':
    main()
