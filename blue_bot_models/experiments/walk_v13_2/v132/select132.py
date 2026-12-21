#!/usr/bin/env python3
"""V13.2 selection + FINAL + report (SIMULATION ONLY).
DEV: every saved checkpoint and the final, plus the parent, on the same DEV starts (n seeds x parquet / mat x 2 cover placements).
Rank (user rule): robot-matched unassisted completions, plain 15-deg completions, robot-matched forward distance at 10 s, straightness.
FINAL: the top 3 by DEV + the parent on fresh held-out starts (40 seeds -> 160 walks each). Best = top by the same rule on FINAL;
saved as best/v13_2_strait_improved_<k>k.zip + _vecnormalize.pkl (+ SHA256SUMS). Report: results/REPORT_V13_2.md."""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common132 as C  # noqa: E402
import eval132 as E  # noqa: E402


def say(run, m):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {m}"
    print(line, flush=True)
    with open(run / 'select.log', 'a') as f:
        f.write(line + '\n')


def evaluate(conds, block, seeds, workers, out, run):
    T = E.tasks(conds, block, seeds)
    rows = E.pool(T, workers, lambda i, n: say(run, f'{block} {i}/{n}') if i % 80 == 0 or i == n else None)
    Path(out).write_text(C.dumps({'conds': conds, 'block': block, 'seeds': seeds, 'rows': rows}))
    S = E.summarize132(rows)
    Path(str(out).replace('_rows', '_summary')).write_text(C.dumps(S))
    return S


def line(lbl, s):
    m = s['matched']
    sc = s['straight_completed']
    f = lambda x, d=1: '-' if x is None else f'{x:.{d}f}'  # noqa: E731
    return (f"| {lbl} | {m['completed']}/{s['n']} (parquet {m['by_surface']['parquet']}, mat {m['by_surface']['mat']}) | {s['completed']}/{s['n']} | "
            f"{f(m['dist_10s_m_med'], 3)} | {f(s['dist_m_med_all'], 3)} | {m['stops'] or '-'} | {s['stops'] or '-'} | "
            f"{f(m['time_above_s_mean']['est_tilt_13'], 2)} / {f(m['time_above_s_mean']['est_tilt_14'], 2)} | {f(m['est_tilt_max_med'])} | "
            f"{m['excursions_14']['n']} {m['excursions_14']['outcomes'] or ''} | {f(s['toe_apex_worse_foot_mm_med'])} | {f(sc['lat_cm_per_m_med'])} | "
            f"{f(sc['head_end_abs_med'])} | {f(sc['cycle_head_end_abs_mean'])} / {f(sc['cycle_yaw_swing_mean_deg'])} |")


HEAD = ('| model | unassisted completions, robot-matched (est. tilt <= 15) | completions, plain 15-deg Pi watchdog | forward distance at 10 s '
        '(robot-matched, median m) | distance at end (plain, median m) | robot-matched stops | plain stops | mean time est. tilt > 13 / > 14 deg (s) | '
        'est. tilt max (median deg) | est. excursions > 14 deg: outcomes | toe apex worse foot (median mm) | lateral drift (cm/m, completed) | '
        '|heading| at end (deg) | per-cycle |net heading| / yaw swing (deg) |')
SEP = '|' + '---|' * 15


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--workers', type=int, default=9)
    ap.add_argument('--dev-seeds', type=int, default=10)
    ap.add_argument('--final-seeds', type=int, default=40)
    a = ap.parse_args()
    run = Path(a.run)
    st = json.loads((run / 'train_state.json').read_text())
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    cands = [('parent_v13_cl_str_4000k', str(C.PARENT) + '.zip')]
    cands += [(Path(c['stem']).name, c['stem'] + '.zip') for c in st['checkpoints']]
    if st.get('final'):
        cands.append((Path(st['final']['stem']).name, st['final']['stem'] + '.zip'))
    say(run, f'DEV: {len(cands)} models x {4 * a.dev_seeds} walks')
    S = evaluate(cands, 'DEV', a.dev_seeds, a.workers, C.RESULTS / 'dev_rows.json', run)
    par = S['parent_v13_cl_str_4000k']
    kids = sorted([k for k in S if k != 'parent_v13_cl_str_4000k'], key=lambda k: E.rank_key(S[k], par))
    top = kids[:3]
    say(run, f'DEV ranking: {kids[:6]}')
    fin = [('parent_v13_cl_str_4000k', str(C.PARENT) + '.zip')] + [(k, dict(cands)[k]) for k in top]
    say(run, f'FINAL: {[k for k, _ in fin]} x {4 * a.final_seeds} walks')
    F = evaluate(fin, 'FINAL', a.final_seeds, a.workers, C.RESULTS / 'final_rows.json', run)
    fpar = F['parent_v13_cl_str_4000k']
    best = sorted(top, key=lambda k: E.rank_key(F[k], fpar))[0]
    beats = E.rank_key(F[best], fpar) < E.rank_key(fpar, fpar)
    src = Path(dict(cands)[best][:-4])
    bd = run / 'best'
    bd.mkdir(exist_ok=True)
    k = src.name.split('_')[-1]
    dst = bd / f'v13_2_strait_improved_{k}'
    for ext in ('.zip', '_vecnormalize.pkl'):
        shutil.copy2(str(src) + ext, str(dst) + ext)
    sums = {Path(str(dst) + ext).name: C.sha(str(dst) + ext) for ext in ('.zip', '_vecnormalize.pkl')}
    assert sums[dst.name + '.zip'] == C.sha(str(src) + '.zip')
    (bd / 'SHA256SUMS.txt').write_text(''.join(f'{v}  {n}\n' for n, v in sums.items()))
    out = {'best': str(dst), 'from': str(src), 'sha256': sums, 'beats_parent_on_final_by_rule': beats, 'dev_top': top, 'dev_ranking': kids}
    (C.RESULTS / 'selection.json').write_text(C.dumps(out))
    # report
    L = ['# BlueBot Walk V13.2 "strait improved" (SIMULATION ONLY)', '',
         f"Child of `v13_cl_str_4000k` (CL_straight checkpoint_4000k, sha256 `{C.PARENT_SHA256[:16]}`, normaliser file kept with every checkpoint). "
         f"Training: {st.get('final', {}).get('steps', 0):,} steps; V13 PPO settings and handoff; the parent's own environment and objective "
         '(push_state), 15 s episodes, plain 15 deg tilt stop.', '',
         'New terms: forward-pitch cost k * max(0, est. pitch - 13)^3 on the estimated robot pitch (simulated Pi pitch + 3.2 deg measured standing '
         'offset; k = 0.134 so 14 deg costs half the maximum per-tick progress reward); per-gait-cycle straightness credit (net heading back toward '
         'the start heading and offset from the start line at each cycle end, paid only with forward progress).', '',
         'Evaluation: same starts for every model; 1.76 kg; both cover placements; parquet-like and mat-like grip; 0.025 m/s with the Pi ramp '
         '0.01 m/s^2; 15 s; every Pi protection as a stop (tilt 15 deg total, rotation 3 rad/s, heading 20 deg, joint lag, target step); no '
         'assistance. "Robot-matched" = the same walk with the estimated robot tilt (pitch + 3.2 deg): counted as stopped at its first estimated '
         '15-deg crossing. Rank: robot-matched completions, plain completions, robot-matched distance at 10 s, straightness.', '',
         '## Simulation vs the physical reference', '',
         'Physical `ppo_floor_v13_cl_str_4000k_20261208_195322.json` (light hand support): standing pitch 2.7 deg; walking pitch mean 10.9 deg, '
         'p95 13.1, max 14.3 deg; 0.98 s above 13 deg total tilt; recovered after 14.89 deg at 5.8 s; watchdog at 15.0 deg at about 10.2 s. '
         'Simulated parent (plain): standing -0.5 deg; walking mean 5.7, p95 7.4, max 8.8 deg (median per walk); 0 s above 13 deg. With the '
         '+3.2 deg standing offset the simulated parent spends 0.88 s above 13 deg per walk and crosses 15 deg in a minority of walks - the '
         'pattern is reproduced only after this offset; the trace does not establish an exact falling angle.', '',
         f"## FINAL (held-out, {4 * a.final_seeds} walks per model)", '', HEAD, SEP] + [line(k, F[k]) for k in [x for x, _ in fin]]
    L += ['', f"**Best child: `{dst.name}`** (from `{src.name}`), sha256 zip `{sums[dst.name + '.zip'][:16]}`, normaliser `{sums[dst.name + '_vecnormalize.pkl'][:16]}`. "
          f"Better than the parent by the ranking rule on FINAL: **{'yes' if beats else 'NO - keep the parent'}**.", '',
          f"## DEV ({4 * a.dev_seeds} walks per model)", '', HEAD, SEP] + [line(k, S[k]) for k in ['parent_v13_cl_str_4000k'] + kids]
    L += ['', '## 15.5 deg forward-only profile', '', 'Not evaluated: the Pi has no forward-only 15.5 deg rule yet (floor_limits.json: 15.0 deg total tilt). '
          'To be added with the exact Pi rule when it exists (a re-run is needed: the plain 15 deg stop ends the walk).', '',
          'Not changed on the Pi; nothing deployed. Physical use needs a new walker bundle (export) and your powered trials.']
    (C.RESULTS / 'REPORT_V13_2.md').write_text('\n'.join(L) + '\n')
    say(run, f'DONE best {dst.name} beats_parent={beats}')


if __name__ == '__main__':
    main()
