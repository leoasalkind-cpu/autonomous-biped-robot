#!/usr/bin/env python3
"""v34 (= v33 + hip-roll-at-touchdown vs home cost, user 15:35; SIMULATION ONLY). Copy of v33_run.py. v33 (= v32 + per-foot start-line cost, user A/B 13:30). Copy of v32_run.py; v32 (= the v31.2 settings, renamed by the user 12:25), user 12-10 12:15: from v31 (v31_strait_feet_13514k) with a stronger straight-stepping penalty + distance
from the green line, "until the black line lands right on top of the green line"; up to 8 h, an evaluation every 2 h.
Chunks of CHUNK_H on all 10 cores (train_line.py --arm v32, resumable), then f1_eval at the Pi command (0.025 m/s, ramp 0.01):
DEV starts x 16 per robot, robots nominal + weakR (right hip roll x0.45, the sim robot that crabs like the real one), 30 s walks.
Target (stop early, user 12:52): on both robots drift <= 1 cm per 1 m forward (median) and median |footprint line| <= 1 deg, completions >= 75 %,
mean time above 13 deg (est) <= 0.3 s/walk. Best checkpoint = accepted first, then the orchestrator score (lower = better).
Log f1_speed_20261210/v32.log, state v32_state.json, report REPORT_V32.md, best -> v13_line_20261209/runs/v32/best/."""
import json
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import orchestrate_f1 as O  # noqa: E402  (train_chunk, evaluate, score)
import f1_eval as F  # noqa: E402
L = O.L

O.LOG = HERE / 'v34.log'
STF = HERE / 'v34_state.json'
DEADLINE = time.mktime(time.strptime('2026-12-10 21:22:00', '%Y-%m-%d %H:%M:%S'))   # same end as v32 (A/B)
CHUNK_H = 2.0
ROBOTS = ['nominal', 'weakR']
ARM = 'v34'
RUN = L.RUNS / ARM


def accept(S):
    why = []
    for rb, s in S.items():
        if s['completed'] < 0.75 * s['n']:
            why.append(f"{rb}: completed {s['completed']}/{s['n']}")
        if s['above13_mean_s'] > 0.3:
            why.append(f"{rb}: above 13 deg {s['above13_mean_s']:.2f} s/walk")
        if not s.get('drift_cm_per_m_med', 99) <= 1.0:                 # 12:52 user: about 1 cm sideways per 1 m forward or less
            why.append(f"{rb}: drift {s.get('drift_cm_per_m_med', float('nan')):.1f} cm per m")
        if not s['foot_line_abs_med'] <= 1.0:
            why.append(f"{rb}: footprint line {s['foot_line_abs_med']:.1f} deg")
    return (bool(S) and not why), why


def report(st):
    lines = ['# v34 - hip roll at home on touchdown + per-foot start lines + straight stepping, stronger penalty + distance from the green line (SIMULATION ONLY)', '',
             f"Updated {time.strftime('%Y-%m-%d %H:%M')}. Parent v31_strait_feet_13514k. Eval: DEV x16 per robot, 30 s, Pi command 0.025 m/s. "
             'Target (user 12:52): drift <= 1 cm sideways per 1 m forward (median |sideways at 30 s| / forward distance) and |footprint line| <= 1 deg, completions >= 75 %, >13 deg <= 0.3 s/walk.', '',
             f"best: {st.get('best', {}).get('published') or st.get('best', {}).get('ckpt')}", '',
             '| eval | at | checkpoint | robot | completed | early stops | foot from its start line cm per m | drift cm per m | footprint line abs med deg | sideways 30 s abs med cm | sideways signed med cm | >13 deg s/walk | speed m/s | target met |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for i, c in enumerate(st['evals']):
        for rb, s in c['eval'].items():
            lines.append(f"| {i} | {c['at']} | {Path(c['ckpt']).name} | {rb} | {s['completed']}/{s['n']} | {s['early_stops']} | {s.get('foot_dev_cm_per_m_med', float('nan')):.1f} | {s.get('drift_cm_per_m_med', float('nan')):.1f} | {s['foot_line_abs_med']:.1f} | "
                         f"{s['lat_end_abs_med_cm']:.1f} | {s['lat_end_med_cm']:+.1f} | {s['above13_mean_s']:.2f} | {s['v_ss_med']:.3f} | "
                         f"{'yes' if c['accepted'] else 'no: ' + '; '.join(c['why'])[:110]} |")
    (HERE / 'REPORT_V34.md').write_text('\n'.join(lines) + '\n')


def main():
    st = json.loads(STF.read_text()) if STF.exists() else {'evals': [], 'started': time.strftime('%Y-%m-%d %H:%M:%S')}
    O.log(f'v34 start; deadline {time.strftime("%H:%M", time.localtime(DEADLINE))}')
    if not st['evals']:
        rows = F.run([('v31 (parent)', L.V31 + '.zip')], ROBOTS, 0.025, 0.01, n=16, workers=10)
        S = F.summarize(rows)
        ok, why = accept(S)
        st['evals'].append({'ckpt': L.V31 + '.zip', 'eval': S, 'accepted': ok, 'why': why, 'at': time.strftime('%H:%M'), 'score': O.score(S)})
        O.log(f"parent v31: {json.dumps({k: (round(v['lat_end_abs_med_cm'], 1), round(v['foot_line_abs_med'], 1), v['completed']) for k, v in S.items()})}")
        STF.write_text(json.dumps(st, indent=1, default=float))
        report(st)
    while time.time() < DEADLINE - 0.25 * 3600:
        hours = min(CHUNK_H, (DEADLINE - time.time()) / 3600)
        O.train_chunk([(ARM, RUN, None)], hours)
        z = str(O.latest_ckpt(RUN))
        try:
            rows = F.run([(ARM, z)], ROBOTS, 0.025, 0.01, n=16, workers=10)
            S = F.summarize(rows)
        except Exception as e:                                 # noqa: BLE001
            O.log(f'EVAL FAILED {e!r}')
            S = {}
        ok, why = accept(S)
        sc = O.score(S)
        tsf = json.loads((RUN / 'train_state.json').read_text())
        st['evals'].append({'ckpt': z, 'eval': S, 'accepted': ok, 'why': why, 'at': time.strftime('%H:%M'), 'score': sc,
                            'foot_w': tsf.get('dir', {}).get('wd'), 'steps': tsf['history'][-1]['steps'] if tsf.get('history') else None})
        O.log(f"v34 eval {len(st['evals']) - 1} ({Path(z).name}, foot weight {tsf.get('dir', {}).get('wd')}): "
              f"{json.dumps({k: (round(v.get('drift_cm_per_m_med', float('nan')), 2), round(v['lat_end_abs_med_cm'], 1), round(v['foot_line_abs_med'], 1), v['completed'], round(v['above13_mean_s'], 2)) for k, v in S.items()})} "
              f"score {sc:.2f} accepted {ok} {why}")
        b = st.get('best')
        if S and (b is None or (ok, -sc) > (b['accepted'], -b['score'])):
            st['best'] = {'ckpt': z, 'score': sc, 'accepted': ok}
        STF.write_text(json.dumps(st, indent=1, default=float))
        report(st)
        if ok:
            break
    b = st.get('best')
    if b:
        dst = RUN / 'best'
        dst.mkdir(parents=True, exist_ok=True)
        stem = b['ckpt'][:-4]
        out = dst / f"v34_{Path(stem).name.replace('ln_', '')}"
        for suf in ('.zip', '_vecnormalize.pkl'):
            shutil.copy2(stem + suf, str(out) + suf)
        b['published'] = str(out) + '.zip'
        STF.write_text(json.dumps(st, indent=1, default=float))
        O.log(f'v34 best -> {out}.zip (accepted {b["accepted"]})')
    report(st)
    O.log('v34 done')


if __name__ == '__main__':
    main()
