#!/usr/bin/env python3
"""Fair A/B (SIMULATION ONLY), user 13:54: v32 vs v33 compared at the SAME number of training steps (v32 started ~10 min earlier and
ran alone at full speed, so wall-clock checks are not matched). Both from the identical parent v31_strait_feet_13514k (sha 933920516189),
same robots, tuner and target; only v33 adds the per-foot start-line cost. For each step count K: each run's checkpoint ln_<K>k
(saved every 400k), the identical test: DEV starts x16 per robot, robots nominal + weakR, 30 s walks, Pi command 0.025 m/s.
    python compare_v32_v33.py 4000 [8000 ...]    -> appends to compare_v32_v33.json and rewrites COMPARE_V32_V33.md"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import f1_eval as F  # noqa: E402
L = F.L
OUT = HERE / 'compare_v32_v33.json'
ARMS = ('v32', 'v33', 'v34')                               # 15:40: v34 (= v33 + hip-roll-at-touchdown cost) joins the matched-step comparison


def main():
    res = json.loads(OUT.read_text()) if OUT.exists() else {'parent': None, 'points': {}}
    if res['parent'] is None:
        res['parent'] = F.summarize(F.run([('v31', L.V31 + '.zip')], ['nominal', 'weakR'], 0.025, 0.01, n=16, workers=10))
    for k in sys.argv[1:]:
        done = set(res['points'].get(k, {}))
        models = [(arm, str(L.RUNS / arm / 'checkpoints' / f'ln_{int(k)}k.zip')) for arm in ARMS if arm not in done]
        models = [m for m in models if Path(m[1]).exists()]
        if not models:
            print('nothing new at', k)
            continue
        rows = F.run(models, ['nominal', 'weakR'], 0.025, 0.01, n=16, workers=10)
        res['points'].setdefault(k, {})
        for arm, _ in models:
            res['points'][k][arm] = F.summarize([r for r in rows if r['label'] == arm])
        res['points'][k]['at'] = time.strftime('%H:%M')
        OUT.write_text(json.dumps(res, indent=1, default=float))
    lines = ['# v32 vs v33 at matched training steps (SIMULATION ONLY)', '', 'Identical parent v31, robots, tuner, target; v33 adds the per-foot start-line cost. '
             'Test: DEV x16 per robot, 30 s, Pi command 0.025 m/s. Lower drift / foot-line distance = straighter.', '',
             '| steps | model | robot | completed | drift cm per m | each foot from its start line cm per m | footprint line deg | sideways 30 s cm | hip roll at touchdown L / R deg (out +) | >13 deg s/walk | speed m/s |',
             '|---|---|---|---|---|---|---|---|---|---|---|']
    pts = [('parent', {'v31': res['parent']})] + [(k, {a: v for a, v in p.items() if a != 'at'}) for k, p in sorted(res['points'].items(), key=lambda t: int(t[0]))]
    for k, P in pts:
        for arm, S in P.items():
            for rb, s in S.items():
                lines.append(f"| {k} | {arm} | {rb} | {s['completed']}/{s['n']} | {s.get('drift_cm_per_m_med', float('nan')):.1f} | {s.get('foot_dev_cm_per_m_med', float('nan')):.1f} | "
                             f"{s['foot_line_abs_med']:.1f} | {s['lat_end_abs_med_cm']:.1f} | {s.get('hip_td_L_med', float('nan')):+.1f} / {s.get('hip_td_R_med', float('nan')):+.1f} | "
                             f"{s['above13_mean_s']:.2f} | {s['v_ss_med']:.3f} |")
    (HERE / 'COMPARE_V32_V33.md').write_text('\n'.join(lines) + '\n')
    print('compare done', sys.argv[1:], flush=True)


if __name__ == '__main__':
    main()
