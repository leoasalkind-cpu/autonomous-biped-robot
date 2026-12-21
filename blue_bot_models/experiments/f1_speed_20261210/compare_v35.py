#!/usr/bin/env python3
"""v34 (control, continues) vs v35 (= v34 + foot / torso forward-vector terms) vs v32.2 (= v32 + the same terms) at MATCHED training steps
(SIMULATION ONLY). All three resume from 11.6M (v35 / v32.2 are forks of v34 / v32 at ln_11600k). Test per point: DEV starts x32 per
robot (twice the earlier 16: the 16-walk medians moved 3-6 cm/m between checks), robots nominal + weakR, 30 s walks, Pi command 0.025 m/s.
    compare_v35.py 11600 13600 ...        evaluate the given step counts now (skips arms already done)
    compare_v35.py --watch DEADLINE        evaluate every 2M from 13.6M as soon as all three checkpoints exist, until the deadline
Results compare_v35.json, table COMPARE_V35.md."""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import f1_eval as F  # noqa: E402
L = F.L
OUT = HERE / 'compare_v35.json'
ARMS = ('v34', 'v35', 'v32.2', 'v36', 'v37', 'v38', 'v39', 'v40', 'v41.1', 'v41.2', 'v41.3', 'v41.4')
START = {'v34': 'v34', 'v35': 'v34', 'v32.2': 'v32', 'v36': 'v34', 'v37': 'v34', 'v38': 'v34', 'v39': 'v34', 'v40': 'v34', 'v41.1': 'v34', 'v41.2': 'v34', 'v41.3': 'v34', 'v41.4': 'v34'}   # at 11.6M the forks ARE their parents
N = 32


def zip_for(arm, k):
    if int(k) == 11600:
        return str(L.RUNS / START[arm] / 'checkpoints' / 'ln_11600k.zip')
    return str(L.RUNS / arm / 'checkpoints' / f'ln_{int(k)}k.zip')


def evaluate(ks):
    res = json.loads(OUT.read_text()) if OUT.exists() else {'points': {}}
    for k in ks:
        k = str(int(k))
        done = set(res['points'].get(k, {}))
        if k == '11600':                                       # one start row per parent
            todo = [(a, zip_for(a, k)) for a in ('v34', 'v32.2') if a not in done]
        else:
            todo = [(a, zip_for(a, k)) for a in ARMS if a not in done]
        todo = [m for m in todo if Path(m[1]).exists()]
        if not todo:
            continue
        rows = F.run(todo, ['nominal', 'weakR'], 0.025, 0.01, n=N, workers=10)
        res['points'].setdefault(k, {})
        for arm, _ in todo:
            res['points'][k][arm] = F.summarize([r for r in rows if r['label'] == arm])
        res['points'][k]['at'] = time.strftime('%H:%M')
        OUT.write_text(json.dumps(res, indent=1, default=float))
    table(res)


def table(res):
    lab = {'v34': 'v34 (control)', 'v35': 'v35 = v34 + new', 'v32.2': 'v32.2 = v32 + new', 'v36': 'v36 = v35, new terms x wd (strong)', 'v37': 'v37 = v36 + distance 3d+0.2d^2', 'v38': 'v38 = v37 + stronger direction', 'v39': 'v39 = v36 + stop charge + launch limits', 'v40': 'v40 = v39 + twist > 1 rad/s', 'v41.1': 'v41.1 = v40, distance stronger', 'v41.2': 'v41.2 = v40, distance from 1st cm', 'v41.3': 'v41.3 = v40, both', 'v41.4': 'v41.4 = v41.2 + tilt > 12 deg'}
    lines = ['# v34 vs v35 vs v32.2 at matched training steps (SIMULATION ONLY)', '',
             f'Updated {time.strftime("%Y-%m-%d %H:%M")}. "new" = foot + torso forward vector parallel to the green line, move-away costs / move-back pays '
             f'(feet: own start line, torso: green line). Test: DEV x{N} per robot, 30 s, Pi command 0.025 m/s. At 11.6M v35 = v34 and v32.2 = v32 (start rows).', '',
             '| steps | model | robot | completed | drift cm per m | each foot from its start line cm per m | footprint line deg | nose deg (+ left) | crab deg | foot yaw abs deg | sideways 30 s cm | >13 deg s/walk | peak pitch deg | speed m/s |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for k, P in sorted(res['points'].items(), key=lambda t: int(t[0])):
        for arm in ARMS:
            S = P.get(arm)
            if not S:
                continue
            name = ('v32 (start of v32.2)' if arm == 'v32.2' else 'v34 (start of v34 / v35)') if k == '11600' else lab[arm]
            for rb, s in S.items():
                g = lambda key: s.get(key, float('nan'))  # noqa: E731
                lines.append(f"| {int(k) / 1000:.1f}M | {name} | {rb} | {s['completed']}/{s['n']} | {g('drift_cm_per_m_med'):.1f} | {g('foot_dev_cm_per_m_med'):.1f} | "
                             f"{g('foot_line_abs_med'):.1f} | {g('nose_med'):+.1f} | {g('crab_med'):+.1f} | {g('foot_yaw_abs_med'):.1f} | {g('lat_end_abs_med_cm'):.1f} | "
                             f"{g('above13_mean_s'):.2f} | {g('pitch_max_med'):.1f} | {g('v_ss_med'):.3f} |")
    (HERE / 'COMPARE_V35.md').write_text('\n'.join(lines) + '\n')


def watch(deadline):
    dl = time.mktime(time.strptime(deadline, '%Y-%m-%d %H:%M'))
    k = 13600
    while time.time() < dl + 1800:
        if all(Path(zip_for(a, k)).exists() and Path(zip_for(a, k)[:-4] + '_vecnormalize.pkl').exists() for a in ARMS):
            time.sleep(20)
            evaluate([k])
            k += 2000
        else:
            time.sleep(60)


if __name__ == '__main__':
    if sys.argv[1] == '--watch':
        watch(sys.argv[2])
    else:
        evaluate(sys.argv[1:])
