#!/usr/bin/env python3
"""V06 comparison video (EVALUATION ONLY): Goal V2 (0.05) | V04-A 500K (0.05) | V05-A 450K (0.065) | V06 candidate (its target),
identical physics / mass / seed (renderer and encoder: juan_imitation/compare_view.py, used read-only).

    .venv/bin/python v06_stable_start/v06_video.py [<review dir>] [--start robot|legacy] [--case nominal|stiff_slow|m_shell]
    .venv/bin/python v06_stable_start/v06_video.py --learner runs_v2/v06_A_startup/checkpoints/checkpoint_300k.zip --out /tmp/v
--start robot (default): the servos hold home for 1.5 s, then gait phase 0 (the real robot's start);
        legacy: the start every earlier video used (reset joint noise, random phase).
Outputs <review>/video_<start>[_<case>]/{startup_3s_0.25x.mp4 (first 3 s, quarter speed), walk_1m.mp4 (real time),
startup_metrics.json, meta.json, frames/}.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v06_common as C  # noqa: E402
import v06_startup as S  # noqa: E402
import compare_view as CV  # noqa: E402


def sim(spec, ref, v, start, cell, seed, seconds):
    """one panel: env through v06_common.make (same construction as the diagnosis), the policy loop, a compare_view record."""
    from blue_bot_rl.v2 import gait_lab as G
    env, obs, cfg_d = C.make(dict(ref=ref, cell=cell, seed=seed, seconds=seconds + 1.0, start=start, target=v))
    env._max_steps = int(round((seconds + 1.0) / env.dt))
    if isinstance(spec, (tuple, list)) and len(spec) == 7 and spec[0] == 'v06b':                   # V06-B 3-network composite
        sys.path.insert(0, str(HERE / 'b'))
        import b_common as B
        model, vn = B.load_b(spec, G.load_policy, cfg_d, lambda: env.episode.t)
    elif S.is_spec(spec):
        lz, bz, bp = spec[1:4]
        model0, vn = G.load_policy((bz, bp), cfg_d)
        base = S.FrozenBase.__new__(S.FrozenBase)
        base.model, base.vn = model0, vn
        model = S.Composite(base, S.StartupModule(lz) if lz else None, lambda: env.episode.t, S.spec_k(spec))
    else:
        model, vn = G.load_policy(spec, cfg_d)
    rec_st = C.attach_recorder(env, 3.0)
    m, d = env.model, env.data
    rec = {'qpos': [], 't': [], 'com': [], 'pitch': [], 'roll': [], 'cmd': []}
    stop, h0 = None, env.yaw()
    for _ in range(int(round(seconds / env.dt))):
        act = model.predict(vn.normalize_obs(obs[None]), deterministic=True)[0][0]
        obs, _, term, trunc, info = env.step(act)
        g = env.gravity_robot()
        rec['qpos'].append(d.qpos.copy()); rec['t'].append(env.episode.t); rec['com'].append(d.subtree_com[env.root].copy())
        rec['pitch'].append(math.degrees(math.atan2(g[0], -g[2]))); rec['roll'].append(math.degrees(math.atan2(g[1], -g[2])))
        rec['cmd'].append(float(env.command.vec[0]))
        if term or trunc:
            mm = info.get('episode_metrics', {})
            why = next((k for k in ('tilt', 'gyro', 'heading') if mm.get(f'stop_{k}')), None)
            why = why or ('fell' if mm.get('fell') else 'broke' if mm.get('broke') else 'goal reached' if mm.get('reached') else 'episode end')
            if term:
                stop = {'t': env.episode.t, 'reason': why}
            break
    return env, rec, stop, h0, env.dt, C.st_row(rec_st)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('review', nargs='?', default=None)
    ap.add_argument('--learner', default=None, help='a V06-A correction checkpoint (.zip) instead of a review')
    ap.add_argument('--start', choices=('robot', 'legacy'), default='robot')
    ap.add_argument('--case', choices=('nominal', 'stiff_slow', 'm_shell'), default='nominal')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--seconds', type=float, default=30.0)
    ap.add_argument('--out', default=None)
    ap.add_argument('--selftest-frames', action='store_true', help='8 s only (pipeline check)')
    a = ap.parse_args()
    if a.selftest_frames:
        a.seconds = 8.0
    if a.learner:
        spec, v, label, out_base = S.spec(a.learner), 0.065, f'V06-A {Path(a.learner).stem}', Path(a.learner).parent.parent / 'review'
    else:
        rev = Path(a.review) if a.review else Path((HERE / 'results' / 'LATEST_REVIEW.txt').read_text().strip())
        R = json.loads((rev / 'review.json').read_text())
        cand = 'v06a' if R['mode'] == 'A' else 'v06b'
        spec, v = tuple(R['specs'][cand]), float(R['targets'][cand])
        label, out_base = f"V06-{R['mode']} {R['lock']['best']}", rev
    out = Path(a.out) if a.out else out_base / (f'video_{a.start}' + ('' if a.case == 'nominal' else f'_{a.case}'))
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f'{out} exists and is not empty')
    out.mkdir(parents=True, exist_ok=True)
    cell = 'nominal' if a.case == 'nominal' else a.case
    V2 = str(C.V2_BEST)
    panels_spec = [('GOAL V2', V2, 0.05, (120, 230, 140), 'walk_v2_goal2_5m/best_goal_policy'),
                   ('V04-A 500K', (str(C.V04A) + '.zip', str(C.V04A) + '_vecnormalize.pkl'), 0.05, (110, 170, 255), 'v04_A_v2/checkpoint_500k'),
                   ('V05-A 450K', (str(C.V05A) + '.zip', str(C.V05A) + '_vecnormalize.pkl'), 0.065, (255, 190, 90), 'v05_A_cons/checkpoint_450k'),
                   (label, spec, v, (240, 120, 220), 'frozen V05-A 450K + startup correction')]
    panels, metrics = [], {}
    for title, sp, vv, color, sub in panels_spec:
        env, rec, stop, h0, dt, st = sim(sp, 'v2', vv, a.start, cell, a.seed, a.seconds)
        p = {'title': title, 'color': color, 'sub': sub, 'warn': False, 'env': env, 'rec': rec, 'stop': stop, 'h0': h0, 'dt': dt,
             'sub2': f"{a.case}, seed {a.seed}, {a.start} start; 1 m goal at {vv:.3f} m/s; startup: surge {st.get('st_surge_mm_06', float('nan')):.0f} mm, "
                     f"pitch +{st.get('st_pitch_max', float('nan')):.1f}/{st.get('st_pitch_min', float('nan')):.1f} deg"}
        CV.derive(p)
        p['look_z'] = float(rec['com'][0][2])
        panels.append(p)
        metrics[title] = {k: (float(x) if isinstance(x, (int, float, np.floating)) else x) for k, x in st.items()}
        print(f"{title} @ {vv:.3f}: distance {100 * p['fwd'][-1]:+.1f} cm; stop {stop}; surge {st.get('st_surge_mm_06', float('nan')):.1f} mm; "
              f"pitch +{st.get('st_pitch_max', float('nan')):.1f}", flush=True)
    dmax = max(0.05, max(float(p['fwd'].max()) for p in panels))
    tan_h = math.tan(math.radians(22.5)) * CV.PANEL_W / CV.RENDER_H
    dist = max(1.15, (dmax + 0.45) / (2 * tan_h) * 1.15)
    for p in panels:
        c, s_ = math.cos(p['h0']), math.sin(p['h0'])
        x0 = p['rec']['com'][0]
        p['follow'], p['cam_dist'], p['marks_m'] = False, dist, dmax + 0.3
        p['fixed_lookat'] = [x0[0] + c * dmax / 2, x0[1] + s_ * dmax / 2, 0.24]
    n = CV.render_all(panels, out, a.seconds)
    (out / 'startup_metrics.json').write_text(json.dumps(metrics, indent=1, default=float))
    (out / 'meta.json').write_text(json.dumps({'frame_dt': CV.FRAME_DT, 'frames': n, 'args': vars(a),
                                               'panels': [{'title': p['title'], 'distance_m': float(p['fwd'][-1]), 'stop': p['stop']} for p in panels]},
                                              indent=1, default=float))
    CV.encode_mp4(out / 'frames', out / 'startup_3s_0.25x.mp4', 0.25 / CV.FRAME_DT, limit=int(round(3.0 / CV.FRAME_DT)))
    CV.encode_mp4(out / 'frames', out / 'walk_1m.mp4', 1.0 / CV.FRAME_DT)
    print('video ->', out)


if __name__ == '__main__':
    main()
