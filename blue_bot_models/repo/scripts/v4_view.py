#!/usr/bin/env python3
"""Goal V4 MuJoCo viewer with live plots (SIMULATION ONLY; macOS: run with mjpython). Loads real policy weights + the
matching VecNormalize: Goal V2 (default) or a Goal V4 checkpoint (its gait - stride / reference proposals - is read
from the checkpoint's config).

    .venv/bin/mjpython scripts/v4_view.py                                    # Goal V2, stride x1.15, 0.05 m/s
    .venv/bin/mjpython scripts/v4_view.py --crouch-mm 9                      # + the reference-crouch proposal
    .venv/bin/mjpython scripts/v4_view.py --mode goal --case randomized --seed 3
    .venv/bin/mjpython scripts/v4_view.py --case backfall
    .venv/bin/mjpython scripts/v4_view.py --policy runs_v2/walk_v4_human_gait_30m_pilot/checkpoints/checkpoint_500k.zip
    .venv/bin/python   scripts/v4_view.py --headless --seconds 10            # no window: print the gait summary

Live figures (right side): torso roll & pitch vs time | foot forward position vs gait phase | foot lateral position vs
gait phase | CoM forward & lateral speed. Text: contact state per foot, last step / stride, roll rate, CoM lateral
velocity, support margin, safety stop. Keys: SPACE pause, R restart, S slow x0.25, F follow, P physics case, M speed <->
1 m goal, [ ] stride -/+ 5 %, 0 back to the start stride.
"""
import argparse
import json
import math
import sys
import time
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from blue_bot_rl.v2 import gait_lab as G  # noqa: E402
from blue_bot_rl.v2 import v4_eval as E  # noqa: E402
from blue_bot_rl.v2 import v4_metrics as M  # noqa: E402

KEYS = {32: 'pause', 82: 'restart', 83: 'slow', 70: 'follow', 80: 'case', 77: 'mode', 91: 'stride-', 93: 'stride+', 48: 'reset'}
N = 250                                                    # 5 s of history in the time plots


def build(a):
    if a.policy.endswith('.zip'):
        z = Path(a.policy)
        cfg = json.loads(Path(str(z.with_suffix('')) + '_config.json').read_text())
        spec = E.policy_spec(cfg)
        pol = (str(z), str(z.with_suffix('')) + '_vecnormalize.pkl')
    else:
        spec, pol = {'stride': a.stride}, (None if a.policy == 'none' else a.policy)
    if a.crouch_mm is not None:
        spec.setdefault('ref', {})['crouch_m'] = a.crouch_mm / 1000.0
    cfg_d = G.variant_config(spec)
    cfg_d['base']['episode_seconds'] = a.seconds
    from blue_bot_rl.v2.env_goal3 import BlueBotGoal3Env
    env = BlueBotGoal3Env(cfg_d)
    env._max_steps = int(a.seconds / env.dt)
    if pol is None:
        act = lambda o: np.zeros(env.nu)
    else:
        model, vn = G.load_policy(pol, cfg_d)
        act = lambda o: model.predict(vn.normalize_obs(o[None]), deterministic=True)[0][0]
    return env, act, spec


def text(env, rec, st):
    r = rec.R[-1]
    td = rec.td[-1] if rec.td else None
    m = {**env.episode_metrics(), **env.tracker.summary()}
    left = ('GOAL V4 VIEW\n t / cmd\n stride gain\n forward / lateral\n speed fwd / lat\n roll / pitch\n roll rate\n CoM lateral v\n'
            ' foot L / R\n last step / stride\n support margin\n alternating / clearance\n joint-limit ticks\n stop')
    right = (f'{st["mode"]} {st["case"]}\n{env.episode.t:5.1f} s / {1000 * env.command.vec[0]:.0f} mm/s\n{env.reference.p.speed_gain:.3f}\n'
             f'{100 * m["forward_m"]:.1f} / {100 * m["lateral_m"]:.1f} cm\n{1000 * r["com_fwd_v"]:+.0f} / {1000 * r["com_lat_v"]:+.0f} mm/s\n'
             f'{r["roll"]:+.1f} / {r["pitch"]:+.1f} deg\n{r["roll_rate"]:+.0f} deg/s\n{1000 * r["com_lat_v"]:+.0f} mm/s\n'
             f'{"stance" if r["loaded"][0] else "AIR"} / {"stance" if r["loaded"][1] else "AIR"}\n'
             + (f'{1000 * td[3]:+.1f} / {1000 * td[4]:.1f} mm' if td and math.isfinite(td[4]) else '-') +
             f'\n{r["support_margin_mm"]:+.0f} mm\n{int(m["alternating_steps"])} / {m["mean_step_clearance_mm"]:.1f} mm\n'
             f'{env.goal["lim_ticks"]}\n{env.goal.get("stop") or "-"}' + ('\nPAUSED' if st['paused'] else ''))
    return left, right


def figures(mujoco, viewport, hist):
    figs = []
    W, H = viewport.width, viewport.height
    w, h = int(W * 0.30), int(H * 0.24)
    spec = [('roll / pitch (deg) vs time', [('roll', hist['t'], hist['roll']), ('pitch', hist['t'], hist['pitch'])]),
            ('foot forward (mm) vs phase', [('L', hist['phL'], hist['fwdL']), ('R', hist['phR'], hist['fwdR'])]),
            ('foot lateral (mm) vs phase', [('L', hist['phL'], hist['latL']), ('R', hist['phR'], hist['latR'])]),
            ('CoM speed fwd / lat (mm/s)', [('fwd', hist['t'], hist['vf']), ('lat', hist['t'], hist['vl'])])]
    for i, (title, lines) in enumerate(spec):
        f = mujoco.MjvFigure()
        mujoco.mjv_defaultFigure(f)
        f.title = title
        f.flg_extend = 1
        f.gridsize = [3, 3]
        for j, (name, xs, ys) in enumerate(lines):
            xs, ys = list(xs), list(ys)
            n = min(len(xs), f.linedata.shape[1] // 2)
            f.linename[j] = name
            f.linepnt[j] = n
            if n:
                f.linedata[j, 0:2 * n:2] = xs[-n:]
                f.linedata[j, 1:2 * n:2] = ys[-n:]
        if 'phase' in title:
            f.range[0] = [0, 1]
        figs.append((mujoco.MjrRect(W - w, H - (i + 1) * h, w, h), f))
    return figs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--policy', default=str(G.V2_BEST), help="Goal V2 dir, a Goal V4 checkpoint .zip, or 'none' (reference only)")
    ap.add_argument('--stride', type=float, default=1.15)
    ap.add_argument('--crouch-mm', type=float, help='reference crouch proposal (current 12.8 mm)')
    ap.add_argument('--mode', default='speed', choices=('speed', 'goal'))
    ap.add_argument('--speed', type=float, default=0.05)
    ap.add_argument('--target', type=float, default=1.0)
    ap.add_argument('--case', default='nominal', choices=G.CASES)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--seconds', type=float, default=40.0)
    ap.add_argument('--slow', type=float, default=1.0)
    ap.add_argument('--headless', action='store_true')
    a = ap.parse_args()
    env, act, spec = build(a)
    gain0 = env.reference.p.speed_gain
    st = {'paused': False, 'restart': False, 'slow': a.slow, 'follow': True, 'case': a.case, 'mode': a.mode, 'episode': 0}
    hist = {k: deque(maxlen=N) for k in ('t', 'roll', 'pitch', 'vf', 'vl')}
    hist.update({k: deque(maxlen=400) for k in ('phL', 'fwdL', 'latL', 'phR', 'fwdR', 'latR')})
    print(f'policy {a.policy}; gait {spec}; {a.mode} / {a.case}', flush=True)

    def new_episode():
        obs = G.reset_episode(env, st['case'], st['mode'], a.target, a.speed, a.seed + st['episode'])
        st['episode'] += 1
        for d in hist.values():
            d.clear()
        return obs, M.Recorder4(env)

    def record(rec):
        rec.step()
        r = rec.R[-1]
        hist['t'].append(r['t'])
        hist['roll'].append(r['roll'])
        hist['pitch'].append(r['pitch'])
        hist['vf'].append(1000 * r['com_fwd_v'])
        hist['vl'].append(1000 * r['com_lat_v'])
        for leg, s in ((0, 'L'), (1, 'R')):
            hist['ph' + s].append(r['phase'])
            hist['fwd' + s].append(1000 * r['foot_fwd'][leg])
            hist['lat' + s].append(1000 * r['foot_lat'][leg])

    def report(info, rec):
        s = rec.summary()
        m = info['episode_metrics']
        stop = next((k for k in ('tilt', 'gyro', 'heading') if m.get(f'stop_{k}')), '')
        print(f'episode {st["episode"]} ({st["mode"]}/{st["case"]}): {stop.upper() + " STOP" if stop else "ok"} {m["seconds"]:.1f} s, forward '
              f'{100 * m["forward_disp_m"]:.1f} cm; roll RMS {s.get("roll_rms_deg", float("nan")):.2f} deg, pitch mean '
              f'{s.get("pitch_mean_deg", float("nan")):+.2f} (back peak {s.get("pitch_back_peak_deg", float("nan")):.2f}), CoM lat v RMS '
              f'{s.get("com_lat_v_rms_mm_s", float("nan")):.0f} mm/s, swing fwd/lat {s.get("swing_fwd_exc_mm", float("nan")):.1f}/'
              f'{s.get("swing_lat_exc_mm", float("nan")):.1f} mm, step {s.get("step_len_mm", float("nan")):.1f} mm, stride '
              f'{s.get("stride_mm", float("nan")):.1f} mm, lim ticks {int(m["lim_viol_ticks"])}'
              + (f', reached {bool(m["reached"])}' if st['mode'] == 'goal' else ''), flush=True)

    if a.headless:
        obs, rec = new_episode()
        while True:
            obs, _, term, trunc, info = env.step(act(obs))
            record(rec)
            if term or trunc:
                report(info, rec)
                text(env, rec, st)
                return
    import mujoco
    import mujoco.viewer

    def on_key(key):
        k = KEYS.get(key)
        if k == 'pause':
            st['paused'] = not st['paused']
        elif k == 'restart':
            st['restart'] = True
        elif k == 'slow':
            st['slow'] = 0.25 if st['slow'] == 1.0 else 1.0
        elif k == 'follow':
            st['follow'] = not st['follow']
        elif k == 'case':
            st['case'] = G.CASES[(G.CASES.index(st['case']) + 1) % len(G.CASES)]
            st['restart'] = True
        elif k == 'mode':
            st['mode'] = 'goal' if st['mode'] == 'speed' else 'speed'
            st['restart'] = True
        elif k in ('stride-', 'stride+'):
            G.set_gait_live(env, speed_gain=env.reference.p.speed_gain * (0.95 if k == 'stride-' else 1.05))
        elif k == 'reset':
            G.set_gait_live(env, speed_gain=gain0)

    obs, rec = new_episode()
    with mujoco.viewer.launch_passive(env.model, env.data, key_callback=on_key) as viewer:
        viewer.cam.distance, viewer.cam.elevation, viewer.cam.azimuth = 0.9, -12.0, 90.0
        while viewer.is_running():
            if st['restart']:
                st['restart'] = False
                obs, rec = new_episode()
            if st['paused']:
                viewer.sync()
                time.sleep(0.02)
                continue
            t0 = time.perf_counter()
            obs, _, term, trunc, info = env.step(act(obs))
            record(rec)
            if st['follow']:
                viewer.cam.lookat[:] = [env.data.qpos[0], env.data.qpos[1], 0.18]
            left, right = text(env, rec, st)
            try:
                viewer.set_texts([(mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT, left, right)])
                vp = viewer.viewport
                if vp is not None and len(rec.R) % 5 == 0:
                    viewer.set_figures(figures(mujoco, vp, hist))
            except Exception:       # noqa: BLE001  (older mujoco: text / figures unavailable)
                pass
            viewer.sync()
            if term or trunc:
                report(info, rec)
                time.sleep(1.0)
                obs, rec = new_episode()
                continue
            spare = env.dt / st['slow'] - (time.perf_counter() - t0)
            if spare > 0:
                time.sleep(spare)


if __name__ == '__main__':
    main()
