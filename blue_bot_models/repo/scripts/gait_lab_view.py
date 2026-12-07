#!/usr/bin/env python3
"""Interactive MuJoCo 3D viewer: the ACTUAL Goal V2 PPO policy (weights + matching VecNormalize) walking with the
original or an experimental stepping reference. SIMULATION ONLY - no training, nothing sent to the robot.

macOS: run with mjpython (the passive viewer needs it):
    .venv/bin/mjpython scripts/gait_lab_view.py                                         # Goal V2, original gait, 0.05 m/s
    .venv/bin/mjpython scripts/gait_lab_view.py --variant slow20_stride15               # preferred experiment
    .venv/bin/mjpython scripts/gait_lab_view.py --freq 0.8 --stride 1.15 --swing 0.42   # any combination
    .venv/bin/mjpython scripts/gait_lab_view.py --mode goal --case randomized --seed 3  # complete 1 m goal task
    .venv/bin/mjpython scripts/gait_lab_view.py --case backfall                         # fitted backward-fall physics
    .venv/bin/mjpython scripts/gait_lab_view.py --policy none                           # scripted reference only
    .venv/bin/python   scripts/gait_lab_view.py --headless --variant slow20 --seconds 10  # no window (test / numbers)

Keys (viewer window focused):
  SPACE pause   R restart   S slow motion x0.25   F follow camera
  [ / ]  stepping frequency -/+ 5 %      - / =  stride -/+ 5 %      , / .  swing share -/+ 0.01
  0      back to the start gait          P  next physics case (nominal -> randomized -> backfall, on restart)
  M      speed command <-> 1 m goal task (on restart)
Gait changes apply immediately (the policy's gait clock and the reference both follow). The policy was trained on
the ORIGINAL gait only: watch for degradation, it is expected.
"""
import argparse
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from blue_bot_rl.v2 import gait_lab as G  # noqa: E402

KEYS = {32: 'pause', 82: 'restart', 83: 'slow', 70: 'follow', 91: 'freq-', 93: 'freq+', 45: 'stride-', 61: 'stride+',
        44: 'swing-', 46: 'swing+', 48: 'reset_gait', 80: 'case', 77: 'mode'}


def build(a):
    spec = dict(G.VARIANTS[a.variant])
    for k in ('freq', 'stride', 'swing'):
        if getattr(a, k) is not None:
            spec[k] = getattr(a, k)
    cfg_d = G.variant_config(spec)
    cfg_d['base']['episode_seconds'] = a.seconds
    from blue_bot_rl.v2.env_goal3 import BlueBotGoal3Env
    env = BlueBotGoal3Env(cfg_d)
    env._max_steps = int(a.seconds / env.dt)
    if a.policy == 'none':
        act = lambda o: np.zeros(env.nu)
    else:
        model, vn = G.load_policy(a.policy, cfg_d)
        act = lambda o: model.predict(vn.normalize_obs(o[None]), deterministic=True)[0][0]
    return env, act, spec


def hud(env, rec, st, info, p0):
    p = env.reference.p
    tr = env.tracker
    g = env.gravity_robot()
    pitch, roll = math.degrees(math.atan2(g[0], -g[2])), math.degrees(math.atan2(g[1], -g[2]))
    m = {**env.episode_metrics(), **tr.summary()}           # forward / lateral + corrected step metrics
    feet = env.data.xpos[env.foot_bodies]
    sep = 1000 * float(env.ahead @ (feet[0][:2] - feet[1][:2]))
    state = ['AIR' if tr.loads[i] < tr.unload else 'stance' for i in (0, 1)]
    stride = 1000 * rec.strides[-1] if rec.strides else float('nan')
    stop = env.goal.get('stop') or ''
    left = ('GAIT (live)\n period / cycle\n steps/s sched / real\n stride gain / swing\n'
            f'{st["mode"].upper()} {st["case"]}\n t / cmd\n forward / lateral\n speed\n alternating steps\n last stride (same foot)\n'
            ' fore-aft foot sep (L-R)\n foot L / R\n load L / R\n clearance (mean)\n pitch / roll\n heading err\n joint-limit ticks\n stop')
    real = m['alternating_steps'] / max(env.episode.t, 1e-6)
    right = (f'freq x{p0["period"] / p.period:.2f}  stride x{p.speed_gain / p0["speed_gain"]:.2f}\n'
             f'{p.period:.3f} s / {1 / p.period:.2f} Hz\n{2 / p.period:.2f} / {real:.2f}\n{p.speed_gain:.2f} / {p.swing_frac:.3f}\n'
             f'{"policy" if st["policy"] else "reference only"}\n{env.episode.t:5.1f} s / {1000 * env.command.vec[0]:.0f} mm/s\n'
             f'{100 * m["forward_m"]:.1f} / {100 * m["lateral_m"]:.1f} cm\n{1000 * float(env.v2.vx_avg):.0f} mm/s\n'
             f'{int(m["alternating_steps"])}\n{stride:.1f} mm\n{sep:+.1f} mm\n{state[0]} / {state[1]}\n'
             f'{tr.loads[0] / env.weight:.2f} / {tr.loads[1] / env.weight:.2f} BW\n{m["mean_step_clearance_mm"]:.1f} mm\n'
             f'{pitch:+.1f} / {roll:+.1f} deg\n{math.degrees(env.heading_error()):+.1f} deg\n{env.goal["lim_ticks"]}\n{stop or "-"}')
    if st['paused']:
        right += '\nPAUSED'
    return left, right


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', default='baseline', choices=list(G.VARIANTS))
    ap.add_argument('--freq', type=float, help='stepping-frequency scale (0.8 = 20 %% slower)')
    ap.add_argument('--stride', type=float, help='fore-aft stride scale (1.15 = 15 %% longer)')
    ap.add_argument('--swing', type=float, help='swing share of the cycle (original 0.397)')
    ap.add_argument('--mode', default='speed', choices=('speed', 'goal'))
    ap.add_argument('--speed', type=float, default=0.05, help='speed mode command (m/s)')
    ap.add_argument('--target', type=float, default=1.0, help='goal mode distance (m)')
    ap.add_argument('--case', default='nominal', choices=G.CASES)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--seconds', type=float, default=40.0)
    ap.add_argument('--policy', default=str(G.V2_BEST), help="policy dir, or 'none' for the scripted reference only")
    ap.add_argument('--slow', type=float, default=1.0)
    ap.add_argument('--headless', action='store_true')
    a = ap.parse_args()
    env, act, spec = build(a)
    p = env.reference.p
    p0 = {'period': p.period * spec.get('freq', 1.0), 'speed_gain': p.speed_gain / spec.get('stride', 1.0)}   # Goal V2's own
    start = {'period': p.period, 'speed_gain': p.speed_gain, 'swing_frac': p.swing_frac}
    st = {'paused': False, 'restart': False, 'slow': a.slow, 'follow': True, 'case': a.case, 'mode': a.mode,
          'policy': a.policy != 'none', 'episode': 0}
    print(f'gait: period {p.period:.3f} s ({2 / p.period:.2f} steps/s), speed_gain {p.speed_gain:.3f}, swing {p.swing_frac:.3f}; '
          f'policy {a.policy}; {a.mode} / {a.case}', flush=True)

    def new_episode():
        obs = G.reset_episode(env, st['case'], st['mode'], a.target, a.speed, a.seed + st['episode'])
        st['episode'] += 1
        return obs, G.Recorder(env)

    def report(info, rec):
        m = info['episode_metrics']
        s = rec.summary()
        stop = next((k for k in ('tilt', 'gyro', 'heading') if m.get(f'stop_{k}')), '')
        print(f'episode {st["episode"]} ({st["mode"]}/{st["case"]}): {stop.upper() + " STOP" if stop else "FELL" if m["fell"] else "ok"} '
              f'{m["seconds"]:.1f} s, forward {100 * m["forward_disp_m"]:.1f} cm, lateral {100 * m["lateral_disp_m"]:.1f} cm, '
              f'alternating {m["alternating_steps"] / max(m["seconds"], 1e-9):.2f}/s, stride {s["stride_mm"]:.1f} mm, '
              f'swing/stance {s["swing_s"]:.3f}/{s["stance_s"]:.3f} s, clearance {m["mean_step_clearance_mm"]:.1f} mm, '
              f'lim ticks {int(m["lim_viol_ticks"])}' + (f', reached {bool(m["reached"])}' if st['mode'] == 'goal' else ''), flush=True)

    if a.headless:
        obs, rec = new_episode()
        while True:
            obs, _, term, trunc, info = env.step(act(obs))
            rec.step()
            if term or trunc:
                report(info, rec)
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
        elif k in ('freq-', 'freq+'):
            G.set_gait_live(env, period=env.reference.p.period / (0.95 if k == 'freq-' else 1.05))
        elif k in ('stride-', 'stride+'):
            G.set_gait_live(env, speed_gain=env.reference.p.speed_gain * (0.95 if k == 'stride-' else 1.05))
        elif k in ('swing-', 'swing+'):
            G.set_gait_live(env, swing_frac=float(np.clip(env.reference.p.swing_frac + (-0.01 if k == 'swing-' else 0.01), 0.25, 0.48)))
        elif k == 'reset_gait':
            G.set_gait_live(env, **start)
        elif k == 'case':
            st['case'] = G.CASES[(G.CASES.index(st['case']) + 1) % len(G.CASES)]
            st['restart'] = True
        elif k == 'mode':
            st['mode'] = 'goal' if st['mode'] == 'speed' else 'speed'
            st['restart'] = True

    obs, rec = new_episode()
    with mujoco.viewer.launch_passive(env.model, env.data, key_callback=on_key) as viewer:
        viewer.cam.distance, viewer.cam.elevation, viewer.cam.azimuth = 0.9, -12.0, 90.0
        info = {}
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
            rec.step()
            if st['follow']:
                viewer.cam.lookat[:] = [env.data.qpos[0], env.data.qpos[1], 0.18]
            left, right = hud(env, rec, st, info, p0)
            try:
                viewer.set_texts([(mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT, left, right)])
            except Exception:       # noqa: BLE001  (older mujoco without set_texts)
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
