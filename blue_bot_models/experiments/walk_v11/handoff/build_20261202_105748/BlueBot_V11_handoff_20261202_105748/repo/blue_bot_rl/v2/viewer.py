"""Interactive MuJoCo playback shared by the reference and policy viewers. SIMULATION ONLY.

macOS needs the passive viewer to run under `mjpython` (installed in .venv/bin by the mujoco package):
    .venv/bin/mjpython scripts/v2_view_reference.py

Keys (viewer window focused): SPACE pause/resume, R restart, S slow motion (x0.25) toggle,
  F follow-camera toggle. Mouse: drag to orbit, right-drag to pan, scroll to zoom; double-click a body
  and Ctrl+drag to push it.
"""
from __future__ import annotations

import time

import mujoco
import numpy as np

KEY_SPACE, KEY_R, KEY_S, KEY_F = 32, 82, 83, 70


def play(env, act_fn, title, seconds, speed=0.0, seed=0, loop=True, slow=1.0):
    """act_fn(obs) -> action (zeros = pure reference). Runs until the window closes."""
    import mujoco.viewer
    state = {'paused': False, 'restart': False, 'slow': slow, 'follow': True}

    def on_key(key):
        if key == KEY_SPACE:
            state['paused'] = not state['paused']
        elif key == KEY_R:
            state['restart'] = True
        elif key == KEY_S:
            state['slow'] = 0.25 if state['slow'] == 1.0 else 1.0
        elif key == KEY_F:
            state['follow'] = not state['follow']

    env.cfg.episode_seconds = seconds
    env._max_steps = int(seconds / env.dt)
    with mujoco.viewer.launch_passive(env.model, env.data, key_callback=on_key) as viewer:
        viewer.cam.distance, viewer.cam.elevation, viewer.cam.azimuth = 0.9, -12.0, 135.0
        episode = 0
        while viewer.is_running():
            obs, _ = env.reset(seed=seed + episode, options={'speed': speed})
            episode += 1
            last = {}
            while viewer.is_running():
                if state['restart']:
                    state['restart'] = False
                    break
                if state['paused']:
                    viewer.sync()
                    time.sleep(0.02)
                    continue
                t0 = time.perf_counter()
                obs, _, term, trunc, info = env.step(act_fn(obs))
                tr = env.tracker
                g = tr.summary()
                if state['follow']:
                    viewer.cam.lookat[:] = [env.data.qpos[0], env.data.qpos[1], 0.18]
                left = (f'{title}\nt\nreal steps (L/R)\nalternating\nstep clearance\nfoot load L/R\n'
                        f'tilt\nforward / lateral\nimpact (5 ms)\nleg contact')
                fwd = env.episode_metrics()['forward_m']
                lat = env.episode_metrics()['lateral_m']
                right = (f'cmd {env.command.forward:.2f} m/s\n{env.episode.t:5.2f} s\n'
                         f'{int(g["real_steps"])} ({int(g["steps_left"])}/{int(g["steps_right"])})\n'
                         f'{int(g["alternating_steps"])}\n{g["mean_step_clearance_mm"]:.1f} mm\n'
                         f'{tr.loads[0] / env.weight:4.2f} / {tr.loads[1] / env.weight:4.2f} BW\n'
                         f'{info["tilt_deg"]:.1f} deg\n{100 * fwd:.1f} / {100 * lat:.1f} cm\n'
                         f'{info["impact_bw"]:.2f} BW\n{int(info["leg_contacts"])}')
                if state['paused']:
                    right += '\nPAUSED'
                try:
                    viewer.set_texts([(mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                       left, right)])
                except Exception:
                    pass
                viewer.sync()
                if term or trunc:
                    last = info.get('episode_metrics', {})
                    print(f'episode {episode}: {"FELL" if last.get("fell") else "STOP" if last.get("broke") else "ok"} '
                          f'{last.get("seconds", 0):.1f} s, real steps {int(last.get("real_steps", 0))}, '
                          f'alternating {int(last.get("alternating_steps", 0))}, '
                          f'clearance {last.get("mean_step_clearance_mm", 0):.1f} mm, '
                          f'forward {100 * last.get("forward_m", 0):.1f} cm', flush=True)
                    time.sleep(1.0)
                    break
                spare = env.dt / state['slow'] - (time.perf_counter() - t0)
                if spare > 0:
                    time.sleep(spare)
            if not loop:
                break
    return np.array([])
