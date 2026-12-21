"""V23 arm C at its TRAINING level (curriculum c = 0.75: timing / lift / stride interpolated 75 % toward the target, stop thresholds
lerp(relaxed, Pi, 0.75): tilt 20 deg, rotation 4.25 rad/s, heading 30 deg, joint jump / lag relaxed accordingly), 0.02 m/s, 10 s.
NOT the Pi limits (under them every FINAL trial stopped at launch). Each tick is also checked against the Pi's current floor tilt rule
(15.0 + 0.5 x forward share, cap 15.5); the moment it would have tripped is marked on screen. Tries FINAL seeds (mat-like, v7_cad) in order and
renders the first that walks the full 10 s, three-quarter view."""
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common23 as C3  # noqa: E402
C22 = C3.C22
sys.path.insert(0, str(C22.PKG / 'experiments' / 'walk_v9' / 'v9'))
sys.path.insert(0, str(C22.PKG / 'experiments' / 'walk_v13_2' / 'pi_rule'))
import v9_video as V9V  # noqa: E402
from tilt_rule import TiltRule  # noqa: E402
import render_threeq as RT  # noqa: E402

LEVEL, CMD, SURF, PL = 0.75, 0.02, 'mat', 'v7_cad'
RULE = TiltRule(15.0, 15.5)


def main():
    out, z, n_try = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
    import torch as th
    th.set_num_threads(1)
    import train21
    import env_v22
    from env_v23 import V23Env
    from stable_baselines3 import PPO
    from PIL import Image
    env_v22.CUR['p_replay'] = 0.0
    E = V23Env(train21.cfg_d(), 'C', mode='eval')
    E.rank = 0
    E.set_eval_cmd(CMD)
    E.set_cur(LEVEL)
    P = PPO.load(z, device='cpu')
    import eval22
    trials, pick = [], None
    for i in range(n_try):
        seed = C3.SEEDS['FINAL'] + i
        E.set_eval(PL, 1.76, 'pi', eval22.grip_mu(SURF, seed), trace=False)
        o, _ = E.reset(seed=seed)
        e = E.env
        yaw0 = float(e.yaw())
        Q, pi_trip, stop = [e.data.qpos.copy()], None, None
        for k in range(500):
            o, r, term, trunc, info = E.step(P.predict(o[None], deterministic=True)[0][0])
            Q.append(e.data.qpos.copy())
            ev, fault = RULE.check(e.gravity_robot())
            if fault and pi_trip is None:
                pi_trip = ((k + 1) * 0.02, fault)
            if term or trunc:
                stop = (E.m.get('stop') or 'ended', (k + 1) * 0.02)
                break
        d = Q[-1][0:2] - Q[0][0:2]
        fwd = np.array([math.cos(yaw0), math.sin(yaw0)])
        rec = {'seed': seed, 'completed_10s': stop is None, 'stop': stop, 'pi_rule_trip': pi_trip, 'dist_m': float(d @ fwd),
               'lat_m': float(d @ np.array([-fwd[1], fwd[0]])), 'c_ep': E.c_ep, 'tilt_limit_deg': E.lim('tilt_deg')}
        trials.append(rec)
        print(json.dumps(rec, default=float), flush=True)
        if stop is None and pick is None:
            pick = (rec, Q, yaw0)
            break
    if pick is None:
        print('no 10 s walk among', n_try)
        return
    rec, Q, h = pick
    V9V.VW, V9V.VH = 640, 480
    views = RT.ThreeQ(E.env.model)
    fd = out.parent / 'frames_l075'
    fd.mkdir(parents=True, exist_ok=True)
    for fi, k in enumerate(range(0, len(Q), 2)):
        im = views.render_q(np.asarray(Q[k]), h)
        t = k * 0.02
        lines = [('V23 arm C  v23C_22500k  at its TRAINING level 0.75 (tilt stop 20 deg)  0.02 m/s', (20, 20, 20)),
                 (f"FINAL seed {rec['seed']}  mat-like  v7_cad  1.76 kg   t {t:5.2f} s", (60, 60, 60))]
        if rec['pi_rule_trip'] and t >= rec['pi_rule_trip'][0]:
            lines.append((f"Pi tilt rule (15.0-15.5 deg) would have STOPPED it at {rec['pi_rule_trip'][0]:.2f} s", (185, 28, 28)))
        if k >= len(Q) - 2:
            lines.append((f"10 s walked: {100 * rec['dist_m']:.1f} cm forward, {100 * rec['lat_m']:+.1f} cm sideways", (21, 128, 61)))
        Image.fromarray(np.asarray(V9V.text(im, lines, size=13))).save(fd / f'f{fi:05d}.png')
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', '25', '-i', str(fd / 'f%05d.png'), '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '22',
                    '-movflags', '+faststart', str(out)], check=True)
    shutil.rmtree(fd)
    out.with_suffix('.json').write_text(json.dumps({'zip': z, 'level': LEVEL, 'cmd': CMD, 'surface': SURF, 'placement': PL, 'trials': trials, 'rendered': rec}, indent=1, default=float))


if __name__ == '__main__':
    main()
