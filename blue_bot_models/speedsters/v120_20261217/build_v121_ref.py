#!/usr/bin/env python3
"""V121 imitation reference (SIMULATION ONLY), 12-17 ~00:45. V121 = V113 w1 g0_81200k's real Pi stack (frozen base walker + V113's
learner, k8 0.5, residual 0.25 around the walking reference) rewarded for copying expert B (the Muybridge running form) through
speed.py's IM_REF imitation terms. The IM_REF table is binned on the WALKER's gait clock (period 0.5135 s); expert B is a 0.5 s cycle
binned on its own phase (0 = left touchdown). This script records V113 w1's own joint cycle on its clock (deterministic, 6 walks,
t >= 3 s) and shifts expert B's cycle to the phase offset that best matches it (hip pitch + knee + ankle, both legs), so V121 only has
to change the SHAPE of its leg motion, not its timing. Writes results/imit_ref_v121_expertB.json ({'bins','q_meas','q_cmd','pitch',...}).
    build_v121_ref.py"""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SPEED = HERE.parent
sys.path.insert(0, str(SPEED))
os.environ.setdefault('SPEED_RUNS', str(SPEED / 'v111_20261216' / 'runs'))
NB = 100
V113_W1 = SPEED / 'v111_20261216' / 'runs' / 'v113' / 'checkpoints' / 'g0_81200k'


def main():
    import speed as V
    import common132  # noqa: F401
    import common13  # noqa: F401
    from stable_baselines3 import PPO
    cfg = V.read_cfg('v113')
    m = PPO.load(str(V113_W1) + '.zip', device='cpu', custom_objects={'learning_rate': 1e-4, 'lr_schedule': lambda _: 1e-4, 'clip_range': lambda _: 0.2})
    cd, ref = V.cfg_d('v113'), V.gait_ref('v113')
    S = np.zeros((NB, 8)); C = np.zeros((NB, 8)); P = np.zeros(NB); N = np.zeros(NB)
    period = None
    REF = None
    for i in range(6):
        env = V.make_env(cd, 'v113', i, 910000 + 13 * i, ref, measure=True, cfg_override=dict(cfg, CMD_V=0.04))()
        obs, _ = env.reset(seed=910000 + 13 * i)
        x = env
        while not hasattr(x, 'foot_forces'):
            x = x.env
        period = x.gait_period()
        if REF is None:                                   # the walking reference on its own clock (clock-locked by definition)
            REF = np.stack([np.asarray(x.reference.targets(float(g_), speed=0.04, t=1e9, amplitude=x.ref_amp), float)
                            for g_ in (np.arange(NB) + 0.5) / NB])
        done, k = False, 0
        while not done:
            a, _ = m.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(a)
            done = term or trunc
            k += 1
            if k * 0.02 >= 3.0 and not done:
                b = int((x.phase() % 1.0) * NB) % NB
                S[b] += x.data.qpos[x.qpos_idx] - x.servo.joint_offset
                C[b] += np.asarray(x.episode.target_buf[-1], float)
                g = x.gravity_robot()
                P[b] += math.degrees(math.atan2(g[0], -g[2]))
                N[b] += 1
        print('walk', i, 'ticks', k, (info.get('line') or {}).get('stop'), flush=True)
    S /= np.maximum(N, 1)[:, None]; C /= np.maximum(N, 1)[:, None]; P /= np.maximum(N, 1)
    XP = sys.argv[sys.argv.index('--expert') + 1] if '--expert' in sys.argv else str(HERE / 'results' / 'expert_v120_B_robot.json')
    X = json.loads(Path(XP).read_text())
    Q = np.asarray(X['q'], float)                      # 400 bins on expert phase
    xb = (np.arange(Q.shape[0]) + 0.5) / Q.shape[0]
    grid = (np.arange(NB) + 0.5) / NB
    best = None
    for sh in np.arange(0.0, 1.0, 0.005):
        E = np.stack([np.interp((grid + sh) % 1.0, xb, Q[:, j], period=1.0) for j in range(8)], 1)
        sc = 0.0
        for j in (1, 2, 5, 6):                            # hip + knee set the gait timing (the ankle's best shift differs: its pattern changes)
            a_ = S[:, j] - S[:, j].mean(); b_ = E[:, j] - E[:, j].mean()
            sc += float(a_ @ b_ / max(np.linalg.norm(a_) * np.linalg.norm(b_), 1e-9))
        if best is None or sc / 4.0 > best[0]:
            best = (sc / 4.0, sh, E)
    corr, shift, E = best
    # V113 (Pi stack: learner +-0.5 action x 0.25 rad = +-7 deg) cannot reach the expert's taller posture: copy the expert's SHAPE around
    # V113's own mean posture (per joint offset), i.e. the timing, swing amplitudes and flight, not the stance height
    E_abs = E.copy()
    E = E - E.mean(0) + S.mean(0)
    out = {'doc': __doc__.split('\n')[0] + ' (shape around V113 mean posture; aligned to the walking reference)', 'bins': NB, 'expert_abs': E_abs.tolist(), 'walk_ref': REF.tolist(), 'q_meas': E.tolist(), 'q_cmd': E.tolist(), 'pitch': P.tolist(),
           'phase_shift': float(shift), 'shape_corr': corr, 'walker_period_s': period, 'expert_period_s': X['period_s'],
           'v113_cycle': S.tolist(), 'v113_cmd_cycle': C.tolist(),
           'rms_diff_deg': float(np.degrees(np.sqrt(np.mean((E - S) ** 2)))),
           'v113_range_deg': {n: [float(np.degrees(S[:, j]).min()), float(np.degrees(S[:, j]).max())] for n, j in (('hip', 1), ('knee', 2), ('ankle', 3))},
           'expert_range_deg': {n: [float(np.degrees(E[:, j]).min()), float(np.degrees(E[:, j]).max())] for n, j in (('hip', 1), ('knee', 2), ('ankle', 3))}}
    import math as _m
    lo_ = _m.radians(-19.8) + 0.005
    for k_ in ('q_meas', 'q_cmd'):
        A_ = np.array(out[k_]); A_[:, [3, 7]] = np.maximum(A_[:, [3, 7]], lo_); out[k_] = A_.tolist()
    out['expert_file'] = XP
    OUT = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else 'imit_ref_v121_expertB.json'
    (HERE / 'results' / OUT).write_text(json.dumps(out, default=float))
    print(json.dumps({k: v for k, v in out.items() if not isinstance(v, list)}, indent=1, default=float))


if __name__ == '__main__':
    main()
