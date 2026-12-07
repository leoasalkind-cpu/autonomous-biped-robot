#!/usr/bin/env python3
"""Stage 2.5 (no training): the trained Goal V2 policy ZERO-SHOT on the Juan-derived reference, and less-crouched
variants against ankle saturation. Goal V2's evaluation environment (fitted servo model, joint limits incl. the -19.8 deg
ankle floor), speed mode 0.05 m/s, 6 s, identical randomized seeds for every configuration (+ 1 nominal).

  v2ref       Goal V2 policy + Goal V2 reference (baseline)
  juan        Goal V2 policy + Juan reference (Goal V2's crouch offset 12.8 mm)
  juan_c9     Goal V2 policy + Juan reference with crouch 9 mm   (the Goal V4 reference proposal)
  juan_c6     Goal V2 policy + Juan reference with crouch 6 mm
Ankle: 'ref_at_floor' = reference ankle on the -19.8 deg floor; 'corr_cut' = the policy's ankle correction pushed the
target below the floor and was clipped (balance correction lost), with the mean lost amount.

    .venv/bin/python juan_imitation/stage25.py        # ~30 s -> out/stage25.json
"""
import json
import math
import multiprocessing as mp
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'juan_imitation'))
import numpy as np  # noqa: E402

V2 = ROOT / 'runs_v2' / 'walk_v2_goal2_5m' / 'best_goal_policy'
SECONDS, SPEED = 6.0, 0.05
CASES = [('randomized', s) for s in range(7101, 7107)] + [('nominal', 0)]
CONFIGS = {'v2ref': None, 'juan': 0.0128055, 'juan_c9': 0.009, 'juan_c6': 0.006}
ANK = (3, 7)


def make(cfgname, case, seed):
    from blue_bot_rl.v2 import gait_lab as G
    from blue_bot_rl.v2.env_goal3 import BlueBotGoal3Env
    import juan_reference as JR
    cfg_d = G.variant_config({})
    cfg_d['base']['episode_seconds'] = SECONDS
    env = BlueBotGoal3Env(cfg_d)
    if CONFIGS[cfgname] is not None:
        JR.install(env)
        env.reference.p.crouch_m = CONFIGS[cfgname]
    obs = G.reset_episode(env, case, 'speed', speed=SPEED, seed=seed)
    env._max_steps = int(SECONDS / env.dt)
    model, vn = G.load_policy(str(V2), cfg_d)
    return env, obs, (lambda o: model.predict(vn.normalize_obs(o[None]), deterministic=True)[0][0]), model


def episode(task):
    cfgname, case, seed = task
    env, obs, act, model = make(cfgname, case, seed)
    m, d, tr = env.model, env.data, env.tracker
    assert obs.shape == model.observation_space.shape, 'observation layout changed'
    h0 = env.yaw()
    fwd = np.array([math.cos(h0), math.sin(h0)])
    p0 = d.qpos[0:2].copy()
    rs = env.cfg2.residual.residual_scale
    lo = env.joint_lo
    roll, pitch, floor, cut, lost, self_contact, act_sat = [], [], 0, 0, [], 0, 0
    world = env.geom_is_world if hasattr(env, 'geom_is_world') else None
    n2 = None
    while True:
        a = act(obs)
        obs, _, term, trunc, info = env.step(a)
        g = env.gravity_robot()
        roll.append(math.degrees(math.atan2(g[1], -g[2])))
        pitch.append(math.degrees(math.atan2(g[0], -g[2])))
        v2 = env.v2
        raw = v2.q_ref + rs * v2.res_f
        floor += int(any(v2.q_ref[i] <= lo[i] + 1e-6 for i in ANK))
        c = [i for i in ANK if raw[i] < lo[i] - 1e-9]
        cut += int(bool(c))
        lost += [math.degrees(lo[i] - raw[i]) for i in c]
        act_sat += int(np.any(np.abs(np.asarray(a)[list(ANK)]) >= 1.0))
        if world is not None:
            for k in range(d.ncon):
                g1, g2 = d.contact[k].geom1, d.contact[k].geom2
                if not world[g1] and not world[g2]:
                    self_contact += 1
                    break
        if n2 is None and env.episode.t >= 2.0:
            n2 = len(roll)
        if term or trunc:
            mm = info['episode_metrics']
            secs = max(mm['seconds'], 1e-9)
            stop = next((k for k in ('tilt', 'gyro', 'heading') if mm.get(f'stop_{k}')), '')
            n = len(roll)
            fw = float((d.qpos[0:2] - p0) @ fwd)
            k2 = n2 or n
            return {'config': cfgname, 'case': case, 'seed': seed, 'seconds': secs, 'fell': bool(mm['fell'] or stop),
                    'stop': stop or ('fell' if mm['fell'] else ''), 'survived_2s': secs >= 2.0 and not (secs < 2.0),
                    'forward_mm': 1000 * fw, 'speed_mm_s': 1000 * fw / secs, 'alt_steps': mm['alternating_steps'],
                    'clear_mm': mm['mean_step_clearance_mm'], 'slip_per_forward': mm['stance_slip_m'] / max(abs(fw), 1e-3),
                    'slip_mm': 1000 * mm['stance_slip_m'],
                    'roll_rms_deg': float(np.sqrt(np.mean(np.square(roll)))), 'pitch_mean_deg': float(np.mean(pitch)),
                    'first2s_roll_max_deg': float(np.max(np.abs(roll[:k2]))), 'first2s_pitch_min_deg': float(np.min(pitch[:k2])),
                    'ref_ankle_at_floor': floor / n, 'ankle_corr_cut': cut / n, 'ankle_corr_lost_deg': float(np.mean(lost)) if lost else 0.0,
                    'ankle_action_sat': act_sat / n, 'lim_viol_ticks': mm['lim_viol_ticks'], 'self_contact_ticks': self_contact}


def main():
    tasks = [(c, case, s) for c in CONFIGS for case, s in CASES]
    with mp.get_context('spawn').Pool(10) as pool:
        rows = pool.map(episode, tasks, chunksize=1)
    keys = ['forward_mm', 'alt_steps', 'clear_mm', 'slip_per_forward', 'roll_rms_deg', 'pitch_mean_deg', 'first2s_roll_max_deg',
            'ref_ankle_at_floor', 'ankle_corr_cut', 'ankle_corr_lost_deg', 'ankle_action_sat', 'lim_viol_ticks', 'self_contact_ticks']
    print('RANDOMIZED (6 identical seeds), mean; falls; survived 2 s')
    print(f"{'config':8s} {'falls':>5s} {'2s ok':>5s} " + ' '.join(f'{k[:10]:>10s}' for k in keys))
    summ = {}
    for c in CONFIGS:
        R = [r for r in rows if r['config'] == c and r['case'] == 'randomized']
        s = {k: float(np.mean([r[k] for r in R])) for k in keys}
        s['slip_per_forward'] = float(np.median([r['slip_per_forward'] for r in R]))
        s.update({'falls': sum(r['fell'] for r in R), 'survived_2s': sum(r['survived_2s'] for r in R), 'n': len(R)})
        summ[c] = s
        print(f"{c:8s} {s['falls']:5d} {s['survived_2s']:5d} " + ' '.join(f'{s[k]:10.2f}' for k in keys))
    print('per seed forward mm:', {c: [round(r['forward_mm']) for r in rows if r['config'] == c and r['case'] == 'randomized'] for c in CONFIGS})
    print('NOMINAL:', {c: {k: round(float(r[k]), 2) for k in ('forward_mm', 'alt_steps', 'slip_per_forward', 'roll_rms_deg', 'ref_ankle_at_floor', 'ankle_corr_cut')}
                       for c in CONFIGS for r in rows if r['config'] == c and r['case'] == 'nominal'})
    (ROOT / 'juan_imitation' / 'out' / 'stage25.json').write_text(json.dumps({'summary_randomized': summ, 'rows': rows}, indent=1, default=float))


if __name__ == '__main__':
    main()
