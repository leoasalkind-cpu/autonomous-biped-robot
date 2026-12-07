#!/usr/bin/env python3
"""V03 diagnosis part 2 (EVALUATION ONLY - no training).

A  TOUCHDOWN: per touchdown, the swing sole's vertical speed in the last 20 ms before contact and the peak filtered
   impact in the 60 ms after it, for Goal V2 (Goal V2 reference) and Juan 500K (Juan reference), nominal servos and
   stiff / slow servos (same seeds).
B  STARTUP FEEDBACK GAIN: along each policy's own startup (t = 0.1 .. 0.8 s, nominal), finite-difference sensitivity of
   the deterministic action (residual, deg) to the observation channels a balance controller needs:
     +1 deg torso pitch in the gravity vector (all history frames), +20 deg/s pitch rate in the (low-passed) gyro,
     and, for scale, a +0.05 cycle shift of the gait clock.
   A feedback policy should respond clearly to pitch / pitch rate; a fixed open-loop lunge does not.
C  ARCHITECTURE facts: network sizes, observation layout, history length, gyro low-pass.

    .venv/bin/python v03_balance_juan/diag_mechanism.py
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(ROOT), str(ROOT / 'juan_imitation'), str(ROOT / 'ss10m_exp')):
    if p not in sys.path:
        sys.path.insert(0, p)
OUT = HERE / 'results'


def touchdowns(pol, ref, stress, seeds):
    import ss_eval as E
    from blue_bot_rl.v2 import gait_lab as G
    v_td, imp_td = [], []
    for seed in seeds:
        t = dict(policy=pol, ref=ref, case='randomized', mass=E.SHELL, stress=stress, task='goal', target=1.0, seconds=12.0, seed=seed)
        env, obs, cfg_d = E._make(t)
        model, vn = G.load_policy(pol, cfg_d)
        m, d, tr = env.model, env.data, env.tracker
        soles = [next(g for g in gs if 'sole' in m.geom(g).name) for gs in env.foot_geoms]
        prev_z = [None, None]
        vz_hist = [[], []]
        watch = []
        while True:
            a = model.predict(vn.normalize_obs(obs[None]), deterministic=True)[0][0]
            obs, _, term, trunc, _ = env.step(a)
            for leg in (0, 1):
                z = float(d.geom_xpos[soles[leg]][2])
                if prev_z[leg] is not None:
                    vz_hist[leg].append((z - prev_z[leg]) / env.dt)
                prev_z[leg] = z
                if tr.new_step[leg]:
                    v_td.append(1000 * min(vz_hist[leg][-2:] or [0.0]))
                    watch.append([env.episode.t, 0.0])
            ib = float(env.v2.impact_bw)
            for w in watch:
                if env.episode.t - w[0] <= 0.06:
                    w[1] = max(w[1], ib)
            if term or trunc:
                break
        imp_td += [w[1] for w in watch]
    return np.array(v_td), np.array(imp_td)


def feedback(pol, ref, cfg_layout):
    import ss_eval as E
    from blue_bot_rl.v2 import gait_lab as G
    t = dict(policy=pol, ref=ref, case='nominal', mass=E.SHELL, stress=None, task='goal', target=1.0, seconds=4.0, seed=0)
    env, obs, cfg_d = E._make(t)
    model, vn = G.load_policy(pol, cfg_d)
    H, per = 3, 3 + 3 + 8 + 8 + 8
    idx_g = [k * per + i for k in range(H) for i in range(3)]
    idx_w = [k * per + 3 + i for k in range(H) for i in range(3)]
    base_clock = H * per + 3                                     # after command[3]
    act = lambda o: np.degrees(model.predict(vn.normalize_obs(o[None]), deterministic=True)[0][0] * 0.25)
    S = {'pitch_1deg': [], 'pitch_rate_20dps': [], 'clock_0.05cycle': []}
    for k in range(40):
        a = model.predict(vn.normalize_obs(obs[None]), deterministic=True)[0][0]
        if 5 <= k <= 40:
            a0 = act(obs)
            o = obs.copy()
            for f in range(H):                                   # rotate each frame's gravity by +1 deg about y (nose down)
                gx, gz = o[idx_g[3 * f]], o[idx_g[3 * f + 2]]
                c, s_ = math.cos(math.radians(1)), math.sin(math.radians(1))
                o[idx_g[3 * f]], o[idx_g[3 * f + 2]] = c * gx - s_ * gz, s_ * gx + c * gz
            S['pitch_1deg'].append(act(o) - a0)
            o = obs.copy()
            for f in range(H):
                o[idx_w[3 * f + 1]] += math.radians(20)
            S['pitch_rate_20dps'].append(act(o) - a0)
            o = obs.copy()
            ph = math.atan2(o[base_clock], o[base_clock + 1]) + 2 * math.pi * 0.05
            o[base_clock], o[base_clock + 1] = math.sin(ph), math.cos(ph)
            S['clock_0.05cycle'].append(act(o) - a0)
        obs, _, term, trunc, _ = env.step(a)
        if term or trunc:
            break
    return {k: {'mean_abs_all_joints_deg': float(np.mean(np.abs(v))), 'sagittal_mean_deg': np.mean(v, axis=0)[[1, 2, 3, 5, 6, 7]].round(2).tolist()}
            for k, v in S.items()}


def main():
    import ss_eval as E
    from blue_bot_rl.v2 import gait_lab as G
    OUT.mkdir(parents=True, exist_ok=True)
    pols = {'goal_v2': E.BASELINES['goal_v2'], 'juan_500k': E.BASELINES['juan_500k']}
    res = {'touchdown': {}, 'feedback': {}, 'architecture': {}}
    seeds = list(range(1_960_000, 1_960_006))
    for n, (p, r) in pols.items():
        for cname, st in (('nominal_servo', None), ('stiff_slow', {'kp': 1.15, 'dead_ms': 80.0})):
            v, imp = touchdowns(p, r, st, seeds)
            res['touchdown'][f'{n}/{cname}'] = {'n_touchdowns': int(len(v)), 'vz_td_mm_s_median': float(np.median(v)), 'vz_td_mm_s_p10': float(np.percentile(v, 10)),
                                                'impact_bw_median': float(np.median(imp)), 'impact_bw_p90': float(np.percentile(imp, 90)),
                                                'share_over_2.5bw': float(np.mean(imp > 2.5))}
            print(f"A {n:10s} {cname:13s} touchdowns {len(v):4d}  sole speed before contact median {np.median(v):6.0f} mm/s (p10 {np.percentile(v, 10):6.0f})"
                  f"  impact median {np.median(imp):.2f} BW, p90 {np.percentile(imp, 90):.2f}, >2.5 BW {100 * np.mean(imp > 2.5):4.1f} %", flush=True)
        fb = feedback(p, r, None)
        res['feedback'][n] = fb
        print(f"B {n:10s} " + '; '.join(f"{k}: mean |d action| {v['mean_abs_all_joints_deg']:.2f} deg, sagittal {v['sagittal_mean_deg']}" for k, v in fb.items()), flush=True)
        cfg_d = G.variant_config({})
        model, vn = G.load_policy(p if isinstance(p, (tuple, list)) else p, cfg_d)
        res['architecture'][n] = {'net_arch': str(model.policy.net_arch), 'activation': model.policy.activation_fn.__name__,
                                  'obs_dim': int(model.observation_space.shape[0]), 'log_std_mean': float(np.exp(model.policy.log_std.detach().numpy()).mean())}
    c = json.loads((ROOT / 'deploy' / 'walk_v2_goal2_homing_stage' / 'artifacts' / 'deploy_config.json').read_text())
    res['architecture']['deploy'] = {k: c[k] for k in ('history', 'gyro_lowpass_hz', 'obs_layout', 'residual_scale', 'residual_filter', 'actor_obs_dim')}
    print('C', json.dumps(res['architecture'], default=str)[:900])
    (OUT / 'diag_mechanism.json').write_text(json.dumps(res, indent=1, default=float))


if __name__ == '__main__':
    main()
