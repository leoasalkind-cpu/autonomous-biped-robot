#!/usr/bin/env python3
"""Goal V3 regression diagnosis (SIMULATION ONLY - never trains, never writes into any run directory).

Replays policies deterministically and records EVERY reward / penalty term per step, so the cause of the Goal V3
collapse is measured rather than guessed. Experiments:

  reward_audit   Goal V2 + Goal V3 checkpoints in the Goal V3 TRAINING distribution (velocity + goal episodes,
                 physics level 1.0 / mix 1.0 = the state training started from, gate ON): mean of each term, share of
                 steps whose reward is wiped out by exp(-penalty), reward while stopped vs moving, progress sign,
                 zero-command share, return vs an immediate fall. Goal V2 is also replayed in its OWN Goal V2
                 environment for the same comparison.
  gate           Goal V2 on the Goal V3 evaluation cells with the gait gate OFF vs ON (identical seeds / physics).
  limits         per-joint joint-limit violations of a checkpoint: which joint, whether the servo TARGET was at the
                 clip limit and how saturated the actions were.
  vecnorm        drift of the VecNormalize observation statistics from Goal V2 through the Goal V3 checkpoints.

    .venv/bin/python scripts/v31_diagnose_v3.py                       # all experiments, ~5 min, 10 processes
    .venv/bin/python scripts/v31_diagnose_v3.py --only vecnorm gate
Output: results/v31/goal3_diagnosis.json (+ printed tables).
"""
import argparse
import json
import math
import multiprocessing as mp
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
V2 = ROOT / 'runs_v2' / 'walk_v2_goal2_5m' / 'best_goal_policy'
V3 = ROOT / 'runs_v2' / 'walk_v2_goal3_25m'
OUT = ROOT / 'results' / 'v31' / 'goal3_diagnosis.json'
GAMMA = 0.99
_CACHE = {}


def policy_files(name):
    if name == 'goal_v2':
        return str(V2 / 'final_model.zip'), str(V2 / 'vecnormalize.pkl')
    return str(V3 / 'checkpoints' / f'{name}.zip'), str(V3 / 'checkpoints' / f'{name}_vecnormalize.pkl')


def _load(model_zip, vecnorm, env_ctor):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    key = (model_zip, vecnorm)
    if key not in _CACHE:
        _CACHE.clear()
        vn = VecNormalize.load(vecnorm, DummyVecEnv([env_ctor]))
        vn.training = False
        _CACHE[key] = (PPO.load(model_zip, device='cpu'), vn)
    return _CACHE[key]


def audit_episode(task):
    """One training-distribution episode; returns per-term sums and the reward bookkeeping."""
    pol, envname, mode, seed = task
    from blue_bot_rl.v2.config_v2 import V2Config
    if envname == 'v3':
        from blue_bot_rl.v2.env_goal3 import BlueBotGoal3Env as Env
        cfg_d = V2Config.load(V3).to_dict()
    else:
        from blue_bot_rl.v2.env_goal import BlueBotGoalEnv as Env
        cfg_d = V2Config.load(V2).to_dict()
    mz, vz = policy_files(pol)
    model, vn = _load(mz, vz, lambda: Env(cfg_d))
    env = Env(cfg_d)
    env.set_curriculum_state(json.loads((V2 / 'curriculum.json').read_text()))   # = the state Goal V3 started from
    env.physics_level, env.mix_c = 1.0, 1.0
    opts = {} if envname == 'v2' else {'mode': mode}
    obs, _ = env.reset(seed=seed, options=opts)
    S = defaultdict(float)
    n = n_zero = n_wiped = n_wiped_zero = 0
    ret = dret = 0.0
    rew_zero = rew_move = 0.0
    prog_zero = prog_move = 0.0
    first15 = 0.0
    while True:
        a, _ = model.predict(vn.normalize_obs(obs[None]), deterministic=True)
        obs, r, term, trunc, info = env.step(a[0])
        cmd = float(info['command'])
        zero = cmd <= 1e-3
        for k, v in info.items():
            if k.startswith(('rew/', 'pen/')):
                S[k] += float(v)
        ps = float(info['penalty_scale'])
        r_body = r - (env.cfg2.rewards.termination if term else 0.0)
        n += 1
        n_zero += zero
        n_wiped += ps < 0.05
        n_wiped_zero += zero and ps < 0.05
        if zero:
            rew_zero += r_body
            prog_zero += float(info.get('rew/progress', 0.0))
        else:
            rew_move += r_body
            prog_move += float(info.get('rew/progress', 0.0))
        if n <= 15:
            first15 += r_body
        dret += GAMMA ** (n - 1) * r
        ret += r
        if term or trunc:
            m = info['episode_metrics']
            stop = next((k for k in ('tilt', 'gyro', 'heading') if m.get(f'stop_{k}')), '')
            return {'policy': pol, 'env': envname, 'mode': mode, 'steps': n, 'terminated': bool(term), 'stop': stop or
                    ('fell' if m.get('fell') else 'broke' if m.get('broke') else ''), 'return': ret, 'disc_return': dret,
                    'terms_mean': {k: v / n for k, v in S.items()}, 'zero_share': n_zero / n, 'wiped_share': n_wiped / n,
                    'wiped_share_when_stopped': n_wiped_zero / max(n_zero, 1), 'rew_per_step_stopped': rew_zero / max(n_zero, 1),
                    'rew_per_step_moving': rew_move / max(n - n_zero, 1), 'progress_per_step_stopped': prog_zero / max(n_zero, 1),
                    'progress_per_step_moving': prog_move / max(n - n_zero, 1), 'reward_first15': first15,
                    'forward_m': m.get('forward_disp_m', m.get('forward_m')), 'alt_per_s': m['alternating_steps'] / max(m['seconds'], 1e-9),
                    'clear_mm': m['mean_step_clearance_mm'], 'lim_ticks': m.get('lim_viol_ticks', 0.0)}


def limits_episode(task):
    pol, seed, target = task
    from blue_bot_rl.v2.config_v2 import V2Config
    from blue_bot_rl.v2.env_goal3 import BlueBotGoal3Env
    cfg_d = V2Config.load(V3).to_dict()
    mz, vz = policy_files(pol)
    model, vn = _load(mz, vz, lambda: BlueBotGoal3Env(cfg_d))
    env = BlueBotGoal3Env(cfg_d)
    env.ref_amp = 0.7325
    env.eval_case, env.eval_mode, env.eval_gate, env.eval_distance = 'randomized', 'goal', True, target
    env.cfg.randomization.enabled = True
    obs, _ = env.reset(seed=seed, options={'target_m': target, 'mode': 'goal'})
    lim = math.radians(1.0)
    viol_lo, viol_hi, tgt_at_lo, tgt_at_hi = (np.zeros(env.nu) for _ in range(4))
    sat, n, max_over = 0.0, 0, np.zeros(env.nu)
    while True:
        a, _ = model.predict(vn.normalize_obs(obs[None]), deterministic=True)
        obs, r, term, trunc, info = env.step(a[0])
        q = env.data.qpos[env.qpos_idx]
        tgt = env.episode.target_buf[-1]
        lo, hi = q < env.joint_lo - lim, q > env.joint_hi + lim
        viol_lo += lo
        viol_hi += hi
        tgt_at_lo += lo & (tgt <= env.joint_lo + 1e-6)
        tgt_at_hi += hi & (tgt >= env.joint_hi - 1e-6)
        max_over = np.maximum(max_over, np.degrees(np.maximum(env.joint_lo - q, q - env.joint_hi)))
        sat += float(np.mean(np.abs(a[0]) > 0.95))
        n += 1
        if term or trunc:
            return {'policy': pol, 'steps': n, 'viol_lo': viol_lo.tolist(), 'viol_hi': viol_hi.tolist(),
                    'target_clipped_at_lo': tgt_at_lo.tolist(), 'target_clipped_at_hi': tgt_at_hi.tolist(),
                    'max_beyond_deg': max_over.tolist(), 'action_saturated_share': sat / n, 'joint_names': list(env.joint_names)
                    if hasattr(env, 'joint_names') else None}


def vecnorm_drift(names):
    out = {}
    with open(policy_files('goal_v2')[1], 'rb') as f:
        base = pickle.load(f)
    m0, v0 = base.obs_rms.mean, base.obs_rms.var
    s0 = np.sqrt(v0 + 1e-8)
    for nm in names:
        with open(policy_files(nm)[1], 'rb') as f:
            vn = pickle.load(f)
        shift = np.abs(vn.obs_rms.mean - m0) / s0
        ratio = np.sqrt(vn.obs_rms.var + 1e-8) / s0
        ref = slice(97, 105)                       # actor obs: ... | ref_now - home (8) | ref_amp
        out[nm] = {'obs_count': float(vn.obs_rms.count), 'mean_shift_sigma_max': float(shift.max()),
                   'mean_shift_sigma_median': float(np.median(shift)), 'n_dims_shift_gt_0.5sigma': int((shift > 0.5).sum()),
                   'ref_dims_mean_shift_sigma': shift[ref].round(3).tolist(), 'ref_dims_std_ratio': ratio[ref].round(3).tolist(),
                   'ret_rms_var': float(vn.ret_rms.var), 'ret_rms_var_goal_v2': float(base.ret_rms.var)}
    return out


def summarize_audit(rows):
    out = {}
    for key in sorted({(r['policy'], r['env'], r['mode']) for r in rows}):
        rs = [r for r in rows if (r['policy'], r['env'], r['mode']) == key]
        mean = lambda k: float(np.mean([r[k] for r in rs]))
        terms = defaultdict(list)
        for r in rs:
            for k, v in r['terms_mean'].items():
                terms[k].append(v)
        out['/'.join(key)] = {'episodes': len(rs), **{k: mean(k) for k in ('steps', 'return', 'disc_return', 'zero_share', 'wiped_share',
                              'wiped_share_when_stopped', 'rew_per_step_stopped', 'rew_per_step_moving', 'progress_per_step_stopped',
                              'progress_per_step_moving', 'reward_first15', 'forward_m', 'alt_per_s', 'clear_mm', 'lim_ticks')},
                              'terminated_share': float(np.mean([r['terminated'] for r in rs])),
                              'stops': {s: sum(r['stop'] == s for r in rs) for s in {r['stop'] for r in rs}},
                              'terms_mean': {k: float(np.mean(v)) for k, v in sorted(terms.items())}}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', nargs='*', default=['vecnorm', 'reward_audit', 'gate', 'limits'])
    ap.add_argument('--episodes', type=int, default=8, help='reward_audit episodes per policy and mode')
    ap.add_argument('--checkpoints', nargs='*', default=['checkpoint_500k', 'checkpoint_1000k', 'checkpoint_1500k',
                                                         'checkpoint_2000k', 'checkpoint_2500k', 'checkpoint_25000k'])
    ap.add_argument('--workers', type=int, default=10)
    a = ap.parse_args()
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if 'vecnorm' in a.only:
        res['vecnorm'] = vecnorm_drift(a.checkpoints)
        print('VecNormalize drift vs Goal V2 (|mean shift| / Goal V2 std):')
        for k, v in res['vecnorm'].items():
            print(f'  {k:18s} max {v["mean_shift_sigma_max"]:6.2f}  dims>0.5sigma {v["n_dims_shift_gt_0.5sigma"]:3d}  '
                  f'ref dims shift {v["ref_dims_mean_shift_sigma"]}  ref std ratio {v["ref_dims_std_ratio"]}  '
                  f'ret var {v["ret_rms_var"]:.3g} (V2 {v["ret_rms_var_goal_v2"]:.3g})')
    with mp.get_context('spawn').Pool(a.workers) as pool:
        if 'reward_audit' in a.only:
            seeds = range(880000, 880000 + a.episodes)
            tasks = [(p, 'v3', m, s) for p in ['goal_v2'] + a.checkpoints for m in ('velocity', 'goal') for s in seeds]
            tasks += [('goal_v2', 'v2', 'goal_v2_env', s) for s in seeds]
            rows = pool.map(audit_episode, tasks, chunksize=1)
            res['reward_audit'] = summarize_audit(rows)
            print('\nreward audit (training distribution, deterministic policy):')
            print(f'  {"policy/env/mode":36s} {"steps":>6s} {"ret":>7s} {"dret":>6s} {"zero%":>6s} {"wiped%":>6s} {"wipedStop%":>10s} '
                  f'{"r/stop":>7s} {"r/move":>7s} {"prog/stop":>9s} {"prog/move":>9s} {"r15":>6s} {"fwd":>5s} {"alt/s":>5s} {"term%":>5s}')
            for k, v in res['reward_audit'].items():
                print(f'  {k:36s} {v["steps"]:6.0f} {v["return"]:7.1f} {v["disc_return"]:6.1f} {100 * v["zero_share"]:6.1f} '
                      f'{100 * v["wiped_share"]:6.1f} {100 * v["wiped_share_when_stopped"]:10.1f} {v["rew_per_step_stopped"]:7.3f} '
                      f'{v["rew_per_step_moving"]:7.3f} {v["progress_per_step_stopped"]:9.3f} {v["progress_per_step_moving"]:9.3f} '
                      f'{v["reward_first15"]:6.2f} {v["forward_m"]:5.2f} {v["alt_per_s"]:5.2f} {100 * v["terminated_share"]:5.0f}')
            print('\n  largest mean penalties per step:')
            for k, v in res['reward_audit'].items():
                pens = sorted(((t, x) for t, x in v['terms_mean'].items() if t.startswith('pen/')), key=lambda z: -z[1])[:5]
                print(f'  {k:36s} ' + '  '.join(f'{t[4:]}={x:.2f}' for t, x in pens))
        if 'gate' in a.only:
            from blue_bot_rl.v2 import goal3_eval
            from blue_bot_rl.v2.config_v2 import V2Config
            cfg_d = V2Config.load(V3).to_dict()
            mz, vz = policy_files('goal_v2')
            gate = {}
            for on in (False, True):
                r = goal3_eval.evaluate(pool, mz, vz, cfg_d, list(range(997000, 997024)), [], list(range(999000, 999012)), on,
                                        targets=(1.0,))
                gate['gate_on' if on else 'gate_off'] = {c: r[c] for c in ('goal_randomized_1.0', 'vel_randomized', 'vel_backfall') if c in r}
            res['gate'] = gate
            print('\nGoal V2 policy, Goal V3 evaluation seeds, gait gate OFF vs ON:')
            for g, cells in gate.items():
                for c, v in cells.items():
                    print(f'  {g:9s} {c:22s} success {v["success"]:.2f} unsafe {v["unsafe"]:.2f} tilt {v["stop_tilt"]:.2f} '
                          f'fwd {v["forward_m"]:.2f} alt/s {v["alt_per_s"]:.2f} clear {v["clear_mm"]:.1f} stop-drift {100 * v["stop_drift_m"]:.1f} cm')
        if 'limits' in a.only:
            rows = pool.map(limits_episode, [(p, s, 1.0) for p in ('goal_v2', 'checkpoint_1500k') for s in range(997000, 997012)], chunksize=1)
            lim = {}
            for p in ('goal_v2', 'checkpoint_1500k'):
                rs = [r for r in rows if r['policy'] == p]
                lim[p] = {k: np.sum([r[k] for r in rs], axis=0).tolist() for k in ('viol_lo', 'viol_hi', 'target_clipped_at_lo', 'target_clipped_at_hi')}
                lim[p]['max_beyond_deg'] = np.max([r['max_beyond_deg'] for r in rs], axis=0).round(2).tolist()
                lim[p]['action_saturated_share'] = float(np.mean([r['action_saturated_share'] for r in rs]))
                lim[p]['episodes'] = len(rs)
            res['limits'] = lim
            print('\njoint-limit violations (12 goal 1.0 m randomized episodes; per joint index 0..7):')
            for p, v in lim.items():
                print(f'  {p:18s} below lo {v["viol_lo"]}  above hi {v["viol_hi"]}')
                print(f'  {"":18s} target at lo clip {v["target_clipped_at_lo"]}  at hi clip {v["target_clipped_at_hi"]}')
                print(f'  {"":18s} max beyond limit deg {v["max_beyond_deg"]}  action |a|>0.95 share {v["action_saturated_share"]:.3f}')
    OUT.write_text(json.dumps(res, indent=1) + '\n')
    print(f'\nwrote {OUT}')


if __name__ == '__main__':
    main()
