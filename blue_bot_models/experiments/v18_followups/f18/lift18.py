"""V18 follow-up 3 (SIMULATION ONLY): raise the swing reference (user-approved in simulation), V14 Lane B clearance checkpoint_13000k.

The stepping reference's swing ankle lift lift_m (currently 8.57 mm, x the walking gate amplitude ~0.73) is set to each sweep value before
the episode; every other reference parameter, the frozen base, the residual and its +-1 clip, the measured joint ranges (every target is
clipped), the servo / bus model and every protective stop are unchanged. Policy weights frozen. Metrics = V16 / V17 evaluation rules
(eval16.run via V17's lift_run with arm L_orig = the original V16 B setup; nothing is paid by the evaluation scorer):
mean ankle lift per foot (V16 definition), completed forward steps, distance, slip, falls / protective stops, nominal + robust sets."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PKG = HERE.parents[2]
N17 = PKG / 'experiments' / 'night_v17' / 'n17'
for p in (str(N17), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import common17 as C17  # noqa: E402
import train17 as T17  # noqa: E402

CFG17 = str(PKG / 'experiments' / 'night_v17' / 'runs' / 'v17_20261205' / 'config_used.json')
PARENT_ZIP = str(PKG / C17.V14_B13) + '.zip'
CURRENT_LIFT_M = 0.008568707491773601


def set_lift(env, lift_m, ramp=None):
    """ramp = (t0, t1): the current lift until t0, then a smooth ramp to lift_m by t1 (episode time); None = from the start."""
    p = env.env.reference.p
    if ramp is None:
        env.__dict__.pop('step', None)
        p.lift_m = float(lift_m)
        return
    t0, t1 = ramp
    cls_step = type(env).step

    def step(a):
        t = float(env.env.episode.t)
        x = min(max((t - t0) / max(t1 - t0, 1e-9), 0.0), 1.0)
        x = x * x * (3 - 2 * x)
        p.lift_m = CURRENT_LIFT_M + (float(lift_m) - CURRENT_LIFT_M) * x
        return cls_step(env, a)
    p.lift_m = CURRENT_LIFT_M
    env.step = step


def run(task):
    """eval16-style lift task + 'lift_m'; arm L_orig env (V16 B setup)."""
    import eval16 as E16
    key = ('env', task['who'], task['cfg'], task['cal'])
    if key not in E16._W:
        import torch as th
        th.set_num_threads(1)
        from env_l17 import LiftEnv
        arm, cfg_path = task['cfg'].split(':', 2)[1:]
        env = LiftEnv(C17.cfg_d_lift(C17.load_config(cfg_path), arm, training=False, scorer=False))
        C17.push_state(env)
        E16._W[key] = (env, C17.cfg16())
    env = E16._W[key][0]
    env.extra_rad = float(env.l17.get('extra_rad', 0.0))
    set_lift(env, task['lift_m'], task.get('ramp'))
    row = E16.run({k: v for k, v in task.items() if k not in ('lift_m', 'ramp')})
    row['ramp'] = task.get('ramp')
    row['lift_m_ref'] = float(env.env.reference.p.lift_m)
    row['lift_m'] = task['lift_m']
    for k in ('pitch_trace', 'capture', 'track', 'swings16', 'trace16'):
        row.pop(k, None)
    return row


def tasks(lifts, block_seed, n_seeds, zip_path=PARENT_ZIP, arm='L_orig', name_fmt='ref{mm:.1f}', ramp=None):
    cfg = C17.load_config(CFG17)
    cfg = dict(cfg, eval=dict(cfg['eval'], seeds=dict(cfg['eval']['seeds'], B18=block_seed)))
    T = []
    for L in lifts:
        nm = name_fmt.format(mm=1000 * L)
        for t in T17.lift_tasks(cfg, CFG17, arm, {nm: {'zip': zip_path}}, 'B18', n_seeds):
            T.append({**t, 'lift_m': L, 'ramp': ramp})
    return T


def traj(task):
    """one nominal walk: time series of requested (commanded joint targets through the forward kinematics) and achieved ankle-axis height per foot,
    foot loads, joint angles; task: zip, lift_m, seed, placement, grip, mu, arm (default L_orig)."""
    import mujoco
    import torch as th
    th.set_num_threads(1)
    from env_l17 import LiftEnv
    from stable_baselines3 import PPO
    cfg = C17.load_config(CFG17)
    env = LiftEnv(C17.cfg_d_lift(cfg, task.get('arm', 'L_orig'), training=False, scorer=False))
    C17.push_state(env)
    env.set_eval(task['placement'], 1.76, 'pi', task['mu'])
    env.set_cmd(0.025)
    env.set_push(None)
    pol = PPO.load(task['zip'], device='cpu')
    set_lift(env, task['lift_m'], task.get('ramp'))
    obs, _ = env.reset(seed=int(task['seed']))
    set_lift(env, task['lift_m'], task.get('ramp'))
    e = env.env
    m = e.model
    aj = env._aj
    d2 = mujoco.MjData(m)
    R = {'t': [], 'ach': [], 'req': [], 'ref': [], 'loads': [], 'q': [], 'qcmd': [], 'clip': []}
    while True:
        a = pol.predict(obs[None], deterministic=True)[0][0]
        obs, _, term, trunc, info = env.step(a)
        d = e.data
        ach = [float(d.xanchor[j][2]) for j in aj]
        d2.qpos[:] = d.qpos
        q_cmd = np.asarray(e.episode.target_buf[-1], float) + e.servo.joint_offset
        d2.qpos[e.qpos_idx] = np.clip(q_cmd, e.joint_lo, e.joint_hi)
        mujoco.mj_kinematics(m, d2)
        req = [float(d2.xanchor[j][2]) for j in aj]
        # the pure reference (no residual): what the raised reference alone asks for
        q_ref = e.reference.targets(e.phase(), speed=float(e.command.forward), t=float(e.episode.t), amplitude=e.ref_amp)
        d2.qpos[:] = d.qpos
        d2.qpos[e.qpos_idx] = q_ref
        mujoco.mj_kinematics(m, d2)
        ref = [float(d2.xanchor[j][2]) for j in aj]
        R['t'].append(float(e.episode.t))
        R['ach'].append(ach)
        R['req'].append(req)
        R['ref'].append(ref)
        R['loads'].append((np.asarray(e.tracker.loads, float) / e.weight).tolist())
        R['q'].append(d.qpos[e.qpos_idx].tolist())
        R['qcmd'].append(q_cmd.tolist())
        R['clip'].append(bool(np.any((q_cmd <= e.joint_lo + 1e-9) | (q_cmd >= e.joint_hi - 1e-9))))
        if term or trunc:
            break
    R['stop'] = (info.get('v9') or {}).get('stop', '')
    R['lift_m'] = task['lift_m']
    R['ref_amp'] = float(e.ref_amp)
    return R
