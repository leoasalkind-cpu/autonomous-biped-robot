#!/usr/bin/env python3
"""Startup A/B evaluation on IDENTICAL conditions (SIMULATION ONLY). Isolated: reads existing code, writes results/ only.

Every policy runs on the same cells and seeds. Physics, mass placement, friction and delay come from the seed. The
reference is either Goal V2's ('v2') or Juan's ('juan', 9 mm crouch).
  walking   juan_imitation/ji_eval.run_episode (su_eval metrics, 16 s, 0.5 m goal): unsafe, reached, forward, alt steps/s,
            clearance, slip / forward m, su_* (first touchdowns ahead / stable, startup roll, lateral CoM, pitch change)
  startup   this file, same seed, first 2 s (goal mode = the robot's 0.01 m/s^2 ramp): forward / backward pitch peak,
            pitch range, peak pitch rate, CoM fore-aft excursion relative to the loaded sole(s), sole-edge ticks (loaded
            foot touching only its toe or heel quarter), stop within 2 s split into BACKWARD / forward,
            FIRST-STEP SUCCESS = no stop in 2 s and the first two touchdowns land ahead of the stance foot and stay stable
Cells: the measured robot (1.711 kg, CAD-scaled and cover-shell placements; ji_eval) and STRESS cells applied after the
reset at t = 0: torso CoM +15 mm forward or backward, servo stiffness x1.15, bus dead time 80 ms (effective ~120 ms;
real 70-100 ms).

    .venv/bin/python startup_stability_exp/startup_ab.py --set quick --workers 2
    # Task 4 (after the 50M run): --set final --policy ji_best=<ckpt.zip>,<vecnormalize.pkl>,juan
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(ROOT), str(ROOT / 'juan_imitation')):
    if p not in sys.path:
        sys.path.insert(0, p)
OUT = HERE / 'results'
V2 = str(ROOT / 'runs_v2' / 'walk_v2_goal2_5m' / 'best_goal_policy')
WINDOW_S = 2.0
STOP_PITCH_DEG = 15.0                         # the robot's floor tilt limit (only used to label a stop's direction)

# cell -> (case, mass variant, kg, stress, seeds); seeds independent of every seed used so far
CELLS = {
    'quick': {'m_cad': ('randomized', 'cad_scaled', 1.711, None, list(range(1450000, 1450008))),
              'm_shell': ('randomized', 'cover_shell', 1.711, None, list(range(1451000, 1451008))),
              'com_fwd15': ('randomized', 'cover_shell', 1.711, {'com_mm': 15.0}, list(range(1452000, 1452006))),
              'com_back15': ('randomized', 'cover_shell', 1.711, {'com_mm': -15.0}, list(range(1453000, 1453006))),
              'stiff_slow': ('randomized', 'cover_shell', 1.711, {'kp': 1.15, 'dead_ms': 80.0}, list(range(1454000, 1454006)))},
    'final': {'m_cad': ('randomized', 'cad_scaled', 1.711, None, list(range(1460000, 1460040))),
              'm_shell': ('randomized', 'cover_shell', 1.711, None, list(range(1461000, 1461040))),
              'nominal': ('nominal', 'cover_shell', 1.711, None, list(range(1462000, 1462004))),
              'com_fwd15': ('randomized', 'cover_shell', 1.711, {'com_mm': 15.0}, list(range(1463000, 1463020))),
              'com_back15': ('randomized', 'cover_shell', 1.711, {'com_mm': -15.0}, list(range(1464000, 1464020))),
              'stiff_slow': ('randomized', 'cover_shell', 1.711, {'kp': 1.15, 'dead_ms': 80.0}, list(range(1465000, 1465020))),
              'backfall': ('backfall', 'cover_shell', 1.711, None, list(range(1466000, 1466008)))},
}


def _apply_stress(env, st):
    import mujoco
    from blue_bot_rl import robot as R
    if not st:
        return
    if 'com_mm' in st:
        env.model.body_ipos[env.root] = env.model.body_ipos[env.root] + R.BODY_FROM_ROBOT[:, 0] * st['com_mm'] / 1000
    if 'kp' in st:
        env.servo.kp = env.servo.kp * st['kp']
    if 'dead_ms' in st:
        env.bus['dead'] = st['dead_ms'] / 1000
    mujoco.mj_forward(env.model, env.data)


def _install(task):
    """gait_lab.make_env -> ji_eval's mass / reference installer + this file's stress, in THIS worker process only."""
    from blue_bot_rl.v2 import gait_lab as G
    import ji_eval as JE
    JE._CUR['task'] = task

    def make_env(cfg_d, case, mode, target=1.0, speed=0.05, seed=0, policy_gate=False):
        env, obs = JE._make_env(cfg_d, case, mode, target, speed, seed, policy_gate)
        _apply_stress(env, task.get('stress'))
        return env, obs
    G.make_env = make_env


def startup_trace(task):
    from blue_bot_rl.v2 import gait_lab as G
    cfg_d = G.variant_config({})
    cfg_d['base']['episode_seconds'] = task.get('seconds', 16.0)     # EXACTLY as su_eval: same reset draws -> same physics
    env, obs = G.make_env(cfg_d, task['case'], 'goal', target=task.get('target', 0.5), seed=task['seed'])
    env._max_steps = int(task.get('seconds', 16.0) / env.dt)
    model, vn = G.load_policy(task['policy'], cfg_d)
    sig = (float(env.model.body_ipos[env.root] @ env.model.body_ipos[env.root]), float(env.bus['dead']),
           float(np.sum(env.model.body_mass)), float(np.sum(env.servo.kp)))
    d, tr = env.data, env.tracker
    m = env.model
    soles = [next(g for g in gs if 'sole' in m.geom(g).name) for gs in env.foot_geoms]
    f0 = env.root_rot()[:, 0]
    axes = [int(np.argmax(np.abs(d.geom_xmat[g].reshape(3, 3).T @ f0))) for g in soles]
    half = [float(m.geom_size[g][a]) for g, a in zip(soles, axes)]
    p, rate, cf, edge, stop, t_stop = [], [], [], 0, '', None
    for _ in range(int(round(WINDOW_S / env.dt))):
        a = model.predict(vn.normalize_obs(obs[None]), deterministic=True)[0][0]
        obs, _, term, trunc, info = env.step(a)
        g, gy = env.gravity_robot(), env.gyro_robot()
        p.append(math.degrees(math.atan2(g[0], -g[2])))
        rate.append(math.degrees(gy[1]))
        fwd = env.root_rot()[:, 0].copy(); fwd[2] = 0; fwd /= np.linalg.norm(fwd)
        loads = np.asarray(tr.loads, float) / env.weight
        loaded = [i for i in (0, 1) if loads[i] > 0.15]
        if loaded:
            sup = np.mean([d.geom_xpos[soles[i]] for i in loaded], axis=0)
            cf.append(1000 * float((d.subtree_com[env.root] - sup) @ fwd))
        for leg in loaded:
            c = d.geom_xpos[soles[leg]]
            pts = [float((d.contact[i].pos - c) @ fwd) for i in range(d.ncon)
                   if env.geom_foot[d.contact[i].geom1] == leg or env.geom_foot[d.contact[i].geom2] == leg]
            if pts and (min(pts) > 0.5 * half[leg] or max(pts) < -0.5 * half[leg]):
                edge += 1
                break
        if term:
            mm = info.get('episode_metrics', {})
            stop = next((k for k in ('tilt', 'gyro', 'heading') if mm.get(f'stop_{k}')), '') or ('fell' if mm.get('fell') else 'broke')
            t_stop = env.episode.t
            break
        if trunc:
            break
    p = np.array(p) - p[0]
    cf = np.array(cf) if cf else np.array([np.nan])
    back = bool(stop) and p[-1] < 0
    return {'su2_fwd_pitch_deg': float(p.max()), 'su2_back_pitch_deg': float(-p.min()), 'su2_pitch_range_deg': float(p.max() - p.min()),
            'su2_pitch_rate_peak_dps': float(np.max(np.abs(rate))), 'su2_com_fa_exc_mm': float(np.nanmax(cf) - np.nanmin(cf)),
            'su2_edge_frac': edge / max(len(p), 1), 'su2_stop': stop, 'su2_t_stop': t_stop,
            'su2_back_stop': float(back), 'su2_fwd_stop': float(bool(stop) and not back), 'physics_sig': sig}


def run_task(task):
    os.nice(10)
    _install(task)
    import ji_eval as JE
    from blue_bot_rl.v2 import gait_lab as G
    seen = {}
    orig = JE._make_env

    def spy(cfg_d, case, mode, target=1.0, speed=0.05, seed=0, policy_gate=False):
        env, obs = orig(cfg_d, case, mode, target, speed, seed, policy_gate)
        _apply_stress(env, task.get('stress'))
        seen['sig'] = (float(env.model.body_ipos[env.root] @ env.model.body_ipos[env.root]), float(env.bus['dead']),
                       float(np.sum(env.model.body_mass)), float(np.sum(env.servo.kp)))
        return env, obs
    JE._make_env = spy                             # ji_eval.run_episode installs JE._make_env -> our spy (+ stress)
    r = JE.run_episode(dict(task))                 # walking + su_* metrics (16 s), same seed
    JE._make_env = orig
    _install(task)
    r.update(startup_trace(task))
    r['same_physics'] = bool(np.allclose(seen.get('sig', (np.nan,)), r['physics_sig']))
    # no stop in the first 2 s, two alternating touchdowns, landing ahead of the stance foot on average
    r['first_step_success'] = float(r['su2_stop'] == '' and r['su_alt_steps'] >= 2 and r['su_td_ahead_mm'] > 0)
    r['stress'] = task.get('stress')
    return r


METRICS = [('su2_back_stop', 'lo'), ('su2_fwd_stop', 'lo'), ('first_step_success', 'hi'), ('su2_fwd_pitch_deg', 'lo'),
           ('su2_back_pitch_deg', 'lo'), ('su2_pitch_range_deg', 'lo'), ('su2_pitch_rate_peak_dps', 'lo'),
           ('su2_com_fa_exc_mm', 'lo'), ('su2_edge_frac', 'lo'), ('su_slip_mm_s', 'lo'), ('su_td_ahead_mm', 'hi'),
           ('unsafe', 'lo'), ('reached', 'hi'), ('forward_m', 'hi'), ('alt_per_s', 'hi'), ('clear_mm', 'hi')]


def report(out, names, cells):
    lines = []
    for c in cells:
        lines.append(f"\n== cell {c} ({len(out[names[0]][c])} seeds)")
        lines.append(f"{'metric':26s}" + ''.join(f"{n:>22s}" for n in names))
        for k, _ in METRICS:
            vals = []
            for n in names:
                x = np.array([r[k] for r in out[n][c]], float)
                vals.append(f"{np.nanmean(x):10.3f} ±{np.nanstd(x) / max(np.sqrt(len(x)), 1):6.3f}   ")
            lines.append(f"{k:26s}" + ''.join(f"{v:>22s}" for v in vals))
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', default='quick', choices=sorted(CELLS))
    ap.add_argument('--policy', action='append', default=[],
                    help='name=<dir>,<ref> or name=<zip>,<pkl>,<ref>  (ref v2 | juan); default: goal_v2 + juan_zero_shot')
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--tag', default=None)
    a = ap.parse_args()
    pols = {}
    for s in a.policy:
        n, v = s.split('=', 1)
        parts = v.split(',')
        pols[n] = ((parts[0], parts[1]) if len(parts) == 3 else parts[0], parts[-1])
    if not pols:
        pols = {'goal_v2': (V2, 'v2'), 'juan_zero_shot': (V2, 'juan')}
    cells = CELLS[a.set]
    tasks = [dict(tag=n, policy=p, ref=ref, case=case, mass=mv, kg=kg, stress=st, seed=s, seconds=16.0, cell=c)
             for n, (p, ref) in pols.items() for c, (case, mv, kg, st, seeds) in cells.items() for s in seeds]
    ctx = mp.get_context('spawn')
    with ctx.Pool(a.workers) as pool:
        rows = pool.map(run_task, tasks, chunksize=1)
    out = {n: {c: sorted([r for r in rows if r['tag'] == n and r['cell'] == c], key=lambda r: r['seed']) for c in cells} for n in pols}
    txt = report(out, list(pols), list(cells))
    same = [r['same_physics'] for r in rows]
    txt += f"\n\nphysics identical in the walking run and the startup trace: {sum(same)}/{len(same)} episodes"
    for c in cells:
        a_ = [r['su2_back_stop'] + r['su2_fwd_stop'] for n in pols for r in out[n][c]]
        b_ = [r['su_unsafe'] for n in pols for r in out[n][c]]
        txt += f"\n  {c}: stops within 2 s - startup trace {sum(a_):.0f}, walking run {sum(b_):.0f}"
    print(txt)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = a.tag or f"{a.set}_{'_'.join(pols)}"
    (OUT / f'ab_{tag}.json').write_text(json.dumps({'policies': {n: [str(x) for x in v] for n, v in pols.items()},
                                                    'cells': {c: [cells[c][0], cells[c][1], cells[c][2], cells[c][3]] for c in cells},
                                                    'rows': out}, default=float))
    (OUT / f'ab_{tag}.txt').write_text(txt + '\n')
    print('->', OUT / f'ab_{tag}.json')


if __name__ == '__main__':
    main()
