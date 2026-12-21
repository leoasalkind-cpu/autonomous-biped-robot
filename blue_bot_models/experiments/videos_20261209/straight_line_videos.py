#!/usr/bin/env python3
"""Side-by-side straight-line videos of the current models (SIMULATION ONLY, Mac). 2026-12-09.

Each model walks the SAME start (seed, converter placement, surface) in the same evaluation harness used for the reports
(overnight_20261208/evalc.py: V13 = eval22 harness, V19 = seq4 session harness; 1.839 kg, converter position ESTIMATED, Pi protections).
Only the first 10 s walk is shown (V19 sessions continue to brake / restart off-camera, exactly as evaluated).

Per model column:
  top     3D chase view from BEHIND, camera fixed on the start line (it follows forward progress only, not sideways drift), so the
          green start line shows any drift; footprints at each touchdown (blue = physical left, orange = physical right)
  middle  FRONT view (camera facing the robot) and SIDE view (from the robot's right), both following the torso, start line + footprints drawn
  bottom  top-down map: start line (green), torso path (black), footprints; SIDEWAYS IS DRAWN 3x the forward scale (labelled)
  text    time, forward distance, sideways offset (+ = left), heading, step length L / R (stride: forward advance of each foot between its own
          touchdowns, median so far), lift L / R (median swing apex of the sole above the floor / pile top), stop reason if any
LAUNCH section (2026-12-09, user: analyse whether the launch is unreliable): after the full walk, the FIRST 5 s of walking again at 1/4 speed
(every 20 ms tick shown for 2 frames at 25 fps): large SIDE view (robot's right) + FRONT view, a stats line (t, Pi ramp command, speed over
the last 0.5 s, forward distance, estimated robot pitch = sim + 3.2 deg, roll), and three plots with a moving cursor:
  torso   estimated forward pitch (+ = nose down) and roll; lines at 13 deg (orange, the pitch target) and 15 deg (red, the tilt stop)
  joints  per leg (physical LEFT / RIGHT): the commanded servo targets (the policy's output after the reference / limits, the env's
          target buffer; solid) and the measured joint angles (thin), hip roll / hip pitch / knee / ankle, in deg from the start crouch
Per-video walk length: 'walk_s' (V13 harness; default 10 s).

    .venv/bin/python experiments/videos_20261209/straight_line_videos.py            # all three videos
"""
import json
import math
import multiprocessing as mp
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PKG = HERE.parents[1]
EXP = PKG / 'experiments'
sys.path.insert(0, str(EXP / 'surface_20261209'))
OUT = HERE / 'out'
FPS, SUB = 25, 2                      # sim ticks are 20 ms; every 2nd tick -> 25 fps real time
W, H = 1920, 1440
SMALL_H = 260                         # front / side view height (2026-12-09: user asked for front + side views in every video)
LAUNCH_S, SLOW = 5.0, 2               # launch section: first 5 s, each tick shown for SLOW frames (2 frames per 20 ms tick at 25 fps = 1/4 speed)
LSIDE = (430, 330)                    # launch side view (w, h); front view uses the rest of the column
OFFSET = 3.2                          # estimated robot pitch = simulated pitch + 3.2 deg (measured standing offset, V13.2)
JNAMES = ['hip roll', 'hip pitch', 'knee', 'ankle']

V13 = [('v13_cl_str_4000k', 'reference - on the Pi', 'walk_v13_2/parent/checkpoint_4000k.zip'),
       ('v13.2_strait_improved 7000k', 'overnight child (Columbia pkg)', 'walk_v13_2/runs/v132_strait_improved/best/v13_2_strait_improved_7000k.zip'),
       ('v13_3_robust c3_4000k', 'today - earned A/B', 'campaign_20261209/runs/v13_3_robust/checkpoints/c3_4000k.zip')]
P19 = 'night_v19/runs/w19_20261206/C_L125/checkpoints/checkpoint_6000k.zip'
V19 = [('v19_sess_w6000k', 'reference - on the Pi', P19),
       ('v19.2_straiter_sym 3000k', 'overnight child (Columbia pkg)', 'walk_v19_2/runs/v192_straiter_sym/best/v19_2_straiter_sym_3000k.zip'),
       ('v19_4_startup c3_3200k', 'today - no A/B (sideways)', 'campaign_20261209/runs/v19_4_startup/checkpoints/c3_3200k.zip'),
       ('v19_grip_rug c3_2000k', 'today - surface child', 'surface_20261209/runs/v19_grip_rug/checkpoints/c3_2000k.zip')]
GRIP = [('v19_sess_w6000k', 'reference - on the Pi', P19),
        ('v19_grip_medium final_4186k', 'surface child', 'surface_20261209/runs/v19_grip_medium/final/c3_final_4186k.zip'),
        ('v19_grip_high c3_2000k', 'surface child', 'surface_20261209/runs/v19_grip_high/checkpoints/c3_2000k.zip'),
        ('v19_grip_rug c3_2000k', 'surface child', 'surface_20261209/runs/v19_grip_rug/checkpoints/c3_2000k.zip')]
SSR = 'straight_speed_20261209/runs/'
SS = [('v19_sess_w6000k', 'baseline - on the Pi', P19),
      ('ss_control 3600k', 'no drift penalty', SSR + 'ss_control/checkpoints/ss_3600k.zip'),
      ('ss_drift_mod 3600k', 'drift 0.25 / cm / cycle', SSR + 'ss_drift_mod/checkpoints/ss_3600k.zip'),
      ('ss_drift_strong 3600k', 'drift 1.0 / cm / cycle', SSR + 'ss_drift_strong/checkpoints/ss_3600k.zip')]
LN = 'v13_line_20261209/runs/'
LAUNCH_TEST = [('v13_cl_str_4000k', 'reference - on the Pi', 'walk_v13_2/parent/checkpoint_4000k.zip'),
               ('v13_line_pow2 final 2125k', '15 s power-2 line arm (stopped)', LN + 'v13_line_pow2/final/ln_final_2125k.zip')]
LINE30P = [('v13_cl_str_4000k', 'parent - on the Pi', 'walk_v13_2/parent/checkpoint_4000k.zip'),
           ('v13_line30p_slope final 6258k', 'slope + 13 deg cost (pick)', LN + 'v13_line30p_slope/final/ln_final_6258k.zip'),
           ('v13_line30p_slope_pos 5600k', 'slope + distance + 13 deg (pick)', LN + 'v13_line30p_slope_pos/checkpoints/ln_5600k.zip')]
TRIM = [('v13_line30p_slope final 6258k', 'no heading trim', LN + 'v13_line30p_slope/final/ln_final_6258k.zip', 0.0),
        ('v13_line30p_slope final 6258k', 'heading trim -8 deg (nose aimed 8 deg right)', LN + 'v13_line30p_slope/final/ln_final_6258k.zip', -8.0)]
V31 = [('v13_line_tilt_6258k (start = v13)', 'tilt-fix walker, before footprint training', LN + 'v13_line30p_slope/final/ln_final_6258k.zip'),
       ('v31_strait_feet 13514k', 'footprint-line training (overnight)', LN + 'v31_strait_feet/best/v31_strait_feet_13514k.zip')]
V34CMP = [('v32 11600k', 'stronger straight-step penalty', LN + 'v32/checkpoints/ln_11600k.zip'),
          ('v33 11600k', 'v32 + each foot on its start line', LN + 'v33/checkpoints/ln_11600k.zip'),
          ('v34 11600k', 'v33 + hip roll at home on touchdown', LN + 'v34/checkpoints/ln_11600k.zip')]
V37CMP = [('v34 11.6M', 'before the new loss', LN + 'v34/checkpoints/ln_11600k.zip'),
          ('v36 15.6M (= v37 start)', '+ foot / torso direction (x wd)', LN + 'v36/checkpoints/ln_15600k.zip'),
          ('v37 17.6M', '+ distance 3d + 0.2d^2 (2M steps)', LN + 'v37/checkpoints/ln_17600k.zip')]
V36V38 = [('v36 20.4M', 'v35 + foot / torso direction x weight', LN + 'v36/checkpoints/ln_20400k.zip'),
          ('v38 20.4M', 'v36 + distance 3d + 0.2d^2 + stronger direction', LN + 'v38/checkpoints/ln_20400k.zip')]
VIDEOS = [
    {'name': 'v36_v38_20400k_weakR_parquet', 'title': 'v36 vs v38 at 20.4M steps - sim robot with WEAK RIGHT HIP ROLL (servo x0.45, like the real robot), parquet, start 30200022 / v7_cad',
     'family': 'v13', 'seed': 30200022, 'placement': 'v7_cad', 'surface': 'parquet', 'models': V36V38, 'walk_s': 30.0, 'kp': {4: 0.45}, 'vectors': True},
    {'name': 'v36_v38_20400k_nominal_parquet', 'title': 'v36 vs v38 at 20.4M steps - normal sim robot, parquet, start 30200022 / v7_cad',
     'family': 'v13', 'seed': 30200022, 'placement': 'v7_cad', 'surface': 'parquet', 'models': V36V38, 'walk_s': 30.0, 'vectors': True},
    {'name': 'v37_17600k_weakR_parquet', 'title': 'v34 -> v36 -> v37 - sim robot with WEAK RIGHT HIP ROLL (servo x0.45, like the real robot), parquet, start 30200022 / v7_cad',
     'family': 'v13', 'seed': 30200022, 'placement': 'v7_cad', 'surface': 'parquet', 'models': V37CMP, 'walk_s': 30.0, 'kp': {4: 0.45}, 'vectors': True},
    {'name': 'v37_17600k_nominal_parquet', 'title': 'v34 -> v36 -> v37 - normal sim robot, parquet, start 30200022 / v7_cad',
     'family': 'v13', 'seed': 30200022, 'placement': 'v7_cad', 'surface': 'parquet', 'models': V37CMP, 'walk_s': 30.0, 'vectors': True},
    {'name': 'vec_test', 'title': 'vector section test', 'family': 'v13', 'seed': 30200022, 'placement': 'v7_cad', 'surface': 'parquet',
     'models': V37CMP[:2], 'walk_s': 10.0, 'kp': {4: 0.45}, 'vectors': True, 'launch': False},
    {'name': 'v32_v33_v34_11600k_nominal_parquet_60s', 'title': 'v32 / v33 / v34 at 11.6M steps - 60 s walk - normal sim robot, parquet, held-out start 30200022 / v7_cad',
     'family': 'v13', 'seed': 30200022, 'placement': 'v7_cad', 'surface': 'parquet', 'models': V34CMP, 'walk_s': 60.0},
    {'name': 'v32_v33_v34_11600k_weakR_parquet_60s', 'title': 'v32 / v33 / v34 at 11.6M steps - 60 s walk - sim robot with WEAK RIGHT HIP ROLL (servo x0.45, like the real robot), parquet, start 30200022 / v7_cad',
     'family': 'v13', 'seed': 30200022, 'placement': 'v7_cad', 'surface': 'parquet', 'models': V34CMP, 'walk_s': 60.0, 'kp': {4: 0.45}},
    {'name': 'v32_v33_v34_11600k_weakR_parquet', 'title': 'v32 / v33 / v34 at 11.6M steps - sim robot with WEAK RIGHT HIP ROLL (servo x0.45, like the real robot), parquet, held-out start 30200022 / v7_cad',
     'family': 'v13', 'seed': 30200022, 'placement': 'v7_cad', 'surface': 'parquet', 'models': V34CMP, 'walk_s': 30.0, 'kp': {4: 0.45}},
    {'name': 'v32_v33_v34_11600k_nominal_parquet', 'title': 'v32 / v33 / v34 at 11.6M steps - normal sim robot, parquet, held-out start 30200022 / v7_cad',
     'family': 'v13', 'seed': 30200022, 'placement': 'v7_cad', 'surface': 'parquet', 'models': V34CMP, 'walk_s': 30.0},
    {'name': 'v31_weakR_parquet', 'title': 'v13 -> v31_strait_feet - sim robot with WEAK RIGHT HIP ROLL (servo x0.45, like the real robot), parquet, held-out start 30200022 / v7_cad',
     'family': 'v13', 'seed': 30200022, 'placement': 'v7_cad', 'surface': 'parquet', 'models': V31, 'walk_s': 30.0, 'kp': {4: 0.45}},
    {'name': 'v31_nominal_parquet', 'title': 'v13 -> v31_strait_feet - normal sim robot, parquet, held-out start 30200022 / v7_cad',
     'family': 'v13', 'seed': 30200022, 'placement': 'v7_cad', 'surface': 'parquet', 'models': V31, 'walk_s': 30.0},
    {'name': 'trim_parquet', 'title': 'Heading trim test - same robot, same model, parquet (mu 0.40-0.50), held-out start 30200022 / v7_cad', 'family': 'v13',
     'seed': 30200022, 'placement': 'v7_cad', 'surface': 'parquet', 'models': TRIM, 'walk_s': 30.0},
    {'name': 'line30p_parquet', 'title': 'V13 line 30 s arms (slope + 13 deg cost) - parquet (mu 0.40-0.50), held-out start 30200022 / v7_cad', 'family': 'v13',
     'seed': 30200022, 'placement': 'v7_cad', 'surface': 'parquet', 'models': LINE30P, 'walk_s': 30.0},
    {'name': 'line30p_rug', 'title': 'V13 line 30 s arms (slope + 13 deg cost) - simulated rug (ESTIMATE), held-out start 30200022 / v7_cad', 'family': 'v13',
     'seed': 30200022, 'placement': 'v7_cad', 'surface': 'rug', 'models': LINE30P, 'walk_s': 30.0},
    {'name': 'launch_test_parquet', 'title': 'launch-section test - parquet, start 30199999 / v7_cad', 'family': 'v13', 'seed': 30199999,
     'placement': 'v7_cad', 'surface': 'parquet', 'models': LAUNCH_TEST, 'walk_s': 10.0},
    {'name': 'v13_family_parquet', 'title': 'V13 family - parquet (mu 0.40-0.50), held-out start 28500012 / v7_cad', 'family': 'v13', 'seed': 28500012,
     'placement': 'v7_cad', 'surface': 'parquet', 'models': V13},
    {'name': 'v19_family_parquet', 'title': 'V19 walkers - parquet (mu 0.40-0.50), held-out start 28500006 / v7_cad', 'family': 'v19', 'seed': 28500006,
     'placement': 'v7_cad', 'surface': 'parquet', 'models': V19},
    {'name': 'v19_surface_children_rug', 'title': 'V19 surface children - simulated rug (ESTIMATE: mu 1.6, pivot, soft, 3 mm pile), start 29500002 / v7_shell',
     'family': 'v19', 'seed': 29500002, 'placement': 'v7_shell', 'surface': 'rug', 'models': GRIP},
    {'name': 'ss_arms_parquet', 'title': 'Straight-then-fast arms (stopped 3600k) - parquet (mu 0.40-0.50), start 28500006 / v7_cad', 'family': 'v19',
     'seed': 28500006, 'placement': 'v7_cad', 'surface': 'parquet', 'models': SS},
    {'name': 'ss_arms_rug', 'title': 'Straight-then-fast arms (stopped 3600k) - simulated rug (ESTIMATE), start 29500002 / v7_shell', 'family': 'v19',
     'seed': 29500002, 'placement': 'v7_shell', 'surface': 'rug', 'models': SS},
]


# ------------------------------------------------------------------ worker: run one model, capture the first walk, render the 3D view
def run_one(job):
    import torch as th
    th.set_num_threads(1)
    import surf as S
    import evalc as E
    cap = {'m': None, 'qpos': [], 't': [], 'feet': [], 'load': [], 'sole_z': [], 'tgt': [], 'qj': [], 'fmat': []}
    walk_s = float(job.get('walk_s', 10.0))
    E.WALK_S = walk_s
    if job['family'] == 'v13':
        E._env13().epi['pi']['walk_ticks'] = int(round(walk_s / 0.02)) + 50     # the eval env's own episode end comes after the walk
    base_init, base_tick = E.Meter.__init__, E.Meter.tick

    def init(self, e):
        base_init(self, e)
        if cap['m'] is None:
            cap['m'] = self

    def tick(self, t):
        base_tick(self, t)
        if self is cap['m']:
            e = self.e
            cap['qpos'].append(e.data.qpos.copy())
            cap['t'].append(t)
            cap['feet'].append([e.data.xpos[e.foot_bodies[k]][:2].copy() for k in (0, 1)])
            cap['load'].append((e.foot_forces() / max(float(e.weight), 1e-6)).tolist())
            pts, _ = e.soles()
            cap['sole_z'].append([float(pts[k][2]) for k in (0, 1)])
            cap['fmat'].append(np.asarray(e.data.xmat[e.foot_bodies], float).reshape(-1, 3, 3)[:, :2, :].copy())   # 12-10 foot forward vectors
            try:
                cap['tgt'].append(np.asarray(e.episode.target_buf[-1], float).copy())
                cap['qj'].append(e.data.qpos[e.qpos_idx].copy())
            except Exception:                                        # noqa: BLE001
                pass
    E.Meter.__init__, E.Meter.tick = init, tick
    DE = None
    if job.get('bus'):                                           # 12-11 dual-controller study: servo-bus configuration (dual_env.py)
        dcd = EXP / 'dual_controller_20261211'
        if str(dcd) not in sys.path:
            sys.path.insert(0, str(dcd))
        import dual_env as DE
        DE.install(E._env13().env if job['family'] == 'v13' else E._env19().env)
        cfg, _, var = job['bus'].partition('+')                  # 'C+v55' = config C with a 55 ms joint-speed window (diagnostic)
        DE.STATE['cfg'] = None if cfg == 'legacy' else cfg
        DE.STATE['vel_win'] = float(var[1:]) / 1000 if var.startswith('v') else None
    ramp = job.get('ramp')                                       # 12-11 friction study: [(t_from, mu, torsion), ...] floor friction steps
    if ramp:
        cap['mu'] = []
        tick_b = E.Meter.tick

        def tick_r(self, t):
            tick_b(self, t)
            if self is cap['m']:
                lvl = max(i for i, r in enumerate(ramp) if t >= r[0] - 1e-9)
                if cap.get('lvl') != lvl:
                    cap['lvl'] = lvl
                    for gg in S.geoms(self.e):
                        self.e.model.geom_friction[gg, 0] = ramp[lvl][1]
                        self.e.model.geom_friction[gg, 1] = ramp[lvl][2]
                cap['mu'].append(lvl)
        E.Meter.tick = tick_r
    trim = float(job.get('trim_deg', 0.0))                       # 12-10 heading trim: heading target += trim right after reset (v13 harness)
    if trim and job['family'] == 'v13':
        env13 = E._env13()
        orig_reset = env13.reset

        def _reset(*a, **k):
            o, i = orig_reset(*a, **k)
            env13.env.command.heading_target = env13.env.command.heading_target + math.radians(trim)
            return o, i
        env13.reset = _reset
    cmdv = job.get('cmd')                                        # 12-17 V123: the checkpoint's own walk command (default: the harness 0.025)
    if cmdv and job['family'] == 'v13':
        env13c = E._env13()
        orig_cmd = env13c.set_eval_cmd
        env13c.set_eval_cmd = lambda c, _o=orig_cmd: _o(float(cmdv))
        orig_cmd(float(cmdv))
    kp = {int(k): float(v) for k, v in (job.get('kp') or {}).items()}   # 12-10: simulated hardware, servo stiffness scale per joint
    if kp and job['family'] == 'v13':
        env13k = E._env13()
        orig_reset_k = env13k.reset

        def _reset_k(*a, **k):
            o, i = orig_reset_k(*a, **k)
            for j, f in kp.items():
                env13k.env.servo.kp[j] = env13k.env.servo.kp[j] * f
            return o, i
        env13k.reset = _reset_k
    task = {'label': job['label'], 'zip': str(EXP / job['zip']), 'family': job['family'], 'seed': job['seed'], 'surface': job['surface'],
            'placement': job['placement'], 'cond': 'nominal', 'set': 'VIDEO', 'mass': '1.839'}
    if job.get('surf') and job['family'] == 'v13':                   # 12-11: an explicit surface spec (friction levels)
        sp = job['surf']
        E.mu_for = lambda surface, seed, scale=1.0: scale * S.draw_mu(sp, seed)
        env_model = E._env13().env
        S.apply_surface(env_model, sp)
        row = E.run13(task)
        margin = float(sp['margin'])
    elif job.get('surf'):                                           # 12-11: explicit surface spec, V19 session harness
        sp = job['surf']
        E.mu_for = lambda surface, seed, scale=1.0: scale * S.draw_mu(sp, seed)
        env_model = E._env19().env
        S.apply_surface(env_model, sp)
        row = E.run19(task)
        margin = float(sp['margin'])
    elif job['surface'] == 'rug' and job['family'] == 'v13':
        sp = json.loads((S.RES / 'surface_ranges.json').read_text())['eval_surfaces']['rug']
        E.mu_for = lambda surface, seed, scale=1.0: scale * S.draw_mu(sp, seed)
        env_model = E._env13().env
        S.apply_surface(env_model, sp)
        row = E.run13(task)
        margin = float(sp['margin'])
    elif job['surface'] == 'rug':
        sp = json.loads((S.RES / 'surface_ranges.json').read_text())['eval_surfaces']['rug']
        row = S.run_surf({**task, 'surf': sp})
        env_model = E._env19().env
        margin = float(sp['margin'])
    elif job['family'] == 'v13':
        row = E.run13(task)
        env_model = E._env13().env
        margin = 0.0
    else:
        row = E.run19(task)
        env_model = E._env19().env
        margin = 0.0
    M = cap['m']
    e = env_model
    x0, yaw0 = M.xy0.copy(), M.yaw0
    fwd = np.array([math.cos(yaw0), math.sin(yaw0)])
    lat = np.array([-fwd[1], fwd[0]])
    loc = lambda p: (float((np.asarray(p) - x0) @ fwd), float((np.asarray(p) - x0) @ lat))  # noqa: E731
    # touchdowns + swing apex per foot
    n = len(cap['t'])
    td, apex, cur = [], [[], []], [None, None]
    for k in range(n):
        for leg in (0, 1):
            ld = cap['load'][k][leg]
            if ld <= 0.05:
                z = 1000 * (cap['sole_z'][k][leg] - margin)
                cur[leg] = z if cur[leg] is None else max(cur[leg], z)
            elif ld > 0.3 and cur[leg] is not None:
                fx, fy = loc(cap['feet'][k][leg])
                td.append({'k': k, 'leg': leg, 'x': fx, 'y': fy, 'world': cap['feet'][k][leg].tolist(), 'apex_mm': cur[leg]})
                apex[leg].append((k, cur[leg]))
                cur[leg] = None
    if cap['fmat']:                                              # 12-10 22:00: foot forward vector at each touchdown (deg vs the green
        FM = cap['fmat']                                         # line, minus that foot's direction standing at the first tick; + = left)
        fax = []
        for leg in (0, 1):
            R0 = FM[0][leg]
            ax, sg = max(((a, g) for a in range(3) for g in (1.0, -1.0)), key=lambda t: t[1] * float(R0[:, t[0]] @ fwd))
            v0 = sg * R0[:, ax]
            fax.append((ax, sg, math.atan2(float(v0 @ lat), float(v0 @ fwd))))
        for s_ in td:
            ax, sg, a0 = fax[s_['leg']]
            vv = sg * FM[s_['k']][s_['leg']][:, ax]
            a = math.atan2(float(vv @ lat), float(vv @ fwd)) - a0
            s_['yaw'] = math.degrees((a + math.pi) % (2 * math.pi) - math.pi)
    torso = [loc(q[0:2]) for q in cap['qpos']]
    head = list(M.T['h'][:n])                                    # the evaluation's own heading (+ = left), same ticks
    # 3D render
    import mujoco
    m = e.model
    gnd = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, 'ground')   # 12-11: draw the floor beyond its 2 m visual half-size
    if gnd >= 0 and m.geom_type[gnd] == mujoco.mjtGeom.mjGEOM_PLANE:  # (render only: the simulation is finished; a plane is infinite for contact)
        m.geom_size[gnd, 0] = max(m.geom_size[gnd, 0], 12.0)
        m.geom_size[gnd, 1] = max(m.geom_size[gnd, 1], 12.0)
    m.vis.global_.offwidth = max(m.vis.global_.offwidth, job['vw'])
    m.vis.global_.offheight = max(m.vis.global_.offheight, job['vh'])
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, job['vh'], job['vw'], max_geom=12000)
    sw = (job['vw'] // 2 - 4) // 2 * 2
    r2 = mujoco.Renderer(m, SMALL_H, sw, max_geom=12000)              # front and side views
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    rot = np.array([[fwd[0], lat[0], 0.0], [fwd[1], lat[1], 0.0], [0.0, 0.0, 1.0]]).flatten()
    FOOT = [np.array([0.15, 0.39, 0.92, 1.0], np.float32), np.array([0.91, 0.35, 0.05, 1.0], np.float32)]

    def add(sc, kind, size, pos, rgba, R=rot):
        if sc.ngeom < sc.maxgeom:
            mujoco.mjv_initGeom(sc.geoms[sc.ngeom], kind, np.asarray(size, float), np.asarray(pos, float), R, rgba)
            sc.ngeom += 1
    frames, fronts, sides = [], [], []
    zf = margin + 0.0008

    def marks(sc, k):
        add(sc, mujoco.mjtGeom.mjGEOM_BOX, [0.75, 0.0025, 0.0004], [*(x0 + 0.6 * fwd), zf], np.array([0.1, 0.7, 0.25, 1.0], np.float32))
        for j in range(-1, 13):                                      # 10 cm ticks across the line
            add(sc, mujoco.mjtGeom.mjGEOM_BOX, [0.0015, 0.03, 0.0004], [*(x0 + 0.1 * j * fwd), zf], np.array([0.1, 0.7, 0.25, 1.0], np.float32))
        for s in td:
            if s['k'] > k:
                break
            add(sc, mujoco.mjtGeom.mjGEOM_BOX, [0.012, 0.008, 0.0005], [*s['world'], zf + 0.0002], FOOT[s['leg']])
    for k in range(SUB - 1, n, SUB):
        d.qpos[:] = cap['qpos'][k]
        mujoco.mj_forward(m, d)
        xf = torso[k][0]
        look = x0 + xf * fwd                                         # on the start line: sideways drift shows against it
        cam.lookat[:] = [look[0] + 0.12 * fwd[0], look[1] + 0.12 * fwd[1], 0.10]
        cam.distance, cam.elevation, cam.azimuth = 1.05, -32.0, math.degrees(yaw0)
        r.update_scene(d, camera=cam)
        marks(r.scene, k)
        frames.append(r.render().copy())
        p = d.xpos[1]                                                # front and side follow the torso
        for az, store in ((180.0, fronts), (90.0, sides)):           # front: facing the robot; side: from the robot's RIGHT
            cam.lookat[:] = [p[0], p[1], 0.17]
            cam.distance, cam.elevation, cam.azimuth = 0.85, -8.0, math.degrees(yaw0) + az
            r2.update_scene(d, camera=cam)
            marks(r2.scene, k)
            store.append(r2.render().copy())
    r.close()
    r2.close()
    extra = {}
    if job.get('launch', True):                                      # launch section: every tick of the first LAUNCH_S seconds
        nl = min(n, int(round(LAUNCH_S / 0.02)))
        fw = (job['vw'] - LSIDE[0] - 6) // 2 * 2
        r3 = mujoco.Renderer(m, LSIDE[1], LSIDE[0], max_geom=12000)
        r4 = mujoco.Renderer(m, LSIDE[1], fw, max_geom=12000)
        ls, lf = [], []
        for k in range(nl):
            d.qpos[:] = cap['qpos'][k]
            mujoco.mj_forward(m, d)
            p = d.xpos[1]
            for rr, az, dist, store in ((r3, 90.0, 0.85, ls), (r4, 180.0, 0.90, lf)):
                cam.lookat[:] = [p[0], p[1], 0.17]
                cam.distance, cam.elevation, cam.azimuth = dist, -8.0, math.degrees(yaw0) + az
                rr.update_scene(d, camera=cam)
                marks(rr.scene, k)
                store.append(rr.render().copy())
        r3.close()
        r4.close()
        T = M.T
        extra = {'l_side': np.stack(ls), 'l_front': np.stack(lf), 'l_pitch': np.asarray(T['pitch'][:nl], float) + float(job.get('pitch_offset', OFFSET)),
                 'l_roll': np.asarray(T['roll'][:nl], float)}
        if len(cap['tgt']) >= nl and nl:
            tg, qj = np.stack(cap['tgt'][:nl]), np.stack(cap['qj'][:nl])
            q0 = qj[0].copy()
            extra.update({'l_tgt': np.degrees(tg - q0), 'l_qj': np.degrees(qj - q0)})
    out = OUT / job['video'] / f"{job['idx']}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    stop = None if row.get('completed') else f"{row.get('stop')} at {row.get('stop_t'):.1f} s"
    if job.get('bus') or ramp:                                   # 12-11 overlays: pitch (est, +3.2) / roll per tick, friction level
        extra['pitch_t'] = np.asarray(cap['m'].T['pitch'][:n], float) + float(job.get('pitch_offset', OFFSET))   # 12-14: per-video offset
        extra['roll_t'] = np.asarray(cap['m'].T['roll'][:n], float)
        if ramp:
            extra['lvl_t'] = np.asarray(cap['mu'][:n], int)
    np.savez_compressed(out, frames=np.stack(frames), fronts=np.stack(fronts), sides=np.stack(sides), t=np.array(cap['t']), torso=np.array(torso), head=np.array(head),
                        **extra)
    meta = {'label': job['label'], 'role': job['role'], 'td': [{k: v for k, v in s.items() if k != 'world'} for s in td], 'stop': stop,
            'dist_m': row.get('dist_m'), 'lat_end_m': row.get('lat_end_m'), 'head_end_deg': row.get('head_end_deg'), 'n': n, 'walk_s': walk_s,
            'above13_adj_s': (row.get('above_s') or {}).get('adj_13'), 'pitch_adj_max': (row.get('pitch_adj') or {}).get('max')}
    if DE is not None:
        bs = DE.bus_stats(env_model)
        meta['busstats'] = bs
        if bs:
            if job.get('role_bus', True):                            # 12-14: speedsters videos keep the subtitle short (3 columns)
                meta['role'] = f"{job['role']} | sim {bs['hz_mean']:.1f} Hz per servo, feedback age {bs['age_p50_ms']:.0f} ms"
    if ramp:
        meta['ramp'] = ramp
    (out.with_suffix('.json')).write_text(json.dumps(meta, default=float))
    return job['label'], stop, row.get('dist_m'), row.get('lat_end_m')


# ------------------------------------------------------------------ compose
def font(sz, bold=False):
    from PIL import ImageFont
    for p in (('/System/Library/Fonts/Supplemental/Arial Bold.ttf',) if bold else ('/System/Library/Fonts/Supplemental/Arial.ttf',)) + ('/System/Library/Fonts/Helvetica.ttc',):
        try:
            return ImageFont.truetype(p, sz)
        except OSError:
            pass
    return ImageFont.load_default()


class _Arrays(dict):
    """np.load(npz)-like: .files + [key]; arrays memory-mapped from uncompressed .npy copies (12-10 19:45: reading the compressed npz
    inside the frame loop decompressed every array again on each frame, ~3 s/frame)."""
    @property
    def files(self):
        return list(self.keys())


def _arrays(npz):
    cache = npz.parent / (npz.stem + '_npy')
    z = np.load(npz)
    if not (cache / 'done').exists():
        cache.mkdir(exist_ok=True)
        for k in z.files:
            np.save(cache / f'{k}.npy', z[k])
        (cache / 'done').write_text('ok')
    return _Arrays({k: np.load(cache / f'{k}.npy', mmap_mode='r') for k in z.files})


def compose(v):
    from PIL import Image, ImageDraw
    nm = len(v['models'])
    cw = W // nm
    D = [_arrays(OUT / v['name'] / f'{i}.npz') for i in range(nm)]
    Mt = [json.loads((OUT / v['name'] / f'{i}.json').read_text()) for i in range(nm)]
    nf = max(len(d['frames']) for d in D)
    vh = D[0]['frames'].shape[1]
    sh = D[0]['fronts'].shape[1]
    top = 62
    smy = top + 70 + vh + 30                                         # front / side row (captions above)
    mapy0 = smy + sh + 24
    maph = H - mapy0 - 150
    F = {s: font(s) for s in (15, 17, 19)}
    FB = {s: font(s, True) for s in (17, 20, 24)}
    # map scale: forward 0..fwd_m over maph px (1.1 m for 10 s walks, longer walks extend it); sideways 3x
    fwd_m = max(1.1, math.ceil((max(float(np.max(d['torso'][:, 0])) for d in D) + 0.15) * 2) / 2)
    long_map = fwd_m > 1.5
    walk_s = Mt[0].get('walk_s', 10.0)
    sy = maph / fwd_m
    sx = 3 * sy
    INK, INK2, GREEN, BLUE, ORANGE, RED = (25, 25, 25), (100, 100, 100), (25, 160, 70), (38, 100, 235), (232, 90, 13), (210, 40, 40)
    path = OUT / f"{v['name']}.mp4"
    ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                           '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', str(path)], stdin=subprocess.PIPE)
    hold = FPS * 2
    for fi in range(nf + hold):
        img = Image.new('RGB', (W, H), (246, 246, 246))
        g = ImageDraw.Draw(img)
        g.text((20, 16), v['title'], font=FB[24], fill=INK)
        g.text((W - 20, 20), 'simulation, 1.839 kg (converter position estimated), Pi protections on', font=F[17], fill=INK2, anchor='ra')
        for i in range(nm):
            d, mt = D[i], Mt[i]
            nfi = len(d['frames'])
            f = min(fi, nfi - 1)
            k = min((f + 1) * SUB - 1, mt['n'] - 1)
            x0 = i * cw
            g.text((x0 + 12, top + 6), mt['label'], font=FB[20], fill=INK)
            g.text((x0 + 12, top + 34), mt['role'], font=F[17], fill=INK2)
            fr = Image.fromarray(d['frames'][f])
            img.paste(fr, (x0 + (cw - fr.width) // 2, top + 70))
            g.text((x0 + (cw - fr.width) // 2 + 6, top + 74), 'behind (camera on the start line)', font=F[15], fill=(255, 255, 255))
            fo, si = Image.fromarray(d['fronts'][f]), Image.fromarray(d['sides'][f])
            sx0 = x0 + (cw - fo.width - si.width - 6) // 2
            g.text((sx0, smy - 22), 'front', font=FB[17], fill=INK)
            g.text((sx0 + fo.width + 6, smy - 22), "side (robot's right)", font=FB[17], fill=INK)
            img.paste(fo, (sx0, smy))
            img.paste(si, (sx0 + fo.width + 6, smy))
            # map
            mx0, my0 = x0 + cw // 2, mapy0 + maph            # start point (bottom centre)
            g.rectangle([x0 + 8, mapy0 - 8, x0 + cw - 8, mapy0 + maph + 8], fill=(255, 255, 255), outline=(220, 220, 220))
            for c in (range(-60, 61, 10) if long_map else range(-15, 16, 5)):   # sideways grid (cm)
                px = mx0 - c / 100 * sx
                if x0 + 10 < px < x0 + cw - 10:
                    g.line([px, mapy0, px, my0], fill=(235, 235, 235) if c else GREEN, width=1 if c else 3)
                    if c and (0.1 * sx >= 30 or c % 20 == 0):          # 12-14: long maps label every 20 cm (no overlap)
                        g.text((px, my0 + 10), f'{c:+d}', font=F[15], fill=INK2, anchor='ma')
            step_m, lab_every = (0.25, 2) if long_map else (0.1, 2)
            for yy in range(0, int(round(fwd_m / step_m)) + 1):
                py = my0 - yy * step_m * sy
                g.line([x0 + 10, py, x0 + 22, py], fill=INK2)
                if yy % lab_every == 0:
                    g.text((x0 + 26, py), f'{yy * step_m:.1f} m', font=F[15], fill=INK2, anchor='lm')
            for s in mt['td']:
                if s['k'] > k:
                    break
                px, py = mx0 - s['y'] * sx, my0 - s['x'] * sy
                g.rectangle([px - 5, py - 3, px + 5, py + 3], fill=BLUE if s['leg'] == 0 else ORANGE)
            T = d['torso'][:k + 1]
            pts = [(mx0 - y * sx, my0 - x * sy) for x, y in T[::2]]
            if len(pts) > 1:
                g.line(pts, fill=INK, width=2)
            px, py = mx0 - T[-1][1] * sx, my0 - T[-1][0] * sy
            g.ellipse([px - 5, py - 5, px + 5, py + 5], fill=INK)
            # stats
            tt = d['t'][k]
            stl = [[], []]
            for s in mt['td']:
                if s['k'] <= k:
                    stl[s['leg']].append(s)
            step = [np.median(np.diff([s['x'] for s in L])) * 1000 if len(L) > 2 else float('nan') for L in stl]
            lift = [np.median([s['apex_mm'] for s in L]) if L else float('nan') for L in stl]
            ty = mapy0 + maph + 34
            lines = [f't {tt:4.1f} s    forward {T[-1][0]:.2f} m    sideways {100 * T[-1][1]:+.1f} cm',
                     f"heading {d['head'][k]:+.1f} deg    steps {len(stl[0])} L / {len(stl[1])} R",
                     f'stride (same foot) L / R  {step[0]:.0f} / {step[1]:.0f} mm    lift L / R  {lift[0]:.0f} / {lift[1]:.0f} mm']
            if 'pitch_t' in d.files:                                 # 12-11: speed, pitch, roll (and the friction level of a ramp)
                kk = min(k, len(d['pitch_t']) - 1)
                k0 = max(0, kk - 50)
                spd = 100 * (d['torso'][kk][0] - d['torso'][k0][0]) / max(d['t'][kk] - d['t'][k0], 1e-6) if kk > k0 else 0.0
                lines[0] = f't {tt:4.1f} s   forward {T[-1][0]:.2f} m   sideways {100 * T[-1][1]:+.1f} cm   speed {spd:.1f} cm/s'
                lines[1] = f"heading {d['head'][k]:+.1f} deg   pitch {d['pitch_t'][kk]:+.1f} deg   roll {d['roll_t'][kk]:+.1f} deg"
                if v.get('band'):                                    # 12-14 speedsters: share of steady walking (after 3 s) inside the band
                    blo, bhi = v['band']
                    ps = np.asarray(d['pitch_t'][150:kk + 1], float)
                    inb = f"{100 * float(np.mean((ps >= blo) & (ps <= bhi))):.0f} %" if len(ps) else '-'
                    lines[1] = (f"heading {d['head'][k]:+.1f} deg   pitch {d['pitch_t'][kk]:+.1f} deg   in {blo:.0f}-{bhi:.0f} deg {inb}   "
                                f"roll {d['roll_t'][kk]:+.1f}")
                if 'lvl_t' in d.files:
                    lv = int(d['lvl_t'][min(kk, len(d['lvl_t']) - 1)])
                    lines[2] = f"FRICTION LEVEL {lv} / 10 (mu {mt['ramp'][lv][1]:.2f})   lift L / R {lift[0]:.0f} / {lift[1]:.0f} mm"
            for j, ln in enumerate(lines):
                g.text((x0 + 14, ty + 24 * j), ln, font=F[17], fill=INK)
            if mt['stop'] and f >= nfi - 1:
                g.text((x0 + 14, ty + 74), f"STOPPED: {mt['stop']}", font=FB[17], fill=RED)
            elif f >= nfi - 1:
                g.text((x0 + 14, ty + 74), f'{walk_s:.0f} s walk completed', font=FB[17], fill=GREEN)
            if i:
                g.line([x0, top, x0, H - 10], fill=(210, 210, 210), width=2)
        g.text((20, H - 20), 'Map: green = start line, black = torso path, blue = physical LEFT footprint, orange = RIGHT. Sideways drawn 3x forward scale '
               '(cm labels). + sideways = left.', font=F[15], fill=INK2)
        ff.stdin.write(np.asarray(img).tobytes())
    if v.get('vectors') and all('yaw' in (mt['td'][0] if mt['td'] else {}) for mt in Mt):
        vectors(v, D, Mt, ff, cw, F, FB)
    if all('l_side' in d.files for d in D):
        launch(v, D, Mt, ff, cw, F, FB)
    ff.stdin.close()
    ff.wait()
    return path


def vectors(v, D, Mt, ff, cw, F, FB):
    """12-10 22:00 (user): large TOP VIEW of the walk again at 2x speed with the direction vectors: an arrow at every 2nd footprint showing
    where that FOOT points (blue left / orange right), and a purple arrow every 0.5 s on the torso path showing where the TORSO (nose) points.
    Arrows use the same sideways stretch as the map, so an arrow parallel to the green line is truly parallel and any angle looks bigger by
    the stretch factor. Bottom strip per model: torso direction (purple) and foot direction at each touchdown (blue / orange) vs time,
    green band = +-2 deg."""
    from PIL import Image, ImageDraw
    nm = len(D)
    INK, INK2, GREEN, BLUE, ORANGE, PURPLE = (25, 25, 25), (100, 100, 100), (25, 160, 70), (38, 100, 235), (232, 90, 13), (130, 40, 170)
    top, stripH = 62, 230
    mapy0, maph = top + 100, H - (top + 100) - stripH - 110
    fwd_m = max(1.1, math.ceil((max(float(np.max(d['torso'][:, 0])) for d in D) + 0.15) * 2) / 2)
    sy = maph / fwd_m
    ymax = max([abs(s['y']) for mt in Mt for s in mt['td']] + [float(np.max(np.abs(d['torso'][:, 1]))) for d in D] + [0.1])
    sx = min(3.0 * sy, (cw / 2 - 40) / ymax)
    stretch = sx / sy
    al = 26.0                                                         # arrow length in px (forward)
    nf = max(len(d['t']) for d in D)
    ticks = list(range(1, nf, 2 * SUB)) + [nf - 1] * (FPS * 2)       # 2x speed, then hold 2 s
    walk_s = Mt[0].get('walk_s', 10.0)

    def arrow(g, x, y, deg, col, w=2):
        a = math.radians(max(-60.0, min(60.0, deg)))                 # forward al px; sideways with the map's stretch (+ = left)
        ex, ey = x - math.tan(a) * al * stretch, y - al
        g.line([x, y, ex, ey], fill=col, width=w)
        g.ellipse([ex - 2, ey - 2, ex + 2, ey + 2], fill=col)
    for k in ticks:
        img = Image.new('RGB', (W, H), (246, 246, 246))
        g = ImageDraw.Draw(img)
        g.text((20, 16), v['title'] + f'  -  TOP VIEW with direction vectors (2x speed)', font=FB[24], fill=INK)
        for i in range(nm):
            d, mt = D[i], Mt[i]
            kk = min(k, len(d['t']) - 1)
            x0 = i * cw
            g.text((x0 + 12, top + 6), mt['label'], font=FB[20], fill=INK)
            g.text((x0 + 12, top + 34), mt['role'], font=F[17], fill=INK2)
            mx0, my0 = x0 + cw // 2, mapy0 + maph
            g.rectangle([x0 + 8, mapy0 - 8, x0 + cw - 8, my0 + 8], fill=(255, 255, 255), outline=(220, 220, 220))
            step_cm = 5 if ymax < 0.3 else 10
            for c in range(-100, 101, step_cm):
                px = mx0 - c / 100 * sx
                if x0 + 12 < px < x0 + cw - 12:
                    g.line([px, mapy0, px, my0], fill=(236, 236, 236) if c else GREEN, width=1 if c else 3)
                    if c and c % (2 * step_cm) == 0:
                        g.text((px, my0 + 10), f'{c:+d}', font=F[15], fill=INK2, anchor='ma')
            for yy in range(0, int(round(fwd_m / 0.5)) + 1):
                py = my0 - yy * 0.5 * sy
                g.line([x0 + 10, py, x0 + 22, py], fill=INK2)
                g.text((x0 + 26, py), f'{yy * 0.5:.1f} m', font=F[15], fill=INK2, anchor='lm')
            cnt = [0, 0]
            last = [None, None]
            for s_ in mt['td']:
                if s_['k'] > kk:
                    break
                px, py = mx0 - s_['y'] * sx, my0 - s_['x'] * sy
                col = BLUE if s_['leg'] == 0 else ORANGE
                g.rectangle([px - 5, py - 3, px + 5, py + 3], fill=col)
                if cnt[s_['leg']] % 2 == 0 and 'yaw' in s_:
                    arrow(g, px, py, s_['yaw'], col)
                cnt[s_['leg']] += 1
                last[s_['leg']] = s_.get('yaw')
            T = d['torso'][:kk + 1]
            pts = [(mx0 - y * sx, my0 - x * sy) for x, y in T[::2]]
            if len(pts) > 1:
                g.line(pts, fill=INK, width=2)
            for j in range(0, kk + 1, 25):                            # torso (nose) direction every 0.5 s
                tx, ty = mx0 - T[j][1] * sx, my0 - T[j][0] * sy
                arrow(g, tx, ty, float(d['head'][j]), PURPLE, 3)
            px, py = mx0 - T[-1][1] * sx, my0 - T[-1][0] * sy
            g.ellipse([px - 6, py - 6, px + 6, py + 6], fill=INK)
            # readout
            ty0 = my0 + 30
            fl = '/'.join('-' if a is None else f'{a:+.1f}' for a in last)
            trav = ''
            if kk > 100:
                dx, dy = T[-1][0] - T[kk - 100][0], T[-1][1] - T[kk - 100][1]
                if dx > 0.02:
                    trav = f'   travel {math.degrees(math.atan2(dy, dx)):+.1f} deg'
            g.text((x0 + 14, ty0), f"t {d['t'][kk]:4.1f} s   sideways {100 * T[-1][1]:+.1f} cm   torso {d['head'][kk]:+.1f} deg{trav}", font=F[17], fill=INK)
            g.text((x0 + 14, ty0 + 22), f'feet at last touchdown L / R {fl} deg', font=F[17], fill=INK)
            # strip: directions vs time
            sy0 = H - stripH - 10
            g.rectangle([x0 + 8, sy0, x0 + cw - 8, H - 34], fill=(255, 255, 255), outline=(220, 220, 220))
            px0, px1 = x0 + 48, x0 + cw - 16
            hh = (H - 34) - sy0 - 16
            ymid = sy0 + 8 + hh / 2
            sc = (hh / 2) / 15.0                                       # +-15 deg
            tx = lambda t: px0 + (px1 - px0) * t / walk_s             # noqa: E731
            g.rectangle([px0, ymid - 2 * sc, px1, ymid + 2 * sc], fill=(222, 244, 228))
            g.line([px0, ymid, px1, ymid], fill=GREEN, width=1)
            for dv in (-10, 10):
                g.line([px0, ymid - dv * sc, px1, ymid - dv * sc], fill=(235, 235, 235))
                g.text((px0 - 6, ymid - dv * sc), f'{dv:+d}', font=F[15], fill=INK2, anchor='rm')
            hv = np.clip(np.asarray(d['head'][:kk + 1], float), -15, 15)
            ptsh = [(tx(float(d['t'][j])), ymid - hv[j] * sc) for j in range(0, kk + 1, 5)]
            if len(ptsh) > 1:
                g.line(ptsh, fill=PURPLE, width=2)
            for s_ in mt['td']:
                if s_['k'] > kk:
                    break
                if 'yaw' in s_:
                    yv = max(-15.0, min(15.0, s_['yaw']))
                    cx, cy = tx(float(d['t'][s_['k']])), ymid - yv * sc
                    g.ellipse([cx - 2, cy - 2, cx + 2, cy + 2], fill=BLUE if s_['leg'] == 0 else ORANGE)
            g.line([tx(float(d['t'][kk])), sy0 + 4, tx(float(d['t'][kk])), H - 38], fill=INK2)
            g.text((x0 + 14, sy0 - 20), 'direction vs time (deg, + = left): torso purple, feet blue / orange, green band +-2 deg', font=F[15], fill=INK2)
            if i:
                g.line([x0, top, x0, H - 10], fill=(210, 210, 210), width=2)
        g.text((20, H - 26), f'Top view: green = start line, black = torso path, squares = footprints with arrows = where the foot points (every 2nd), purple arrows = where '
               f'the torso points (every 0.5 s). Sideways drawn {stretch:.1f}x the forward scale - arrow angles look {stretch:.1f}x bigger.', font=F[15], fill=INK2)
        ff.stdin.write(np.asarray(img).tobytes())


def launch(v, D, Mt, ff, cw, F, FB):
    """slow-motion launch section: first LAUNCH_S s at 1/4 speed, views + torso and joint plots with a cursor."""
    from PIL import Image, ImageDraw
    nm = len(D)
    INK, INK2, RED, ORANGE = (25, 25, 25), (100, 100, 100), (210, 40, 40), (235, 140, 20)
    JC = [(31, 119, 180), (44, 160, 44), (214, 39, 40), (148, 103, 189)]          # hip roll, hip pitch, knee, ankle
    nl = max(len(d['l_side']) for d in D)
    jl = max([float(np.max(np.abs(np.concatenate([d['l_tgt'], d['l_qj']])))) for d in D if 'l_tgt' in d.files] or [10.0])
    jl = math.ceil(jl / 5) * 5
    top = 62
    vy = top + 70
    sty = vy + LSIDE[1] + 10
    plots = [('torso', 'torso: estimated forward pitch (+ = nose down) / roll  [deg]', (-20, 20), 210),
             ('L', 'physical LEFT leg joints  [deg from start crouch]  solid = commanded target, thin = measured', (-jl, jl), 262),
             ('R', 'physical RIGHT leg joints  [deg from start crouch]  solid = commanded target, thin = measured', (-jl, jl), 262)]
    py0 = sty + 54

    def frame(k, title_only=False):
        img = Image.new('RGB', (W, H), (246, 246, 246))
        g = ImageDraw.Draw(img)
        g.text((20, 16), 'LAUNCH - first 5 s of walking at 1/4 speed  |  ' + v['title'], font=FB[24], fill=INK)
        g.text((W - 20, 20), 'simulation, 1.839 kg (converter position estimated), Pi protections on', font=F[17], fill=INK2, anchor='ra')
        if title_only:
            g.text((W // 2, H // 2 - 40), 'LAUNCH: the first 5 s of walking again, at 1/4 speed', font=FB[24], fill=INK, anchor='mm')
            g.text((W // 2, H // 2), 'side + front views, torso pitch / roll, and every joint: commanded target (solid) vs measured angle (thin)',
                   font=F[19], fill=INK2, anchor='mm')
            return img
        for i in range(nm):
            d, mt = D[i], Mt[i]
            x0 = i * cw
            ni = len(d['l_side'])
            kk = min(k, ni - 1)
            t = 0.02 * (kk + 1)
            g.text((x0 + 12, top + 6), mt['label'], font=FB[20], fill=INK)
            g.text((x0 + 12, top + 34), mt['role'], font=F[17], fill=INK2)
            si, fo = Image.fromarray(d['l_side'][kk]), Image.fromarray(d['l_front'][kk])
            sx0 = x0 + (cw - si.width - fo.width - 6) // 2
            img.paste(si, (sx0, vy))
            img.paste(fo, (sx0 + si.width + 6, vy))
            g.text((sx0 + 6, vy + 4), "side (robot's right)", font=F[15], fill=(255, 255, 255))
            g.text((sx0 + si.width + 12, vy + 4), 'front', font=F[15], fill=(255, 255, 255))
            tor = d['torso']
            k5 = max(0, kk - 25)
            spd = (tor[kk][0] - tor[k5][0]) / max(0.02 * (kk - k5), 1e-6)
            cmd = float(d['cmd_t'][min(kk, len(d['cmd_t']) - 1)]) if 'cmd_t' in d.files else min(float(v.get('cmd') or 0.025), 0.01 * t)   # 12-17 V124: the speed plan
            p, rl = float(d['l_pitch'][kk]), float(d['l_roll'][kk])
            g.text((x0 + 12, sty), f"t {t:4.2f} s   {'plan' if 'cmd_t' in d.files else 'cmd'} {cmd:.3f} m/s   speed {spd:+.3f} m/s   dist {100 * tor[kk][0]:+.1f} cm", font=F[17], fill=INK)
            bad = (p < v['band'][0] or p > v['band'][1]) if v.get('band') else p > 13
            g.text((x0 + 12, sty + 20), f'pitch (est) {p:+.1f} deg   roll {rl:+.1f} deg', font=F[17], fill=RED if bad else INK)
            y = py0
            for key, cap_, (lo, hi), ph in plots:
                X0, X1 = x0 + 44, x0 + cw - 12
                g.rectangle([X0, y, X1, y + ph], fill=(255, 255, 255), outline=(215, 215, 215))
                g.text((x0 + 12, y + ph + 3), cap_, font=F[15], fill=INK2)
                Y = lambda val: y + ph - (min(max(val, lo), hi) - lo) / (hi - lo) * ph  # noqa: E731
                Xt = lambda j: X0 + (j + 1) * 0.02 / LAUNCH_S * (X1 - X0)  # noqa: E731
                for gv in (lo, 0, hi):
                    g.text((X0 - 4, Y(gv)), f'{gv:+.0f}', font=F[15], fill=INK2, anchor='rm')
                g.line([X0, Y(0), X1, Y(0)], fill=(225, 225, 225))
                for sec in range(1, int(LAUNCH_S)):
                    g.line([Xt(sec / 0.02 - 1), y, Xt(sec / 0.02 - 1), y + ph], fill=(238, 238, 238))
                series = []
                if key == 'torso' and v.get('band'):                 # 12-14 speedsters: the 9-11 deg target band (green) + 15 deg
                    blo, bhi = v['band']
                    for lv, col in ((blo, (25, 160, 70)), (bhi, (25, 160, 70)), (15, RED), (-15, RED)):
                        g.line([X0, Y(lv), X1, Y(lv)], fill=col, width=1)
                    g.text((X1 - 4, Y(bhi) - 2), f'{blo:.0f}-{bhi:.0f}', font=F[15], fill=(25, 160, 70), anchor='rb')
                    series = [(d['l_pitch'], (38, 100, 235), 2, 'pitch'), (d['l_roll'], (150, 80, 190), 1, 'roll')]
                elif key == 'torso':
                    for lv, col in ((13, ORANGE), (15, RED), (-15, RED)):
                        g.line([X0, Y(lv), X1, Y(lv)], fill=col, width=1)
                    g.text((X1 - 4, Y(13) - 2), '13', font=F[15], fill=ORANGE, anchor='rb')
                    series = [(d['l_pitch'], (38, 100, 235), 2, 'pitch'), (d['l_roll'], (150, 80, 190), 1, 'roll')]
                elif 'l_tgt' in d.files:
                    off = 0 if key == 'L' else 4
                    for j in range(4):
                        series.append((d['l_qj'][:, off + j], tuple(int(c * 0.45 + 255 * 0.55) for c in JC[j]), 1, None))
                        series.append((d['l_tgt'][:, off + j], JC[j], 2, None))
                for arr, col, wdt, _ in series:
                    full = [(Xt(j), Y(float(a))) for j, a in enumerate(arr)]
                    faint = tuple(int(c * 0.25 + 255 * 0.75) for c in col)
                    if len(full) > 1:
                        g.line(full, fill=faint, width=1)
                    if kk > 0:
                        g.line(full[:kk + 1], fill=col, width=wdt)
                if key == 'torso':
                    g.text((X0 + 6, y + 4), 'pitch', font=F[15], fill=(38, 100, 235))
                    g.text((X0 + 56, y + 4), 'roll', font=F[15], fill=(150, 80, 190))
                g.line([Xt(kk), y, Xt(kk), y + ph], fill=INK, width=1)
                y += ph + 30
            if i:
                g.line([x0, top, x0, H - 10], fill=(210, 210, 210), width=2)
        lx = 20
        for j, nmj in enumerate(JNAMES):
            g.line([lx, H - 18, lx + 26, H - 18], fill=JC[j], width=3)
            g.text((lx + 32, H - 18), nmj, font=F[15], fill=INK, anchor='lm')
            lx += 130
        g.text((lx + 10, H - 18), 'joint lines: solid = commanded servo target (policy output), thin = measured angle.  Grey grid = 1 s.  '
               + (v.get('pitch_note') or 'Pitch (est) = sim + 3.2 deg; orange 13 deg, red 15 deg tilt stop.'), font=F[15], fill=INK2, anchor='lm')
        return img
    card = np.asarray(frame(0, True)).tobytes()
    for _ in range(int(FPS * 1.5)):
        ff.stdin.write(card)
    for k in range(nl):
        b = np.asarray(frame(k)).tobytes()
        for _ in range(SLOW):
            ff.stdin.write(b)
    b = np.asarray(frame(nl - 1)).tobytes()
    for _ in range(FPS * 2):
        ff.stdin.write(b)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', nargs='*', help='video names to (re)render (default: all)')
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    vids = [v for v in VIDEOS if not a.only or v['name'] in a.only]
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = []
    for v in vids:
        nm = len(v['models'])
        vw = min(W // nm - 16, 620)
        for i, m in enumerate(v['models']):
            lab, role, z = m[:3]
            jobs.append({'video': v['name'], 'idx': i, 'label': lab, 'role': role, 'zip': z, 'family': v['family'], 'seed': v['seed'],
                         'trim_deg': float(m[3]) if len(m) > 3 else 0.0, 'kp': v.get('kp'),
                         'bus': (m[4] if len(m) > 4 else v.get('bus')), 'surf': v.get('surf'), 'ramp': v.get('ramp'),   # 12-11
                         'placement': v['placement'], 'surface': v['surface'], 'vw': vw - vw % 2, 'vh': 400,
                         'walk_s': v.get('walk_s', 10.0), 'launch': v.get('launch', True), 'role_bus': v.get('role_bus', True), 'cmd': v.get('cmd'),
                         'pitch_offset': float(v.get('pitch_offset', OFFSET))})   # 12-14 speedsters: robot-equivalent pitch (+3.2 + cal_eval)
    with mp.get_context('spawn').Pool(min(len(jobs), a.workers), maxtasksperchild=1) as p:
        for res in p.imap_unordered(run_one, jobs):
            print('ran', res, flush=True)
    for v in vids:
        print('wrote', compose(v), flush=True)


if __name__ == '__main__':
    main()
