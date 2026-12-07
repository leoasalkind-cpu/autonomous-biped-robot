#!/usr/bin/env python3
"""V21 frozen-weight evaluation under the Pi's floor protections (SIMULATION ONLY, Mac only; the Pi is not used).

Policies: V13 CL clearance 3500k (parent), V21 best 48750k (primary), V21 final 48809k (secondary). Pattern level L (V21 stepping reference,
env_v21.level_params): 0 = the V13 reference, 0.95, 1.00. Speed: the level's trained command (0.05825 m/s at L 0.95, 0.06 at L 1.0), the Pi's
maximum 0.05 (deploy_config command_range_mps [0, 0.05]: the Pi controller CLIPS any larger command, and the floor launcher only offers 0.025 /
0.05), and the 0.025 m/s presentation command. Command profile as on the Pi: 0 -> v at 0.010 m/s^2 from the first walking tick.
Robot 1.76 kg (both cover placements), parquet-like (low grip) and mat-like (normal grip) floors, settled homing-crouch start, 50 Hz
controller, robust servo / bus / IMU model, 15 s (the floor-trial maximum).
PI PROTECTIONS (floor_limits.json + deploy_config safety): total IMU tilt > 15 deg, body rotation > 3 rad/s, heading error > 20 deg, a joint
> 6 deg behind its command for 0.6 s, a target step > 0.12 rad in one tick. The simulator's broken-hardware detector is NOT a Pi protection: it
never stops an attempt here; its indicators (filtered foot impact > 3 body weights, joint speed > 1.3 x servo no-load speed) are logged per
attempt. Modes: 'pi' = every Pi protection incl. the target-step limit; 'pi_nojump' = the same without the target-step stop (to see what
else would fail). The walk's own end at 15 s is a completion. Every attempt counts.
    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python experiments/walk_v21/v21/pieval21.py --seeds 50 --workers 9
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
PKG = EXP.parents[1]
for p in (str(HERE), str(PKG / 'experiments' / 'walk_v13' / 'v13')):
    if p not in sys.path:
        sys.path.insert(0, p)
import numpy as np  # noqa: E402

import common13  # noqa: E402,F401  (sets the V8-V13 module paths env_v13 needs)

SEED0 = 22200000                                     # fresh block (V21 training 21000+, V21 eval 21.9M, V20 26.x M)
KG = 1.76
SECONDS = 15.0
GRIPS = {'parquet': [0.4, 0.5], 'mat': [0.725, 1.2]}  # V13 evaluation grip bands (low / normal)
PI = {'tilt_deg': 15.0, 'gyro': 3.0, 'heading_deg': 20.0, 'lag_deg': 6.0, 'lag_s': 0.6, 'jump_rad': 0.12}
RUN = EXP / 'runs' / 'v21_20261206'
POLICIES = {'V13': str(PKG / 'experiments/walk_v13/runs/v13_20261203/CL_clearance/checkpoints/checkpoint_3500k.zip'),
            'V21best': str(RUN / 'best' / 'v21_48750k.zip'),
            'V21final': str(RUN / 'final' / 'v21_final_48809k.zip')}
_ENV, _POL, _CLAMP = {}, {}, {}


def conditions():
    """(policy, level, command, tag). Levels 0.20 / 0.25 = the highest V21 pattern levels whose REFERENCE stays inside the Pi's 0.12 rad /
    tick target-step limit (reference alone: 5.5 / 6.0 deg per tick; 0.30 -> 6.6, 0.35 -> 7.2; 0.95 -> 14.2 deg)."""
    from env_v21 import level_params
    C = [('V13', 0.0, 0.025, 'own pattern, presentation'), ('V13', 0.0, 0.05, 'own pattern, pi_max')]
    for pol in ('V13', 'V21best', 'V21final'):
        for L in (0.95, 1.0):
            for v, tag in ((level_params(L)['v_cmd'], 'trained'), (0.05, 'pi_max'), (0.025, 'presentation')):
                C.append((pol, L, round(v, 5), tag))
    for pol in ('V21best', 'V21final'):
        for L in (0.2, 0.25):
            for v, tag in ((0.05, 'pi_max'), (0.025, 'presentation')):
                C.append((pol, L, v, tag + ', Pi-step-compatible level'))
    return C


def env():
    if 'e' not in _ENV:
        import torch as th
        th.set_num_threads(1)
        import train21
        from env_v21 import V21Env

        class PiEnv(V21Env):
            v_override = None

            def _relax(self):                                    # Pi protections instead of the V21 training relaxations
                e = self.env
                e.g['stop_tilt_deg'], e.g['stop_gyro'], e.g['stop_heading_deg'] = PI['tilt_deg'], PI['gyro'], PI['heading_deg']
                if hasattr(e, 'speed_cap'):
                    e.speed_cap = 0.15                               # no SIM speed cap: the command itself is the condition

            def set_cmd(self, v):
                return super().set_cmd(self.v_override if self.v_override is not None else v)

        e = PiEnv(train21.cfg_d())
        e.rank = 0
        inner = e.env
        inner.cfg2.break_impact_bw = 1e9                         # the simulator's broken-hardware detector is NOT a Pi protection: logged, never a stop
        inner.cfg.rewards.break_joint_speed = 1e9
        inner.cfg.rewards.break_leg_penetration = 1e9
        _ENV['e'] = e
    return _ENV['e']


def pol(name):
    if name not in _POL:
        from stable_baselines3 import PPO
        _POL[name] = PPO.load(POLICIES[name], device='cpu')
    return _POL[name]


def grip_mu(grip, seed):
    lo, hi = GRIPS[grip]
    return float(np.random.default_rng([int(seed), 111, list(GRIPS).index(grip)]).uniform(lo, hi))


def run(task):
    E = env()
    P = pol(task['policy'])
    E.set_fixed_level(task['L'])
    E.v_override = task['v']
    E.set_eval(task['placement'], KG, 'pi', grip_mu(task['grip'], task['seed']), trace=False)
    E.env._max_steps = int(round(SECONDS / 0.02))
    clamp = None
    if task.get('ankle'):
        import ankle21
        clamp = _CLAMP.setdefault('c', ankle21.AnkleClamp({int(k): tuple(v) for k, v in task['ankle'].items()}))
        clamp.install(E.env)
    elif 'c' in _CLAMP:
        _CLAMP['c'].uninstall(E.env)
    o, _ = E.reset(seed=int(task['seed']))
    e = E.env
    if clamp is not None:
        clamp.install(e)                                          # (re-applied after the reset; the reset does not rebuild the limits)
    ref = e.reference
    yaw0 = float(e.yaw())
    fwd = np.array([math.cos(yaw0), math.sin(yaw0)])
    lat = np.array([-fwd[1], fwd[0]])
    xy0 = e.data.qpos[0:2].copy()
    toe0 = E.toe_points()[:, 2].copy()
    fb = [int(e.model.geom_bodyid[e.foot_geoms[leg][0]]) for leg in (0, 1)]
    ank0 = np.array([e.data.xpos[b][2] for b in fb])
    alt0 = int(e.tracker.alt_steps)
    first = {'pitch_max': -99.0, 'pitch_min': 99.0, 'roll_abs_max': 0.0, 'rate_fwd_max': -999.0, 'tilt_max': 0.0, 'dist_3s_mm': None}
    full = {'tilt_max': 0.0, 'pitch_max': -99.0, 'roll_abs_max': 0.0}
    t_step, t_useful = None, None
    swing = [False, False]
    apex = [[], []]
    cur = [0.0, 0.0]
    ank_sum, ank_n = [0.0, 0.0], [0, 0]
    steps = []
    stop, stop_t, stop_src = None, None, None
    lag_acc = np.zeros(8)
    jumps, jump_t, jump_deg = 0, None, None
    imp_t, imp_max, ovs_t = None, 0.0, None
    prev_tgt = None
    head_max, lat_max = 0.0, 0.0
    n = int(round(SECONDS / 0.02))
    k = 0
    ramp_end = task['v'] / 0.01
    prog_ramp = None
    for k in range(n):
        a = P.predict(o[None], deterministic=True)[0][0]
        o, r, term, trunc, info = E.step(a)
        t = (k + 1) * 0.02
        if clamp is not None:
            clamp.record(e)
        ib = float(e.v2.impact_bw)                                 # damage indicators at the simulator's stock thresholds (logged only)
        imp_max = max(imp_max, ib)
        if imp_t is None and ib > 3.0:
            imp_t = t
        if ovs_t is None and float(e.episode.peaks.get('speed', 0.0)) > 1.3:
            ovs_t = t
        g = e.gravity_robot()                                     # the simulated IMU (what the Pi's checks read)
        pitch = math.degrees(math.atan2(g[0], -g[2]))
        roll = math.degrees(math.atan2(-g[1], -g[2]))
        tilt = math.degrees(math.acos(float(np.clip(-g[2] / max(np.linalg.norm(g), 1e-9), -1, 1))))
        rate = math.degrees(float(e.gyro_robot()[1]))
        d = e.data.qpos[0:2] - xy0
        prog, latd = float(d @ fwd), float(d @ lat)
        head = math.degrees((float(e.yaw()) - yaw0 + math.pi) % (2 * math.pi) - math.pi)
        head_max, lat_max = max(head_max, abs(head)), max(lat_max, abs(latd))
        if prog_ramp is None and t >= ramp_end - 1e-9:
            prog_ramp = prog
        full['tilt_max'], full['pitch_max'], full['roll_abs_max'] = max(full['tilt_max'], tilt), max(full['pitch_max'], pitch), max(full['roll_abs_max'], abs(roll))
        if t <= 3.0 + 1e-9:
            first['pitch_max'], first['pitch_min'] = max(first['pitch_max'], pitch), min(first['pitch_min'], pitch)
            first['roll_abs_max'] = max(first['roll_abs_max'], abs(roll))
            first['rate_fwd_max'] = max(first['rate_fwd_max'], rate)
            first['tilt_max'] = max(first['tilt_max'], tilt)
            if abs(t - 3.0) < 1e-6:
                first['dist_3s_mm'] = 1000 * prog
        if t_step is None and int(e.tracker.alt_steps) > alt0:
            t_step = t
        if t_useful is None and t_step is not None and prog >= 0.010:
            t_useful = t
        # feet
        ph = float(e.phase()) % 1.0 if callable(getattr(e, 'phase', None)) else float(e.command.phase) % 1.0
        toe = E.toe_points()[:, 2]
        for leg in (0, 1):
            sw = ref.swing_u(ph, leg) is not None
            if sw:
                cur[leg] = max(cur[leg], float(toe[leg] - toe0[leg]))
                ank_sum[leg] += float(e.data.xpos[fb[leg]][2] - ank0[leg])
                ank_n[leg] += 1
            if swing[leg] and not sw:
                apex[leg].append(cur[leg])
                cur[leg] = 0.0
                f = [e.data.xpos[b][:2] for b in fb]
                steps.append(float((f[leg] - f[1 - leg]) @ fwd))
            swing[leg] = sw
        # Pi checks not in the simulator: joint lag and target jump (tilt / rotation / heading: the env's own stops at the Pi values)
        tgt = np.asarray(e.episode.target_buf[-1], float) if e.episode.target_buf else None
        if tgt is not None and stop is None and not trunc and t < SECONDS - 1e-6:   # (the walk-end tick resets targets)
            qm = e.data.qpos[e.qpos_idx] - e.servo.joint_offset
            lag_acc = np.where(np.abs(tgt - qm) > math.radians(PI['lag_deg']), lag_acc + 0.02, 0.0)
            if np.any(lag_acc >= PI['lag_s'] - 1e-9):
                stop, stop_t, stop_src = f"joint lag > {PI['lag_deg']:.0f} deg for {PI['lag_s']} s", t, 'pi'
            elif prev_tgt is not None and float(np.abs(tgt - prev_tgt).max()) > PI['jump_rad']:
                jumps += 1
                if jump_t is None:
                    jump_t, jump_deg = t, math.degrees(float(np.abs(tgt - prev_tgt).max()))
                if task['mode'] == 'pi':
                    stop, stop_t, stop_src = 'target jump > 0.12 rad', t, 'pi'
            prev_tgt = tgt.copy()
        if term and stop is None and t < SECONDS - 1e-6:          # (the walk's own end at 15 s is a completion)
            v9 = (info or {}).get('v9') or {}
            s = v9.get('stop') or 'fell'
            stop, stop_t = s, t
            stop_src = 'pi' if s in ('tilt', 'gyro', 'heading') else 'sim'
        if stop is not None or trunc:
            break
    T = (k + 1) * 0.02
    d = e.data.qpos[0:2] - xy0
    out = {k2: task[k2] for k2 in ('policy', 'L', 'v', 'tag', 'seed', 'grip', 'placement', 'mode')}
    out.update({'jumps': jumps, 'jump_first_t': jump_t, 'jump_first_deg': jump_deg, 'impact_over3bw_t': imp_t, 'impact_max_bw': imp_max,
                'overspeed_1p3_t': ovs_t})
    out.update({'completed': stop is None, 'stop': stop, 'stop_t': stop_t, 'stop_src': stop_src, 'seconds': T, 'first3': first,
                't_first_step': t_step, 't_useful_step': t_useful, 'full': full,
                'dist_m': float(d @ fwd), 'lat_end_m': float(d @ lat), 'lat_max_m': lat_max, 'head_end_deg': head, 'head_max_deg': head_max,
                'speed_mps': None, 'toe_apex_mm': [1000 * float(np.median(x)) if x else None for x in apex],
                'ankle_lift_mean_mm': [1000 * ank_sum[i] / ank_n[i] if ank_n[i] else None for i in (0, 1)],
                'step_len_med_mm': 1000 * float(np.median(steps)) if steps else None, 'n_steps': len(steps)})
    if clamp is not None:
        out['ankle'] = clamp.summary()
    if prog_ramp is not None and T > ramp_end + 2.0:                 # steady speed after the command ramp (0.01 m/s^2)
        out['speed_mps'] = (out['dist_m'] - prog_ramp) / (T - ramp_end)
    return out


def tasks(n_seeds, ankle=None):
    T = []
    for mode in ('pi', 'pi_nojump'):
        for name, L, v, tag in conditions():
            for grip in GRIPS:
                for pl in ('v7_shell', 'v7_cad'):
                    for i in range(n_seeds):
                        T.append({'policy': name, 'L': L, 'v': v, 'tag': tag, 'seed': SEED0 + i, 'grip': grip, 'placement': pl, 'mode': mode,
                                  **({'ankle': ankle} if ankle else {})})
    return T


def med(a):
    a = [x for x in a if x is not None]
    return float(np.median(a)) if a else None


def pct(a, q):
    a = [x for x in a if x is not None]
    return float(np.percentile(a, q)) if a else None


def summarize(rows):
    from collections import Counter
    out = {}
    keys = sorted({(r['mode'], r['policy'], r['L'], r['v'], r['tag']) for r in rows}, key=lambda k: (k[0], k[1] != 'V13' or k[2] != 0.0, k[1], k[2], -k[3]))
    for key in keys:
        R = [r for r in rows if (r['mode'], r['policy'], r['L'], r['v'], r['tag']) == key]
        n = len(R)
        comp = sum(r['completed'] for r in R)
        st = [r for r in R if not r['completed']]
        buckets = Counter('launch 0-3 s' if r['stop_t'] <= 3.0 else ('3-6 s' if r['stop_t'] <= 6.0 else 'after 6 s') for r in st)
        reasons = Counter(r['stop'] for r in st)
        done = [r for r in R if r['completed']]
        lo, hi = wilson(comp, n)
        d = {'mode': key[0], 'policy': key[1], 'L': key[2], 'v': key[3], 'tag': key[4], 'n': n, 'completed': comp, 'ci95': [lo, hi],
             'target_jump': {'attempts_with_jump': sum(1 for r in R if r['jumps']), 'first_t_med': med([r['jump_first_t'] for r in R]),
                             'first_deg_med': med([r['jump_first_deg'] for r in R])},
             'sim_damage_flags': {'impact_over_3bw': sum(1 for r in R if r['impact_over3bw_t'] is not None), 'impact_first_t_med': med([r['impact_over3bw_t'] for r in R]),
                                  'impact_max_bw_med': med([r['impact_max_bw'] for r in R]), 'joint_overspeed_1p3': sum(1 for r in R if r['overspeed_1p3_t'] is not None)},
             'by_floor': {g: f"{sum(r['completed'] for r in R if r['grip'] == g)}/{sum(1 for r in R if r['grip'] == g)}" for g in GRIPS},
             'stop_time_buckets': dict(buckets), 'stop_reasons': dict(reasons), 'stop_t_med': med([r['stop_t'] for r in st]),
             'first3': {'pitch_max_med': med([r['first3']['pitch_max'] for r in R]), 'pitch_max_p95': pct([r['first3']['pitch_max'] for r in R], 95),
                        'pitch_min_p05': pct([r['first3']['pitch_min'] for r in R], 5), 'roll_abs_max_med': med([r['first3']['roll_abs_max'] for r in R]),
                        'roll_abs_max_p95': pct([r['first3']['roll_abs_max'] for r in R], 95), 'rate_fwd_max_med': med([r['first3']['rate_fwd_max'] for r in R]),
                        'rate_fwd_max_p95': pct([r['first3']['rate_fwd_max'] for r in R], 95), 'tilt_max_med': med([r['first3']['tilt_max'] for r in R]),
                        'tilt_max_p95': pct([r['first3']['tilt_max'] for r in R], 95), 'tilt_over_15_in_3s': sum(1 for r in R if r['first3']['tilt_max'] > 15.0),
                        't_first_step_med': med([r['t_first_step'] for r in R]), 't_useful_med': med([r['t_useful_step'] for r in R]),
                        'no_useful_step': sum(1 for r in R if r['t_useful_step'] is None), 'dist_3s_mm_med': med([r['first3']['dist_3s_mm'] for r in R])},
             'full_completed_only': {'n': len(done), 'speed_mps_med': med([r['speed_mps'] for r in done]), 'cmd_mps': key[3], 'dist_m_med': med([r['dist_m'] for r in done]),
                                     'head_end_abs_med_deg': med([abs(r['head_end_deg']) for r in done]), 'head_max_p95_deg': pct([r['head_max_deg'] for r in done], 95),
                                     'lat_end_abs_med_mm': 1000 * (med([abs(r['lat_end_m']) for r in done]) or 0), 'lat_max_p95_mm': 1000 * (pct([r['lat_max_m'] for r in done], 95) or 0),
                                     'tilt_max_med': med([r['full']['tilt_max'] for r in done])},
             'all_attempts': {'toe_apex_right_mm': med([r['toe_apex_mm'][0] for r in R]), 'toe_apex_left_mm': med([r['toe_apex_mm'][1] for r in R]),
                              'ankle_lift_right_mm': med([r['ankle_lift_mean_mm'][0] for r in R]), 'ankle_lift_left_mm': med([r['ankle_lift_mean_mm'][1] for r in R]),
                              'step_len_mm': med([r['step_len_med_mm'] for r in R]), 'dist_m_med': med([r['dist_m'] for r in R])}}
        A2 = [r['ankle'] for r in R if r.get('ankle')]
        if A2:
            d['ankle'] = {}
            for side in ('left', 'right'):
                X = [a[side] for a in A2 if side in a]
                if not X:
                    continue
                d['ankle'][side] = {'interval_deg': X[0]['interval_deg'],
                                    'commanded_min_max_deg': [min(x['commanded_min_max_deg'][0] for x in X), max(x['commanded_min_max_deg'][1] for x in X)],
                                    'achieved_min_max_deg': [min(x['achieved_min_max_deg'][0] for x in X), max(x['achieved_min_max_deg'][1] for x in X)],
                                    'unconstrained_min_max_deg': [min(x['unconstrained_min_max_deg'][0] for x in X), max(x['unconstrained_min_max_deg'][1] for x in X)],
                                    'closest_to_lower_deg': {'commanded': min(x['closest_to_lower_deg']['commanded'] for x in X),
                                                             'achieved': min(x['closest_to_lower_deg']['achieved'] for x in X)},
                                    'closest_to_upper_deg': {'commanded': min(x['closest_to_upper_deg']['commanded'] for x in X),
                                                             'achieved': min(x['closest_to_upper_deg']['achieved'] for x in X)},
                                    'unconstrained_tick_share_beyond': {
                                        'lower': sum(x['unconstrained_ticks_beyond']['lower'] for x in X) / max(sum(x['unconstrained_ticks_beyond']['ticks'] for x in X), 1),
                                        'upper': sum(x['unconstrained_ticks_beyond']['upper'] for x in X) / max(sum(x['unconstrained_ticks_beyond']['ticks'] for x in X), 1)},
                                    'attempts_unconstrained_beyond': sum(1 for x in X if x['unconstrained_ticks_beyond']['lower'] + x['unconstrained_ticks_beyond']['upper'] > 0),
                                    'attempts_achieved_beyond': sum(1 for x in X if x['achieved_ticks_beyond']['lower'] + x['achieved_ticks_beyond']['upper'] > 0),
                                    'attempts': len(X)}
        out['|'.join(map(str, key))] = d
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0.0, c - h), min(1.0, c + h)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, default=50)
    ap.add_argument('--workers', type=int, default=9)
    ap.add_argument('--out', default=None)
    ap.add_argument('--ankle-dir', default=None, help='folder with the two ankle_clearance_*.json files from the Pi: apply the measured ankle intervals')
    ap.add_argument('--ankle-files', nargs=2, default=None, metavar=('LEFT_JSON', 'RIGHT_JSON'))
    a = ap.parse_args()
    ankle = None
    if a.ankle_dir or a.ankle_files:
        import ankle21
        lf, rf = a.ankle_files if a.ankle_files else ankle21.latest_files(a.ankle_dir)
        if lf is None:
            raise SystemExit(f'no ankle_clearance_left_id5_*.json / right_id1_*.json in {a.ankle_dir}')
        ankle = {str(k): list(v) for k, v in ankle21.load_intervals(lf, rf).items()}
        print(f'[pieval21] measured ankle intervals from {lf} and {rf}: ' + ', '.join(f"{('left' if int(k) == 3 else 'right')} [{math.degrees(v[0]):+.2f}, {math.degrees(v[1]):+.2f}] deg" for k, v in ankle.items()), flush=True)
    if a.out is None:
        a.out = str(EXP / 'results' / ('pieval21_ankle' if ankle else 'pieval21'))
    import multiprocessing as mp
    outd = Path(a.out)
    outd.mkdir(parents=True, exist_ok=True)
    T = tasks(a.seeds, ankle)
    print(f'[pieval21] {len(T)} episodes ({len(conditions())} conditions x {len(T) // len(conditions())} starts) on {a.workers} workers', flush=True)
    t0 = time.time()
    rows = []
    with mp.get_context('spawn').Pool(a.workers, maxtasksperchild=60) as p:
        for i, r in enumerate(p.imap_unordered(run, T, chunksize=2)):
            rows.append(r)
            if (i + 1) % 200 == 0:
                print(f'  {i + 1}/{len(T)} {(time.time() - t0) / 60:.1f} min', flush=True)
    (outd / 'rows.json').write_text(json.dumps(rows, default=float))
    S = summarize(rows)
    (outd / 'summary.json').write_text(json.dumps({'summary': S, 'pi': PI, 'seed0': SEED0, 'seeds': a.seeds, 'kg': KG, 'seconds': SECONDS, 'grips': GRIPS,
                                                   'policies': POLICIES, 'ankle_intervals_rad': ankle, 'wall_min': round((time.time() - t0) / 60, 1)}, indent=1, default=float))
    F = lambda x, nd=0: '-' if x is None else f'{x:.{nd}f}'
    for k, d in S.items():
        f, A = d['first3'], d['all_attempts']
        print(f"{k:58s} {d['completed']:3d}/{d['n']} stops {d['stop_time_buckets']} {d['stop_reasons']} jump {d['target_jump']['attempts_with_jump']} dmg>3BW {d['sim_damage_flags']['impact_over_3bw']} | 3s pitch "
              f"{F(f['pitch_max_med'], 1)}/{F(f['pitch_max_p95'], 1)} tilt {F(f['tilt_max_med'], 1)}/{F(f['tilt_max_p95'], 1)} useful {F(f['t_useful_med'], 2)} d3 {F(f['dist_3s_mm_med'])} | "
              f"apex R/L {F(A['toe_apex_right_mm'])}/{F(A['toe_apex_left_mm'])} step {F(A['step_len_mm'])}", flush=True)
    print(f'wall {(time.time() - t0) / 60:.1f} min')


if __name__ == '__main__':
    main()
