"""V05 evaluation (SIMULATION ONLY). V04's evaluator (v04_eval: 13 cells, identical seeds for every policy, the
physics-rate touchdown monitor) + a WALKING TARGET per episode + actuator / speed-tracking measurements.

WALKING TARGET (goal cells): the open-loop goal controller's cruise speed v_max. V04 (and Goal V2, Juan, the deployed Pi
controller) use v_max 0.05 m/s with 0.01 m/s^2 ramps = 5 s to cruise. A target v uses accel = decel = 0.01 x v / 0.05,
i.e. the SAME 5 s ramps (the profile is time-scaled; the controller commands 1 m in 24.3 s at 0.05, 19.8 s at 0.065,
16.9 s at 0.08 = ideal_1m_s). The controller is replaced right after the reset (no step taken yet; the observed command is 0 then).
The 'sequence' cell is Goal V3's fixed stand-walk-stop-walk test (0 / 0.03 / 0 / 0.05 / 0 m/s); it does not depend on
the target, so it is evaluated at the base target only (results are reported per target; 'all cells' at a raised
target means the 12 goal cells).

Extra per-episode measurements:
  cruise_mps        mean cycle-averaged forward speed while the command is >= 95 % of the target (after 3 s)
  cruise_ratio      cruise_mps / target (speed-tracking ratio)
  sat_frac          share of servo torque samples clipped by the torque-speed limit (all 8 servos, physics rate)
  speed_ratio_p99   99th percentile over control steps of the peak |joint speed| / no-load speed (randomised per servo)
  tau_ratio_p99     99th percentile over control steps of the peak |torque| / stall torque
  overload_s        seconds with any servo above 80 % of stall (the env's overload threshold)
"""
import math
import sys
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(ROOT), str(ROOT / 'juan_imitation'), str(ROOT / 'ss10m_exp'), str(ROOT / 'v03_balance_juan'),
          str(ROOT / 'v04_impact_robust'), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import ss_eval as E  # noqa: E402
import v04_eval as W  # noqa: E402

CELLS = W.CELLS
GOAL_CELLS = [c for c in CELLS if CELLS[c][3] == 'goal']
BASE_V = 0.05
# NEW seed sets, disjoint from all earlier sets (SS10M 1.7-1.9M, V03 2.1-2.6M, V04 diag 2.70-2.71M,
# V04_DEV 3.10M, V04_SELECT 3.30M, V04_FINAL 3.60M - the V04 locked set is NOT reused anywhere in V05)
SEEDS = {'V05_PROBE': 4_000_000, 'V05_DEV': 4_100_000, 'V05_SELECT': 4_300_000, 'V05_FINAL': 4_600_000}
_ACT = {}


def seed_set(name, n):
    base = SEEDS[name]
    if not 0 < n <= 1000:
        raise ValueError(n)
    return {c: list(range(base + 1000 * i, base + 1000 * i + n)) for i, c in enumerate(CELLS)}


def accel_for(v):
    return 0.01 * v / BASE_V


def ideal_1m_s(v, dt=0.02):
    """time the goal controller itself needs to command 1 m at target v (~ 1 / v + 5 s minus the braking overlap)."""
    from blue_bot_rl.v2.env_goal import GOAL_DEFAULTS, GoalController
    gc, t = GoalController({**GOAL_DEFAULTS, 'v_max': v, 'accel': accel_for(v), 'decel': accel_for(v)}, 1.0), 0.0
    while gc.est < 0.998 and t < 120.0:
        gc.step(dt)
        t += dt
    return t


def set_target(env, v):
    """replace the goal controller with cruise v (same 5 s ramps); call right after the reset, before the first step."""
    from blue_bot_rl.v2.env_goal import GoalController
    a = accel_for(v)
    env.ctrl = GoalController({**env.g, 'v_max': float(v), 'accel': a, 'decel': a}, env.goal['D'])


def _attach_act(env, target):
    st = {'sat': 0, 'n': 0, 'spd': [], 'tau': [], 'over': 0, 'cruise': [], 'target': target, 'dt': float(env.dt)}
    act, step, fs, nu = env._actuate, env.step, env.frame_skip, env.nu

    def actuate(a):
        out = act(a)
        st['sat'] += int(out.saturated)
        st['n'] += fs * nu
        st['spd'].append(float(out.peak_speed_ratio))
        r = float(np.max(out.peak_tau / env.servo.stall))
        st['tau'].append(r)
        st['over'] += int(r > 0.8)
        return out

    def step_(a):
        res = step(a)
        if 'goal_metrics' in res[4] or ((res[2] or res[3]) and 'episode_metrics' in res[4]):
            st['end'] = dict(res[4].get('episode_metrics', {}))
        if target and env.episode.t > 3.0 and float(env.command.vec[0]) >= 0.95 * target:
            st['cruise'].append(float(env.v2.vx_avg))
        return res
    env._actuate, env.step = actuate, step_
    _ACT['st'] = st


_W_ATTACH = W._attach


def _attach_v05(env):
    """installed as v04_eval._attach (called on the freshly reset env inside v04_eval.run_episode, after v03_eval's make)."""
    t = _ACT['task']
    v = t.get('vmax')
    if t['task'] == 'goal' and v is not None and abs(v - BASE_V) > 1e-12:
        set_target(env, v)
    _attach_act(env, (v or BASE_V) if t['task'] == 'goal' else None)
    _W_ATTACH(env)


def run_episode(task):
    """v04_eval.run_episode + target + actuator spy. task['vmax']: walking target (None = the env's own 0.05 profile)."""
    v = task.get('vmax')
    _ACT['task'], _ACT['st'] = task, None
    W._attach = _attach_v05
    try:
        row = W.run_episode(task)
    finally:
        W._attach = _W_ATTACH
    st = _ACT['st']
    end = st.get('end', {})
    lat = float(end.get('lateral_disp_m', float('nan')))
    fwd = float(end.get('forward_disp_m', float('nan')))
    tgt = (v or BASE_V) if task['task'] == 'goal' else float('nan')
    cr = float(np.mean(st['cruise'])) if st['cruise'] else float('nan')
    row.update({'vmax': tgt, 'broke': float(row.get('stop') == 'broke'), 'cruise_mps': cr, 'cruise_ratio': cr / tgt if np.isfinite(cr) else float('nan'),
                'sat_frac': st['sat'] / max(st['n'], 1), 'speed_ratio_p99': float(np.percentile(st['spd'], 99)) if st['spd'] else float('nan'),
                'tau_ratio_p99': float(np.percentile(st['tau'], 99)) if st['tau'] else float('nan'),
                'overload_s': st['over'] * st['dt'], 'lateral_m': lat, 'abs_lateral_m': abs(lat), 'overshoot_m': fwd - 1.0,
                'final_dist_m': float(end.get('final_distance_m', float('nan')))})
    return row


def evaluate(policies, seeds, pool, targets=(BASE_V,), cells=None, seconds_goal=32.0, seconds_seq=27.0):
    """policies {name: (pol, ref)} -> {target: {name: {cell: [rows]}}}; identical (cell, seed) episodes for every policy and
    target; the sequence cell only at the base target."""
    cells = cells or list(seeds)
    tasks = []
    for v in targets:
        for n, spec in policies.items():
            pol, ref = spec[0], spec[1]
            for c in cells:
                case, mass, stress, kind = CELLS[c]
                if kind == 'sequence' and abs(v - BASE_V) > 1e-12:
                    continue
                for s in seeds[c]:
                    tasks.append(dict(tag=n, policy=pol, ref=ref, arch='base', case=case, mass=mass, stress=stress, task=kind, seed=s, cell=c,
                                      target=1.0, vmax=float(v), seconds=seconds_seq if kind == 'sequence' else seconds_goal))
    rows = pool.map(run_episode, tasks, chunksize=1)
    out = {}
    for v in targets:
        key = tkey(v)
        out[key] = {n: {c: sorted([r for r in rows if r['tag'] == n and r['cell'] == c and _same_target(r, v, c)], key=lambda r: r['seed'])
                        for c in cells if not (CELLS[c][3] == 'sequence' and abs(v - BASE_V) > 1e-12)} for n in policies}
    return out


def tkey(v):
    return f'{v:.3f}'


def _same_target(r, v, c):
    return CELLS[c][3] == 'sequence' or abs(r['vmax'] - v) < 1e-9


def summarize(res_t):
    """{target: {name: summary}}: v04_eval.summarize + speed / actuator aggregates (goal cells)."""
    out = {}
    for key, res in res_t.items():
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='Mean of empty slice', category=RuntimeWarning)
            S = W.summarize({n: {c: [{k: x for k, x in r.items()} for r in rows] for c, rows in by.items()} for n, by in res.items()})
            for n, by in res.items():
                goal = [r for c, rows in by.items() if CELLS[c][3] == 'goal' for r in rows]
                m = lambda k: float(np.nanmean([r[k] for r in goal])) if goal else float('nan')
                S[n].update({'vmax': float(key), 'cruise_mps': m('cruise_mps'), 'cruise_ratio': m('cruise_ratio'), 'sat_frac': m('sat_frac'),
                             'speed_ratio_p99': m('speed_ratio_p99'), 'tau_ratio_p99': m('tau_ratio_p99'),
                             'unsafe_goal': m('unsafe'), 'ideal_1m_s': ideal_1m_s(float(key))})
                if 'unsafe_sequence' not in S[n] or not np.isfinite(S[n].get('unsafe_sequence', float('nan'))):
                    S[n]['unsafe_sequence'] = float('nan')
        out[key] = S
    return out


def paired(res, a, b, key='unsafe', cells=None):
    return W.paired(res, a, b, key=key, cells=cells)


def paired_cross(res_a, a, res_b, b, key, cells=None):
    """CI of (a at one target - b at another) on identical (cell, seed) episodes (e.g. V05 at 0.065 vs V04-A at 0.05)."""
    d = []
    for c in (cells or [c for c in res_a[a] if c in res_b[b]]):
        ra, rb = {r['seed']: r for r in res_a[a][c]}, {r['seed']: r for r in res_b[b][c]}
        d += [float(ra[s][key]) - float(rb[s][key]) for s in ra if s in rb and np.isfinite(ra[s][key]) and np.isfinite(rb[s][key])]
    d = np.array(d, float)
    if d.size < 2:
        return {'mean': float('nan'), 'lo': float('nan'), 'hi': float('nan'), 'n': int(d.size)}
    h = 1.96 * d.std(ddof=1) / math.sqrt(d.size)
    return {'mean': float(d.mean()), 'lo': float(d.mean() - h), 'hi': float(d.mean() + h), 'n': int(d.size)}


def v05_score(s_base, s_tgt):
    """RANKING ONLY (guards / gates use explicit thresholds). Safety at BOTH targets (V04's score at each, which already
    weighs unsafe x4, worst cell, stiff/slow, late, hard landings, 3 BW stops, startup, 1 m success, time) + a speed term:
    3 x 1 m success at the raised target and 0.05 per second saved on the 1 m time there."""
    t1 = s_tgt['time_to_1m_s'] if np.isfinite(s_tgt['time_to_1m_s']) else 40.0
    return W.v04_score(s_base) + W.v04_score(s_tgt) + 3.0 * s_tgt['reached_1m'] - 0.05 * t1


STIFFSLOW_CELLS = ['stiff_slow', 'stiff_only', 'slow_only']


def promotion_decision(x_b, x_t, p_b, ci):
    """V05 promotion on the LOCKED set. Fixed thresholds; never relaxed to pass.
    x_b / x_t: candidate summary at 0.05 / at its target; p_b: V04-A 500K at 0.05 (today's robot); ci: paired 95 % CIs on
    identical episodes (see v05_post.paired_set). 'Not credibly worse' = CI lower bound <= 0 (no statistically credible
    deterioration) AND mean <= +0.02 AND CI upper <= +0.05 (the plausible worst case is bounded)."""
    def not_worse(d, mean_max=0.02, hi_max=0.05):
        return d['lo'] <= 0.0 and d['mean'] <= mean_max and d['hi'] <= hi_max
    t1 = lambda s: s['time_to_1m_s'] if np.isfinite(s['time_to_1m_s']) else float('inf')
    c = {
        # safety: no statistically credible deterioration vs V04-A and Goal V2
        'unsafe at 0.05 not credibly worse than V04-A at 0.05 (original-target robustness kept)': not_worse(ci['b_vs_v04a_b']),
        'unsafe at target not credibly worse than V04-A at 0.05 (goal cells)': not_worse(ci['t_vs_v04a_b']),
        'unsafe at target not credibly worse than Goal V2 at 0.05 (goal cells)': not_worse(ci['t_vs_v2_b']),
        'stiff/slow servo cells at target: CI lower <= 0 and mean <= +0.05 vs V04-A at 0.05': ci['t_ss_vs_v04a_b']['lo'] <= 0.0 and ci['t_ss_vs_v04a_b']['mean'] <= 0.05,
        '3 BW stops <= 0.02 of episodes at both targets': max(x_b['broke_rate'], x_t['broke_rate']) <= 0.02,
        'hard landings (> 2.5 BW) <= 1.0 % of touchdowns at both targets': max(x_b['hard25_per_td'], x_t['hard25_per_td']) <= 0.010,
        'hard landings at target <= V04-A at 0.05 + 0.3 % of touchdowns': x_t['hard25_per_td'] <= p_b['hard25_per_td'] + 0.003,
        'startup failures <= V04-A at 0.05 + 0.02 (both targets)': max(x_b['unsafe_early'], x_t['unsafe_early']) <= p_b['unsafe_early'] + 0.02,
        'late-walking failures <= V04-A at 0.05 + 0.02 (both targets)': max(x_b['unsafe_late'], x_t['unsafe_late']) <= p_b['unsafe_late'] + 0.02,
        'actuators at target: torque-clipped <= 0.5 %, p99 joint speed <= 90 % of no-load': x_t['sat_frac'] <= 0.005 and x_t['speed_ratio_p99'] <= 0.90,
        # still a proper walk
        'first-step success at target >= V04-A - 0.05': x_t['first_step_success'] >= p_b['first_step_success'] - 0.05,
        'cadence at target >= 0.8 x V04-A': x_t['cadence_steps_s'] >= 0.8 * p_b['cadence_steps_s'],
    }
    imp = {
        'speed: cruise at target >= 1.15 x V04-A cruise at 0.05 and paired CI lower > 0':
            x_t['cruise_mps'] >= 1.15 * p_b['cruise_mps'] and ci['t_cruise_vs_v04a_b']['lo'] > 0.0,
        '1 m: success at target - V04-A at 0.05 >= +0.05 and paired CI lower > 0':
            ci['t_reached_vs_v04a_b']['mean'] >= 0.05 and ci['t_reached_vs_v04a_b']['lo'] > 0.0,
        '1 m time at target <= 0.85 x V04-A with success >= V04-A - 0.03':
            t1(x_t) <= 0.85 * t1(p_b) and x_t['reached_1m'] >= p_b['reached_1m'] - 0.03,
    }
    c['meaningful improvement (speed OR 1 m success OR 1 m time)'] = any(imp.values())
    return all(c.values()), c, imp
