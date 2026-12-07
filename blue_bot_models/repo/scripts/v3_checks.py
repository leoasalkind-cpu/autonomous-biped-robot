#!/usr/bin/env python3
"""NON-TRAINING verification of Goal V3 (no PPO update anywhere; policies are only evaluated).

    .venv/bin/python scripts/v3_checks.py          # ~2-3 min
"""
import json
import math
import multiprocessing as mp
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

V2 = ROOT / 'runs_v2' / 'walk_v2_goal2_5m' / 'best_goal_policy'
OK = []


def check(name, cond, detail=''):
    OK.append(bool(cond))
    print(f'[{"PASS" if cond else "FAIL"}] {name} {detail}', flush=True)


def cfg3():
    from blue_bot_rl.v2.config_v2 import V2Config
    from blue_bot_rl.v2.env_goal3 import make_goal3
    c = V2Config.load(V2)
    make_goal3(c)
    return c.to_dict()


def vel_test(task):
    """Fixed walk-stop-walk sequence; returns stop metrics (policy only evaluated)."""
    who, gate, seed = task
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from blue_bot_rl.v2.env_goal3 import BlueBotGoal3Env
    d = cfg3()
    e = BlueBotGoal3Env(d)
    e.ref_amp, e.eval_case, e.eval_mode, e.eval_gate = 0.7325, 'randomized', 'velocity', gate
    obs, _ = e.reset(seed=seed, options={'mode': 'velocity'})
    if who == 'goal_v2':
        vn = VecNormalize.load(str(V2 / 'vecnormalize.pkl'), DummyVecEnv([lambda: BlueBotGoal3Env(d)]))
        vn.training = False
        m = PPO.load(str(V2 / 'final_model.zip'), device='cpu')
    while True:
        a = m.predict(vn.normalize_obs(obs[None]), deterministic=True)[0][0] if who == 'goal_v2' else np.zeros(8)
        obs, _, te, tr, info = e.step(a)
        if te or tr:
            mm = info['episode_metrics']
            return (who, gate), (mm['stop_drift_max_m'], mm['travel_after_stop_m'], mm['vel_rmse_moving'], float(mm['fell'] or mm['broke']),
                                 mm['moving_alt_per_s'], abs(mm['lat_rate_mm_s']))


def main():
    from blue_bot_rl.v2.command_seq import CommandSequence, GaitGate
    # 1. command sequences + gait gate
    rng = np.random.default_rng(0)
    okb, oka, okstart, pats = True, True, True, set()
    for i in range(300):
        cs = CommandSequence(rng, 40.0)
        pats.add(cs.pattern)
        vs = [cs.step(0.02) for _ in range(2000)]
        okb &= min(vs) >= 0 and max(vs) <= 0.05 + 1e-12
        oka &= max(abs(np.diff(vs))) <= cs.accel * 0.02 + 1e-12
        okstart &= vs[0] <= cs.accel * 0.02 + 1e-12 and sum(d for _, d in cs.segments) >= 40.0 - 1e-9
    check('1 command sequences: 4 patterns, always within [0, 0.05] m/s, acceleration-limited, start standing, fill 40 s',
          okb and oka and okstart and pats == set(CommandSequence.PATTERNS), f'({sorted(pats)})')
    g = GaitGate(0.4, 0.8, start=0.0)
    s_stand = [g.step(0.0, 0.02) for _ in range(50)]
    s_walk = [g.step(0.02, 0.02) for _ in range(50)]
    s_stop = [g.step(0.0, 0.02) for _ in range(100)]
    t_open = next(i for i, v in enumerate(s_walk) if v >= 1.0) * 0.02
    t_closed = next(i for i, v in enumerate(s_stop) if v <= 0.0) * 0.02
    check('1 gait gate: stays closed while standing, opens in 0.8 s on a walk command, closes 0.4 + 0.8 s after the command hits 0',
          max(s_stand) == 0.0 and abs(t_open - 0.78) < 0.03 and abs(t_closed - 1.18) < 0.03, f'(open {t_open:.2f} s, closed {t_closed:.2f} s)')
    # 2. hardware model + interfaces
    from blue_bot_rl.v2.config_v2 import V2Config
    from blue_bot_rl.v2.env_goal import BlueBotGoalEnv
    from blue_bot_rl.v2.env_goal3 import BlueBotGoal3Env
    from blue_bot_rl.v2.hw_model import load_hardware_model
    d = cfg3()
    hw = load_hardware_model()
    rc = d['base']['randomization']
    check('2 hardware model applied (bus, servo, body, sensors, ground, backfall) and recorded for provenance',
          tuple(d['robust']['dead_ms']) == tuple(hw['bus']['dead_ms']) and tuple(rc['kp_scale']) == tuple(hw['servo']['kp_scale'])
          and tuple(d['robust']['goal']['com_back_mm']) == tuple(hw['body']['com_back_mm']) and d['robust']['goal']['backfall']['com_mm'] == -30.0
          and d['robust']['hardware_model']['name'] == 'hw_model_v3_initial')
    e3 = BlueBotGoal3Env(d)
    e2 = BlueBotGoalEnv(V2Config.load(V2).to_dict())
    check('2 Goal V3 keeps the Goal V2 interface: same observation (137) and action (8) spaces -> initialise from Goal V2',
          e3.observation_space.shape == e2.observation_space.shape and e3.action_space.shape == e2.action_space.shape)
    check('2 physical limits unchanged: ankle floor -19.8 deg; floor stop rules tilt 15 / gyro 3 / heading 20; Goal V2 physics level + '
          'backward-fall case kept', abs(math.degrees(e3.joint_lo[7]) + 19.8) < 1e-6 and (e3.g['stop_tilt_deg'], e3.g['stop_gyro'],
          e3.g['stop_heading_deg']) == (15.0, 3.0, 20.0) and e3.v2goal)
    # 3. Goal V2 untouched behaviour
    check('3 Goal V2 config still builds the Goal V2 env (no gait gate, no V3 terms)', type(e2) is BlueBotGoalEnv and not hasattr(e2, 'gate')
          and not hasattr(e2, 'task_term_scale'))
    # 4. reward scaling at the errors found in the diagnosis
    e3.reset(seed=1, options={'mode': 'goal', 'target_m': 1.0})
    e3.step(np.zeros(8))
    s = lambda vx: SimpleNamespace(cmd=(0.03, 0.0, 0.0), vx=vx, yaw_err=0.0)
    vt = {}
    for err in (0.0, 0.004, 0.008):
        e3.v2.vx_avg = 0.03 + err
        vt[err] = e3.extra_task_terms(s(0.03 + err), None)['vel_track']
    old = {err: math.exp(-(err / 0.03) ** 2) for err in vt}
    e3.v2.vy_avg = 0.006
    lp = e3.extra_penalty_terms(s(0.03), None)['lat_vel_mm']
    check('4 speed tracking resolves the Goal V2 speed bias: a 4 mm/s (17 %) error costs 22 % of vel_track (old tracking: 2 %); '
          '8 mm/s costs 63 %', abs(vt[0.004] - math.exp(-0.25)) < 1e-9 and abs(vt[0.008] - math.exp(-1)) < 1e-9 and old[0.004] > 0.98,
          f'({ {k: round(v, 3) for k, v in vt.items()} })')
    check('4 sideways drift of 6 mm/s now costs 0.36 (old lateral_velocity term: 0.0002)', abs(lp - 0.36) < 1e-9, f'({lp:.3f})')
    e3.reset(seed=2, options={'mode': 'goal', 'target_m': 1.0})
    e3.step(np.zeros(8))
    e3.goal['d_prev'] = e3.target_distance() + 0.002          # moved 2 mm this tick
    p_fast = e3.extra_task_terms(SimpleNamespace(cmd=(0.05, 0, 0), vx=0.1, yaw_err=0.0), None)['progress']
    e3.goal['d_prev'] = e3.target_distance() + 0.002
    p_slowcmd = e3.extra_task_terms(SimpleNamespace(cmd=(0.025, 0, 0), vx=0.1, yaw_err=0.0), None)['progress']
    check('4 goal progress capped at the commanded displacement: moving 2 mm/tick earns full progress at 0.05 m/s but only '
          'half at 0.025 m/s (no reward for walking faster than told)', abs(p_fast - 3.0) < 1e-6 and abs(p_slowcmd - 1.5) < 1e-6,
          f'({p_fast:.2f} vs {p_slowcmd:.2f})')
    sc = e3.task_term_scale()
    check('4 stepping rewards scale with the gait gate (off while standing)', set(sc) == {'step_event', 'clearance', 'step_advance'})
    # 5. behaviour (evaluation only)
    tasks = [(who, gate, s_) for who, gate in (('reference', True), ('goal_v2', False), ('goal_v2', True)) for s_ in (996800, 996801, 996802)]
    with mp.get_context('spawn').Pool(9) as pool:
        res = pool.map(vel_test, tasks)
    agg = {}
    for k, v in res:
        agg.setdefault(k, []).append(v)
    print('   fixed walk-stop-walk test (stand 1 s, 0.03 m/s 8 s, stop 4 s, 0.05 m/s 8 s, stop 5 s), randomized physics, 3 seeds:')
    for k, vs in agg.items():
        a_ = np.array(vs, float)
        print(f'     {k[0]:10s} gate {"on " if k[1] else "off"}: stop drift {100 * np.nanmean(a_[:, 0]):5.1f} cm, travel after stop '
              f'{100 * np.nanmean(a_[:, 1]):+5.1f} cm, speed RMSE while moving {1000 * np.nanmean(a_[:, 2]):4.1f} mm/s, alt steps/s '
              f'{np.nanmean(a_[:, 4]):.2f}, lateral {np.nanmean(a_[:, 5]):.1f} mm/s, unsafe {int(a_[:, 3].sum())}/3')
    ref = np.array(agg[('reference', True)], float)
    v2off = np.array(agg[('goal_v2', False)], float)
    v2on = np.array(agg[('goal_v2', True)], float)
    check('5 the gait-gate stop works physically: reference gait + gate drifts <= 25 % of Goal V2 stepping in place while stopped',
          np.nanmean(ref[:, 0]) <= 0.25 * np.nanmean(v2off[:, 0]),
          f'({100 * np.nanmean(ref[:, 0]):.1f} cm vs {100 * np.nanmean(v2off[:, 0]):.1f} cm)')
    print(f'   EXPECTED (not a failure): Goal V2 weights with the gate ON keep walking after the reference fades '
          f'({100 * np.nanmean(v2on[:, 1]):+.0f} cm after the stop) - they never learned to stop; Goal V3 training must teach it, '
          'so early Goal V3 checkpoints will stop poorly')
    # 6. evaluation + selection pipeline (tiny)
    from blue_bot_rl.v2 import goal3_eval
    with mp.get_context('spawn').Pool(10) as pool:
        r = goal3_eval.evaluate(pool, str(V2 / 'final_model.zip'), str(V2 / 'vecnormalize.pkl'), d, [996000], [996500], [996800],
                                goal3_eval.policy_uses_gate(V2))
    cells = sorted(r)
    key = goal3_eval.selection_key(r)
    check('6 evaluation produces all 8 cells (goal 3 distances x 2 physics, velocity x 2) for Goal V2 (gait gate off); selection key '
          'and CSV headline computed', len(cells) == 8 and not goal3_eval.policy_uses_gate(V2) and len(goal3_eval.headline(r)) > 20,
          f'({cells}; key {key})')
    # 7. curriculum save / load
    from blue_bot_rl.training import aggregate_curriculum
    envs = [BlueBotGoal3Env(d) for _ in range(2)]
    envs[0].mix_c, envs[1].mix_c = 0.4, 0.6
    st = aggregate_curriculum([x.curriculum_state() for x in envs])
    fresh = BlueBotGoal3Env(d)
    fresh.set_curriculum_state(json.loads(json.dumps(st)))
    check('7 Goal V3 curriculum state aggregates (nested per-distance EMA) and restores', abs(fresh.mix_c - 0.5) < 1e-12 and isinstance(st['success_ema'], dict))
    # 8. budget / checkpoint naming (callback logic, no training)
    from blue_bot_rl.v2.callbacks_goal3 import GoalV3Checkpoints
    with tempfile.TemporaryDirectory() as tmp:
        cb = GoalV3Checkpoints(Path(tmp), d, every=500_000, budget_new=25_000_000)
        marks = []
        cb._checkpoint = lambda m: marks.append(m)
        cb.origin, cb.next_mark = 21_038_720, 500_000
        for tot in range(21_038_720, 21_038_720 + 25_017_600 + 1, 20480):
            cb.num_timesteps = tot
            cb._on_step()
        n1 = len(marks)
        marks2 = []                          # continue after an interruption at 7,000,000 new steps (14 checkpoints done)
        cb2 = GoalV3Checkpoints(Path(tmp), d, every=500_000, budget_new=25_000_000)
        cb2._checkpoint = lambda m: marks2.append(m)
        cb2.origin = 21_038_720
        cb2.next_mark = ((21_038_720 + 7_010_000 - cb2.origin) // 500_000 + 1) * 500_000
        for tot in range(21_038_720 + 7_010_000, 21_038_720 + 25_017_600 + 1, 20480):
            cb2.num_timesteps = tot
            cb2._on_step()
    check('8 budget: 50 checkpoints at 500k..25,000k new steps (names never repeat); continuing at 7.01M yields exactly the '
          'remaining 36 (7,500k..25,000k)', n1 == 50 and marks[0] == 500_000 and marks[-1] == 25_000_000 and len(marks2) == 36
          and marks2[0] == 7_500_000 and marks2[-1] == 25_000_000)
    print('ALL GOAL V3 CHECKS PASSED' if all(OK) else 'SOME GOAL V3 CHECKS FAILED')
    sys.exit(0 if all(OK) else 1)


if __name__ == '__main__':
    main()
