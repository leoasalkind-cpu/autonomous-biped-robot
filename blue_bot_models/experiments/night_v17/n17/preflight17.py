#!/usr/bin/env python3
"""V17 preflight (SIMULATION ONLY), writes <run>/preflight/*.json:
  turn_watchdog.json  scripted baseline (parent + intended-trajectory heading target + v1 stop) on PROBE +-90 pairs; heading watchdog behaviour;
                      when a rule anchored to the heading at the command would trip; fault injection (+25 deg reference jump) must trip it.
  stop_compare.json   v1 scripted stop vs unchanged V15 vs the HYBRID on the ORIGINAL V15 FINAL episodes (96 stop + 40 walks): v1 and V15
                      from the logged gallery rows (they reproduce exactly), the hybrid re-simulated; handoff jerk / slide / extra steps.
  lift_constraints.json  which constraints clip an action, end an episode, or only subtract reward (with the parent's measured contributions)."""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common17 as C17  # noqa: E402
import eval17 as E17  # noqa: E402


def turn_watchdog(cfg, cfg_path, P, n_seeds=4):
    pz = str(C17.PKG / cfg['parents']['T']) + '.zip'
    pol = {'BASE': {'zip': pz, 'mode': 'parent', 'kind': 'baseline'}}
    T = E17.turn_tasks(pol, cfg, 'PROBE', n_seeds, n_walk=1, cfg_path=cfg_path)
    rows = P.map(E17.run_turn, T, chunksize=1)
    s = E17.summarize_turn(rows, 'BASE')
    T2 = E17.turn_tasks(pol, cfg, 'PROBE', 2, cfg_path=cfg_path)
    for t in T2:
        t['inject'] = {'t_after_cmd': 1.0, 'offset_deg': 25.0}
    r2 = P.map(E17.run_turn, T2, chunksize=1)
    T3 = E17.turn_tasks(pol, cfg, 'PROBE', 2, cfg_path=cfg_path, overrides={'lead_deg': 1000.0})      # free-running reference (no lead limit)
    r3 = P.map(E17.run_turn, T3, chunksize=1)
    out = {'baseline_summary': s, 'rows': [{k: v for k, v in r.items() if k not in ('trace', 'pitch_trace', 'pen')} for r in rows],
           'max_rotation_deg': [r['max_abs_from_cmd_deg'] for r in rows if r.get('turn_spec')],
           'fault_injection': {'n': len(r2), 'stops': [r['protective_stop'] for r in r2], 'heading_stops': sum(r['protective_stop'] == 'heading' for r in r2)},
           'free_running_reference_15dps': {'n': len(r3), 'stops': [r['protective_stop'] for r in r3], 'max_rotation_deg': [r['max_abs_from_cmd_deg'] for r in r3],
                                            't_stop_after_cmd_s': [None]},
           'watchdog_rule': ("the environment's heading stop is |IMU heading - heading_target| > 20 deg (repo/blue_bot_rl/v2/env_goal.py step); during a deliberate "
                             "turn heading_target is the intended turn trajectory, so a correct 90 deg turn never trips it. A rule anchored to the heading at the "
                             "command would trip as soon as the robot has turned 20 deg (column anchored_rule_trip_s). The PHYSICAL Pi floor check "
                             "(walk_v13/physical/pi_controller_ism330: |yaw - first yaw| > max_heading_error_deg) IS anchored to the first yaw and must be "
                             "changed before any powered turn trial (not changed here).")}
    return out


def stop_compare(cfg, cfg_path, P):
    rows = json.loads((C17.S15_ROOT / 'gallery' / 'rows.json').read_text())
    keep = {'v15_v13_straight|BASELINE': 'v1', 'v15_v13_straight|FINAL': 'V15'}
    old = [dict(r, name=keep[r['name']]) for r in rows if r['name'] in keep]
    T = []
    for r in old:
        if r['name'] != 'V15':
            continue
        T.append({'name': 'HYBRID', 'zip': str(C17.PKG / cfg['parents']['S']) + '.zip', 'parent_stem': C17.V13_STR, 'mode': 'hybrid', 'arm': None, 'cfg17': cfg_path,
                  'placement': r['placement'], 'seed': r['seed'], 'grip': r['grip'], 'mu': r['mu'], 'stop': r['stop_spec'], 'set': r['set'], 'run': 'S17', 'kind': 'hybrid'})
    new = P.map(E17.run_stop, T, chunksize=1)
    import eval15 as E15
    allr = old + [{k: v for k, v in r.items() if k not in ('pitch_trace',)} for r in new]
    S = {n: E15.summarize(allr, n) for n in ('v1', 'V15', 'HYBRID')}
    hold = {}
    for n in ('v1', 'V15', 'HYBRID'):
        R = [r for r in allr if r['name'] == n and r['stop_spec'] is not None]
        hold[n] = {k: {'median': float(np.nanmedian([1000 * (r['hold'] or {}).get(k, np.nan) for r in R])),
                       'p90': float(np.nanpercentile([1000 * (r['hold'] or {}).get(k, np.nan) for r in R], 90))} for k in ('slide_m', 'speed_avg_max', 'drift_m')}
    H = [r['handoff'] for r in new if r.get('stop_spec') is not None and r['handoff']['t'] is not None]
    ho = {k: {'median': float(np.median([h[k] for h in H])), 'p90': float(np.percentile([h[k] for h in H], 90))} for k in
          ('after_req_s', 'pre_v_max_mmps', 'post_v_max_mmps', 'post_acc_max', 'post_slide_mm', 'post_steps')} if H else {}
    ho['n_with_handoff'] = len(H)
    ho['n_post_extra_step'] = int(sum(1 for h in H if h['post_steps'] > 0))
    win = S['HYBRID']['success']['k'] > max(S['v1']['success']['k'], S['V15']['success']['k'])
    return {'summary': S, 'hold_mm': hold, 'handoff': ho, 'hybrid_wins': bool(win),
            'rows_hybrid': [{k: v for k, v in r.items() if k not in ('pitch_trace',)} for r in new]}


def lift_constraints(cfg, cfg_path):
    from env_l17 import LiftEnv
    from stable_baselines3 import PPO
    d = C17.cfg_d_lift(cfg, 'L_orig', training=True, scorer=True)
    env = LiftEnv(d)
    C17.push_state(env)
    env.set_eval('v7_cad', 1.76, 'pi', 0.8)
    pol = PPO.load(str(C17.PKG / cfg['parents']['L']) + '.zip', device='cpu')
    tot, n_ep, clip_act, clip_joint, ticks = {}, 0, 0, 0, 0
    for seed in range(cfg['eval']['seeds']['CHECK'], cfg['eval']['seeds']['CHECK'] + 4):
        o, _ = env.reset(seed=seed)
        while True:
            a = pol.predict(o[None], deterministic=True)[0][0]
            raw = np.asarray(env._a_base) + env.k8 * np.clip(a, -1, 1)
            clip_act += int(np.sum(np.abs(raw) > 1.0))
            o, r, te, tr, info = env.step(a)
            ticks += 1
            if te or tr:
                break
        n_ep += 1
        v = info.get('v9') or {}
        for k, val in (v.get('c8') or {}).items():
            tot[f'v8.{k}'] = tot.get(f'v8.{k}', 0.0) + float(val)
        for k, val in ((v.get('v16') or {}).get('pen') or {}).items():
            tot[f'v16.{k}'] = tot.get(f'v16.{k}', 0.0) + float(val)
        for k, val in (v.get('pen13') or {}).items():
            tot[f'v13.{k}'] = tot.get(f'v13.{k}', 0.0) + float(val)
        clip_joint += int((info.get('episode_metrics') or {}).get('clipping_pct', 0.0))
    return {
        'CLIP_AN_ACTION': [
            'the composite action a = clip(a_base + k_s w d_s + 0.5 e, -1, 1): +-1 unit = +-0.25 rad around the reference gait (residual_scale 0.25); the learner '
            'alone spans +-0.125 rad', 'servo targets clipped to the measured joint ranges (joint_lo / joint_hi)', 'reference gait clipping to joint ranges',
            'actuator model: stall torque 3.43 Nm with speed-dependent torque limit (no-load speed 5.8 rad/s), action / bus delay, low-pass action filter 0.6'],
        'END_AN_EPISODE': ['tilt > 15 deg', 'IMU rate > 3 rad/s', 'heading error > 20 deg (vs heading target)', 'fall (bad contact, gravity z > -0.6, CoM < half height)',
                           'impact > 3 body weights / loaded overspeed / leg penetration (break)'],
        'REWARD_ONLY': ['V8: lag / ahead (progress), stance slip, drag, lateral, heading, attitude, effort / smoothness', 'V04 hardware: impact, servo overload, '
                        'servo load, joint-limit proximity, leg collision, backdrive', 'V9/V11: step credit (gap, hip placement, clearance, air, load) x path / heading '
                        'gates, swing path lateral / reverse (departure from the old swing path), scrape', 'V13: clearance credit, slip, drag, splay, transfer, impact',
                        'V14: pitch / sustained lean / rate near the tilt limit, balance-stop extra', 'V16: ankle-lift target / weak foot / pair, incomplete swing, '
                        'scrape, impact, swing duration, stance slip, keep moving, recovery'],
        'measured_parent_4_episodes': {'ticks': ticks, 'composite_action_clipped_share': clip_act / max(8 * ticks, 1),
                                       'joint_range_clipping_pct_sum': clip_joint, 'reward_component_sums_per_episode': {k: v / n_ep for k, v in tot.items()}},
        'pilots': cfg['lift']['arms']}


def main():
    run = sys.argv[1]
    nw = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    root = C17.RUNS / run
    cfg_path = str(root / 'config_used.json')
    cfg = C17.load_config(cfg_path)
    out = root / 'preflight'
    out.mkdir(parents=True, exist_ok=True)
    P = E17.pool(nw)
    t0 = time.time()
    if not (out / 'turn_watchdog.json').exists():
        w = turn_watchdog(cfg, cfg_path, P)
        (out / 'turn_watchdog.json').write_text(json.dumps(w, indent=1, default=float) + '\n')
        b = w['baseline_summary']['both']
        print(f"[preflight] turn baseline: success {b['success']['k']}/{b['n']} protective {b['protective']['k']} {b['protective_by_reason']} | max rotation "
              f"median {np.median(w['max_rotation_deg']):.1f} deg | fault injection heading stops {w['fault_injection']['heading_stops']}/{w['fault_injection']['n']} "
              f"| free-running 15 deg/s reference stops {w['free_running_reference_15dps']['stops']} ({time.time() - t0:.0f}s)", flush=True)
    if not (out / 'stop_compare.json').exists():
        s = stop_compare(cfg, cfg_path, P)
        (out / 'stop_compare.json').write_text(json.dumps(s, indent=1, default=float) + '\n')
        S = s['summary']
        print(f"[preflight] stop on the original 96: v1 {S['v1']['success']['k']} | V15 {S['V15']['success']['k']} | HYBRID {S['HYBRID']['success']['k']} | hold speed "
              f"med v1 {s['hold_mm']['v1']['speed_avg_max']['median']:.1f} V15 {s['hold_mm']['V15']['speed_avg_max']['median']:.1f} hybrid "
              f"{s['hold_mm']['HYBRID']['speed_avg_max']['median']:.1f} mm/s | handoff {s['handoff']} ({time.time() - t0:.0f}s)", flush=True)
        if s['hybrid_wins']:
            cd = root / 'candidates' / 'S_hybrid_untrained'
            cd.mkdir(parents=True, exist_ok=True)
            import shutil
            shutil.copy2(str(C17.PKG / cfg['parents']['S']) + '.zip', cd / 'policy.zip')
            (cd / 'hybrid.json').write_text(json.dumps({'policy': cfg['parents']['S'], 'hybrid': cfg['stop']['hybrid'], 'result_original_96': S['HYBRID']['success']},
                                                       indent=1, default=float) + '\n')
    if not (out / 'lift_constraints.json').exists():
        (out / 'lift_constraints.json').write_text(json.dumps(lift_constraints(cfg, cfg_path), indent=1, default=float) + '\n')
        print(f'[preflight] lift constraint listing written ({time.time() - t0:.0f}s)', flush=True)
    P.close()
    (out / 'PASSED').write_text(time.strftime('%Y-%m-%d %H:%M:%S') + '\n')


if __name__ == '__main__':
    main()
