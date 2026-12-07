#!/usr/bin/env python3
"""Writes experiments/night_v17/config17.json (the frozen definitions of the three V17 experiments)."""
import json
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]

CFG = {
    '_doc': ("Night V17 (SIMULATION ONLY, local MuJoCo). T: Turn_Left() / Turn_Right() from V13 v13_cl_str_4000k (one policy conditioned on the signed "
             "target angle); S: Stop_and_Stand() hold from v15_v13_straight final checkpoint_4000k (V15 braking + smooth handoff to the v1 stand controller); "
             "L: exploratory high-step walker from V14 Lane B checkpoint_13000k (V16 mean ankle lift). Robot 1.76 kg both covers, 50 Hz controller, "
             "Pi profile to 0.025 m/s, measured joint ranges, modelled actuators and every protective stop unchanged. Target compute split 60/30/10."),
    'parents': {'T': 'experiments/walk_v13/runs/v13_20261203/CL_straight/checkpoints/checkpoint_4000k',
                'S': 'experiments/stop_and_stand_v15/runs/s15_20261204/v15_v13_straight/checkpoints/checkpoint_4000k',
                'L': 'experiments/walk_v14/runs/v14_20261204/B_clearance/checkpoints/checkpoint_13000k'},
    'turn': {
        'turn_rate_dps': 15.0, 'lead_deg': 10.0, 'min_rate_dps': 6.0, 'settle_deg': 5.0, 'extra_s': 2.0, 'curriculum': {'start_deg': 30.0, 'full_at_steps': 3000000},
        'stop_overrides': {},
        'train': {'p_noturn': 0.15, 'p_90': 0.6, 'angle_deg': [30.0, 90.0], 't_cmd_s': [2.5, 10.0], 'hold_s': [3.0, 6.0]},
        'eval': {'t_cmd_s': [3.0, 10.0], 'hold_s': 5.0},
        'success': {'head_tol_deg': 5.0, 'settle_max_s': 4.0, 'hold_both_feet_loaded_min': 0.99, 'hold_drift_max_m': 0.03, 'hold_tilt_change_max_deg': 3.0},
        'reward': {'w_prog': 0.5, 'w_time': 0.1, 'w_track': 0.2, 'track_free_deg': 3.0, 'track_full_deg': 15.0, 'w_rate': 0.3, 'rate_free': 0.8, 'rate_full': 2.5,
                   'w_tilt': 0.3, 'tilt_free_deg': 6.0, 'tilt_full_deg': 13.0, 'w_slip': 0.1, 'slip_free_mmps': 5.0, 'slip_full_mmps': 40.0,
                   'fail_penalty': -300.0, 'charge_remaining': 0.4, 'w_head_hold': 0.1, 'head_free_deg': 2.0, 'head_full_deg': 10.0, 'success_bonus': 150.0},
        '_doc': ("Turn_Left(A) / Turn_Right(A): target heading = IMU heading at the command + A. The walker keeps walking while its heading target (the "
                 "watchdog reference) follows a minimum-jerk profile at turn_rate_dps, never more than lead_deg ahead of the measured heading and never moving "
                 "back; the turn ends when the reference is complete and the heading is within settle_deg (or at |A| / min_rate_dps + extra_s, a timeout); "
                 "then the V15 Stop_and_Stand() transition and a hold. BASELINE = the parent (its own residual active) following that reference + the scripted v1 "
                 "stop (step 0 of the learner, fork parity exact). Turn-phase reward: w_prog x progress / "
                 "(rate x dt) (speed-neutral) - w_time per tick - tracking / rate / tilt / slip costs. Curriculum: maximum angle 30 -> 90 deg over 3 M steps. "
                 "Training: left / right in strict alternation, |A| = 90 deg with p_90 else U(30, 90); command at U(2.5, 10) s (any gait phase); p_noturn plain "
                 "walks keep walking. Evaluation: matched +-90 deg pairs, command at a seed-derived time in [3, 10] s, 5 s hold. SUCCESS: no fall / protective "
                 "stop, standing within 4 s of the stop request, hold completed with both feet loaded >= 99 %, no lift-off, drift <= 30 mm, tilt change <= 3 deg, "
                 "|final heading error| <= 5 deg through the hold; the strict V15 hold rules are reported as 'successful hold'.")},
    'stop': {
        'hybrid': {'enabled': True, 'accept_bw': 0.25, 'accept_s': 0.10, 'min_after_req_s': 0.30, 'handoff_s': 0.30, 'k_post': 0.0},
        'arms': {
            'S_hybrid': {'hybrid': {'k_post': 0.0},
                         'reward': {'w_speed': 1.0, 'speed_full': 0.015, 'w_slip': 0.8, 'slip_free_mmps': 1.0, 'slip_full_mmps': 15.0, 'success_bonus': 200.0}},
            'S_hybrid_res': {'hybrid': {'k_post': 0.15},
                             'reward': {'w_speed': 1.0, 'speed_full': 0.015, 'w_slip': 0.8, 'slip_free_mmps': 1.0, 'slip_full_mmps': 15.0, 'success_bonus': 200.0}}},
        '_doc': ("HYBRID: V15's learner brakes and steps out as trained; once the feet have landed and accepted weight (both feet >= accept_bw body weight "
                 "for accept_s, at least min_after_req_s after the request) the learner's authority fades smoothly (smoothstep over handoff_s) to k_post "
                 "(0 = the pure v1 stand controller). Arms trained from v15_v13_straight final 4000k: S_hybrid (k_post 0: training can only improve the "
                 "transition into the handoff) and S_hybrid_res (k_post 0.15: a small residual stays for the hold). Hold reward tightened toward the frozen "
                 "success rules (torso speed, sole slip); the eight-second hold criteria and walking are unchanged.")},
    'lift': {
        'target_m': 0.05, 'milestones_m': [0.02, 0.03, 0.04, 0.05],
        'arms': {
            'L_orig': {'_doc': 'the V16 B-family setup (reward paid toward 5 cm)'},
            'L_relax': {'scales': {'v8.reward.w_slip': 0.25, 'v8.reward.w_drag': 0.25, 'v8.reward.w_att': 0.25, 'v8.reward.w_e': 0.25, 'v8.reward.w_e_smooth': 0.25,
                                   'v10.hardware.w_v04': 0.25, 'v10.hardware.w_e_smooth': 0.25, 'v10.steps.path.w_lat': 0.25, 'v10.steps.path.w_rev': 0.25,
                                   'v10.grip.w_scrape': 0.25, 'v10.v13.clear13.slip.w': 0.25, 'v10.v13.clear13.drag_w': 0.25,
                                   'v10.v16.lift.reward.w_impact': 0.25, 'v10.v16.lift.reward.w_slip': 0.25, 'v10.v16.lift.reward.w_dur': 0.25,
                                   'v10.v16.lift.reward.w_scrape': 0.25},
                        '_doc': ('shaping costs at 1/4: foot slip and drag (V8, V13, V16), attitude / effort / smoothness (V8), the V04 hardware penalties '
                                 '(impact, servo overload / load, joint-limit proximity, leg collision, backdrive - penalties only: the servo model and joint '
                                 'ranges are unchanged), departure from the old swing path (V9 path lateral / reverse), toe scrape, swing duration')},
            'L_wide': {'extra_rad': 0.25, '_doc': 'the learner deviation from the frozen parent output also drives an extra +-0.25 rad beyond the +-1 action clip (learner authority +-0.125 -> +-0.375 rad around the reference; step 0 = parent)'},
        },
        'pilot_steps': 400000,
        '_doc': ("V16's exact mean ankle lift (ankle joint centre, contact-tracker swing, above the last loaded tick, per foot, completed swings). Reward paid "
                 "toward 5 cm (min(1, lift / 5 cm)) so it keeps paying past each milestone; milestones 2 / 3 / 4 / 5 cm saved when both feet's DEV mean lift "
                 "first reaches them. Pilots (same steps, same seeds): L_orig, L_relax, L_wide; the exploratory run uses the combination the pilots support.")},
    'eval': {'seeds': {'DEV': 21100000, 'PROBE': 21200000, 'SELECT': 21300000, 'FINAL': 21600000, 'FRESH': 21700000, 'CHECK': 21050000,
                       'LIFT_DEV': 22100000, 'LIFT_FINAL': 22600000},
             '_doc': 'new seed blocks, disjoint from every earlier experiment (14-19 M blocks). FINAL / FRESH are used once, after all choices.'},
    'train': {'ppo': {'lr': 3e-05, 'clip': 0.1, 'kl': 0.01, 'epochs': 10, 'rollout': 4096, 'batch': 512, 'gamma': 0.99, 'lambda': 0.95, 'kl_stop': 0.04},
              'critic_warmup': 102400, 'monitor_every': 500000, 'seed': 17,
              'turn': {'budget': 12000000, 'n_envs': 12, 'monitor_seeds': 4},
              'stop': {'budget': 5000000, 'n_envs': 6, 'monitor_seeds': 6},
              'lift': {'budget': 4000000, 'n_envs': 3, 'monitor_seeds': 4}},
}

A = CFG['lift']['arms']
A['L_both'] = {'scales': dict(A['L_relax']['scales']), 'extra_rad': A['L_wide']['extra_rad'], '_doc': 'L_relax + L_wide combined'}

if __name__ == '__main__':
    (EXP / 'config17.json').write_text(json.dumps(CFG, indent=1) + '\n')
    print('config17.json written')
