#!/usr/bin/env python3
"""Builds experiments/walk_v16/config16.json from the frozen V14 run config (V14 sections are inherited verbatim unless marked _doc_v16)."""
import copy
import json
from pathlib import Path

PKG = Path(__file__).resolve().parents[3]
V14R = 'experiments/walk_v14/runs/v14_20261204'


def main():
    c14 = json.loads((PKG / V14R / 'config_used.json').read_text())
    par = {
        'B': {'parent_stem': f'{V14R}/B_clearance/checkpoints/checkpoint_13000k', 'zip_sha256': '41a71f6a97b57f05e1f5425d98b58882cb55eb2fd3e8ab7189f8aa9a8f5a16fe',
              'label': 'V14 Lane B clearance checkpoint_13000k (30 mm milestone)', 'short': 'B 13M', 'objective': 'clearance', 'v14lane': 'B_clearance'},
        'A': {'parent_stem': f'{V14R}/A_straight/checkpoints/checkpoint_5000k', 'zip_sha256': 'a4d2f68920dcecec3ffe7e6bb89e674584ec83563145ce9372ed0fee75c437d0',
              'label': 'V14 Lane A straight checkpoint_5000k', 'short': 'A 5M', 'objective': 'straight', 'v14lane': 'A_straight'}}
    lanes = {}
    for nm, p, H, cond in (('B_3cm', 'B', 0.03, 'trained only if neither unchanged parent averages about 3 cm of ankle lift (preflight decides)'),
                           ('B_4cm', 'B', 0.04, None), ('B_5cm', 'B', 0.05, None), ('A_4cm', 'A', 0.04, None), ('A_5cm', 'A', 0.05, None)):
        P = par[p]
        lanes[nm] = {'parent': p, 'parent_stem': P['parent_stem'], 'zip_sha256': P['zip_sha256'], 'label': f"{P['short']} -> {int(round(H * 100))} cm mean ankle lift",
                     'parent_label': P['label'], 'objective': P['objective'], 'v14lane': P['v14lane'], 'target_m': H,
                     'v14': {'clear_ref': {'w': 0.0}, 'weak_clear': {'w': 0.0}, 'impact': {'w': 0.0, 'free_bw': 1.6, 'full_bw': 2.6}, 'still': {'w': 0.0, 'frac': 0.5}}}
        if cond:
            lanes[nm]['conditional'] = cond
    reward_doc = ("kT = T / expected swings (the V11-V14 per-swing normaliser). Paid when a swing is RESOLVED (after the other foot's next swing lands, so the walk "
                  "continued): completed -> kT x [w_target x min(1, mean/H) + w_weak x min(1, mean/H) if this foot is currently the lower one (mean of its last 6 "
                  "completed swings)]; PAIR (successive completed left/right swings) -> kT x w_pair x min(1, lower mean / H): only the LOWER swing earns it, so the gap "
                  "closes only by bringing the low foot up (no symmetry credit when the higher foot drops; the gap is tracked, never paid); a swing that does not "
                  "complete (no landing, no weight acceptance, not forward, repeated foot, walk stopped) -> - kT x w_incomplete. Costs: toe scrape (contact while "
                  "airborne after the ankle rose 5 mm) kT x w_scrape; landing impact kT x w_impact x ramp(peak load in 0.1 s, 1.6..2.6 BW); swing duration "
                  "kT x w_dur x c2(duration, 1.3x..2.0x the parent's median swing) - lingering on one foot to inflate the average scores poorly; stance-foot slip per "
                  "tick w_slip x c2(loaded stance sole speed, 10..60 mm/s) while the other foot is airborne; keep moving (clearance parent; the straight parent keeps "
                  "its V13 standing-still cost) w_still x (1 - stride progress / (0.5 x parent steady speed x ramp)). RECOVERY: each TRAINING forward kick followed by "
                  "2 s without a stop and the torso back within 1 deg of the parent's natural lean pays kT x w_recover (external kicks only: a self-made tip cannot farm it).")
    cfg = {
        '_doc': ("BlueBot Walk V16 (SIMULATION ONLY, local MuJoCo). Independent walkers trained DIRECTLY from two V14 checkpoints toward a MEAN ANKLE LIFT per foot "
                 "(4 cm and 5 cm from each parent; a matched 3 cm reference from the clearance parent if neither unchanged parent already averages about 3 cm). Each lane "
                 "keeps its parent's V13 objective (straight: cross-track + keep moving; clearance: the 30 mm toe credit its parent trained with) and the V14 balance terms "
                 "(softer lean costs: natural lean allowed), and adds the V16 ankle-lift terms. Robot (1.76 kg, both covers), 50 Hz controller, 15 s Pi profile to "
                 "0.025 m/s, actuator limits, stop rules and the zero simulation-only swing lift are unchanged from V14."),
        'v13_config': c14['v13_config'],
        'v14_run': V14R,
        'parents': par,
        'lanes': lanes,
        'order': ['B_4cm', 'B_5cm', 'A_4cm', 'A_5cm', 'B_3cm'],
        'robot': c14['robot'],
        'episode': c14['episode'],
        'balance': {**copy.deepcopy(c14['balance']), 'w_pitch': 0.25, 'w_sustain': 0.15,
                    '_doc_v16': ("V14 balance terms with softer lean costs (w_pitch 0.4 -> 0.25, w_sustain 0.3 -> 0.15) so a natural forward lean is not over-paid; free lean = "
                                 "each parent's own p75 pitch (calibrated in preflight); the rotation term near the tilt limit and the -50 balance-stop extra are unchanged.")},
        'push': c14['push'],
        'lift': {
            'metric': ("ANKLE LIFT (primary). Point = the ankle joint centre (MuJoCo joint anchor of left_ankle / right_ankle). A swing = the foot's contact-tracker airborne "
                       "interval (lift-off when its load drops below 0.02 body weight, touchdown when it rises above 0.10 BW; shorter than 0.06 s = a flicker, not a swing). "
                       "Liftoff reference = the ankle's height above the local floor at the last loaded tick before lift-off. lift(t) = (ankle z(t) - floor z under the ankle "
                       "at t) - liftoff reference. Swing mean = average of lift(t) over every airborne 20 ms tick; swing peak = its maximum. Per foot: the average of the swing "
                       "means (and of the peaks) over COMPLETED swings, left and right separately. Local floor = the world floor geometry under the point (the simulated "
                       "ground is one flat plane; the code evaluates it generally)."),
            'completed': ("a swing that (1) lasts >= 0.06 s, (2) lands, (3) accepts weight (that foot >= 0.5 BW within 0.2 s of touchdown), (4) moves forward (ankle >= 5 mm "
                          "along the walking direction and lands ahead of the other ankle), (5) alternates with the previous swing, and (6) leads into continued walking "
                          "(the other foot's next swing lands, or the 15 s walk completes)."),
            'meets_target': 'a completed swing whose mean ankle lift >= the lane target',
            'min_air_s': 0.06, 'accept_bw': 0.5, 'accept_window_s': 0.2, 'forward_min_m': 0.005, 'scrape_min_lift_m': 0.005, 'impact_window_s': 0.1,
            'reward': {'w_target': 0.20, 'w_weak': 0.10, 'w_pair': 0.10, 'w_incomplete': 0.30, 'w_scrape': 0.10, 'w_impact': 0.10, 'impact_free_bw': 1.6, 'impact_full_bw': 2.6,
                       'w_dur': 0.20, 'dur_free_x': 1.3, 'dur_full_x': 2.0, 'w_slip': 0.20, 'slip_free_mmps': 10.0, 'slip_full_mmps': 60.0, 'w_recover': 1.0, 'recover_s': 2.0,
                       'recover_margin_deg': 1.0, 'w_still': 0.3, 'still_frac': 0.5, 'weak_window': 6, '_doc': reward_doc}},
        'reference_3cm': {'band_m': [0.027, 0.033],
                          'rule': "a parent 'averages about 3 cm' if BOTH feet's mean ankle lift on completed swings is within 2.7-3.3 cm (REF seeds, nominal)"},
        'train': {'first_block_steps': 5000000, 'block_steps': 5000000, 'max_steps_per_lane': 20000000, 'monitor_every': 500000, 'monitor_seeds': 8, 'n_envs': 8, 'workers': 3,
                  'seed': 16, 'extend_min_gain': 0.005,
                  'extend_rule': ("every lane first trains 5M steps (identical budget); after each 5M block a lane is EXTENDED by another 5M block if its best eligible DEV "
                                  "score improved during that block by >= 0.005, otherwise it stops. Cap 20M per lane. Checkpoints every 500k (each DEV-monitored); best "
                                  "(DEV) and final checkpoints kept separately."),
                  'ppo': c14['train']['ppo']},
        'handoff': c14['handoff'],
        'select': {'min_travel_frac': 0.8, 'max_moving_completion_drop': 0.05, 'max_slip_ratio': 1.3, 'slip_allow_mmps': 3.0, 'max_xt_increase_m': 0.015,
                   'max_head_increase_deg': 2.0, 'w_balance': 0.40, 'w_moving': 0.20, 'w_lift': 0.40,
                   '_doc': ("DEV seeds only. ELIGIBLE vs the unchanged parent on the same episodes: nominal travel >= 0.8 x parent; nominal moving completion >= parent - 0.05; "
                            "slip <= 1.3 x parent + 3 mm/s; mean |cross-track| <= parent + 15 mm; mean |heading| <= parent + 2 deg. SCORE = 0.40 balance_q (1 - (0.4 nominal + "
                            "0.6 robust balance-failure rate)) + 0.20 moving completion (nominal + robust) + 0.40 lift_q; lift_q = 0.5 min(1, LOWER foot's mean ankle lift / H) "
                            "+ 0.3 min over feet of the share of completed swings meeting H + 0.2 completed share of all swings.")},
        'eval': {'seeds': {'DEV': 19100000, 'REF': 19200000, 'FEAS': 19300000, 'FINAL': 19600000, 'CHECK': 19050000}, 'grips': c14['eval']['grips'],
                 'robust_phases': c14['eval']['robust_phases'], 'robust_t_min_s': c14['eval']['robust_t_min_s'], 'clear_marks_mm': c14['eval']['clear_marks_mm'],
                 'ref_seeds': 8, 'final': {'nominal_seeds': 24, 'robust_seeds': 12},
                 '_doc': ("V16 seed blocks are disjoint from every earlier block. DEV = monitors, best-checkpoint choice, extension decisions; REF = parent measurements + "
                          "calibration; FEAS = feasibility test; FINAL = held-out comparison (never used for a choice). NOMINAL = unsupported 15 s walks; ROBUST = the same "
                          "with ONE matched pitch kick (V14 sizes M1 / M2 forward at 4 gait phases, M1 backward at 2), reported separately. Every attempted episode "
                          "counts, early stops included.")},
        'v14_calibration': f'{V14R}/calibration.json',
    }
    (PKG / 'experiments' / 'walk_v16' / 'config16.json').write_text(json.dumps(cfg, indent=1) + '\n')
    print('config16.json written:', list(cfg['lanes']))


if __name__ == '__main__':
    main()
