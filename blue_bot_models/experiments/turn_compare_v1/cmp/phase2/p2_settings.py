"""turn_compare_v1 Phase 2 candidate settings (SIMULATION ONLY). Fixed from the CMP_DEV probes (results/phase2/, REPORT_PHASE2.md);
hashed with the rest of the Phase 2 code in integrity/phase2_code_frozen.json before training.

Each Phase 2 run warm-starts from the Phase 1 checkpoint selected for that branch (policy weights, log-std and optimiser state) and
changes ONE part of the scripted controller; everything else (walker, learner architecture, observations, reward, PPO settings,
curriculum, gate size, criteria, mastery rule, 3M-step budget) is the Phase 1 setting of that branch.
  A2  return step after the pivot: amplitude fade 0.35 -> 0.60 s and residual blend 0.30 -> 0.40 s (stop_and_stand_v1's own defaults).
  B2  braking + settling (stop_and_stand_v1): step in place 0.3 s at zero speed before the amplitude fade, so each foot is set down
      at its home position (the narrow-track stop behind the hold foot creep), and require 1.0 s (was 0.5 s) of quiet before
      HOLD_HOME. Steering onset unchanged (Phase 1: heading target from the command, ~0.4 s before the first weight transfer).
  C2  exactly B2's settings; only the radius differs (B 0.20 m, C 0.30 m).
"""
from pathlib import Path

EXP = Path(__file__).resolve().parents[2]
ARC_P2 = {'arc': {}, 'sas': {'inplace_s': 0.3, 'fade_after_brake': True, 'settle_hold_s': 1.0}, 'pivot': {}}
SETTINGS = {
    'A2': {'kind': 'pivot', 'base': 'A1', 'init': EXP / 'candidates' / 'A1' / 'tip_pilot_3003k.zip',
           'v2': {'arc': {}, 'sas': {}, 'pivot': {'fade_s': 0.6, 'blend_s': 0.4}}},
    'B2': {'kind': 'arc', 'branch': 'B', 'base': 'B1', 'init': EXP / 'candidates' / 'B1' / 'arc_B_250k.zip', 'v2': ARC_P2},
    'C2': {'kind': 'arc', 'branch': 'C', 'base': 'C1', 'init': EXP / 'candidates' / 'C1' / 'arc_C_300k.zip', 'v2': ARC_P2},
}
SEED_OFFSET = 1          # Phase 1 training used offset 0 (ARC_TRAIN for B1/C1, TIP_TRAIN for Pilot A): Phase 2 episodes are new
GATE_BLOCK = 'CMP_SELECT'   # all three Phase 2 runs gate on the same matched pairs (B1/C1's gate block)
