"""turn_90_v1 training settings (SIMULATION ONLY). Chosen from the +-90 deg baseline and the T90_DEV probes (REPORT.md); hashed with
the rest of the training code in integrity/t90_code_frozen.json before launch.

P90  pivot in place, warm-started from A1 (turn_compare_v1/candidates/A1/tip_pilot_3003k: weights, log-std, optimiser state).
     Controller = A1's TurnInPlaceV1 plus
       pace_guard     the next compact step waits until the heading guard's commanded heading has caught up with the measured turn
                      (A1 at 90 deg: 33 of 99 turns per direction ended in the 20 deg heading stop because the turn ran ahead of the
                      guard's unchanged 4 deg/s commanded heading; the guard, its rate and the stop rule are unchanged);
       k_net          stroke sizing from the net turn of the whole step (A1's slow tail: near the target the return step takes back
                      what a small pivot gains, up to 31-33 steps and the 84 s turn timeout);
       settle_hold_s  1.0 s of quiet before HOLD_HOME (A1's own parameter; 0.5 s before): foot slide is the main hold failure.
C90  arc R 0.30 m, warm-started from C2 (turn_compare_v1/candidates/C2/arc_C2_1500k). Controller = C2's ArcTurnV2 plus
       brake_on_heading  braking starts when the IMU heading reaches the target - 2 deg (odometry only as a backstop, + 0.15 m): C2 at
                         90 deg ended 3-14 deg short in 47-54 of 99 turns per direction (heading 81-83 deg when odometry triggered braking,
                         still rotating 10-12 deg/s);
       steer_over_deg 5  while still walking with the plan at the target, the walker's heading target leads the target by 5 deg (near the
                         end the walker otherwise eases off and creeps short); removed when braking starts;
       inplace_s 1.0     stop_and_stand_v1's step-in-place after braking 0.3 -> 1.0 s, heading target = the exact target, so the walker
                         trims the last degrees before the fade (C2's other Phase 2 stop / settle settings unchanged).
B2   NOT trained: the frozen 20 cm comparison (turn_compare_v1/candidates/B2, its Phase 2 controller, unchanged).
BOTH RUNS: the same reward change (5 s post-hold scored like the success check: foot-slide penalty and a success bonus), the same angle
mix (60 % 90 deg, 25 % 45 deg, 15 % 15 deg, left = right at every angle, from the first rollout), the same gates, stopping rules and
selection rule; each keeps its own parent's learner architecture, PPO settings and base reward.
"""
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
CMPX = EXP.parent / 'turn_compare_v1'
C2_SAS = {'inplace_s': 0.3, 'fade_after_brake': True, 'settle_hold_s': 1.0}           # C2's registered Phase 2 stop / settle settings

SETTINGS = {
    'P90': {'kind': 'pivot', 'parent': 'A1', 'parent_ckpt': 'tip_pilot_3003k', 'tag': 'p90', 'branch_id': 1,
            'controller': {'arc': {}, 'sas': {}, 'pivot': {'settle_hold_s': 1.0}, 't90': {'pace_guard': True, 'k_net': True}},
            'steps': 6_000_000},
    'C90': {'kind': 'arc', 'parent': 'C2', 'parent_ckpt': 'arc_C2_1500k', 'tag': 'c90', 'branch_id': 2, 'radius_m': 0.30,
            'controller': {'arc': {}, 'sas': {**C2_SAS, 'inplace_s': 1.0}, 'pivot': {},
                           't90': {'brake_on_heading': True, 'brake_tau_s': 0.0, 'brake_margin_deg': 2.0, 'steer_over_deg': 5.0}},
            'steps': 4_000_000},
}
MIX = {90.0: 0.60, 45.0: 0.25, 15.0: 0.15}              # share of episodes per angle; left = right inside each angle
DECK = 40                                               # per-worker shuffled deck: 24 x 90, 10 x 45, 6 x 15 (each half left, half right)
JITTER = {90.0: (1.0, 1.0), 45.0: (0.8, 1.2), 15.0: (0.8, 1.2)}   # 90 deg = the real command exactly; shorter turns jittered as before
HOLD = dict(post_hold_s=5.0, slide_w=10.0, slide_scale_mm=3.0, success_bonus=10.0)   # added to each parent's own reward
GATE = dict(every=100_000, n90=3, nreg=2, workers=7, block='T90_SELECT', offset=0)
STOP = dict(success_rate=0.95, success_consecutive=3, plateau_gates=15, plateau_min_frac=0.5, collapse_margin=0.15, collapse_consecutive=3)
SELECT = dict(block='T90_SELECT', offset=100, n90=8, nreg=4, top_k=6, stop_tol=0.02, clearance_tol_mm=20.0, reg_success_tol=0.10,
              reg_stop_tol=1, side_gap=0.15)
