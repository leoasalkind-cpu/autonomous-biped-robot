"""C91 settings, fixed before training (evidence: results/c91_controller.json, results/reward_check.json).

CONTROLLER  {} = the turn_90_v1 C90 controller unchanged. True heading did not raise success and every rate-aware braking variant
            lowered it, so there is no controller change; step 0 of C91 is c90_0k exactly.
REWARD      t91_env reward with the weights chosen by reward_check (all of K1-K4 pass on 848 recorded T91_AUDIT episodes; the old
            weights fail every check): the parent's per-tick shaping scaled by 0.1 (arc-path weight 0.5 -> 0.25), success bonus 10 -> 100,
            protective stop -100 -> -200, timeout -20 -> -150, the negative slide / torso-drift terminal removed (under gamma 0.99 a
            negative terminal on a finished turn pays to postpone HOLD_HOME); the graded heading / end-point hold bonus (20) is kept.
"""
import t90_settings as S90

CONTROLLER = {}
REWARD = {'shaping': 0.1, 'prog': 2.0, 'path': 0.25, 'slip': 0.3, 'tilt': 0.3, 'act': 0.05, 'time': 0.02, 'hold_bonus': 20.0, 'hold_err_deg': 2.0,
          'hold_drift': 0.0, 'slide_w': 0.0, 'success': 100.0, 'miss': 0.0, 'unsafe': -200.0, 'timeout': -150.0, 'hold_q': 0.0}
MIX = S90.MIX                          # {90: 0.60, 45: 0.25, 15: 0.15}, left = right at each angle, from the first rollout
DECK = S90.DECK
JITTER = S90.JITTER
STEPS = 4_000_000
GATE = dict(every=200_000, n90=6, nreg=3, workers=7, block='T91_SELECT', offset=0)
STOP = dict(success_rate=0.95, success_consecutive=3, collapse_margin=0.15, collapse_consecutive=3,
            plateau_min_frac=0.5, plateau_gates=8, plateau_margin_se=1.0)
SELECT = dict(block='T91_SELECT', offset=100, n90=20, nreg=8, top_k=5, stop_tol=0.02, clearance_tol_mm=20.0, reg_success_tol=0.05,
              reg_stop_tol=2, side_gap=0.15)
CONFIRM = dict(block='T91_CONFIRM', offset=0, n90=30, nreg=10, alpha=0.05, stop_tol=0.02, reg_success_tol=0.05, side_tol=0.05)
