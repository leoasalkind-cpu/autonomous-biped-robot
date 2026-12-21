"""SPEEDSTERS (12-13 night, SIMULATION ONLY on the Mac): two lineages from EXACTLY V60.2 g1_2162k (sha256 c813b117d5f9, the best physical
walker: ~10 deg pitch, ~5 cm/s on the robot). User 12-13 ~23:10: 12 h of training with full compute, review every 3 h, adjust the
reward when needed. Goal for next week: 10 cm/s physical (2x).

V80 - "precise fast walker" (built on the V66 env = V60.2's own env + the measured Pi servo bus A + robot-calibrated pitch):
  1) PITCH exactly 10 deg (robot-equivalent: sim + 3.2 + cal_train 2.59, V60.2 rug = its physical ~10). Per tick, zero at 10, rising
     toward 9 / 11, EXTREME outside [9, 11]:  e = |x - 10|
         e <= 1 : lam x A x e^2                              (A = 2 -> 2 ticks of walking reward per tick at 9 or 11)
         e  > 1 : lam x (A + B x (d + d^2) + C x d^3), d = e - 1   (B 20, C 10 -> 52 lam at 8 / 12 deg; capped at CAP lam)
     weight 0 before 1 s, then linear to 1 at 3 s (the stand -> walk lean-in; "at any point" = all steady walking).
  2) FOOT LIFT never below V60.2's current lift (per foot, per surface class, mean lift AND mean sole apex), NO upper limit:
     per tick lam x K_C x mean_feet(d + d^2), d = mm below the reference of the foot's smoothed (EMA ~6 steps) lift / apex (K_C 8);
     a foot without a touchdown for 0.8 s (after 3 s) counts as lift 0 (standing still / shuffling never escapes the floor);
     + streak of raw steps below V60.2's p25: K_S x lambda_clear x (streak - 2); the V63 high-step guard and the V50 lift upper band are
     OFF. Premature-contact, L/R asymmetry, drag and flight (hopping) terms as V66.
  3) SPEED rises 20 % every 3 h: window k (0..3) target v_t = v0(class) x 1.2^k, v0 = V60.2's steady speed in this env (measured,
     results/baseline_speed.json: rug 0.0601, hard 0.0887 m/s). Window 1 holds V60.2's speed, then x1.2, x1.44, x1.728.
     per tick after 3 s: + lam x W_V x min(1, v/v_t)  - lam x K_V x min(25, (max(0, 1 - v/v_t) / 0.1)^2) (W_V 2, K_V 4), v = torso advance along the
     walk line over the last gait cycle (0.52 s). The V50 per-cycle progress band is made ONE-SIDED (slower is still penalised, faster
     is free).
  Everything else = V66 / V60.2 (V13 walking reward, V60 longitudinal stability, Pi floor tilt rule as termination + stop charge,
  KL anchor 0.01, 50 % rug / 50 % friction 4-10, domain randomisation, 1.839 kg, command 0.025 m/s).

V100 - "runner": constraints removed. Reward = ONLY
     + W_V x v / V0          per tick (uncapped; v = advance along the walk line over the last 0.52 s, V0 = 0.065 m/s)
     + ALIVE                 per tick while the walk continues
     - K_T x min(4, (max(0, 1 - v / v_tgt) / 0.1)^2) x 0.25   per tick; v_tgt per surface class (start 1.2 x V60.2: rug 0.0722,
                             hard 0.1064 m/s), raised every 30 min by the controller ("non stop": x1.03 or 1.15 x training speed)
     - FALL                  once, on ANY protective stop (fell / broke / gyro / tilt / heading / the Pi floor tilt rule)
     - K_J x min(1, ((step - 4.5 deg) / 2.38)^2)  per tick (soft, keeps the joint-target step below the Pi's 6.88 deg = 0.12 rad limit)
  Ending early forfeits all later speed + alive reward. (Added 12-14 01:55: the Pi's joint-lag (> 6 deg for 0.6 s) and target-step
  (> 0.12 rad / tick) checks are protective stops in BOTH lineages, exactly as the harness / Pi apply them; V100 had learned target
  jumps that the Pi stops: 6 of 16 harness walks at 2 h.) 01:55: the per-tick step is a STEEP COST, not a stop, in training
  (cfg JUMP_STOP False): exploration noise alone (V100 sigma ~0.047 rad tick-to-tick) tripped the 0.12 rad stop every ~14 ticks, while
  the Pi runs the noise-free policy. Cost: K_J x min(1, ((step - 4.5) / 2.38)^2) + K_JX x (step - 6.88 deg) beyond the limit, per tick
  (V100 raw units K_J 5, K_JX 5; V80 x lam, K_J 10, K_JX 10). The joint-lag rule stays a protective stop. No pitch, lift, gait, stability, straightness terms and no KL anchor.
  12-14 04:35 (review, "don't fall"): MARGIN cost, per tick, raw units, only when cfg K_M > 0 (V100 only; V80 has no K_M):
     - K_M x (min(1.5, mt)^2 + min(1.5, mg)^2 + min(1.5, mh)^2)
       mt = max(0, (M_T - (Pi boundary - tilt)) / M_T)      0 while >= M_T (4) deg inside the Pi floor tilt boundary, 1 at it
       mg = max(0, (|gyro| - G0) / (3.0 - G0))              Pi floor limit 3.0 rad/s, G0 2.2
       mh = max(0, (|heading error| - H0) / (20 - H0))      Pi floor limit 20 deg, H0 12
     Probe at 04:20 (V100 g2_14400k, 10 noise-free walks): 7 stopped, all in the first 1-6 s (backward tilt x3 at -13..-14.5 deg,
     gyro > 3 rad/s x2, forward Pi tilt x1, heading x1). The single FALL cost is discounted (gamma 0.99 = ~2 s horizon) and clipped
     by the reward normaliser (|r| <= 10 x ret std 148 = ~1480 raw), so it gives little signal at the moment the fall starts;
     the margin cost is paid on the ticks where the fall is being decided.
  12-14 06:00 (window 2): cfg P_PARQUET (V100 0.25): a share of walks on the harness parquet (mu 0.40-0.50). V100 never trained below
     mu 1.27 (friction 4-10 + rug) and failed 8/8 harness parquet launches in windows 1 and 2 (gyro / heading).
  12-14 06:50: cfg LOW_LEVELS (V100 [0, 1, 2, 3]): the P_PARQUET share is spread over the friction study's levels 0-3 (mu 0.45 /
     0.66 / 0.86 / 1.07; level 0 = the harness parquet 0.40-0.50). Parquet alone: 0 % completed after 1 h (no gradient to learn from).
  12-14 06:00 (window 2): cfg PITCH_FRAME 'imu' (V80): the pitch cost reads the pitch the IMU reports (domain.imu_tilt @ gravity, the
     same 3.2 + cal_train offsets) instead of the true body pitch. The env randomises the IMU mounting per walk (obs - true pitch sd
     1.45 deg, -2.4..+2.8, mean +0.3 over 40 resets); the policy only sees the IMU, so ~half of the between-walk lean spread in true
     pitch was out of its reach. The robot's own "10 deg" is its IMU reading (Pi logs), so the IMU frame is the physical target.
     Stats keep both frames (pitch_mean / in_band = true; pitch_mean_imu / in_band_imu = IMU).
  12-14 05:00: cfg SHORT_T0 (s): the below-target cost starts at SHORT_T0 (3 s, as V80's speed terms) instead of the first tick;
     before, the launch (v ~ 0 vs v_tgt ~0.27 m/s) paid the maximum below-target cost for 2-3 s, pushing a violent start.
  Physics, servo bus, randomisation, the Pi floor tilt rule (termination) and every protective stop are unchanged.
  12-14 13:20 ROUND 2 (speedsters/v81_v101, orchestrate_v81.py): V81 (precise, from V80 final) and V101 (runner, from V100 final).
     V101 new cfg terms (runner branch, inactive when the keys are absent, i.e. for V100):
       PAY_T1 (s): the speed pay is scaled by t / PAY_T1 during the launch (V100's falls were launch falls; ALIVE is paid in full)
       K_H, H_DB, H_SC: per tick K_H x min(4, (max(0, |heading error| - H_DB) / H_SC)^2), heading error vs the start heading (deg)
     V100's rising v_tgt becomes a floor at V100's speed (raised only to V101's own training speed).

Reward settings live in runs/<arm>/reward_cfg.json (hot reloaded by every env worker at each episode reset) so the 3-hourly reviews can
change them without stopping training. Policy inputs / actions unchanged (147 obs, 8 actions, residual 0.25 rad / unit): the Pi bundle
format is the V19 session bundle used for V60.2 / V66, walk_v_cmd 0.025."""
import json
import math
import os
import sys
from collections import deque
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EXP = ROOT / 'experiments'
V66D = EXP / 'pitch_v66_20261213'
for p in (str(V66D), str(EXP / 'pitch_v62_20261212'), str(EXP / 'pitch_v60_20261212'), str(EXP / 'friction_v50_20261212'),
          str(EXP / 'dual_controller_20261211'), str(EXP / 'surface_20261209')):
    if p not in sys.path:
        sys.path.insert(0, p)
import v66 as V66  # noqa: E402  (read-only use: BASE references, Pi rule, tilt estimate)

V62, V60, V5 = V66.V62, V66.V60, V66.V5
RUNS = Path(os.environ.get('SPEED_RUNS', str(HERE / 'runs')))
RES = HERE / 'results'
START, START_SHA = V66.START, V66.START_SHA
START_LABEL = V66.START_LABEL
CMD, TILT_RULE, STOP_CAP = V66.CMD, V66.TILT_RULE, V66.STOP_CAP
pi_boundary = V66.pi_boundary
BASE = V66.BASE
LAM = float(BASE['lambda_pitch'])            # 0.578 = V60.2's median positive walking reward per steady tick (bus-A env)
LAMC = float(BASE['lambda_clear'])           # 7.37 per step
F_STEPS = float(BASE['f_steps'])
CAL_TRAIN = float(BASE['cal_train'])         # 2.59
WALK_S = V60.WALK_S
CYC_TICKS = 26                               # one gait cycle (0.5135 s) at 50 Hz
LIGHT, LOADED, MIN_SWING = V66.LIGHT, V66.LOADED, V66.MIN_SWING
V_DRAG, DRAG_K, FLIGHT_K = V66.V_DRAG, V66.DRAG_K, V66.FLIGHT_K
EMA_A, SLOW_A, ASYM_MARGIN = V66.EMA_A, V66.SLOW_A, V66.ASYM_MARGIN
DRAG_TAU, DRAG_EXCESS = V66.DRAG_TAU, V66.DRAG_EXCESS
PI_JUMP_RAD, PI_LAG_RAD, PI_LAG_S = 0.12, math.radians(6.0), 0.6   # the Pi's own checks (pieval21 / Pi safety.py)
STALL_TICKS = 40                             # 0.8 s without a touchdown (V60.2 steps each foot every ~0.5 s)
FAIL_WORDS = ('fell', 'broke', 'gyro', 'tilt', 'heading', 'pi_tilt')

ARMS = {
    'v80': {'kind': 'precise', 'seed': 80000000, 'beta': 0.01, 'label': 'V80 precise fast walker (pitch 10 +-1, lift floor, speed +20 % / 3 h)'},
    'v100': {'kind': 'runner', 'seed': 100000000, 'beta': 0.0, 'label': 'V100 runner (speed + do not fall only)'},
}
_B = V60.ARMS['v60_2_pitch_8_13']
for _a in ARMS.values():
    _a.update(family='v60_2', gait_k=_B['gait_k'], scale=1.0, start=str(START), anchor_ref=_B['anchor_ref'])
# 12-14 13:20 round 2 (user: "v80's need to be faster (without loosing reliability); v100's need to be more reliable (without loosing
# speed, ... slightly ... straiter)"): V81 / V101 continue from the night's finals (weights, Adam, reward normaliser); KL anchor = that final.
V80_FINAL = HERE / 'runs' / 'v80' / 'checkpoints' / 'g4_42905k'
V100_FINAL = HERE / 'runs' / 'v100' / 'checkpoints' / 'g6_40972k'
ARMS['v81'] = {'kind': 'precise', 'seed': 81000000, 'beta': 0.002, 'label': 'V81 faster precise walker (from V80 final; pitch 10 +-1, lift floor)',
               'family': 'v60_2', 'gait_k': _B['gait_k'], 'scale': 1.0, 'start': str(V80_FINAL), 'anchor_ref': str(V80_FINAL)}
ARMS['v101'] = {'kind': 'runner', 'seed': 101000000, 'beta': 0.0, 'label': 'V101 reliable runner (from V100 final; speed floor, straighter)',
                'family': 'v60_2', 'gait_k': _B['gait_k'], 'scale': 1.0, 'start': str(V100_FINAL), 'anchor_ref': str(V100_FINAL)}

DEFAULT_CFG = {
    'v80': {'T': 10.0, 'half': 1.0, 'A': 2.0, 'B': 20.0, 'C': 10.0, 'CAP': 400.0, 'w_t0': 1.0, 'w_t1': 3.0,
            'K_C': 8.0, 'K_S': 3.0, 'K_PREM': 1.0, 'K_ASYM': 1.0,
            'stage': 0, 'growth': 1.2, 'v0': {'rug': 0.0601, 'hard': 0.0887}, 'W_V': 2.0, 'K_V': 4.0, 'speed_t0': 3.0,
            'JUMP_STOP': False, 'K_J': 10.0, 'K_JX': 10.0},
    'v100': {'V0': 0.065, 'W_V': 1.0, 'ALIVE': 0.5, 'FALL': 200.0, 'K_T': 1.0, 'K_J': 1.0, 'K_JX': 5.0, 'JUMP_STOP': False, 'v_tgt': {'rug': 0.0722, 'hard': 0.1064}},
    # V81 = V80 final cfg; speed target v0 = 1.25 x V80's training speed over its last ~2 M steps (rug 0.0895, hard 0.0997), +15 % per review
    'v81': {'T': 10.0, 'half': 1.0, 'A': 6.0, 'B': 30.0, 'C': 15.0, 'CAP': 400.0, 'w_t0': 1.0, 'w_t1': 3.0,
            'K_C': 12.0, 'K_S': 3.0, 'K_PREM': 1.0, 'K_ASYM': 1.0,
            'stage': 0, 'growth': 1.15, 'v0': {'rug': 0.1119, 'hard': 0.1246}, 'W_V': 2.0, 'K_V': 4.0, 'speed_t0': 3.0,
            'JUMP_STOP': False, 'K_J': 10.0, 'K_JX': 10.0, 'PITCH_FRAME': 'imu'},
    # V101 = V100 final cfg; v_tgt = a speed FLOOR at V100's training speed (rug 0.2029, hard 0.2209; raised only when V101 gets faster),
    # speed pay ramps in over the first 3 s (launch falls), margin K_M 15 -> 20, low-grip share 0.25 -> 0.35, heading cost K_H
    'v101': {'V0': 0.065, 'W_V': 1.0, 'ALIVE': 2.0, 'FALL': 3000.0, 'K_T': 1.0, 'v_tgt': {'rug': 0.2029, 'hard': 0.2209},
             'K_J': 5.0, 'K_JX': 100.0, 'JUMP_STOP': False, 'K_M': 20.0, 'M_T': 4.0, 'G0': 2.2, 'H0': 12.0, 'SHORT_T0': 3.0,
             'P_PARQUET': 0.35, 'LOW_LEVELS': [0, 1, 2, 3], 'PAY_T1': 3.0, 'K_H': 0.5, 'H_DB': 2.0, 'H_SC': 8.0},
}

# 12-14 night 2 (user, after the rug tests: "train v100, v101 w1 and v81 w2"; V81 w2 lineage: "no backwards leaning or backwards swinging,
# 10 % speed increase"; V101 w1: "analyze the angle I was holding it to train it to stay there"). The held V101 w1 rug walk read a median
# IMU pitch of 11.5-12.0 deg on the Pi (slow sway 8.4-13.3; speedsters/results/phys_angle_20261214.json) = the target on the robot.
# Measured real-minus-sim IMU pitch on the rug (same models; frames_check rug vs Pi logs): precise V80 / V81 family -2.7 to -3.8 (V81 w2 -3.1),
# runners +2.9 (V101 w2, not held) to +3.5 (V101 w1, held), V100 final ~+4.7. Sim targets = 11.5 - that gap: V82a 12.5 (half way, hedge),
# V82b 14.5 (full), V102 8.7, V103 7.0; reached by a ramp (T_goal / T_step per 20 min, orchestrate_night2.py).
V81_W2 = HERE / 'v81_v101' / 'runs' / 'v81' / 'checkpoints' / 'g1_58000k'
V101_W1 = HERE / 'v81_v101' / 'runs' / 'v101' / 'checkpoints' / 'g0_48800k'
for _n, _seed, _goal in (('v82a', 82100000, 12.5), ('v82b', 82200000, 14.5)):
    ARMS[_n] = {'kind': 'precise', 'seed': _seed, 'beta': 0.0002, 'family': 'v60_2', 'gait_k': _B['gait_k'], 'scale': 1.0,
                'label': f'{_n.upper()} precise walker from V81 w2 (pitch target {_goal} IMU frame, backward side x2, speed +10 %)',
                'start': str(V81_W2), 'anchor_ref': str(V81_W2)}
    DEFAULT_CFG[_n] = dict(DEFAULT_CFG['v81'], JUMP_STOP=True, K_J=30.0, stage=0, growth=1.0, v0={'rug': 0.1065, 'hard': 0.1145}, LO_X=2.0,
                           T=10.0, T_goal=_goal, T_step=0.5)
ARMS['v102'] = {'kind': 'runner', 'seed': 102000000, 'beta': 0.0, 'family': 'v60_2', 'gait_k': _B['gait_k'], 'scale': 1.0,
                'label': 'V102 runner from V101 w1 (holds the physical perfect angle: IMU pitch 8.7 sim = ~11.5 on the robot)',
                'start': str(V101_W1), 'anchor_ref': str(V101_W1)}
ARMS['v103'] = {'kind': 'runner', 'seed': 103000000, 'beta': 0.0, 'family': 'v60_2', 'gait_k': _B['gait_k'], 'scale': 1.0,
                'label': 'V103 runner from V100 final (avoid falls; IMU pitch 7.0 sim = ~11.5 on the robot)',
                'start': str(V100_FINAL), 'anchor_ref': str(V100_FINAL)}
_R = dict(DEFAULT_CFG['v101'], SHORT_T0=5.0, PAY_T1=5.0, K_B=1.0, P_LO=4.0, P_SC=2.0, K_P=0.6, HW_P=2.0, CAP_P=6.0)
DEFAULT_CFG['v102'] = dict(_R, v_tgt={'rug': 0.2101, 'hard': 0.2291}, T_R=8.7)                    # speed floor = V101 w1's training speed
DEFAULT_CFG['v103'] = dict(_R, v_tgt={'rug': 0.2029, 'hard': 0.2209}, T_R=9.0, T_goal=7.0, T_step=0.5)   # = V100 final's; 9.0 -> 7.0

# 12-15 EXACT ANGLE (speedsters/angle_20261215, orchestrate_angle.py). User 12-15 ~13:25: "train the next round of 80's and 100's for the
# rest of today: 8 hours, to stay at the exact angle [of] the best v101 w1 (11.5 in real life) ... penalizes shifting away from this angle
# extremely. eval every 3 hours". Parents = the best of night 2 on its 68-walk held-out final: V82A final g0_76034k (158.0, +9 % speed),
# V82B final g0_75949k (152.8, most forward lean, rug 100 %), V102 final g0_66476k (86.4, good .69), V103 final g0_58603k (76.8).
# Sim IMU target = 11.5 (robot) - the lineage's measured real-minus-sim rug gap: precise V80 / V81 family -3.1 -> 14.6; V101 lineage +3.5
# -> 8.0; V100 lineage +4.7 -> 6.8. New cost PX (px_cost, cfg PX_*): extreme and never flat, on the gait-cycle-averaged IMU pitch. Precise
# targets ramp 0.25 deg / 20 min toward 14.6 while the trained lean is within T_LEAD of the target (orchestrate_angle.py); runner targets fixed.
# The parents' night-2 reward cfgs (hot-reload state at their final) are the base; the precise arms keep their pitch80 term as well.
PERFECT_IMU_ROBOT = 11.5
GAP_REAL_MINUS_SIM = {'precise': -3.1, 'v101_line': 3.5, 'v100_line': 4.7}
N2R = HERE / 'night2_20261214' / 'runs'
V82A_FINAL = N2R / 'v82a' / 'checkpoints' / 'g0_76034k'
V82B_FINAL = N2R / 'v82b' / 'checkpoints' / 'g0_75949k'
V102_FINAL = N2R / 'v102' / 'checkpoints' / 'g0_66476k'
V103_FINAL = N2R / 'v103' / 'checkpoints' / 'g0_58603k'
_PX_P = {'PX_K': 10.0, 'PX_W': 0.5, 'PX_L': 3.0, 'PX_LO': 2.0, 'PX_MA': 26}          # precise: x LAM per tick (1 deg behind = 80 lam)
_PX_R = {'PX_K': 0.5, 'PX_W': 0.5, 'PX_L': 3.0, 'PX_LO': 1.0, 'PX_MA': 26,            # runner: raw per tick (1 deg = 2, 2 deg = 8)
         'PX_SCAP': 3000.0, 'w_t0': 1.0, 'w_t1': 3.0}
for _n, _seed, _par, _pn, _t0 in (('v83a', 83700000, V82A_FINAL, 'V82A final', 12.5), ('v83b', 83800000, V82B_FINAL, 'V82B final', 13.5)):
    ARMS[_n] = {'kind': 'precise', 'seed': _seed, 'beta': 0.0002, 'family': 'v60_2', 'gait_k': _B['gait_k'], 'scale': 1.0,
                'label': f'{_n.upper()} precise walker from {_pn} (exact angle: IMU pitch 14.6 sim = 11.5 on the robot, extreme cost)',
                'start': str(_par), 'anchor_ref': str(_par)}
    DEFAULT_CFG[_n] = dict(DEFAULT_CFG['v81'], JUMP_STOP=True, K_J=30.0, stage=0, growth=1.0, v0={'rug': 0.1065, 'hard': 0.1145}, LO_X=2.0,
                           T=_t0, T_goal=14.6, T_step=0.25, T_LEAD=1.5, **_PX_P)
ARMS['v104'] = {'kind': 'runner', 'seed': 104000000, 'beta': 0.0, 'family': 'v60_2', 'gait_k': _B['gait_k'], 'scale': 1.0,
                'label': 'V104 runner from V102 final (exact angle: IMU pitch 8.0 sim = 11.5 on the robot, extreme cost)',
                'start': str(V102_FINAL), 'anchor_ref': str(V102_FINAL)}
ARMS['v105'] = {'kind': 'runner', 'seed': 105000000, 'beta': 0.0, 'family': 'v60_2', 'gait_k': _B['gait_k'], 'scale': 1.0,
                'label': 'V105 runner from V103 final (exact angle: IMU pitch 6.8 sim = 11.5 on the robot, extreme cost)',
                'start': str(V103_FINAL), 'anchor_ref': str(V103_FINAL)}
DEFAULT_CFG['v104'] = dict(_R, JUMP_STOP=True, v_tgt={'rug': 0.213, 'hard': 0.2352}, T_R=8.0, **_PX_R)      # = V102's final speed floor
DEFAULT_CFG['v105'] = dict(_R, JUMP_STOP=True, v_tgt={'rug': 0.2158, 'hard': 0.2373}, T_R=6.8, **_PX_R)     # = V103's final speed floor

# 12-15 REAL -> SIM IMITATION (speedsters/imit_20261215, orchestrate_imit.py; replaces V83a / V105 of the exact-angle run, which are held).
# User 12-15 ~13:55: "take the exact signals from the good walk I had of V101 w1 and make the simulator learn to copy that motion exactly
# (the motion I supported with the wire to hold 11 degrees)". Reference imit_20261215/results/imit_ref_v101w1.json (build_imit_ref.py:
# 28 gait cycles of the held 12-14 20:04:48 rug walk, 26 phase bins: measured joints (bus-age corrected), commanded joints, IMU pitch;
# the Pi's phase = the sim's command.phase, joint order checked: sim reference vs Pi q_ref within 0.002 rad). Runner branch, cfg IM_*:
#   + W_IQ x exp(-mean_j (q_j - Rq_j(phase))^2 / IM_SQ^2)   sim joints (qpos - servo offset, post-step phase) vs the real measured joints
#   + W_IC x exp(-mean_j (target_j - Rc_j(phase0))^2 / IM_SC^2)   this tick's commanded targets vs the real commands
#   + W_IP x exp(-((IMU pitch - Rp(phase)) / IM_SP)^2)   the real pitch at this point of the stride (mean 11.7)
#   weights ramp in over 1-3 s (the launch is not in the reference). PX exact-angle cost at T_R 11.7 = the real walk's mean, NOT
#   gap-corrected (the sim reproduces the real signals themselves). Speed pay capped at V_CAP; speed floor 0.06 m/s (no shuffling).
#   ASSIST_N: "the wire" (Speedster._assist), a vertical pull at the top of the torso, faded to 0 by the controller (V106 only).
# Baseline (V101 w1 deterministic in this env, 3 walks): joint error rms 0.05-0.09 rad, IMU pitch 9.5-10.9 (real 11.7), pitch error rms 1.5-2.6.
_IM = dict(_R, JUMP_STOP=True, T_R=11.7, **_PX_R, IM_REF='imit_20261215/results/imit_ref_v101w1.json', W_IQ=3.0, W_IC=1.0, W_IP=1.5,
           IM_SQ=0.07, IM_SC=0.07, IM_SP=2.0, W_V=0.5, V_CAP=0.12, v_tgt={'rug': 0.06, 'hard': 0.06}, P_PARQUET=0.2)
ARMS['v106'] = {'kind': 'runner', 'seed': 106000000, 'beta': 0.0, 'family': 'v60_2', 'gait_k': _B['gait_k'], 'scale': 1.0,
                'label': 'V106 imitation of the real held V101 w1 rug walk, from V101 w1 itself, with a simulated wire faded out',
                'start': str(V101_W1), 'anchor_ref': str(V101_W1)}
ARMS['v107'] = {'kind': 'runner', 'seed': 107000000, 'beta': 0.0, 'family': 'v60_2', 'gait_k': _B['gait_k'], 'scale': 1.0,
                'label': 'V107 imitation of the real held V101 w1 rug walk, from V102 final, no wire',
                'start': str(V102_FINAL), 'anchor_ref': str(V102_FINAL)}
# smoke (parents, deterministic): rug IMU lean 8.5-9.2 -> PX 12-19 per tick at T_R 11.7, so T_R ramps 9.5 -> 11.7 (0.25 per 20 min, lead-gated
# 1.5 deg, as the precise arms); the per-phase pitch imitation term always aims at the real 10.5-13 curve
_IM.update(T_R=9.5, T_goal=11.7, T_step=0.25, T_LEAD=1.5)
DEFAULT_CFG['v106'] = dict(_IM, ASSIST_N=2.0, ASSIST_H=0.45, ASSIST_STEP=0.25)   # 2 N = 11 % of the 18 N weight, -0.25 N per 30 min
DEFAULT_CFG['v107'] = dict(_IM)

# 12-15 SPRINT (speedsters/sprint_20261215, orchestrate_sprint.py). User 12-15 15:38: "in 2 hours eval today's models and then pick the best
# and fastest to train alone for 2 hours to reach 25 cm/s in real life". At 17:38 the exact-angle and imitation runs stop, each run's own FINAL
# evaluates every checkpoint of today, the controller picks one runner (fastest steady speed; best score within 8 % of it) and writes
# sprint_20261215/pick.json {'arm', 'display', 'stem', 'target', 'cfg'}. V108 continues that checkpoint alone (10 envs) with the speed pushed
# (cfg built by the controller): W_V 1.5, K_T 2, v_tgt raised every 20 min to 1.06 x the training speed toward rug 0.33 / hard 0.36 m/s
# (25 cm/s on the robot / 0.75, the only measured real/sim ratio: V60.2 ~5 cm/s real vs 6.6 sim rug steady); imitation terms, speed cap, wire and
# pitch-target ramps removed; the angle cost (PX at the pick's T_R), Pi target-step stop, margins and every protective stop kept.
SPRINT = HERE / 'sprint_20261215'
_PICK = Path(os.environ.get('SPEED_SPRINT_PICK', str(SPRINT / 'pick.json')))
_pk = json.loads(_PICK.read_text()) if _PICK.exists() else None
if _pk:
    ARMS['v108'] = {'kind': 'runner', 'seed': 108000000, 'beta': 0.0, 'family': 'v60_2', 'gait_k': _B['gait_k'], 'scale': 1.0,
                    'label': f"V108 sprint from {_pk['display']} (speed toward 25 cm/s on the robot)", 'start': _pk['stem'],
                    'anchor_ref': _pk['stem']}
    DEFAULT_CFG['v108'] = dict(_pk['cfg'])

# 12-16 GAIT25 overnight (speedsters/gait25_20261216, orchestrate_gait25.py). User 12-15 ~23:30 after the rug tests: "take these two models
# [V107 w1 g0_70000k: very good, stable, barely needed support, but almost fell BACKWARDS 3 times; V107 w2 g0_72696k: the best, ~1 m without
# support, launches itself FORWARD at the start, lost control after that ~1 m] and teach them the new form of walking required to reach
# 25 cm/s ... either larger steps or running (both legs off the floor) ... 4 models tomorrow ... 9 hours, inspect every 3 hours".
# V108 (2 h, 3x speed pay) kept V107's gait (~36 mm harness steps at 4.1 steps/s, flight share 0.001): the speed must come from a new gait.
# Arms: V109S / V109R from V107 w1, V110S / V110R from V107 w2. S = LONGER STEPS, R = RUNNING (flight phase). New runner-branch cfg terms
# (inactive when the keys are absent):
#   W_S, K_S, S_T, S_CAP, S_T0: per touchdown of a foot after >= 3 swing ticks: d = the foot's advance along the walk line during that swing;
#       + W_S x min(S_CAP, d / S_T) - 0.25 x K_S x min(4, ((1 - d / S_T) / 0.1)^2)   (S_T ramped by the controller toward S_GOAL)
#   W_F, F_MAX: a flight phase (both feet <= 5 % body weight) entered from single support on one foot and ended by landing on the OTHER foot
#       alone = a running step: + W_F x min(F_MAX, flight ticks) x v-gate, paid at the landing (two-foot jumps / same-foot hops earn nothing)
#   W_BO: dense bounce shaping: + W_BO x max(0, 1 - (left + right foot load / body weight)) x v-gate per tick (the vertical force
#       oscillation of a running gait; averages to 0 for a flat walk). v-gate = min(1, v / v_tgt) (hopping in place earns nothing)
#   K_LF, LF_DB, LF_SC, LF_T1: launch lunge cost (V107 w2 "launches itself forward"): before LF_T1 s,
#       K_LF x min(4, (max(0, IMU pitch - (T_R + LF_DB)) / LF_SC)^2) per tick
#   PB_RATE, PB_LO, PB_HI: random BACKWARD pushes after 3 s (rate per s, torso velocity -U(PB_LO, PB_HI) m/s along the walk line, as the
#       harness push test) so the policy learns to recover from backward lean (V107 w1 "almost fell backwards 3 times")
# The back-lean guard K_B / P_LO (pe < P_LO deg) is raised for all four arms (K_B 1 -> 3, P_LO 4 -> 6 deg).
G25 = HERE / 'gait25_20261216'
V107_W1 = HERE / 'imit_20261215' / 'runs' / 'v107' / 'checkpoints' / 'g0_70000k'
V107_W2 = HERE / 'imit_20261215' / 'runs' / 'v107' / 'checkpoints' / 'g0_72696k'
_C107 = json.loads((HERE / 'imit_20261215' / 'runs' / 'v107' / 'reward_cfg.json').read_text())
for _k in ('_history', 'IM_REF', 'W_IQ', 'W_IC', 'W_IP', 'IM_SQ', 'IM_SC', 'IM_SP', 'V_CAP', 'T_goal', 'T_step', 'T_LEAD'):
    _C107.pop(_k, None)
_G25 = dict(_C107, W_V=1.5, K_T=2.0, JUMP_STOP=True, v_tgt={'rug': 0.2073, 'hard': 0.2313}, SPRINT_GOAL={'rug': 0.33, 'hard': 0.36},
            K_B=3.0, P_LO=6.0, P_SC=2.0, K_LF=6.0, LF_DB=1.0, LF_SC=1.5, LF_T1=4.0, PB_RATE=0.03, PB_LO=0.04, PB_HI=0.10)
# PX_LO stays 1.0 (V107's): at 2.5 the angle cost alone was ~4x the speed pay per walk in the baseline (V107 leans ~9.3 IMU vs T_R 11).
# Baseline (V107 w1 / w2 deterministic in this env, 8 walks each, gait25 measure): foot advance per swing median 85.6 / 83.4 mm (rug ~78,
# hard ~90), 3.9 touchdowns/s, bounce 0.135 / 0.13, no running steps (flight 0-2 ticks per walk), launch IMU pitch max 13.6 / 13.5.
# S_T starts at 0.090 m (1.05 x) and is ramped by the controller toward S_GOAL 0.14 m (x1.65 = the 25 cm/s robot goal / today's speed).
_G25S = dict(_G25, W_S=20.0, K_S=8.0, S_T=0.090, S_GOAL=0.14, S_CAP=1.5, S_T0=3.0)
_G25R = dict(_G25, W_F=6.0, F_MAX=8, W_BO=3.0)
for _n, _seed, _par, _pn, _c, _what in (('v109s', 109100000, V107_W1, 'V107 w1', _G25S, 'longer steps'),
                                        ('v109r', 109200000, V107_W1, 'V107 w1', _G25R, 'running (flight phase)'),
                                        ('v110s', 110100000, V107_W2, 'V107 w2', _G25S, 'longer steps'),
                                        ('v110r', 110200000, V107_W2, 'V107 w2', _G25R, 'running (flight phase)')):
    ARMS[_n] = {'kind': 'runner', 'seed': _seed, 'beta': 0.0, 'family': 'v60_2', 'gait_k': _B['gait_k'], 'scale': 1.0,
                'label': f'{_n.upper()} from {_pn}: {_what} toward 25 cm/s on the robot; back-lean guard, launch lunge cost, backward pushes',
                'start': str(_par), 'anchor_ref': str(_par)}
    DEFAULT_CFG[_n] = json.loads(json.dumps(_c))

# 12-16 V111-V113 (speedsters/v111_20261216, orchestrate_v111.py), 10 h, reviews every 3 h. User 12-16 ~10:05 after the GAIT25 videos:
# "take v109 [= V109R w1 g1_74800k, picked by the user], train v111 and give it a massive penalty if the feet don't land on the exact same
# line as the original location of the foot, ^2 as the distance from the first foot increases; v112 takes v109 and loosens the constraints
# even more, a positive reward for running-like motion [Muybridge running sequence: flight, long strides, high knee drive / heel kick,
# forward lean]; v113 tries both approaches at the same time". User chose a HIGHER WALK COMMAND for V112 / V113: the Pi launcher refuses any
# walker whose deploy_config differs from the Pi's shared one (command_range_mps [0, 0.05] included), so the bundle's walk_v_cmd can rise to
# 0.05 at most (reference stride ~6 -> ~11 mm); the Pi software and config, joint limits, the 0.12 rad step stop and the watchdogs are unchanged.
# Parent reward cfg = V109R's cfg in effect when g1_74800k was saved (v111_20261216/parent_cfg_v109r_w1.json). New cfg terms (inactive when absent):
#   CMD_V: this walk's command (V13Env.cmd_fixed; the Pi ramp 0.01 m/s^2 is kept); ramped by the controller 0.03 -> 0.05
#   K_LN, LN_Q, LN_CAP, LN_T0: FOOTPRINT LINE. At each touchdown of a foot (after >= MIN_SWING swing ticks, t >= LN_T0): d = |sideways offset
#       of that foot from its own position at the walk start| in cm (perpendicular to the start heading); g = d^2 up to LN_Q cm, linear beyond
#       with the same slope; cost K_LN x min(LN_CAP, g) (V111: LN_Q 100 = pure d^2, K_LN 0.12, cap 1000 = 120 per touchdown at 32 cm;
#       smoke test: parent feet median 18-34 cm off their start lines over 30 s). LN_SCAP: a protective stop is charged the walk's average
#       line cost per tick x the remaining ticks (cap LN_SCAP) so a stop never escapes the line cost (as PX_SCAP for the angle cost).
#       12-16 window-1 review: the average undercharged (the offset grows over a walk; V111 training completion fell .59 -> .40 while V112
#       without the line held .50): the rate is now max(average so far, the CURRENT rate = mean latest per-foot touchdown cost x touchdowns
#       per tick, LN_SRATE floor per tick); V111 / V113 LN_SRATE 5.0 (~ a full walk's mean line cost per tick), LN_SCAP 6000 -> 9000.
#   W_KN, KN_0, KN_SC, KN_CAP: KNEE DRIVE (heel kick of the running swing): at each touchdown, + W_KN x v-gate x min(KN_CAP,
#       max(0, peak swing knee flexion - KN_0) / KN_SC), knee flexion in degrees from the start crouch (parent peak ~23-26 deg)
V111D = HERE / 'v111_20261216'
_PCF = V111D / 'parent_cfg_v109r_w1.json'
if _PCF.exists():
    V109R_W1 = G25 / 'runs' / 'v109r' / 'checkpoints' / 'g1_74800k'
    _C109 = json.loads(_PCF.read_text())['cfg']
    _LN = dict(K_LN=0.12, LN_Q=100.0, LN_CAP=1000.0, LN_T0=0.5, LN_SCAP=6000.0)   # pure d^2 (cm) up to the cap: 120 per touchdown at 32 cm
    # 12-16 ~11:00 user: "remove the gyro constraints that caused many walks to stop early ... the new faster walk will require the body to
    # shift in ways we did not allow earlier, be more lenient with the new policy to move as it wants". The Pi's own gyro watchdog (3 rad/s
    # protective stop) is a physical safety limit and stays (the robot would stop there anyway); the TRAINING-side gyro margin cost (from
    # G0 2.2 rad/s) is removed for all three arms (G0 2.99 = no cost below the Pi limit). V112 / V113 posture constraints loosened further:
    # angle cost PX_K 0.5 -> 0.1, pitch band K_P 0.6 -> 0, soft joint-speed K_J 5 -> 1 (the Pi 0.12 rad step stop stays), heading cost
    # K_H 0.5 -> 0.25 with a 4 deg free band (was 2), tilt margin from 2 deg inside the Pi boundary (was 4), heading margin from 16 deg (was 12).
    # Kept: launch lunge cost, back-lean guard, backward pushes, every protective stop.
    _NOGYRO = dict(G0=2.99)
    _LOOSE = dict(PX_K=0.1, K_P=0.0, K_J=1.0, K_H=0.25, H_DB=4.0, M_T=2.0, H0=16.0)
    _RUN = dict(W_F=12.0, F_MAX=8, W_BO=3.0, W_H=20.0, H_DS=8.0, H_UL=1.0, H_GAP=6, H_T0=3.0,
                W_S=20.0, K_S=0.0, S_T=0.105, S_GOAL=0.16, S_CAP=1.5, S_T0=3.0,
                W_KN=15.0, KN_0=20.0, KN_SC=5.0, KN_CAP=2.0, CMD_V=0.03, CMD_GOAL=0.05)
    for _n, _seed, _c, _what in (('v111', 111000000, dict(_C109, **_NOGYRO, **_LN), 'footprint line (feet land on their own start line)'),
                                 ('v112', 112000000, dict(_C109, **_NOGYRO, **_LOOSE, **_RUN), 'running-like motion, looser constraints, walk command to 0.05'),
                                 ('v113', 113000000, dict(_C109, **_NOGYRO, **_LOOSE, **_RUN, **_LN), 'footprint line + running-like motion, walk command to 0.05')):
        ARMS[_n] = {'kind': 'runner', 'seed': _seed, 'beta': 0.0, 'family': 'v60_2', 'gait_k': _B['gait_k'], 'scale': 1.0,
                    'label': f'{_n.upper()} from V109R w1 g1_74800k: {_what}', 'start': str(V109R_W1), 'anchor_ref': str(V109R_W1)}
        DEFAULT_CFG[_n] = json.loads(json.dumps(_c))


# 12-17 ~00:50 V121 (user: "lets train the brand new one along side V113"): V113 w1 g0_81200k's real Pi stack (frozen base walker + V113's
# learner; k8 0.5 x residual 0.25 around the walking reference: the learner can move each joint ~+-7 deg) rewarded for copying expert B
# (the Muybridge running form at BlueBot's servo speed, v120_20261217/expert_v120.py) through the IM_REF imitation terms: joint angles
# per phase of the walker's clock (v120_20261217/build_v121_ref.py: expert B aligned to V113's own hip / knee timing, centred on V113's
# own mean posture - V113 cannot reach the expert's taller stance - ankle clamped at the -19.8 deg floor). Runs next to V120 (the brand
# new student with expert B as its reference, v120_20261217/train_v120.py). Base cfg = V113's final live cfg; footprint line OFF (user
# 12-16 23:50: "i only care about speed"); soft jump cost K_J 5 (the V112 fix: stay clear of the Pi 0.12 rad step stop); walk command
# 0.04 (V113 w1's). Every Pi protective stop unchanged.
V113_W1 = V111D / 'runs' / 'v113' / 'checkpoints' / 'g0_81200k'
_C113F = V111D / 'runs' / 'v113' / 'reward_cfg.json'
if _C113F.exists() and V113_W1.with_suffix('.zip').exists():
    _c121 = {k: v for k, v in json.loads(_C113F.read_text()).items() if not k.startswith('_')}
    _c121.update(K_LN=0.0, LN_SCAP=0.0, LN_SRATE=0.0, IM_REF='v120_20261217/results/imit_ref_v121_expertB.json', W_IQ=6.0, IM_SQ=0.15,
                 W_IC=0.0, W_IP=0.0, CMD_V=0.04, CMD_GOAL=0.04, K_J=5.0)
    ARMS['v121'] = {'kind': 'runner', 'seed': 121000000, 'beta': 0.0, 'family': 'v60_2', 'gait_k': _B['gait_k'], 'scale': 1.0,
                    'label': 'V121 from V113 w1 g0_81200k: copy expert B (Muybridge running form) on the Pi stack, speed pay kept',
                    'start': str(V113_W1), 'anchor_ref': str(V113_W1)}
    DEFAULT_CFG['v121'] = _c121


# 12-17 ~01:40 V123 (user before sleeping: restart the two models on the 45 cm/s running teacher for a 10 h night): V113 w1's Pi stack
# copying teacher A7 (v120_20261217/teacher_run_opt_v120.py: 45 cm/s, 51 ms flight per step) through IM_REF on its own 0.51 s clock
# (v120_20261217/results/imit_ref_v123_expertA7.json: hip / knee timing aligned to V113 (shape corr 0.96), centred on V113's posture,
# knee capped at 64.8 deg, ankle floor -19.8). A7's swings are 3-5x V113's and the learner can move ~+-7 deg: this arm measures how far
# the Pi stack can go toward the running form. Same cfg as V121 otherwise; IM_SQ 0.25 so the imitation term still pulls at large errors.
if 'v121' in ARMS:
    ARMS['v123'] = dict(ARMS['v121'], seed=123000000, label='V123 from V113 w1 g0_81200k: copy teacher A7 (45 cm/s run) on the Pi stack, speed pay kept')
    DEFAULT_CFG['v123'] = dict(DEFAULT_CFG['v121'], IM_REF='v120_20261217/results/imit_ref_v123_expertA7.json', IM_SQ=0.25)


def cfg_file(arm):
    return RUNS / arm / 'reward_cfg.json'


def read_cfg(arm):
    f = cfg_file(arm)
    c = json.loads(json.dumps(DEFAULT_CFG[arm]))
    if f.exists():
        try:
            c.update(json.loads(f.read_text()))
        except Exception:                                                  # noqa: BLE001  (partial write: keep defaults this episode)
            pass
    return c


def write_cfg(arm, c, why=''):
    f = cfg_file(arm)
    f.parent.mkdir(parents=True, exist_ok=True)
    c = dict(c)
    hist = []
    if f.exists():
        try:
            hist = json.loads(f.read_text()).get('_history', [])
        except Exception:                                                  # noqa: BLE001
            hist = []
    hist.append({'at': __import__('time').strftime('%Y-%m-%d %H:%M:%S'), 'why': why,
                 'cfg': {k: v for k, v in c.items() if not k.startswith('_')}})
    c['_history'] = hist[-60:]
    tmp = f.with_suffix('.tmp')
    tmp.write_text(json.dumps(c, indent=1))
    tmp.replace(f)


def pitch80(x, c):
    """V80 pitch penalty in units of lam (multiply by LAM): 0 at T, A at T +- half, extreme beyond"""
    e = abs(x - c['T'])
    h = float(c['half'])
    lo = float(c.get('LO_X', 1.0)) if x < c['T'] else 1.0               # 12-14 night 2: backward side x LO_X ("no backward leaning")
    if e <= h:
        return lo * c['A'] * (e / h) ** 2
    d = e - h
    return min(c['CAP'], lo * (c['A'] + c['B'] * (d + d * d) + c['C'] * d ** 3))


_IMREF = {}


def imit_ref(path):
    """12-15: the phase-binned real reference (imit_20261215/build_imit_ref.py), cached per worker: q (bins x 8) measured joints,
    c (bins x 8) commanded joints, p (bins) IMU pitch deg"""
    if path not in _IMREF:
        R = json.loads((HERE / path).read_text())
        _IMREF[path] = {'q': np.asarray(R['q_meas'], float), 'c': np.asarray(R['q_cmd'], float), 'p': np.asarray(R['pitch'], float),
                        'nb': int(R['bins'])}
    return _IMREF[path]


def ref_at(A, phase):
    """circular linear interpolation between bin centres of a phase-binned array (bins first)"""
    nb = A.shape[0]
    x = (phase % 1.0) * nb - 0.5
    i0 = int(math.floor(x))
    f = x - i0
    return (1.0 - f) * A[i0 % nb] + f * A[(i0 + 1) % nb]


def px_cost(xi, T, c):
    """12-15 EXACT ANGLE cost per tick (cfg PX_*; precise arms x LAM, runners raw). On the IMU pitch averaged over the last PX_MA ticks
    (26 = one gait cycle: the stride's own rocking averages out, a lean drift or a slow swing away from T does not): e = |mean - T| deg,
    g = (e / PX_W)^2 up to PX_L deg, beyond that linear with the same slope (never flat, unlike pitch80's cap), x PX_LO when behind
    (leaning back from) the target. Returns (g, mean)."""
    n = int(c.get('PX_MA', 26))
    m = float(np.mean(xi[-n:]))
    e = abs(m - T)
    W, L = float(c.get('PX_W', 0.5)), float(c.get('PX_L', 3.0))
    g = (e / W) ** 2 if e <= L else (L / W) ** 2 + 2.0 * L / W ** 2 * (e - L)
    if m < T:
        g *= float(c.get('PX_LO', 1.0))
    return min(float(c.get('PX_CAP', 1e9)), g), m


def speed_target(c, cls_):
    v0 = (c.get('v0') or {}).get(cls_)
    if not v0:
        return None
    return float(v0) * float(c['growth']) ** int(c['stage'])


class Clear80:
    """per-foot clearance vs V60.2 (same surface class): EMA (alpha 0.15 ~ 6 steps) of lift / apex / swing ticks, initialised at the
    reference. Deficit d = max(0, ref_lift - ema_lift, ref_apex - ema_apex) mm. NO upper limit (no high-step term)."""

    def __init__(self):
        self.ref, self.asym = BASE.get('ref') or {}, BASE.get('asym') or {}
        self.ema = [None, None]
        self.slow = [None, None]
        self.streak = [0, 0]
        self.d = [0.0, 0.0]
        self.since = [0, 0]                      # ticks since this foot's last touchdown (stall = not stepping)

    def touchdown(self, leg, lift, apex, air, cls_):
        R = self.ref.get(cls_)
        if not R:
            return 0, 0.0
        rf = R[leg]
        if self.ema[leg] is None:
            self.ema[leg] = [rf['lift_mean'], rf['apex_mean'], rf['air_mean']]
            self.slow[leg] = rf['lift_mean']
        E = self.ema[leg]
        E[0] += EMA_A * (lift - E[0])
        E[1] += EMA_A * (apex - E[1])
        E[2] += EMA_A * (air - E[2])
        self.slow[leg] += SLOW_A * (lift - self.slow[leg])
        self.d[leg] = max(0.0, rf['lift_mean'] - E[0], rf['apex_mean'] - E[1])
        self.since[leg] = 0
        self.streak[leg] = self.streak[leg] + 1 if (lift < rf['lift_p25'] or apex < rf['apex_p25']) else 0
        return min(max(self.streak[leg] - 2, 0), 5), self.d[leg]

    def tick_terms(self, cls_, walking=True):
        """(deficit term, premature term, asym term) in lam units per tick (before the K weights). walking (t >= 3 s): a foot that has
        not touched down for STALL_TICKS counts as lift 0 (full deficit) - standing still or hovering never escapes the lift floor"""
        R = self.ref.get(cls_)
        if not R:
            return 0.0, 0.0, 0.0
        c1 = c2 = 0.0
        for leg in (0, 1):
            self.since[leg] += 1
            rf = R[leg]
            if walking and self.since[leg] > STALL_TICKS:
                d = max(rf['lift_mean'], rf['apex_mean'])
                c1 += 0.5 * (d + d * d)
                continue
            if self.ema[leg] is None:
                continue
            E = self.ema[leg]
            d = self.d[leg]
            c1 += 0.5 * (d + d * d)
            c2 += 0.5 * (max(0.0, 0.9 - E[2] / max(rf['air_mean'], 1.0)) / 0.1) ** 2
        c4 = 0.0
        if self.slow[0] is not None and self.slow[1] is not None:
            c4 = max(0.0, abs(self.slow[0] - self.slow[1]) - (float(self.asym.get(cls_, 0.0)) + ASYM_MARGIN)) ** 2
        return c1, c2, c4


def gait_ref(arm=None):
    return V66.gait_ref()


def cfg_d(arm=None):
    return V66.cfg_d()


def _new_q():
    return {'n': 0, 'x': [], 'w': [], 'xs': deque(maxlen=CYC_TICKS + 1), 'v': [], 'vt': [], 'cur': [None, None], 'fxy': None, 'trk': None,
            'steps': [], 'drag_ticks': 0, 'flight_ticks': 0, 'drag_ema': 0.0, 'c': {}, 'cfg': None, 'pos': 0.0, 'pos_ticks': 0,
            'prev_sum': None, 'prev_tgt': None, 'lag': np.zeros(8), 'jump_max': 0.0, 'jump_soft': 0.0, 'xi': [],
            'px_sum': 0.0, 'px_ticks': 0, 'pxd': []}


def _acc(Q, k, v):
    Q['c'][k] = Q['c'].get(k, 0.0) + float(v)


def make_env(cd, arm, rank, seed, ref, measure=False, cfg_override=None):
    """measure=True: the arm's reward terms are computed but not applied (stats only). cfg_override: fixed reward cfg (no hot reload)."""
    kind = ARMS[arm]['kind']
    base_init = V60.make_env(cd, 'v60_2_pitch_8_13', rank, seed, ref)

    def _init():
        import dual_env as DE
        import surf
        mon = base_init()                                                 # the V60.2 training env (v50_8 family), built in this worker
        inner = mon.env
        cls = type(inner)
        V5.TILT['limit_deg'] = 99.0                                       # V50 hard 13 deg stop OFF (the Pi rule below replaces it)
        V5.TILT['barrier_from_deg'] = 99.0                                # V50 barrier from 11.5 OFF
        V5.STOPC['cap'] = STOP_CAP
        inner.pitch_on = False                                            # line VLine cost above 12 deg OFF
        inner.band = (-1e9, 1e9)                                          # V60 band cost OFF
        if kind == 'runner':                                              # V100: V60 longitudinal-stability terms OFF (this worker)
            for k_ in ('w_k', 'a_k', 'os_k', 'dv_k', 'dp_k'):
                V60.STAB[k_] = 0.0
        DE.install(inner.env)                                             # measured Pi servo bus (this worker process only)
        DE.STATE['cfg'] = 'A'
        gid = surf.geoms(inner.env)[0]
        DRAG0 = BASE.get('rates') or {}
        cfg_path = cfg_file(arm)
        state = {'mtime': None, 'cfg': cfg_override or read_cfg(arm)}

        def cur_cfg():
            if cfg_override is not None:
                return cfg_override
            try:
                mt = cfg_path.stat().st_mtime
            except OSError:
                mt = None
            if mt != state['mtime']:
                state['mtime'] = mt
                state['cfg'] = read_cfg(arm)
            return state['cfg']

        class Speedster(cls):
            def _surface(self):
                """12-14 06:00: cfg P_PARQUET = share of walks on the harness parquet (sliding mu 0.40-0.50, surf.PARQUET; lvl 0 = the
                friction study's level 0, mu 0.45, 'hard' class). The rest keeps V60's 50 % rug / 50 % friction 4-10."""
                c_ = cur_cfg()
                p = float(c_.get('P_PARQUET', 0.0))
                if p > 0.0 and self.srng.uniform() < p:
                    lv = [int(i) for i in (c_.get('LOW_LEVELS') or [0])]       # 06:50: low-grip curriculum, levels 0-3 (mu 0.45-1.07)
                    i = lv[int(self.srng.integers(len(lv)))]
                    self.lvl = i
                    return dict(surf.PARQUET) if i == 0 else V5.level(i)
                return cls._surface(self)

            def _cycle_cost(self, x_now):
                """V50 gait lock per cycle. V80: one-sided (slower / lower than the v50_8 gait still costs; faster / higher is free).
                V100: recorded only, no cost."""
                G, R, P = self.G, self.ref, V5.GAIT
                step = x_now - G['x0']
                lifts = [max(z) - min(z) if len(z) > 3 else None for z in G['tz']]
                zm = float(np.mean(G['z'])) if G['z'] else None
                rec = {'t': 0.02 * G['n'], 'step_m': step, 'lift_m': lifts, 'z_m': zm}
                G['cyc'].append(rec)
                if kind == 'runner' or not self.gait_on or 0.02 * G['n'] < P['start_s']:
                    return 0.0
                us = V5._u(max(0.0, -(step / R['step_m'] - 1.0) - P['step_band']) / P['rel_unit'])
                ul = []
                for f in (0, 1):
                    if lifts[f] is None:
                        continue
                    rr = lifts[f] / R['lift_m'][f] - 1.0
                    ul.append(V5._u(max(0.0, -rr - P['lift_band_lo']) / P['rel_unit']))
                uh = V5._u(max(0.0, abs(zm - R['z_m']) - P['height_band_m']) / P['height_unit_m']) if zm is not None else 0.0
                c = -P['k'] * (us + (float(np.mean(ul)) if ul else 0.0) + uh)
                rec['cost'] = c
                return c

            def _assist(self, F, h):
                """12-15 imitation, "the wire": a vertical pull of F newtons at a point h m above the torso origin along the torso's
                own up axis (the top of the robot; the torso CoM is ~0.36 m up), applied through xfrc_applied (the env's pushes
                change qvel, they never use it). F <= 0 clears it."""
                d_ = self.env.data
                b_ = int(self.env.model.jnt_bodyid[0])
                if F <= 0.0:
                    d_.xfrc_applied[b_, :] = 0.0
                    return
                pa = d_.xpos[b_] + d_.xmat[b_].reshape(3, 3) @ np.array([0.0, 0.0, h])
                f_ = np.array([0.0, 0.0, F])
                d_.xfrc_applied[b_, 0:3] = f_
                d_.xfrc_applied[b_, 3:6] = np.cross(pa - d_.xipos[b_], f_)

            def step(self, action):
                c0 = self.QS['cfg']
                if 'ASSIST_N' in c0:                                      # 12-15 imitation: the wire (before the physics step)
                    self._assist(float(c0['ASSIST_N']), float(c0.get('ASSIST_H', 0.45)))
                if float(c0.get('PB_RATE', 0.0)) > 0.0 and 0.02 * self.QS['n'] >= 3.0:   # 12-16 GAIT25: random backward push
                    Q0 = self.QS
                    if Q0.get('prng') is None:
                        Q0['prng'] = np.random.default_rng(int(self.srng.integers(1 << 31)))
                    if Q0['prng'].uniform() < float(c0['PB_RATE']) * 0.02:
                        mps = float(Q0['prng'].uniform(float(c0.get('PB_LO', 0.04)), float(c0.get('PB_HI', 0.10))))
                        self.env.data.qvel[0:2] -= mps * np.asarray(self.K['fwd'], float)
                        Q0['pushes'] = Q0.get('pushes', 0) + 1
                self.QS['ph0'] = float(self.env.phase()) if c0.get('IM_REF') else None   # the phase this tick's command is made at
                obs, r, term, trunc, info = cls.step(self, action)
                e = self.env
                Q = self.QS
                c = Q['cfg']
                Q['n'] += 1
                tt = 0.02 * Q['n']
                _, pe, ro = V5.tilt_est(e)                                # degrees; pe = sim pitch + 3.2 (signed), ro = roll
                pe = pe + CAL_TRAIN                                       # robot-equivalent pitch (V60.2 = ~10 on the rug)
                ti = math.hypot(pe, ro)                                   # Pi rule on the robot-equivalent tilt (stricter, not weaker)
                bnd = pi_boundary(pe, ro)
                cls_ = 'rug' if getattr(self, 'lvl', None) == 'rug' else 'hard'
                K = self.K
                xx = float((e.data.qpos[0:2] - K['xy0']) @ K['fwd'])     # advance along the walk line
                Q['xs'].append(xx)
                v = (Q['xs'][-1] - Q['xs'][0]) / (0.02 * (len(Q['xs']) - 1)) if len(Q['xs']) > CYC_TICKS else None
                Q['x'].append(pe)
                gi = e.domain.imu_tilt @ e.gravity_robot()               # 12-14 06:00: what the IMU reads (this walk's random mounting bias)
                pi_ = math.degrees(math.atan2(gi[0], -gi[2])) + V5.TILT['offset_deg'] + CAL_TRAIN
                Q['xi'].append(pi_)
                cmd = float(getattr(e.command, 'forward', CMD) or 0.0)
                ramp = min(1.0, max(0.0, cmd / CMD))
                cur = getattr(self.r9, 'sum', None) or {}
                ps = sum(float(cur.get(k, 0.0)) for k in ('progress', 'grip', 'straight', 'steps'))
                if Q['prev_sum'] is not None and tt >= 3.0 and ramp >= 0.999:
                    Q['pos'] += ps - Q['prev_sum']
                    Q['pos_ticks'] += 1
                Q['prev_sum'] = ps
                if tt >= 3.0 and v is not None:
                    Q['v'].append(v)
                stop = None
                # ---- the Pi's own checks (as the harness, pieval21): joint lag > 6 deg for 0.6 s, then per-tick target step > 0.12 rad;
                #      skipped on the walk-end tick (the walk end resets the targets)
                pi_stop, jdeg = None, 0.0
                if not (term or trunc):
                    tb = e.episode.target_buf
                    tgt = np.asarray(tb[-1], float) if tb else None
                    if tgt is not None:
                        qm = e.data.qpos[e.qpos_idx] - e.servo.joint_offset
                        Q['lag'] = np.where(np.abs(tgt - qm) > PI_LAG_RAD, Q['lag'] + 0.02, 0.0)
                        if np.any(Q['lag'] >= PI_LAG_S - 1e-9):
                            pi_stop = 'pi_lag'
                        elif Q['prev_tgt'] is not None:
                            js = float(np.abs(tgt - Q['prev_tgt']).max())
                            Q['jump_max'] = max(Q['jump_max'], js)
                            jdeg = math.degrees(js)
                            if js > PI_JUMP_RAD:
                                Q['jumps_over'] = Q.get('jumps_over', 0) + 1
                                if c.get('JUMP_STOP'):
                                    pi_stop = 'pi_jump'
                        Q['prev_tgt'] = tgt.copy()
                if kind == 'precise':
                    w = min(1.0, max(0.0, (tt - c['w_t0']) / max(c['w_t1'] - c['w_t0'], 1e-6)))
                    Q['w'].append(w)
                    pp = LAM * pitch80(pi_ if c.get('PITCH_FRAME') == 'imu' else pe, c) * w
                    _acc(Q, 'pitch', pp)
                    px = 0.0
                    if float(c.get('PX_K', 0.0)) > 0.0:                   # 12-15 exact angle (px_cost)
                        g_, m_ = px_cost(Q['xi'], float(c['T']), c)
                        px = LAM * float(c['PX_K']) * g_ * w
                        _acc(Q, 'px', px)
                        if tt >= 3.0:
                            Q['pxd'].append(m_ - float(c['T']))
                    cb = -TILT_RULE['barrier_k'] * max(0.0, ti - (bnd - TILT_RULE['barrier_margin'])) ** 2
                    _acc(Q, 'barrier', -cb)
                    # ---- foot clearance (V66 step detection)
                    cc = 0.0
                    loads = e.foot_forces() / max(float(e.weight), 1e-6)
                    fb = e.foot_bodies
                    fxy = np.array([e.data.xpos[b][:2] for b in fb])
                    pts, _ = e.soles()
                    mg = float(e.model.geom_margin[gid])
                    drag_now = False
                    if Q['trk'] is None:
                        Q['trk'] = Clear80()
                    for leg in (0, 1):                                    # leg 0 = MJCF right chain = PHYSICAL LEFT
                        fz = float(e.data.xpos[fb[leg]][2])
                        zs = 1000.0 * (float(pts[leg][2]) - mg)
                        cu = Q['cur'][leg]
                        if loads[leg] <= LIGHT:
                            if cu is None:
                                Q['cur'][leg] = [1, fz, fz, zs]
                            else:
                                cu[0] += 1
                                cu[2] = max(cu[2], fz)
                                cu[3] = max(cu[3], zs)
                            continue
                        if cu is not None and cu[0] >= MIN_SWING and tt > 0.5:
                            lift, apex, air = 1000.0 * (cu[2] - cu[1]), cu[3], cu[0]
                            sk, d = Q['trk'].touchdown(leg, lift, apex, air, cls_)
                            cs_ = c['K_S'] * LAMC * sk * ramp
                            _acc(Q, 'streak', cs_)
                            cc += cs_
                            Q['steps'].append([leg, round(lift, 3), round(apex, 3), air, round(tt, 2), cls_, round(d, 3)])
                        Q['cur'][leg] = None
                        if loads[leg] <= LOADED and loads[1 - leg] > 0.5 and Q['fxy'] is not None:
                            if float(np.linalg.norm(fxy[leg] - Q['fxy'][leg])) / 0.02 > V_DRAG:
                                drag_now = True
                    if tt > 0.5:
                        Q['drag_ticks'] += int(drag_now)
                        Q['drag_ema'] += (float(drag_now) - Q['drag_ema']) / DRAG_TAU
                        f0 = float((DRAG0.get(cls_) or {}).get('drag_share', 1.0))
                        if drag_now and Q['drag_ema'] > DRAG_EXCESS * f0:
                            cd_ = DRAG_K * LAM * ramp
                            _acc(Q, 'drag', cd_)
                            cc += cd_
                    c1, c2, c4 = Q['trk'].tick_terms(cls_, walking=tt >= 3.0)
                    kc = LAM * ramp
                    _acc(Q, 'clear', kc * c['K_C'] * c1)
                    _acc(Q, 'prem', kc * c['K_PREM'] * c2)
                    _acc(Q, 'asym', kc * c['K_ASYM'] * c4)
                    cc += kc * (c['K_C'] * c1 + c['K_PREM'] * c2 + c['K_ASYM'] * c4)
                    if loads[0] <= LIGHT and loads[1] <= LIGHT and tt > 0.5:
                        Q['flight_ticks'] += 1
                        cf = FLIGHT_K * LAM * ramp
                        _acc(Q, 'flight', cf)
                        cc += cf
                    Q['fxy'] = fxy
                    # ---- speed stage
                    pay = short = 0.0
                    vt = speed_target(c, cls_)
                    if vt and v is not None and tt >= c['speed_t0']:
                        q = v / vt
                        pay = LAM * c['W_V'] * min(1.0, max(0.0, q))
                        short = LAM * c['K_V'] * min(25.0, (max(0.0, 1.0 - q) / 0.1) ** 2)
                        _acc(Q, 'speed_pay', pay)
                        _acc(Q, 'speed_short', short)
                        Q['vt'].append(vt)
                    cj = LAM * (c.get('K_J', 0.0) * min(1.0, (max(0.0, jdeg - 4.5) / (6.88 - 4.5)) ** 2)
                                + c.get('K_JX', 0.0) * max(0.0, jdeg - 6.88))      # Pi step limit (0.12 rad = 6.88 deg), soft
                    _acc(Q, 'jump_soft', cj)
                    pen = -pp - px + cb - cc - short - cj
                    cst = pen + pay
                    if measure:
                        cst = pen = 0.0
                    self.G['extra'] += pen                                # the V50 stop charge covers the V80 penalties
                    if not (term or trunc) and (ti > bnd or pi_stop):     # the Pi floor tilt rule / Pi lag + jump checks = termination
                        stop = 'pi_tilt' if ti > bnd else pi_stop
                        term = True
                        G = self.G
                        ch = float(self.r9.stop_charge()) if hasattr(self.r9, 'stop_charge') else 0.0
                        wt = int(round(WALK_S / 0.02))
                        rate = min(0.0, G['extra'] / max(G['n'], 1), getattr(self, '_ema50', 0.0))
                        cs = max(rate * max(0, wt - G['n']), -STOP_CAP) if G['n'] < wt - 5 else 0.0
                        G['cost_stop'] += -50.0 + ch + cs
                        if not measure:
                            cst += -50.0 + ch + cs
                    r = float(r) + cst
                else:                                                     # ---- V100 runner: speed + alive + fall, nothing else
                    loads = e.foot_forces() / max(float(e.weight), 1e-6)
                    if loads[0] <= LIGHT and loads[1] <= LIGHT and tt > 0.5:
                        Q['flight_ticks'] += 1
                    # ---- 12-16 GAIT25: swing advance per step, running steps (alternating flight), bounce (stats always; reward by cfg)
                    g5 = Q.get('g5')
                    if g5 is None:
                        g5 = Q['g5'] = {'sw': [None, None], 'st': 'D', 'fl': 0, 'fl_from': None, 'adv': [], 'runs': 0, 'run_ticks': 0,
                                        'bo': 0.0, 'bo_n': 0, 'r_s': 0.0, 'r_f': 0.0}
                    vt_ = float(c['v_tgt'][cls_] if isinstance(c['v_tgt'], dict) else c['v_tgt'])
                    vv_ = v if v is not None else (xx / max(tt, 0.02))
                    gate_v = min(1.0, max(0.0, vv_ / vt_)) if vt_ > 0 else 0.0
                    fxy_ = [np.asarray(e.data.xpos[b][:2], float) for b in e.foot_bodies]
                    r_s = r_f = r_bo = r_h = r_kn = c_ln = 0.0
                    s_t = c.get('S_T')
                    qk_ = np.asarray(e.data.qpos[e.qpos_idx] - e.servo.joint_offset, float)   # 12-16 V111-V113: knees, footprint line
                    lat_ = np.asarray(K['lat'], float)
                    if 'y0' not in g5:                                    # each foot's own start position (sideways) and the start crouch
                        g5['y0'] = [float((fxy_[i] - K['xy0']) @ lat_) for i in (0, 1)]
                        g5['q0'] = qk_.copy()
                        g5['km'] = [None, None]
                        g5['ln'], g5['kn'] = [], []
                    for leg in (0, 1):
                        sw = g5['sw'][leg]
                        if loads[leg] <= LIGHT:
                            kf_ = math.degrees(float(qk_[2 + 4 * leg] - g5['q0'][2 + 4 * leg]))   # knee flexion (+) from the start crouch
                            g5['km'][leg] = kf_ if g5['km'][leg] is None else max(g5['km'][leg], kf_)
                            if sw is None:
                                g5['sw'][leg] = [1, fxy_[leg].copy()]
                            else:
                                sw[0] += 1
                            continue
                        if sw is not None and sw[0] >= MIN_SWING and tt > 0.5:
                            d_ = float((fxy_[leg] - sw[1]) @ np.asarray(K['fwd'], float))
                            if tt >= 3.0:
                                g5['adv'].append(d_)
                            if s_t and float(c.get('W_S', 0.0)) > 0.0 and tt >= float(c.get('S_T0', 3.0)):
                                q_ = d_ / float(s_t)
                                r_s += (float(c['W_S']) * min(float(c.get('S_CAP', 1.5)), max(0.0, q_))
                                        - 0.25 * float(c.get('K_S', 0.0)) * min(4.0, (max(0.0, 1.0 - q_) / 0.1) ** 2))
                            dl_ = 100.0 * abs(float((fxy_[leg] - K['xy0']) @ lat_) - g5['y0'][leg])   # cm off this foot's own start line
                            km_ = g5['km'][leg]
                            if tt >= 3.0:
                                g5['ln'].append(dl_)
                                if km_ is not None:
                                    g5['kn'].append(km_)
                            if float(c.get('K_LN', 0.0)) > 0.0 and tt >= float(c.get('LN_T0', 0.5)):
                                lq_ = float(c.get('LN_Q', 4.0))
                                gl_ = dl_ ** 2 if dl_ <= lq_ else lq_ ** 2 + 2.0 * lq_ * (dl_ - lq_)
                                cf_ = float(c['K_LN']) * min(float(c.get('LN_CAP', 40.0)), gl_)
                                c_ln += cf_
                                g5.setdefault('lc', [None, None])[leg] = cf_      # 12-16 w1 review: latest cost per foot (stop charge)
                                g5['ln_td'] = g5.get('ln_td', 0) + 1
                            if float(c.get('W_KN', 0.0)) > 0.0 and km_ is not None and tt >= float(c.get('KN_T0', 3.0)):
                                r_kn += float(c['W_KN']) * gate_v * min(float(c.get('KN_CAP', 2.0)),
                                                                        max(0.0, km_ - float(c.get('KN_0', 24.0))) / float(c.get('KN_SC', 5.0)))
                        g5['sw'][leg] = None
                        g5['km'][leg] = None
                    st_now = ('A' if (loads[0] <= LIGHT and loads[1] <= LIGHT) else
                              ('L0' if loads[1] <= LIGHT else ('L1' if loads[0] <= LIGHT else 'D')))
                    if st_now == 'A' and tt > 0.5:
                        if g5['st'] != 'A':
                            g5['fl_from'] = {'L0': 0, 'L1': 1}.get(g5['st'])
                            g5['fl'] = 0
                        g5['fl'] += 1
                    elif g5['st'] == 'A':                                 # landing
                        if g5['fl_from'] is not None and st_now == ('L1' if g5['fl_from'] == 0 else 'L0'):
                            g5['runs'] += 1
                            g5['run_ticks'] += g5['fl']
                            if float(c.get('W_F', 0.0)) > 0.0 and tt >= 1.0:
                                r_f = float(c['W_F']) * min(float(c.get('F_MAX', 8)), g5['fl']) * gate_v
                        g5['fl'], g5['fl_from'] = 0, None
                    # 12-16 01:50 review: HANDOVER (single support on one foot -> single support on the other): double-support ticks and the
                    # lowest total foot load in between (stats always; reward with cfg W_H). The path from walking to running.
                    tot_ = float(loads[0] + loads[1])
                    if st_now in ('L0', 'L1'):
                        if g5.get('ho_ss') is not None and st_now != g5['ho_ss'] and tt > 0.5:
                            hm_ = g5['ho_min'] if g5['ho_min'] < 8.0 else tot_
                            gap_ok = (g5['n'] - g5.get('ho_last', -99)) >= int(c.get('H_GAP', 6))
                            if gap_ok:
                                g5['ho_last'] = g5['n']
                                if tt >= 3.0:
                                    g5.setdefault('ho_ds', []).append(g5['ho_d'])
                                    g5.setdefault('ho_mn', []).append(hm_)
                                if float(c.get('W_H', 0.0)) > 0.0 and tt >= float(c.get('H_T0', 3.0)):
                                    r_h = float(c['W_H']) * gate_v * (max(0.0, 1.0 - g5['ho_d'] / float(c.get('H_DS', 6.0)))
                                                                      + float(c.get('H_UL', 1.0)) * max(0.0, 1.0 - hm_))
                        g5['ho_ss'], g5['ho_d'], g5['ho_min'] = st_now, 0, 9.0
                    else:
                        g5['ho_d'] = g5.get('ho_d', 0) + int(st_now == 'D')
                        g5['ho_min'] = min(g5.get('ho_min', 9.0), tot_)
                    g5['n'] = g5.get('n', 0) + 1
                    g5['st'] = st_now
                    bo_ = max(0.0, 1.0 - float(loads[0] + loads[1]))
                    if tt >= 3.0:
                        g5['bo'] += bo_
                        g5['bo_n'] += 1
                    if float(c.get('W_BO', 0.0)) > 0.0 and tt >= 1.0:
                        r_bo = float(c['W_BO']) * bo_ * gate_v
                    clf = 0.0
                    if float(c.get('K_LF', 0.0)) > 0.0 and tt < float(c.get('LF_T1', 4.0)):   # launch lunge (forward) cost
                        clf = float(c['K_LF']) * min(4.0, (max(0.0, pi_ - (float(c['T_R']) + float(c.get('LF_DB', 1.5))))
                                                          / float(c.get('LF_SC', 1.5))) ** 2)
                    if r_s:
                        _acc(Q, 'stride', r_s)
                    if r_f:
                        _acc(Q, 'run_step', r_f)
                    if r_bo:
                        _acc(Q, 'bounce', r_bo)
                    if r_h:
                        _acc(Q, 'handover', r_h)
                    if float(c.get('K_LN', 0.0)) > 0.0 and tt >= float(c.get('LN_T0', 0.5)):   # 12-16 V111: average line cost per tick
                        Q['ln_sum'] = Q.get('ln_sum', 0.0) + c_ln
                        Q['ln_ticks'] = Q.get('ln_ticks', 0) + 1
                    if r_kn:
                        _acc(Q, 'knee_drive', r_kn)
                    if c_ln:
                        _acc(Q, 'foot_line', c_ln)
                    if clf:
                        _acc(Q, 'lunge', clf)
                    if not (term or trunc) and (ti > bnd or pi_stop):
                        stop = 'pi_tilt' if ti > bnd else pi_stop
                        term = True
                    vv = v if v is not None else (xx / max(tt, 0.02))
                    pay = c['W_V'] * (min(vv, float(c['V_CAP'])) if 'V_CAP' in c else vv) / c['V0']   # 12-15 imitation: capped pay
                    if float(c.get('PAY_T1', 0.0)) > 0.0 and tt < float(c['PAY_T1']):   # 12-14 V101: speed pay ramps in over the launch
                        pay *= tt / float(c['PAY_T1'])
                    vt = float(c['v_tgt'][cls_] if isinstance(c['v_tgt'], dict) else c['v_tgt'])
                    short = 0.25 * c['K_T'] * min(4.0, (max(0.0, 1.0 - vv / vt) / 0.1) ** 2) if vt > 0 else 0.0
                    if tt < float(c.get('SHORT_T0', 0.0)):                # 12-14 05:00: no below-target cost during the launch (as V80)
                        short = 0.0
                    cj = (c.get('K_J', 0.0) * min(1.0, (max(0.0, jdeg - 4.5) / (6.88 - 4.5)) ** 2)   # soft: stay clear of the Pi step limit
                          + c.get('K_JX', 0.0) * max(0.0, jdeg - 6.88))
                    Q['jump_soft'] += cj
                    _acc(Q, 'jump_soft', cj)
                    cm = 0.0
                    if c.get('K_M', 0.0) > 0.0:                           # 12-14 04:35: margin to the Pi's own stops (see docstring)
                        m_t, g0, h0 = float(c.get('M_T', 4.0)), float(c.get('G0', 2.2)), float(c.get('H0', 12.0))
                        mt = max(0.0, (m_t - (bnd - ti)) / m_t)
                        mg = max(0.0, (float(np.linalg.norm(e.gyro_robot())) - g0) / max(3.0 - g0, 1e-6))
                        mh = max(0.0, (abs(math.degrees(float(e.heading_error()))) - h0) / max(20.0 - h0, 1e-6))
                        cm = float(c['K_M']) * (min(1.5, mt) ** 2 + min(1.5, mg) ** 2 + min(1.5, mh) ** 2)
                        _acc(Q, 'margin', cm)
                    ch = 0.0
                    if c.get('K_H', 0.0) > 0.0:                           # 12-14 V101: straighter - heading error vs the start heading
                        hd = abs(math.degrees(float(e.heading_error())))
                        ch = float(c['K_H']) * min(4.0, (max(0.0, hd - float(c.get('H_DB', 2.0))) / float(c.get('H_SC', 8.0))) ** 2)
                        _acc(Q, 'straight', ch)
                    cb = 0.0
                    if c.get('K_B', 0.0) > 0.0:                           # 12-14 16:50 V101: backward-lean guard (rug launches tipping back)
                        cb = float(c['K_B']) * min(4.0, (max(0.0, float(c.get('P_LO', 3.0)) - pe) / float(c.get('P_SC', 2.0))) ** 2)
                        _acc(Q, 'back_lean', cb)
                    cpt = 0.0
                    if c.get('K_P', 0.0) > 0.0:                           # 12-14 night 2: hold the physical "perfect angle" (IMU frame)
                        cpt = float(c['K_P']) * min(float(c.get('CAP_P', 6.0)), (abs(pi_ - float(c['T_R'])) / float(c.get('HW_P', 1.5))) ** 2)
                        _acc(Q, 'pitch_band', cpt)
                    cpx = 0.0
                    if float(c.get('PX_K', 0.0)) > 0.0:                   # 12-15 exact angle (px_cost), weight ramps in over the lean-in
                        w0_, w1_ = float(c.get('w_t0', 1.0)), float(c.get('w_t1', 3.0))
                        wr = min(1.0, max(0.0, (tt - w0_) / max(w1_ - w0_, 1e-6)))
                        g_, m_ = px_cost(Q['xi'], float(c['T_R']), c)
                        cpx = float(c['PX_K']) * g_ * wr
                        Q['px_sum'] += cpx
                        Q['px_ticks'] += 1
                        _acc(Q, 'px', cpx)
                        if tt >= 3.0:
                            Q['pxd'].append(m_ - float(c['T_R']))
                    rim = 0.0
                    if c.get('IM_REF'):                                   # 12-15 real -> sim imitation of the held V101 w1 rug walk
                        Rf = imit_ref(c['IM_REF'])
                        w0_, w1_ = float(c.get('w_t0', 1.0)), float(c.get('w_t1', 3.0))
                        wi = min(1.0, max(0.0, (tt - w0_) / max(w1_ - w0_, 1e-6)))
                        ph1 = float(e.phase())                            # after the step (the measured joints / IMU are post-step)
                        qm_ = np.asarray(e.data.qpos[e.qpos_idx] - e.servo.joint_offset, float)
                        eq = float(np.mean((qm_ - ref_at(Rf['q'], ph1)) ** 2))
                        tb_ = e.episode.target_buf
                        ec = (float(np.mean((np.asarray(tb_[-1], float) - ref_at(Rf['c'], Q['ph0'])) ** 2))
                              if (tb_ and Q.get('ph0') is not None) else None)
                        dp_ = pi_ - float(ref_at(Rf['p'], ph1))
                        rq = math.exp(-eq / float(c.get('IM_SQ', 0.07)) ** 2)
                        rc = math.exp(-ec / float(c.get('IM_SC', 0.07)) ** 2) if ec is not None else 0.0
                        rp = math.exp(-(dp_ / float(c.get('IM_SP', 2.0))) ** 2)
                        wq, wc, wp = float(c.get('W_IQ', 0.0)), float(c.get('W_IC', 0.0)), float(c.get('W_IP', 0.0))
                        rim = wi * (wq * rq + wc * rc + wp * rp)
                        _acc(Q, 'im_q', wi * wq * rq)
                        _acc(Q, 'im_c', wi * wc * rc)
                        _acc(Q, 'im_p', wi * wp * rp)
                        if tt >= 3.0:
                            Q.setdefault('imq', []).append(math.sqrt(eq))
                            Q.setdefault('imp', []).append(dp_)
                            if ec is not None:
                                Q.setdefault('imc', []).append(math.sqrt(ec))
                    rr = (pay + c['ALIVE'] - short - cj - cm - ch - cb - cpt - cpx + rim + r_s + r_f + r_bo - clf + r_h
                          + r_kn - c_ln)                                  # 12-16 V111-V113: knee drive, footprint line
                    _acc(Q, 'speed_pay', pay)
                    _acc(Q, 'alive', c['ALIVE'])
                    _acc(Q, 'target_short', short)
                    if term:
                        s_ = stop or str((info.get('line') or {}).get('stop') or (info.get('v9') or {}).get('stop') or '')
                        if s_ and s_ != 'ended' and Q['n'] < int(round(WALK_S / 0.02)) - 5:
                            rr -= c['FALL']
                            _acc(Q, 'fall', c['FALL'])
                            if float(c.get('PX_SCAP', 0.0)) > 0.0 and Q['px_ticks']:   # 12-15: a stop never escapes the angle cost
                                chg = min(float(c['PX_SCAP']), Q['px_sum'] / Q['px_ticks'] * max(0, int(round(WALK_S / 0.02)) - Q['n']))
                                rr -= chg
                                _acc(Q, 'px_stop', chg)
                            if float(c.get('LN_SCAP', 0.0)) > 0.0 and (Q.get('ln_ticks') or float(c.get('LN_SRATE', 0.0)) > 0.0):   # 12-16 V111
                                lnt_ = Q.get('ln_ticks', 0)                       # a stop never escapes the line cost (floor: also < LN_T0)
                                lr_ = Q.get('ln_sum', 0.0) / lnt_ if lnt_ else 0.0   # the walk's average line cost per tick so far
                                g5s = Q.get('g5') or {}                           # 12-16 w1 review: the average undercharged stops (the
                                lcs = [x for x in (g5s.get('lc') or []) if x is not None]   # offset grows over a walk) -> charge at
                                if lcs and lnt_:                                  # least the CURRENT offset's rate and the floor LN_SRATE
                                    lr_ = max(lr_, float(np.mean(lcs)) * g5s.get('ln_td', 0) / lnt_)
                                lr_ = max(lr_, float(c.get('LN_SRATE', 0.0)))
                                chg2 = min(float(c['LN_SCAP']), lr_ * max(0, int(round(WALK_S / 0.02)) - Q['n']))
                                rr -= chg2
                                _acc(Q, 'ln_stop', chg2)
                    Q['vt'].append(vt)
                    r = 0.0 if measure else rr
                if term or trunc:
                    info = dict(info)
                    ln = dict(info.get('line') or {})
                    if stop:
                        ln['stop'] = stop
                    X = np.asarray(Q['x'])
                    st = X[int(3.0 / 0.02):] if len(X) > int(3.0 / 0.02) else X[:0]
                    XI = np.asarray(Q['xi'])
                    sti = XI[int(3.0 / 0.02):] if len(XI) > int(3.0 / 0.02) else XI[:0]
                    S_ = [s for s in Q['steps'] if s[4] >= 3.0]
                    lifts = [[s[1] for s in S_ if s[0] == lg] for lg in (0, 1)]
                    apexs = [[s[2] for s in S_ if s[0] == lg] for lg in (0, 1)]
                    mn = lambda a: float(np.mean(a)) if len(a) else None  # noqa: E731
                    ln['speed'] = {'arm': arm, 'surface': cls_, 'ticks': Q['n'], 't': tt,
                                   'v_ss': mn(Q['v']), 'v_tgt': mn(Q['vt']),
                                   'pitch_mean': mn(st), 'pitch_std': float(np.std(st)) if len(st) else None,
                                   'pitch_min': float(np.min(st)) if len(st) else None, 'pitch_max': float(np.max(st)) if len(st) else None,
                                   'in_band': float(np.mean(np.abs(st - 10.0) <= 1.0)) if len(st) else None,
                                   'pitch_mean_imu': mn(sti), 'in_band_imu': float(np.mean(np.abs(sti - 10.0) <= 1.0)) if len(sti) else None,
                                   'level': str(getattr(self, 'lvl', '')),
                                   'abs_err': float(np.mean(np.abs(st - 10.0))) if len(st) else None,
                                   'lift_mean': [mn(lifts[0]), mn(lifts[1])], 'apex_mean': [mn(apexs[0]), mn(apexs[1])],
                                   'low_share': float(np.mean([s[6] > 0.5 for s in S_])) if S_ else None, 'n_steps': len(S_),
                                   'flight_ticks': Q['flight_ticks'], 'drag_ticks': Q['drag_ticks'],
                                   'pos_per_tick': Q['pos'] / Q['pos_ticks'] if Q['pos_ticks'] else None,
                                   'costs': {k: round(v_, 3) for k, v_ in Q['c'].items()},
                                   'stage': c.get('stage'), 'jump_max_deg': math.degrees(Q['jump_max']), 'jumps_over': Q.get('jumps_over', 0), 'pitch_start_max': float(np.max(X[:150])) if len(X) else None}
                    if float(c.get('PX_K', 0.0)) > 0.0:                   # 12-15 exact angle stats (IMU frame, after 3 s)
                        T_ = float(c['T_R'] if kind == 'runner' else c['T'])
                        D = np.asarray(Q['pxd'])
                        ln['speed'].update({'T_used': T_, 'px_dev': float(np.mean(np.abs(D))) if len(D) else None,
                                            'px_dev_signed': float(np.mean(D)) if len(D) else None,
                                            'ma_sd': float(np.std(D)) if len(D) else None,
                                            'in_tgt_imu': float(np.mean(np.abs(sti - T_) <= 1.0)) if len(sti) else None})
                    g5 = Q.get('g5')
                    if g5 is not None:                                    # 12-16 GAIT25 stats (after 3 s)
                        A_ = g5['adv']
                        ln['speed'].update({'adv_mm': 1000.0 * float(np.median(A_)) if A_ else None, 'n_adv': len(A_),
                                            'run_steps': g5['runs'], 'run_ticks': g5['run_ticks'],
                                            'bounce': g5['bo'] / g5['bo_n'] if g5['bo_n'] else None, 'pushes': Q.get('pushes', 0),
                                            'S_T': c.get('S_T'),
                                            'ds_med': float(np.median(g5['ho_ds'])) if g5.get('ho_ds') else None,
                                            'ho_min_med': float(np.median(g5['ho_mn'])) if g5.get('ho_mn') else None,
                                            'n_ho': len(g5.get('ho_ds', [])),
                                            'ln_med_cm': float(np.median(g5['ln'])) if g5.get('ln') else None,     # 12-16 V111-V113
                                            'ln_p90_cm': float(np.percentile(g5['ln'], 90)) if g5.get('ln') else None,
                                            'kn_med_deg': float(np.median(g5['kn'])) if g5.get('kn') else None,
                                            'cmd_v': float(getattr(self, 'cmd_fixed', None) or 0.025)})
                    if c.get('IM_REF'):                                   # 12-15 imitation stats (after 3 s)
                        ln['speed'].update({'im_q_rms': mn(Q.get('imq', [])), 'im_c_rms': mn(Q.get('imc', [])),
                                            'im_p_abs': mn(np.abs(Q.get('imp', []))) if Q.get('imp') else None,
                                            'assist_n': float(c.get('ASSIST_N', 0.0))})
                    info['line'] = ln
                return obs, r, term, trunc, info

            def reset(self, *a, **k):
                self.QS = _new_q()
                self.QS['cfg'] = cur_cfg()
                if self.QS['cfg'].get('CMD_V'):                           # 12-16 V112/V113: this walk's command (V13Env.cmd_fixed)
                    self.cmd_fixed = float(self.QS['cfg']['CMD_V'])
                return cls.reset(self, *a, **k)
        inner.__class__ = Speedster
        inner.QS = _new_q()
        inner.QS['cfg'] = cur_cfg()
        mon.reset(seed=seed + rank)
        return mon
    return _init


if __name__ == '__main__':
    print(json.dumps({'arms': ARMS, 'lam': LAM, 'lamc': LAMC, 'cal_train': CAL_TRAIN, 'cfg': {a: read_cfg(a) for a in ARMS},
                      'pitch80': {x: round(pitch80(x, DEFAULT_CFG['v80']), 2) for x in (10, 9.5, 9, 8.5, 8, 7, 12, 13)}}, indent=1, default=str))
