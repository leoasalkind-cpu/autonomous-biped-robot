"""V13 line-keeping campaign 2026-12-09 evening (SIMULATION ONLY, Mac). Shared definitions.

PARENT (frozen, read-only): v13_cl_str_4000k = experiments/walk_v13/runs/v13_20261203/CL_straight/checkpoints/checkpoint_4000k
  zip sha256 e5bf6d77...  vecnormalize sha256 452863f4...  (the Pi walker; user pick 2026-12-09 19:00, "estimated speed 10 cm/s")

TRAINING ENV = the parent's own V13Env, CL lane, 'straight' objective, 15 s episodes, the saved V13 training state (C13.push_state), every
protective stop unchanged (15 deg tilt, 3 rad/s, heading 20 deg, fall, broken hardware). Identical for both arms:
  * 1.839 kg (V7 placement 1.76 kg + 79 g converter, position ESTIMATED and jittered: campaign_20261209 c3.install_1839)
  * per-episode surface 55 % parquet / 15 % medium grip / 30 % rug (surface_20261209 ranges; ESTIMATES)
LINE = the straight line through the torso's ground position at reset along the start heading (the green line in the videos); y = the torso's
signed sideways distance from it (the black dot). Simulator position: REWARD ONLY, never a policy input (policy inputs unchanged: the parent's
116 Pi-available entries). Measured once per gait cycle (the stepping reference's phase wrap): d = |mean y over that cycle| in cm, so the
normal +-1-2 cm sway inside a step is not charged.

ARMS (the only difference):
  v13_line_pow2   cost per cycle = w * min(d, CAP)^2          (1 cm -> 1w, 2 cm -> 4w, 5 cm -> 25w, CAP 10 cm -> 100w, flat beyond)
  v13_line_accum  per cycle  - a * (d_k - d_{k-1})              (moving away costs, coming back pays; telescopes, i.e. immediate feedback)
                             - e * min(d_k, CAP)                (staying out keeps accumulating loss every cycle)
                             + b  if d_k < NEAR and the cycle moved forward >= half the commanded distance  (never paid standing still)
  Weights from the parent audit (results/audit.json, 50 episodes): the parent's net reward per cycle is NEGATIVE (-9.4; falls carry the
  stop charge, ending early never pays), its progress pay is +6.27 per cycle, and the existing straightness terms are SATURATED (pen.straight
  -11.9 per cycle, near its maximum: no extra cost for more drift). Rule: w = 0.4 x progress pay per cycle / 25, i.e. a steady 5 cm costs
  40 % of the progress pay (w = 0.100: 1 cm 0.1, 2 cm 0.4, 5 cm 2.5, 10 cm 10 per cycle); e = 5w (steady 5 cm costs the same in both arms);
  a = 2e; b = e.
  19:49 (user): 15 s walks are too short for the drift to build up -> new arms with 30 s walks (walk_ticks 1500; per-tick reward sizes do not
  depend on the walk length: kT = period / 2dt). v13_line30_pow2 = the same power-2 line cost; v13_line30_pow2_head = the same + wh *
  min(h, 10 deg)^2 per cycle on |cycle-mean heading error| (deg; the policy OBSERVES heading error, unlike the sideways position);
  wh = w = 0.100 (5 deg costs the same as 5 cm). Both from the parent. Evaluation: 30 s walks (EVAL_S).
  19:52 (user, map screenshot): the path is a straight line at a DIFFERENT SLOPE from the green line - that slope is what to correct. Parent
  smoke (30 s): heading error ~2 deg but travel angle ~6 deg (crabbing), 24 cm off after 24 s. The pow2_head arm was replaced before training:
    v13_line30_slope      ws * min(slope, 15 deg)^2 per cycle, slope = atan2(|dy|, dx) of the cycle-mean torso position over the last 3 cycles
                          (~13 cm of walking; local: caused by the last steps, inside the ~2 s discount horizon); ws = 0.100 (5 deg = 2.5)
    v13_line30_slope_pos  the same + the power-2 distance cost w * min(d, 10)^2 (a reason to come back to the line)
  Note: the existing straight_b lateral-velocity part shares one min(1, .) cap with the cross-track part, so it is silent once >2.3 cm off."""
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PKG = HERE.parents[1]
EXP = PKG / 'experiments'
for p in (str(EXP / 'campaign_20261209'), str(EXP / 'surface_20261209')):
    if p not in sys.path:
        sys.path.insert(0, p)
import c3 as C3  # noqa: E402  (adds overnight / walk_v22 / walk_v13_2 paths)
import surf as S  # noqa: E402

RES = HERE / 'results'
RUNS = HERE / 'runs'
PARENT = EXP / 'walk_v13/runs/v13_20261203/CL_straight/checkpoints/checkpoint_4000k'
PARENT_LABEL = 'v13_cl_str_4000k'
PARENT_SHA = 'e5bf6d770b7505978b36c56533d5872923efe883871a948ff58bdc1e0406b3ed'
MIX = [(0.55, 'parquet'), (0.15, 'medium'), (0.30, 'rug')]
CAP_CM = 10.0
NEAR_CM = 1.0
ARMS = {'v13_line_pow2': {'mode': 'pow2', 'seed': 30000000, 'seconds': 15.0},           # 15 s walks; stopped 19:49 at 2125k (user: walks too short)
        'v13_line_accum': {'mode': 'accum', 'seed': 30010000, 'seconds': 15.0},         # 15 s walks; stopped 19:49 at 2162k
        'v13_line30_slope': {'mode': 'slope', 'seed': 30020000, 'seconds': 30.0},        # 30 s walks; power-2 cost on the travel SLOPE (user 19:50)
        'v13_line30_slope_pos': {'mode': 'slope_pos', 'seed': 30030000, 'seconds': 30.0}}  # 30 s walks; slope + the power-2 distance cost
ARMS['v13_line30p_slope'] = {'mode': 'slope', 'seed': 30040000, 'seconds': 30.0, 'pitch': True}        # + forward-pitch cost (user 20:00)
ARMS['v13_line30p_slope_pos'] = {'mode': 'slope_pos', 'seed': 30060000, 'seconds': 30.0, 'pitch': True}
ACTIVE = ('v13_line30p_slope', 'v13_line30p_slope_pos')
# forward-pitch cost (user 20:00: "make sure the torso does not pass 13 degrees so the physical robot does not fall forward"). Estimated robot
# pitch = the Pi pitch formula on the simulated gravity vector (atan2(g_x, -g_z), + = nose down; V13.2 sign check) + 3.2 deg (measured standing
# offset robot vs sim, V13.2). V13.2's cubic from 13 deg cut time above 13 deg 0.83 -> 0.31 s per 10 s walk (overnight, 160 walks) but not to
# zero; stronger here: k * max(0, est - 12)^2 per tick, k 0.134 (13 deg = V13.2's 14 deg cost; 14 deg 4x V13.2's). Shaping only: the training
# stop stays the simulator's plain 15 deg total tilt.
PITCH = {'offset_deg': 3.2, 'free_deg': 12.0, 'k': 0.134, 'power': 2, 'report_deg': 13.0}
SLOPE_WIN = 3                                       # cycles: travel direction from the cycle-mean torso position 3 cycles back (~13 cm of walking)
SLOPE_CAP_DEG = 15.0
SLOPE_MIN_DX_M = 0.005
# 22:20 (user): next run from BOTH picks, new loss "to finally get rid of the diagonal drifting" (user idea 21:51: direction vector of the
# drift vs the green line, cubic so it is large already above ~2 deg). Mode 'dir', replacing the 3-cycle slope cost and the distance cost:
#   travel direction = least-squares line through the last DIR.win_strides + 1 cycle-mean torso positions (~4 strides, ~16 cm, ~2 s);
#   theta = |angle to the green line| (the CROSS-product / sideways share, not the dot product: cos 8 deg = 0.990, flat at small angles);
#   cost per stride = wd * min(theta / 2 deg, 5)^3 (2 deg 1 wd, 4 deg 8 wd, 6 deg 27 wd, 8 deg 64 wd, cap 10 deg 125 wd);
#   bonus +0.5 per stride when theta < 1 deg and the stride moved forward (the "reward when aligned" part).
#   Why fitted over 4 strides: measured single-stride angle noise SD 5.7-7.2 deg (2 strides 3.3-4.8, 3 strides 2.8-3.8) vs a true slope of
#   ~5 deg -> a cube of the single-stride angle would mostly punish noise.
# Strength is TUNED DURING TRAINING (user 22:22 "a fast way to learn how strong the penalty should be"): every DIR.update_steps the trainer
# compares the mean whole-walk slope of the training walks since the last update with DIR.target_deg and multiplies wd by
# clip(exp(0.5 (slope - target) / target), 0.7, 1.5) (bounds w_min..w_max); if walks completed drop > 0.08 below, or speed below 90 % of, the
# first post-warm-up window, wd backs off x0.8 instead. The weight reaches the env workers through runs/<arm>/dir_weight.json (read at reset).
# Both arms also loosen the existing nose-heading reward (straight_b w_head 0.3 -> 0.15, free zone 1.5 -> 5 deg) so the robot may turn its nose
# against the crab (HELD: drift side is set by the per-seed robot variation; nose stays on target while the path drifts). The 13 deg pitch
# cost (PITCH) stays. Pi heading stop (20 deg) and every protective stop unchanged.
DIR = {'win_strides': 4, 'unit_deg': 2.0, 'power': 3, 'cap_deg': 10.0, 'w0': 0.15, 'bonus': 0.5, 'bonus_deg': 1.0, 'target_deg': 2.0,
       'w_min': 0.05, 'w_max': 1.5, 'update_steps': 200_000, 'gain': 0.5, 'step_lo': 0.7, 'step_hi': 1.5, 'backoff': 0.8,
       'compl_drop': 0.08, 'speed_frac': 0.90, 'min_walks': 20}
HEAD_LOOSE = {'w_head': 0.15, 'head_free_deg': 5.0}
ARMS['v13_dir_s6258'] = {'mode': 'dir', 'seed': 30300000, 'seconds': 30.0, 'pitch': True, 'straight_b': HEAD_LOOSE,
                         'init': str(RUNS / 'v13_line30p_slope/final/ln_final_6258k')}
ARMS['v13_dir_sp5600'] = {'mode': 'dir', 'seed': 30310000, 'seconds': 30.0, 'pitch': True, 'straight_b': HEAD_LOOSE,
                          'init': str(RUNS / 'v13_line30p_slope_pos/checkpoints/ln_5600k')}
ACTIVE_DIR = ('v13_dir_s6258', 'v13_dir_sp5600')
# 12-10 ~01:45 (user): "train the robot with a very large loss if the subsequent step is not in the same line as the one before".
# Real floor: v13_line_tilt_6258k crabs ~24 deg (travel 21 deg right, IMU nose ~3 deg left); a heading trim (+20) put the path on the
# line but the whole robot then points ~22-27 deg left (crab hidden, not removed). Sim sweep (crab_hiproll_20261210/sim_crab_sweep.py):
# a WEAK RIGHT HIP-ROLL SERVO (kp x0.4) makes the same policy crab -31 deg (travel -30, nose -3) = the real robot; weak left -> +34;
# both weak -> -1; hip-pitch / knee / ankle zero offsets of 3-4 deg -> ~+9. Real log: right hip roll sits 1.3 deg off its command vs
# left 0.6. Mode 'foot':
#   FOOTPRINT LINE cost: touchdown of foot f = its load rises above td_on x body weight after being below td_off; footprint = that
#   foot's ground xy in the start-line frame (after start_s). At each touchdown: theta = |angle of the least-squares line through
#   that foot's last win_prints footprints vs the green line|; cost = wf * min(theta / 2 deg, 5)^3 (2 deg 1 wf, 4 deg 8 wf, 8 deg 64 wf,
#   10+ deg 125 wf), + bonus when theta < 1 deg and the step moved forward. Both feet -> 2 touchdowns per stride.
#   wf AUTO-TUNED as the dir arms (target: whole-walk footprint-line angle <= 2 deg, mean of both feet), cap 3.0 (20x the start).
#   HARDWARE randomisation per episode (the cause): hip-roll servo stiffness kp x U(lo, hi) per side (arm 'hw').
#   Normal heading reward (no HEAD_LOOSE): face straight AND step straight. 13 deg pitch cost kept. Start: the tilt-fix walker.
FOOT = {'win_prints': 4, 'unit_deg': 2.0, 'power': 3, 'cap_deg': 10.0, 'w0': 0.15, 'bonus': 0.5, 'bonus_deg': 1.0, 'target_deg': 2.0,
        'w_min': 0.05, 'w_max': 3.0, 'update_steps': 200_000, 'gain': 0.5, 'step_lo': 0.7, 'step_hi': 1.5, 'backoff': 0.8,
        'compl_drop': 0.08, 'speed_frac': 0.90, 'min_walks': 20, 'td_on': 0.3, 'td_off': 0.05, 'start_s': 1.0, 'min_dx_m': 0.01,
        'stat_key': 'foot_line_deg'}
DIR['stat_key'] = 'walk_slope_deg'
# 02:40 fix: the first hour (both arms at the 20x weight cap) stalled at 10.5-11 deg (random arm) / ~16 deg (weak-right arm) because
# the cubic was FLAT beyond cap_deg 10: a 16 deg robot got the same cost for 15 deg -> no gradient. Now: cubic up to cap_deg, then
# LINEAR with the cubic's slope at cap_deg (37.5 units per deg), so every degree pays at any crab size; w0 0.05, w_max 1.0.
FOOT['w0'], FOOT['w_max'] = 0.05, 1.0


def foot_cost_units(th_deg):
    u, c, pw = FOOT['unit_deg'], FOOT['cap_deg'], FOOT['power']
    if th_deg <= c:
        return (th_deg / u) ** pw
    return (c / u) ** pw + pw * (c / u) ** (pw - 1) / u * (th_deg - c)      # 2 deg 1, 4 deg 8, 10 deg 125, 16 deg 350, 30 deg 875
TILT_FINAL = str(RUNS / 'v13_line30p_slope/final/ln_final_6258k')
ARMS['v13_foot_rand'] = {'mode': 'foot', 'seed': 30400000, 'seconds': 30.0, 'pitch': True, 'init': TILT_FINAL,
                         'hw': {'L': (0.4, 1.0), 'R': (0.4, 1.0)}}            # any robot: each hip roll 40-100 % stiffness
ARMS['v13_foot_rweak'] = {'mode': 'foot', 'seed': 30410000, 'seconds': 30.0, 'pitch': True, 'init': TILT_FINAL,
                          'hw': {'L': (0.85, 1.0), 'R': (0.35, 0.6)}}         # this robot: weak right hip roll
ACTIVE_FOOT = ('v13_foot_rand', 'v13_foot_rweak')
# 12-10 ~01:50 (user, overnight, unattended): stage S = straight footprints (13 cm after 30 s), then F1.1_15 -> F1.2_20 -> F1.3_25
# (+5 cm/s each, each from the previous), straight path and forward tilt < 13 deg kept, learning to ACCELERATE (not jump) to the speed.
# Speed mode (arm key 'speed', run files spd.json / pitch.json written by the trainer's tuners, read at every reset):
#   the env's own walking command = v_now (V13Env.cmd_fixed) ramped from 0 at accel m/s^2 (epi pi accel = the Pi bundle's
#   command_accel_mps2; the command is a policy input and drives the reference stepping pattern);
#   speed tracking per gait cycle: + SPD.w * (1 - min(1, |cycle forward speed - mean command over the cycle| / SPD.band));
#   curriculum (trainer, every update): walks completed >= adv_compl and early stops (< early_s) <= early_frac_max -> v_now += step
#   (up to the target); completed < ret_compl -> v_now -= step; early stops > early_frac_max -> accel x0.8 (>= accel_min), else
#   accel back toward accel0. Pitch: k x1.3 when the window's mean time above 13 deg (est) > pitch_hi_s (cap 4x PITCH k).
# 12-10 12:15 (user): v31.2 from v31 (v31_strait_feet_13514k), a STRONGER straight-stepping penalty "until the black line lands on the
# green line", up to 8 h with evaluations every 2 h. Overnight the footprint weight tuner backed off to 0.23 (completions dropped);
# v31.2: start 0.5, cap 5.0, back-off only on a 0.12 completion drop; + distance from the green line (pos_w * min(d, 10 cm)^2 per
# gait cycle, d = |cycle-mean sideways| cm) so the path also comes back ONTO the line. Robots: left hip roll 70-100 %, right 35-100 %.
V31 = str(RUNS / 'v31_strait_feet/best/v31_strait_feet_13514k')
ARMS['v31.2'] = {'mode': 'foot', 'seed': 30600000, 'seconds': 30.0, 'pitch': True, 'init': V31, 'hw': {'L': (0.7, 1.0), 'R': (0.35, 1.0)},
                 'w0': 0.5, 'w_max': 5.0, 'compl_drop': 0.12, 'pos_w': 0.1}
# 12:25 user: renamed - the 8 h run of the v31.2 settings is called v32 (v31.2 stopped at 78k to give the video render the CPU).
ARMS['v32'] = dict(ARMS['v31.2'], seed=30700000, target_deg=0.5)
# 13:30 user A/B: v33 = v32 + PER-FOOT START-LINE cost: each foot's ground position at reset (standing, before walking) defines that
# foot's own line parallel to the green line; at every touchdown cost += wd * footline_k * d^2 (d = |footprint sideways - that foot's
# start sideways| in cm; linear beyond 10 cm with the same slope), scaled by the same auto-tuned weight wd as the angle cost.
# wd 0.5, k 0.2: 2 cm -> 0.4 per touchdown, 5 cm -> 2.5, 10 cm -> 10. Everything else identical to v32 (only v33 sets footline_k).
ARMS['v33'] = dict(ARMS['v32'], seed=30800000, footline_k=0.2)
# 15:35 user: v34 = v33 + HIP ROLL at touchdown vs its HOME angle (user: "the home position is the good place to want the robot to keep
# feet" ... "in terms of the hip not being in the proper angle"). d = the hip-roll joint angle the servo reports (qpos - joint offset,
# what the policy observes), OUTWARD + for both legs, minus its home value (0). At every touchdown of leg f:
# cost wd * leg_k * min(|d|, 10)^2 (no free band; the V11 lean term is free below 4 deg and ignores one-in / one-out); plus
# wd * leg_asym_k * (mean d of the left leg's last 4 touchdowns - mean d of the right leg's last 4)^2 (one leg consistently tucked).
# The policy SENSES its hip-roll angles every tick, so this cost lands on something it can feel and correct.
ARMS['v34'] = dict(ARMS['v33'], seed=30900000, leg_k=1.0, leg_asym_k=2.0)   # 1.5 deg ~ a step's walking pay at wd 0.5   # 12:52 user: <= 1 cm per 1 m (0.57 deg) -> tuner aims at 0.5 deg
# 12-10 20:00 user: "a new penalty which tracks the vector going out of each foot's forward direction and makes sure it stays parallel to
# the green line and also keeps its distance from it constant: moving away from that starting distance increases the loss, moving back
# towards the starting distance decreases the loss ... we should also have the same vector for the forward of the centre of the torso".
# v35 = v34 + (FIXED weights, not scaled by the tuner weight wd, which v34 had backed off to ~0.09):
#   fyaw_k  each touchdown: foot forward vector vs the green line, psi = foot yaw - its yaw standing at reset (deg):
#           cost fyaw_k * min(|psi|, 10)^2 (+ 20 per deg beyond 10)           0.04: 5 deg -> 1.0 (~ one step's walking pay), 10 deg -> 4
#   fsh_k   each touchdown: d = |footprint sideways - this foot's start sideways| (cm, capped 20): reward -fsh_k * (d - d at its previous
#           touchdown) -> moving away costs, moving back pays the same back (potential shaping: weaving nets 0, only drift counts)
#   tyaw_k  each gait cycle: torso heading (cycle mean) vs the green line, cost tyaw_k * min(|h|, 10)^2 (+ 20 per deg beyond 10)
#   tsh_k   each gait cycle: torso cycle-mean sideways d (cm, capped 20) vs the previous cycle's: reward -tsh_k * (d - d_prev)
# The torso + foot yaw terms forbid hiding the crab by turning the nose (v32-v34 learned nose -5..-9 deg with a +5..+9 deg crab).
# Both start as a FORK of their parent run at 11.6M (copy of the run dir: checkpoint, tuner weight, pitch k), so steps stay matched.
_NEW = {'fyaw_k': 0.04, 'fsh_k': 1.0, 'tyaw_k': 0.08, 'tsh_k': 1.0}
ARMS['v35'] = dict(ARMS['v34'], seed=31000000, **_NEW)
ARMS['v32.2'] = dict(ARMS['v32'], seed=31100000, **_NEW)   # user 20:05: v32 looked best on the normal robot -> same new terms on v32
# 12-10 21:10 user: "start v36 with the strong enough penalty". v35's fixed-weight vector terms were drowned out: the tuner weight wd
# that scales the footprint / start-line costs rose 0.13 -> 2.55 after the fork, so the vector terms fell from ~25 % to ~1.5 % of the
# straightness penalty and foot / torso direction did not move vs the v34 control (training logs 11.6M -> 14.3M). v36 = v35 with the four
# vector terms MULTIPLIED BY wd (new_wd), sized so that at v35's 14.4M state (wd ~2) foot + torso direction ~ 40 % of the footprint +
# start-line cost: fyaw_k 0.45, tyaw_k 0.9 (x11 the v35 values per unit wd), shaping fsh_k / tsh_k 11. They now rise and back off with wd.
# Forked from v35 ln_14400k (= v34 + 2.8M steps of v35).
ARMS['v36'] = dict(ARMS['v35'], seed=31200000, new_wd=1, fyaw_k=0.45, tyaw_k=0.9, fsh_k=11.0, tsh_k=11.0)
# 12-10 21:35 user: distance from the line should already be strong at 2 cm and grow every cm ("their is no reason for the penalty to
# become effective only after 10 cm of drift"), linear term 3*d. v37 = v36 with:
#   distance cost u(d) = 3*d + 0.2*d^2 (d in cm; beyond 20 cm linear with the slope at 20) x wd, for EACH FOOT vs its own start line (every
#   touchdown; replaces 0.2*d^2) and for the TORSO cycle-mean vs the green line (every gait cycle; replaces the fixed 0.1*d^2, now x wd).
#   1 cm 3.2, 2 cm 6.8, 3 cm 10.8, 5 cm 20, 10 cm 50 (old foot: 0.2 / 0.8 / 1.8 / 5 / 20; a 2 deg footprint line = 1 per touchdown).
#   footprint-line angle counted only when that foot's 4 prints span >= 5 cm forward (was 1 cm: during the slow launch the angle through
#   prints 1-3 cm apart is mostly noise and v36 charged it heavily).
# Forked from v36's newest 400k checkpoint.
ARMS['v37'] = dict(ARMS['v36'], seed=31300000, dist_lin=3.0, dist_sq=0.2, fl_min_dx=0.05)
# 12-10 22:15 user: replace v37 with v38 = v37 + a LARGER foot / torso direction penalty. In v36 / v37 the nose stayed 3-6 deg right and
# the feet ~6 deg (training logs flat; video arrows all tilted right): turning the nose partly hides the crab in the path, which lowers the
# footprint / distance costs more than the quadratic direction cost charges (soft near zero). v38 (all x wd as in v36 / v37):
#   torso direction per gait cycle  tyaw_lin * |h| + tyaw_k * h^2  = 6 |h| + 1.5 h^2   (was 0.9 h^2):  2 deg 18 (3.6), 5 deg 67 (22.5)
#     h = cycle-mean heading vs the green line, so the step-to-step sway cancels and is not charged
#   foot direction per touchdown    1.35 psi^2  (3x v36 / v37; no linear part: feet land mid-sway)
# Forked from v37's newest 400k checkpoint.
ARMS['v38'] = dict(ARMS['v37'], seed=31400000, fyaw_k=1.35, tyaw_k=1.5, tyaw_lin=6.0)
# 12-11 00:05 user: keep v36 + v38, start v39 from the current v36 and train all three; "increase the penalty for the tilt during the
# first 10 cm of walking so we can eliminate the early stopping at the launch". Measured (v36 / v38 at 20.4M, 64 walks each): 11 / 9 walks
# stopped within the first 10 cm, by the GYRO (3 rad/s) and HEADING (20 deg) stops at 0.3-2.3 s with est pitch only 1-9 deg (1 tilt stop).
# Cause: a protective stop costs only -50 (+ the V11 base charge) while the straightness terms (x wd 5) cost ~-60k per walk and are NOT
# charged on a stop, so ending the walk early is cheap (the robot can jerk into the gyro / heading stop). v39 = v36 + (fixed weights):
#   stop_charge   on a protective stop: + (remaining walk ticks) x (cost per tick: the worse of this walk so far and this worker's running
#                 average over completed walks) -> stopping costs what walking the rest at the usual penalty rate would have cost
#   launch (forward travel < 10 cm), per tick: tilt 2 x max(0, est pitch - 11)^2 (13 deg -> 8, 15 deg -> 32),
#                 body rotation rate 5 x max(0, |w| - 1.5 rad/s)^2, heading 1 x max(0, |h| - 8 deg)^2   (the stops: 15 deg, 3 rad/s, 20 deg)
ARMS['v39'] = dict(ARMS['v36'], seed=31500000, stop_charge=1.0, launch_m=0.10, launch_tilt_k=2.0, launch_tilt_deg=11.0,
                   launch_gyro_k=5.0, launch_gyro_rad=1.5, launch_head_k=1.0, launch_head_deg=8.0)
# 12-11 00:20 user: replace v39 with v40 = v39 + a penalty for TWISTING the torso faster than 1 rad/s ("then we can count the number of
# stops we eliminated"). Measured (v36, 24 training walks): yaw rate while walking median 0.22, p95 0.82, p99 1.57 rad/s; both gyro stops
# were yaw twists (3.05 / 2.52 rad/s) and all 4 heading stops were fast launch twists (yaw 2.2-2.7 rad/s at 0.9-1.9 s); tilt stops were not.
# Every tick, whole walk: twist_k * max(0, |yaw rate| - twist_rad)^2 = 20 * (|w_z| - 1.0)^2  (1.5 -> 5, 2 -> 20, 3 -> 80 per tick), w_z = torso
# angular velocity about its own up axis (free-joint qvel, body frame) = what the IMU gyro reads. Forked from v39's newest 400k checkpoint.
# Stop charge capped at 5000 in v40 (v39's reached -110k on one walk: such lumps inflate the reward normaliser and shrink every other
# signal; with gamma 0.99 the policy weighs ~2 s ahead, so -5000 already far exceeds what any stop could save).
ARMS['v40'] = dict(ARMS['v39'], seed=31600000, twist_k=20.0, twist_rad=1.0, stop_cap=5000.0)
# 12-11 02:15 user (overnight, unattended): v40 trains alone until it plateaus; then "stay close to the green line" variants, in order:
#   v41.1 STRONGER   v41.2 STARTS CLOSER TO THE LINE (linear part, felt from the first cm)   v41.3 BOTH
# all = v40 (stop charge, launch limits, twist, foot / torso direction, hip roll, footprint line unchanged) with the two distance costs
# replaced, both x the tuner weight wd, uncapped (linear beyond 20 cm with the slope at 20 cm):
#   each foot vs its start line, per touchdown   fl_lin * d + fl_sq * d^2        (v40: 0.2 d^2)
#   torso cycle-mean vs the green line, per cycle to_lin * d + to_sq * d^2       (v40: fixed 0.1 d^2 capped at 10 cm, NOT x wd)
#   at wd 5, foot 2 / 5 / 10 cm: v40 4 / 25 / 100, v41.1 12 / 75 / 300, v41.2 19 / 62 / 175, v41.3 42 / 150 / 450
#            torso 2 / 10 cm:    v40 0.4 / 10,     v41.1 6 / 150,     v41.2 17 / 125,     v41.3 36 / 300
for _n, _seed, _kw in (('v41.1', 31710000, {'fl_lin': 0.0, 'fl_sq': 0.6, 'to_lin': 0.0, 'to_sq': 0.3}),
                       ('v41.2', 31720000, {'fl_lin': 1.5, 'fl_sq': 0.2, 'to_lin': 1.5, 'to_sq': 0.1}),
                       ('v41.3', 31730000, {'fl_lin': 3.0, 'fl_sq': 0.6, 'to_lin': 3.0, 'to_sq': 0.3})):
    ARMS[_n] = dict(ARMS['v40'], seed=_seed, **_kw)
# 12-11 08:30 user: 8 h run. v41.4 = v41.2 (40.8M, the night's #1) + a STRONGER penalty for crossing 12 deg forward tilt "so we can
# teach it to walk more stable", goal: time above 13 deg ~0 while keeping v41.2's straightness / closeness to the line / completions.
# v41.2's own pitch cost (tuned k at its cap 0.536 x (p-12)^2) was ~-370 per walk vs ~-45k of straightness costs (<1 %), so lean grew.
# Every tick, fixed (not x wd): tilt_lin * e + tilt_sq * e^2, e = max(0, est pitch - 12 deg) = 10 e + 20 e^2: 13 -> 30, 14 -> 100, 15 -> 210.
ARMS['v41.4'] = dict(ARMS['v41.2'], seed=31740000, tilt_lin=10.0, tilt_sq=20.0, tilt_free=12.0)
# 12-11 08:45 user: when v41.4 has ~0 time above 13 deg and keeps v41.2's performance, restart the speed ladder: F1.10, F1.11, F1.12
# (then F1.13 / F1.14 / F1.15 if all succeed), each +5 % top speed over the previous, from the previous stage; next stage only when the
# model keeps its straightness / closeness to the line, stays below 13 deg and has mastered the new speed. Speed barely follows the
# command (v41.2: cmd 0.025 -> 0.108 / 0.096 m/s normal / weak-right, cmd 0.045 -> 0.123 / 0.108), so each stage = v41.4 settings +
# (from the run's arm_override.json, written by day_1211.py): cmd_v = 0.025 x (1 + 0.05 n) (the Pi's --floor-speed for that stage) and
# a speed reward per gait cycle spd_w * (1 - min(1, |cycle speed - spd_target| / spd_band)), spd_target = the measured v41.4 speed x
# (1 + 0.05 n), spd_w 50, spd_band 0.01 m/s.
for _i in range(10, 16):
    ARMS[f'F1.{_i}'] = dict(ARMS['v41.4'], seed=31800000 + 10000 * (_i - 10))
SPD = {'w': 3.0, 'band': 0.05, 'early_s': 8.0, 'step': 0.01, 'adv_compl': 0.70, 'ret_compl': 0.55, 'early_frac_max': 0.15,
       'accel0': 0.02, 'accel_min': 0.008, 'pitch_hi_s': 0.3, 'pitch_k_max': 4 * 0.134}
# 02:00 user naming: v13 (the tilt-fix walker v13_line_tilt_6258k) is TRAINED INTO v31_strait_feet (footprints parallel to the green line); v31 -> F1.1_15 -> F1.2_20 -> F1.3_25
# (-> F1.4_30 -> F1.5_35 only if time remains before the 10 h deadline and every model performs well)
for _n, _s in (('v31_strait_feet', 30500000), ('F1.1_15', 30510000), ('F1.2_20', 30520000), ('F1.3_25', 30530000), ('F1.4_30', 30540000),
               ('F1.5_35', 30550000), ('v31_strait_feet_r', 30560000)):
    ARMS[_n] = {'mode': 'foot', 'seed': _s, 'seconds': 30.0, 'pitch': True, 'init': TILT_FINAL, 'hw': {'L': (0.85, 1.0), 'R': (0.35, 0.6)}}
EVAL_S = 30.0
HEAD_CAP_DEG = 10.0
SEEDS = {'AUDIT': 30050000, 'DEV': 30100000, 'HELD': 30200000}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def dumps(o):
    return json.dumps(o, indent=1, default=float)


def weights():
    f = RES / 'weights.json'
    return json.loads(f.read_text()) if f.exists() else None


def cfg_d(seconds=15.0):
    import env_v132
    import common13 as C13
    root = C13.RUNS / 'v13_20261203'
    cal = json.loads((root / 'calibration.json').read_text())
    cd = C13.cfg_d_for(C13.load_config(root / 'config_used.json'), 'CL', 'straight', cal, seconds=float(seconds))   # = env_v132.cfg_d() at 15 s
    cd['robust']['juan'] = {**cd['robust']['juan'], 'heavy_kg': [1.76, 1.76], 'p_heavy': 1.0}
    return cd


def ranges():
    R = json.loads((S.RES / 'surface_ranges.json').read_text())['ranges']
    return {'parquet': R['parquet'], 'medium': R['medium'], 'rug': R['rug']}


def draw_surface(rng):
    w = np.array([m[0] for m in MIX])
    name = MIX[int(rng.choice(len(MIX), p=w / w.sum()))][1]
    r = ranges()[name]
    u = lambda v: float(rng.uniform(v[0], v[1])) if isinstance(v, (list, tuple)) else float(v)  # noqa: E731
    return S.spec(name, (r['mu'][0], r['mu'][1]), int(r['condim']), u(r['torsion']), u(r['solref_t']), u(r['solimp_w']), u(r['margin']))


def _cls():
    import env_v132  # noqa: F401  (adds the walk_v13 stack paths)
    from env_v13 import V13Env

    class VLine(V13Env):
        def __init__(self, cfg_d, mode, W, pitch=False, hw=None):
            V13Env.__init__(self, cfg_d)
            self.mode, self.W = mode, dict(W or {})
            self.hw = hw
            self.pitch_on = bool(pitch)
            self.sp = None
            self.K = None

        def _draw_friction(self, rng_seed):
            lo, hi = self.sp['mu']
            return float(np.random.default_rng([int(rng_seed), int(self._fcount), 37]).uniform(lo, hi)), self.sp['name']

        def reset(self, *a, **k):
            fs = getattr(self, 'force_surface', None)
            self.sp = draw_surface(self.np_random) if fs is None else fs
            S.apply_surface(self.env, self.sp)
            self.pitch_k = PITCH['k']
            if self.W.get('pitch_file'):
                try:
                    self.pitch_k = float(json.loads(Path(self.W['pitch_file']).read_text())['k'])
                except Exception:                               # noqa: BLE001
                    pass
            if self.W.get('spd_file'):                          # speed curriculum: this episode's command and ramp
                try:
                    sp = json.loads(Path(self.W['spd_file']).read_text())
                    self.cmd_fixed = float(sp['v'])
                    self.epi['pi']['accel'] = float(sp['accel'])
                except Exception:                               # noqa: BLE001  (keep the previous episode's values)
                    pass
            if self.W.get('cmd_v'):                             # F1.10+: this stage's fixed walking command and the Pi ramp
                self.cmd_fixed = float(self.W['cmd_v'])
                self.epi['pi']['accel'] = float(self.W.get('cmd_accel', 0.01))
            obs, info = V13Env.reset(self, *a, **k)
            if self.mode in ('dir', 'foot'):
                self.wd = float(self.W['w0'])
                try:
                    self.wd = float(json.loads(Path(self.W['wd_file']).read_text())['wd'])
                except Exception:                               # noqa: BLE001  (file mid-write: keep the start weight)
                    pass
            e = self.env
            hr = None
            if self.hw:                                          # hip-roll servo stiffness per side (servo.kp is redrawn at every reset)
                hr = {sd: float(self.np_random.uniform(*self.hw[sd])) for sd in ('L', 'R')}
                e.servo.kp[0] = e.servo.kp[0] * hr['L']
                e.servo.kp[4] = e.servo.kp[4] * hr['R']
            y0 = float(e.yaw())
            f = np.array([math.cos(y0), math.sin(y0)])
            self.K = {'xy0': e.data.qpos[0:2].copy(), 'yaw0': y0, 'fwd': f, 'lat': np.array([-f[1], f[0]]), 'ph': None, 'cyc_y': [], 'cyc_x0': 0.0,
                      'cyc_n': 0, 'd_prev': 0.0, 'd': [], 'cost': {'pow': 0.0, 'away': 0.0, 'stay': 0.0, 'near': 0.0, 'head': 0.0, 'slope': 0.0, 'dir': 0.0, 'bonus': 0.0},
                      'R': 0.0, 'n': 0, 'n_cyc': 0, 'cyc_h': [], 'hd': [], 'cyc_xs': [], 'cm_xy': [], 'sl': [], 'dl': [], 'pitch_cost': 0.0, 'above13': 0,
                      'pitch_est_max': -90.0, 'fp': ([], []), 'air': [False, False], 'fl': [], 'hr': hr}
            self.K['cost']['foot'] = 0.0
            self.K['cost']['fbonus'] = 0.0
            self.K['cost']['spd'] = 0.0
            self.K['cost']['fline'] = 0.0
            self.K['cost']['leg'] = 0.0
            for _c in ('fyaw', 'fsh', 'tyaw', 'tsh', 'launch', 'stopc', 'twist', 'tilt', 'spd2'):
                self.K['cost'][_c] = 0.0
            self.K['fyaw'] = [[], []]
            self.K['fax'] = [self._foot_axis(ff) for ff in (0, 1)]       # (axis, sign, standing yaw) of each foot's forward vector
            self.K['foot0'] = [float((e.data.xpos[e.foot_bodies[ff]][:2] - self.K['xy0']) @ self.K['lat']) for ff in (0, 1)]
            if not hasattr(self, '_leg_roots'):
                import blue_bot_rl.robot as _R
                self._leg_roots = [e.model.body(n).id for n in _R.LEG_ROOTS]
            self.K['leg0'] = [self._leg_out_deg(ff) for ff in (0, 1)]
            self.K['legd'] = [[], []]
            self.K['legang'] = [[], []]
            self.K['fdev'] = [[], []]
            self.K.update({'cyc_cmd': [], 'v_cyc': [], 'xt': []})
            return obs, info

        @staticmethod
        def _lin_sq(d, a, b):                                   # v41: a d + b d^2 (cm), linear beyond 20 cm with the slope at 20 cm
            dc = min(d, 20.0)
            return a * d + b * dc * dc + 2.0 * b * 20.0 * max(0.0, d - 20.0)

        def _dist_u(self, d):                                   # v37: 3 d + 0.2 d^2 (cm), linear beyond 20 cm with the slope at 20
            a, b = float(self.W['dist_lin']), float(self.W.get('dist_sq', 0.2))
            dc = min(d, 20.0)
            return a * d + b * dc * dc + 2.0 * b * 20.0 * max(0.0, d - 20.0)

        def _nw(self):                                          # v36: the vector terms scale with the tuner weight wd (v35: fixed)
            return float(self.wd) if self.W.get('new_wd') else 1.0

        def _foot_axis(self, f):                                # the foot-body axis that points most forward when standing
            e, K = self.env, self.K
            R = e.data.xmat[e.foot_bodies[f]].reshape(3, 3)
            best = max(((ax, sg) for ax in range(3) for sg in (1.0, -1.0)), key=lambda t: t[1] * float(R[:2, t[0]] @ K['fwd']))
            v = best[1] * R[:2, best[0]]
            return best[0], best[1], math.atan2(float(v @ K['lat']), float(v @ K['fwd']))

        def _foot_yaw_deg(self, f):                             # foot forward vector vs the green line, minus its standing yaw (+ = left)
            e, K = self.env, self.K
            ax, sg, y0 = K['fax'][f]
            v = sg * e.data.xmat[e.foot_bodies[f]].reshape(3, 3)[:2, ax]
            a = math.atan2(float(v @ K['lat']), float(v @ K['fwd'])) - y0
            return math.degrees((a + math.pi) % (2 * math.pi) - math.pi)

        def _leg_out_deg(self, f):                              # frontal-plane leg angle vs the world vertical, OUTWARD + (deg)
            e = self.env
            d = e.data
            left = e.root_rot()[:, 1].copy()
            left[2] = 0.0
            left /= max(float(np.linalg.norm(left)), 1e-9)
            v = d.xpos[e.foot_bodies[f]] - d.xpos[self._leg_roots[f]]
            ang = math.degrees(math.atan2(float(v @ left), float(-v[2])))
            return ang if f == 0 else -ang

        @staticmethod
        def _v_ss(xt):                                          # steady forward speed: fit of x over the second half of the walk (>= 6 s)
            A = np.asarray(xt)
            if len(A) < 10:
                return None
            sel = A[:, 0] >= max(6.0, A[-1, 0] / 2)
            return float(np.polyfit(A[sel, 0], A[sel, 1], 1)[0]) if sel.sum() >= 5 else None

        @staticmethod
        def _foot_line(K, absolute=True):                       # whole-walk footprint line per foot vs the green line (deg), mean of the feet
            out = []
            for fp in K['fp']:
                P = np.asarray(fp)
                if len(P) >= 4 and np.ptp(P[:, 0]) > 0.05:
                    a = math.degrees(math.atan(np.polyfit(P[:, 0], P[:, 1], 1)[0]))
                    out.append(abs(a) if absolute else a)
            return float(np.mean(out)) if out else None

        def line_terms(self, d_cm, moved_ok, h_deg=0.0, slope_deg=None):
            W, K = self.W, self.K
            c = {'pow': 0.0, 'away': 0.0, 'stay': 0.0, 'near': 0.0, 'head': 0.0, 'slope': 0.0}
            if self.mode in ('pow2', 'pow2_head', 'slope_pos'):
                c['pow'] = -W['w'] * min(d_cm, CAP_CM) ** 2
            if self.mode in ('slope', 'slope_pos') and slope_deg is not None:
                c['slope'] = -W['ws'] * min(slope_deg, SLOPE_CAP_DEG) ** 2
            if self.mode == 'pow2_head':
                c['head'] = -W['wh'] * min(h_deg, HEAD_CAP_DEG) ** 2
            elif self.mode == 'accum':
                c['away'] = -W['a'] * (min(d_cm, CAP_CM) - min(K['d_prev'], CAP_CM))
                c['stay'] = -W['e'] * min(d_cm, CAP_CM)
                c['near'] = W['b'] if (d_cm < NEAR_CM and moved_ok) else 0.0
            return c

        def step(self, action):
            obs, r, term, trunc, info = V13Env.step(self, action)
            e, K = self.env, self.K
            K['n'] += 1
            d = e.data.qpos[0:2] - K['xy0']
            x, y = float(d @ K['fwd']), float(d @ K['lat'])
            ph = float(e.phase()) % 1.0
            K['cyc_y'].append(y)
            K['cyc_xs'].append(x)
            K['cyc_h'].append(math.degrees((float(e.yaw()) - K['yaw0'] + math.pi) % (2 * math.pi) - math.pi))
            K['cyc_n'] += 1
            K['cyc_cmd'].append(float(getattr(e.command, 'forward', 0.0)))
            if K['n'] % 10 == 0:
                K['xt'].append((0.02 * K['n'], x))
            extra = 0.0
            g = e.gravity_robot()
            pe = math.degrees(math.atan2(g[0], -g[2])) + PITCH['offset_deg']        # estimated robot forward pitch
            K['pitch_est_max'] = max(K['pitch_est_max'], pe)
            K['above13'] += int(pe > PITCH['report_deg'])
            if self.W.get('tilt_sq') or self.W.get('tilt_lin'):            # v41.4: fixed forward-tilt cost above 12 deg
                ex = max(0.0, pe - float(self.W.get('tilt_free', 12.0)))
                if ex > 0.0:
                    ctl = -(float(self.W.get('tilt_lin', 0.0)) * ex + float(self.W.get('tilt_sq', 0.0)) * ex * ex)
                    K['cost']['tilt'] = K['cost'].get('tilt', 0.0) + ctl
                    extra += ctl
            if self.pitch_on:
                pc = getattr(self, 'pitch_k', PITCH['k']) * max(0.0, pe - PITCH['free_deg']) ** PITCH['power']
                K['pitch_cost'] -= pc
                extra -= pc
            if self.mode == 'foot' or self.hw:                         # footprints (both modes log them when hw is set)
                F = FOOT
                ld = e.foot_forces() / max(float(e.weight), 1e-6)
                for f in (0, 1):
                    if ld[f] < F['td_off']:
                        K['air'][f] = True
                    elif K['air'][f] and ld[f] > F['td_on']:
                        K['air'][f] = False
                        if 0.02 * K['n'] > F['start_s']:
                            q = e.data.xpos[e.foot_bodies[f]][:2] - K['xy0']
                            fp = K['fp'][f]
                            fp.append((float(q @ K['fwd']), float(q @ K['lat'])))
                            j = 0 if f == 0 else 4                                  # hip-roll joint of this leg (physical order)
                            qhr = float(e.data.qpos[e.qpos_idx][j] - e.servo.joint_offset[j] - e.home_joint[j])
                            dleg = math.degrees(-qhr if f == 0 else qhr)            # hip roll vs home, OUTWARD + (robot.py: + = to the right)
                            K['legd'][f].append(dleg)
                            K['legang'][f].append(self._leg_out_deg(f) - K['leg0'][f])   # leg vs floor (log only)
                            if self.W.get('leg_k'):
                                cg = -self.wd * float(self.W['leg_k']) * min(abs(dleg), 10.0) ** 2
                                if K['legd'][1 - f] and self.W.get('leg_asym_k'):
                                    asym = float(np.mean(K['legd'][0][-4:]) - np.mean(K['legd'][1][-4:]))
                                    cg -= self.wd * float(self.W['leg_asym_k']) * min(abs(asym), 10.0) ** 2
                                K['cost']['leg'] += cg
                                extra += cg
                            dcm = 100.0 * abs(fp[-1][1] - K['foot0'][f])          # distance from this foot's own start line
                            K['fdev'][f].append(dcm)
                            psi = self._foot_yaw_deg(f)
                            K['fyaw'][f].append(psi)
                            if self.W.get('fyaw_k'):                                # v35: foot forward vector parallel to the green line
                                ay = abs(psi)
                                cy = -self._nw() * float(self.W['fyaw_k']) * (min(ay, 10.0) ** 2 + 20.0 * max(0.0, ay - 10.0))
                                K['cost']['fyaw'] += cy
                                extra += cy
                            if self.W.get('fsh_k'):                                 # v35: away from the foot's start line costs, back pays
                                prev = K['fdev'][f][-2] if len(K['fdev'][f]) >= 2 else 0.0
                                cs = -self._nw() * float(self.W['fsh_k']) * (min(dcm, 20.0) - min(prev, 20.0))
                                K['cost']['fsh'] += cs
                                extra += cs
                            if self.W.get('footline_k'):
                                if 'fl_sq' in self.W:                               # v41: own linear / quadratic parts
                                    cl = -self.wd * self._lin_sq(dcm, float(self.W['fl_lin']), float(self.W['fl_sq']))
                                elif self.W.get('dist_lin'):                        # v37: 3 d + 0.2 d^2, felt from the first cm
                                    cl = -self.wd * self._dist_u(dcm)
                                else:
                                    u = dcm * dcm if dcm <= 10.0 else 100.0 + 20.0 * (dcm - 10.0)
                                    cl = -self.wd * float(self.W['footline_k']) * u
                                K['cost']['fline'] += cl
                                extra += cl
                            if self.mode == 'foot' and len(fp) >= F['win_prints']:
                                P = np.asarray(fp[-F['win_prints']:])
                                if np.ptp(P[:, 0]) > float(self.W.get('fl_min_dx', F['min_dx_m'])):   # v37: >= 5 cm span
                                    th = abs(math.degrees(math.atan(np.polyfit(P[:, 0], P[:, 1], 1)[0])))
                                    K['fl'].append(th)
                                    cst = -self.wd * foot_cost_units(th)
                                    bon = F['bonus'] if (th < F['bonus_deg'] and fp[-1][0] - fp[-2][0] > F['min_dx_m']) else 0.0
                                    K['cost']['foot'] += cst
                                    K['cost']['fbonus'] += bon
                                    extra += cst + bon
            if self.W.get('twist_k'):                                      # v40: torso twisting faster than 1 rad/s, whole walk
                wz = abs(float(e.data.qvel[5]))
                if wz > float(self.W.get('twist_rad', 1.0)):
                    ct = -float(self.W['twist_k']) * (wz - float(self.W.get('twist_rad', 1.0))) ** 2
                    K['cost']['twist'] += ct
                    extra += ct
            if self.W.get('launch_m') and not K.get('launched'):          # v39: the first 10 cm of forward travel
                if x >= float(self.W['launch_m']):
                    K['launched'] = True
                else:
                    cl = -float(self.W.get('launch_tilt_k', 0.0)) * max(0.0, pe - float(self.W.get('launch_tilt_deg', 11.0))) ** 2
                    wr = float(np.linalg.norm(e.data.qvel[3:6]))
                    cl -= float(self.W.get('launch_gyro_k', 0.0)) * max(0.0, wr - float(self.W.get('launch_gyro_rad', 1.5))) ** 2
                    cl -= float(self.W.get('launch_head_k', 0.0)) * max(0.0, abs(K['cyc_h'][-1]) - float(self.W.get('launch_head_deg', 8.0))) ** 2
                    K['cost']['launch'] += cl
                    extra += cl
            if K['ph'] is not None and ph < K['ph'] - 0.5:                # gait cycle ended
                d_cm = 100.0 * abs(float(np.mean(K['cyc_y'])))
                v = max(float(getattr(self.r9, 'cmd_v', 0.025) or 0.025), 0.0)
                moved_ok = (x - K['cyc_x0']) >= 0.5 * v * 0.02 * K['cyc_n']
                h_deg = abs(float(np.mean(K['cyc_h'])))
                K['cm_xy'].append((float(np.mean(K['cyc_xs'])), float(np.mean(K['cyc_y']))))
                sl = None
                if len(K['cm_xy']) > SLOPE_WIN:
                    (xa, ya), (xb, yb) = K['cm_xy'][-1 - SLOPE_WIN], K['cm_xy'][-1]
                    sl = math.degrees(math.atan2(abs(yb - ya), max(xb - xa, SLOPE_MIN_DX_M)))
                    K['sl'].append(sl)
                c = self.line_terms(d_cm, moved_ok, h_deg, sl)
                if self.mode == 'foot' and self.W.get('pos_w'):            # v31.2: pull the path back ONTO the green line
                    c['pow'] = -float(self.W['pos_w']) * min(d_cm, CAP_CM) ** 2
                    if self.W.get('dist_lin'):                              # v37: torso distance 3 d + 0.2 d^2, x wd
                        c['pow'] = -self.wd * self._dist_u(d_cm)
                    if 'to_sq' in self.W:                                   # v41: torso distance, own parts, x wd, uncapped
                        c['pow'] = -self.wd * self._lin_sq(d_cm, float(self.W['to_lin']), float(self.W['to_sq']))
                if self.W.get('tyaw_k'):                                    # v35: torso forward vector parallel to the green line
                    c['tyaw'] = -self._nw() * float(self.W['tyaw_k']) * (min(h_deg, 10.0) ** 2 + 20.0 * max(0.0, h_deg - 10.0))
                    if self.W.get('tyaw_lin'):                              # v38: every degree counts from the first one
                        c['tyaw'] -= self._nw() * float(self.W['tyaw_lin']) * h_deg
                if self.W.get('tsh_k'):                                     # v35: torso away from the line costs, back pays
                    c['tsh'] = -self._nw() * float(self.W['tsh_k']) * (min(d_cm, 20.0) - min(K['d_prev'], 20.0))
                v_c = (x - K['cyc_x0']) / max(0.02 * K['cyc_n'], 1e-6)
                v_star = float(np.mean(K['cyc_cmd'])) if K['cyc_cmd'] else 0.0
                K['v_cyc'].append(v_c)
                if self.W.get('spd_target'):                                # F1.10+: walk at the stage's target speed
                    c['spd2'] = float(self.W.get('spd_w', 50.0)) * (1.0 - min(1.0, abs(v_c - float(self.W['spd_target'])) / float(self.W.get('spd_band', 0.01))))
                if self.W.get('spd_file') and v_star > 0.01:
                    c['spd'] = SPD['w'] * (1.0 - min(1.0, abs(v_c - v_star) / SPD['band']))
                K['cyc_cmd'] = []
                nw = DIR['win_strides'] + 1
                if len(K['cm_xy']) >= nw:
                    P = np.asarray(K['cm_xy'][-nw:])
                    if np.ptp(P[:, 0]) > 0.01:
                        th_deg = abs(math.degrees(math.atan(np.polyfit(P[:, 0], P[:, 1], 1)[0])))
                        K['dl'].append(th_deg)
                        if self.mode == 'dir':
                            c['dir'] = -self.wd * min(th_deg / DIR['unit_deg'], DIR['cap_deg'] / DIR['unit_deg']) ** DIR['power']
                            c['bonus'] = DIR['bonus'] if (th_deg < DIR['bonus_deg'] and moved_ok) else 0.0
                K['hd'].append(h_deg)
                for k2, v2 in c.items():
                    K['cost'][k2] += v2
                    extra += v2
                K['d'].append(d_cm)
                K['d_prev'] = d_cm
                K['n_cyc'] += 1
                K['cyc_y'], K['cyc_h'], K['cyc_xs'], K['cyc_x0'], K['cyc_n'] = [], [], [], x, 0
            K['ph'] = ph
            K['extra_sum'] = K.get('extra_sum', 0.0) + extra
            if (term or trunc) and self.W.get('stop_charge'):              # v39: a protective stop costs the rest of the walk
                v9s = (info.get('v9') or {}).get('stop')
                wt = int(self.epi['pi'].get('walk_ticks', 1500) or 1500)
                rate_ep = K['extra_sum'] / max(K['n'], 1)
                if v9s and v9s != 'ended' and K['n'] < wt - 5:
                    rate = min(rate_ep, getattr(self, '_ema_rate', rate_ep))
                    cs = float(self.W['stop_charge']) * rate * (wt - K['n'])
                    if self.W.get('stop_cap'):                              # v40
                        cs = max(cs, -float(self.W['stop_cap']))
                    K['cost']['stopc'] += cs
                    extra += cs
                elif K['n'] >= 250:                                         # completed walk: update this worker's running rate
                    self._ema_rate = rate_ep if not hasattr(self, '_ema_rate') else 0.9 * self._ema_rate + 0.1 * rate_ep
            r = float(r) + extra
            K['R'] += r
            if term or trunc:
                info = dict(info)
                v9 = info.get('v9') or {}
                info['line'] = {'surface': self.sp['name'], 'stop': v9.get('stop'), 't': 0.02 * K['n'], 'dist_m': x, 'lat_m': y,
                                'head_deg': math.degrees((float(e.yaw()) - K['yaw0'] + math.pi) % (2 * math.pi) - math.pi),
                                'cyc_cm_mean': float(np.mean(K['d'])) if K['d'] else None, 'n_cyc': K['n_cyc'], 'cost': dict(K['cost']),
                                'cyc_head_deg_mean': float(np.mean(K['hd'])) if K['hd'] else None,
                                'slope_deg_mean': float(np.mean(K['sl'])) if K['sl'] else None,
                                'dir_deg_mean': float(np.mean(K['dl'])) if K['dl'] else None,
                                'walk_slope_deg': (abs(math.degrees(math.atan(np.polyfit(*np.asarray(K['cm_xy'][4:]).T, 1)[0])))
                                                   if len(K['cm_xy']) >= 12 and np.ptp(np.asarray(K['cm_xy'][4:])[:, 0]) > 0.05 else None),
                                'wd': getattr(self, 'wd', None),
                                'foot_line_deg': self._foot_line(K, absolute=True), 'foot_line_signed': self._foot_line(K, absolute=False),
                                'foot_theta_mean': float(np.mean(K['fl'])) if K['fl'] else None, 'hr_kp': K['hr'],
                                'foot_dev_end_cm': float(np.mean([v[-1] for v in K['fdev'] if v])) if any(K['fdev']) else None,
                                'leg_dev_L_deg': float(np.mean(K['legd'][0])) if K.get('legd') and K['legd'][0] else None,
                                'leg_dev_R_deg': float(np.mean(K['legd'][1])) if K.get('legd') and K['legd'][1] else None,
                                'leg_floor_dev_L_deg': float(np.mean(K['legang'][0])) if K.get('legang') and K['legang'][0] else None,
                                'leg_floor_dev_R_deg': float(np.mean(K['legang'][1])) if K.get('legang') and K['legang'][1] else None,
                                'foot_yaw_abs_deg': float(np.mean([abs(x) for v in K['fyaw'] for x in v])) if K.get('fyaw') and any(K['fyaw']) else None,
                                'foot_yaw_L_deg': float(np.mean(K['fyaw'][0])) if K.get('fyaw') and K['fyaw'][0] else None,
                                'foot_yaw_R_deg': float(np.mean(K['fyaw'][1])) if K.get('fyaw') and K['fyaw'][1] else None,
                                'foot_dev_mean_cm': float(np.mean([x for v in K['fdev'] for x in v])) if any(K['fdev']) else None,
                                'cmd_v': float(getattr(self, 'cmd_fixed', None) or getattr(self.r9, 'cmd_v', 0.0) or 0.0),
                                'cmd_accel': float(self.epi['pi'].get('accel', 0.0)), 'pitch_k': getattr(self, 'pitch_k', PITCH['k']),
                                'v_ss': self._v_ss(K['xt']),
                                'early_stop': bool(v9.get('stop')) and 0.02 * K['n'] < SPD['early_s'],
                                'pitch_cost': K['pitch_cost'], 'above13_s': 0.02 * K['above13'], 'pitch_est_max': K['pitch_est_max'],
                                'R': K['R'], 'cmd': float(getattr(self.r9, 'cmd_v', 0.0) or 0.0),
                                'r9_sum': {k3: float(v3) for k3, v3 in (getattr(self.r9, 'sum', {}) or {}).items()},
                                'r9_pen': {k3: float(v3) for k3, v3 in (getattr(self.r9, 'pen', {}) or {}).items()},
                                'r9_pen14': {k3: float(v3) for k3, v3 in (getattr(self.r9, 'pen14', {}) or {}).items()}}
            return obs, r, term, trunc, info
    return VLine


def make_env(cd, mode, W, rank, seed, pitch=False, hw=None):
    def _init():
        from stable_baselines3.common.monitor import Monitor
        import common13 as C13
        C3.install_1839()
        inner = _cls()(cd, mode, W, pitch, hw)
        inner.rank = rank
        C13.push_state(inner)
        env = Monitor(inner)
        env.reset(seed=seed + rank)
        return env
    return _init
