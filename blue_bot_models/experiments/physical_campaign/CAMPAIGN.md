# Physical comparison campaign (started 2026-12-05)

The Mac prepares; the operator launches every powered trial. Interlocks, operator checklist, confirmation code and floor limits are unchanged.

## Physical reference walkers (preserved read-only in reference_walkers/, SHA256SUMS)
| Walker | Checkpoint (zip sha256) | Pi bundle | Recorded result |
|---|---|---|---|
| v13_cl_str_4000k | V13 CL_straight checkpoint_4000k (e5bf6d770b75) | ec94bb05c227 | 15 s complete, 88.9 cm WITH fingertip assistance, peak pitch +14.8 deg |
| v13_cl_clr_3500k | V13 CL_clearance checkpoint_3500k (c218db63c7f0) | 4cb793c650fd | 15 s complete, about 50 cm, visibly higher steps, assistance UNRECORDED |

## Full list
trial_list.csv / trial_list.json (build_trial_list.py hashes every checkpoint).

## Straight family (straight_family_log.csv), block S1 then repeat S2 before promoting
V13 CL straight -> V14 A 5000k -> V16 A_4cm 5000k -> V13 CL straight. 15 s, 0.025 m/s, same tape start line, surface, camera
positions, 1.76 kg, both covers, --hold-for-lowering. Record start voltage, distance before first assistance, total travel,
heading drift (log yaw + visual), peak forward pitch, interventions, stop reason, max servo temperature.
Blocker for #2/#3: V14/V16 bundles not built; launcher registry glob is v1[23]_* (needs v1[2-6]_* or explicit names).

## Clearance family (clearance_family_log.csv)
Side camera perpendicular at foot height with a mm scale card in the walking plane, calibrated per session (mm/px); ankle-axis
height per foot (median and max over completed swings), left and right reported separately.
Candidates: V13 CL clearance (reference), V14 B 2000k / 13000k (bundle needed), V18 L_ref13 1000k (blocked by the
reference_params interlock: trained with a 13 mm reference lift vs deployed 8.57 mm).

## Stop and turn: not schedulable yet
- Stop (V15 runs, V17 S_hybrid_res 3500k): 152-input policies; launcher has no Stop_and_Stand() command, stop-input feed, braking /
  reference fade, or v1 stand controller. Use the V18 fixed 0.8 s handoff (the sim foot-load trigger has no Pi signal).
- Turn (V17 T_signed 2500k): 156 inputs incl. heading reference; no Turn_Left/Right command; the Pi floor heading check is anchored
  to the first yaw (20 deg) and would stop any 90 deg turn; the V18 K3 finish also needs the stop controller.

## Prep per walker (motion disabled)
bash experiments/physical_campaign/prep_walker.sh <walker>
