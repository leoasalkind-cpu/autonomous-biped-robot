# V13 physical comparison: 12 walkers (Mac-prepared; you operate the robot)

Nothing here has run on the Pi. Motion stays disabled until the gates in section 2 pass and you say go.

## 1. Walkers (exact gallery checkpoints; Pi logs the zip sha256 as `policy.model_sha256`)
See `MANIFEST.json` / `walkers.json`. Every checkpoint ships with its own `_vecnormalize.pkl` (norm_obs False; the V05-A observation
normaliser inside the composite is the one that applies) and `_config.json`. All 12 configs equal V9-D's outside the reward block; the
NumPy port reproduces each SB3 controller to <= 2.5e-7 (open loop, 1000 ticks). No walker uses the V12 simulation-only swing lift.

## 2. Gates before any powered trial
1. `bash pi_readonly_check.sh` on the Pi (read-only), send the report back.
2. Resolve the blockers it confirms (servo port, IMU driver/frame, hub ownership, walker registry, floor-limit duration).
3. Install: `scp BlueBot_V13_Pi_inputs_20261203_134955.tar.gz` to the Pi, extract into `~/bluebot_v13_inputs`, run
   `python3 ~/bluebot_v13_inputs/pi_check/verify_on_pi.py` (NumPy only, nothing moves). Must print ALL PASS.
4. Existing supported preflight: `robot_joint_reset` and the launcher's own pose / IMU / servo / bus-timing / watchdog / floor checks.
5. Supervised baseline: the existing reference walker at 0.025 m/s for the launcher's floor duration (trial order 1).

## 3. Matched conditions (identical for every trial)
- Same surface, tape start line, toe marks for both feet, same facing direction; robot set from the same crouch after `robot_joint_reset`.
- Command 0.025 m/s, the existing 0.010 m/s^2 ramp, the launcher's floor duration (not raised), 1.806 kg, both covers.
- Each powered trial starts only on your explicit go at the launcher's "press Enter" prompt; the stop controls stay as they are.
- Rest until the hottest servo (ID 1 right ankle has the strictest limit) is back near its starting temperature; log the max.

## 4. Cameras and floor marks
- FRONT: fixed, on the walking line ~1 m ahead, lens at ankle height; mm tape across the start line -> ankle spacing, inward leg lean (visual).
- SIDE: fixed, perpendicular, lens at foot height, ~0.6 m off the line, slow motion; mm scale card standing in the near foot's plane
  -> step length and toe clearance (near foot only; label visual unless the scale card is in frame and in plane).
- TOP or floor grid: tape centre line + 50 mm lateral ticks -> sideways distance; forward distance = heel mark at start vs at stop.
- Heading change: launcher log yaw (and visual from the front/top view).
Record per trial: stops (reason + time), slips, toe catches, completed steps, interrupted (y/n + why). Blocked starts with zero walking
ticks are logged as interrupted attempts and the reset is repeated.

## 5. Order (trial_log.csv)
1 baseline; 2-8 CL family (P-CL, CL-wid, CL-str, CL-spd, CL-clr, CL-stp, P-CL); 9-15 AL family (P-AL, ..., P-AL). The parent at the
start and end of each family exposes drift (battery, temperature, floor). After pass 1, repeat promising or surprising walkers
(add rows with pass = repeat), each repeat bracketed by its parent again.

## 6. After the trials
Copy the Pi `trial_records/` + logs to the Mac, fill `trial_log.csv`, then:
`.venv/bin/python experiments/walk_v13/physical/make_scorecard.py --export experiments/walk_v13/physical/export_20261203_134955`
