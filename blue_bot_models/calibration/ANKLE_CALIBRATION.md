# Blue Bot ankle calibration (covers on), 2026-12-07

Shared record: `calibration/ankle_calibration.json`. Raw recordings (unchanged originals, read-only):
- `calibration/ankle_clearance_20261207/ankle_clearance_left_id5_20261207_130901.json`, sha256 `4d703742a61d493744be74fb28f8cf1ecb058a85242c48de04e33916ea778993`
- `calibration/ankle_clearance_20261207/ankle_clearance_right_id1_20261207_130901.json`, sha256 `e7a81e77bb6cb3092c22d6f490de7d46db28e494d957be2f021f6b4fadf3e7f0`

Both were copied read-only from the Pi (`~/bluebot_walk_v13_ism330/logs/ankle_clearance/`). The SHA-256 of each copy matched the Pi's own hash.
The deployed Pi configuration was not changed.

**Calibration evidence only.** The measured endpoints do **not** authorize wider powered motion. Powered motion keeps the existing, tighter
limits listed below.

## How it was measured
- Tool: `ankle_clearance_recorder.py` on the Pi (read-only bus guard: position, voltage and temperature reads plus the torque-state read
  only; no motion command can be sent), sha256 `a1efab791ab2…`.
- Robot: both covers installed, servo torque OFF (read back on all 8 servos before the first recording, after each recording and at the end),
  supported, feet unloaded, ankles moved by hand.
- Labels: **forward** = toes toward the front shin cover (dorsiflexion). **Back** = toes away from the front shin cover.
- Each endpoint is a **single manual measurement**, so there is no repeatability estimate. It is the median of fresh position reads taken
  when the operator pressed Enter at the last position with visible clearance.
- Angles use the deployed calibration (MJCF sign convention, degrees). On both ankles, forward is negative and back is positive. This matches
  the 2026-11-19 verified export (`ankle_forward_meaning` = dorsiflexion, +q = backward).

## Values (kept separate)

| | left ankle, servo ID 5 | right ankle, servo ID 1 |
|---|---|---|
| **Measured clearance endpoint: forward** (toes toward the shin cover) | **−29.28°** (752 counts) | **−30.96°** (620 counts) |
| **Measured clearance endpoint: back** (toes away) | **+31.44°** (499 counts) | **+39.12°** (328 counts) |
| Recorder inward margin | 3.0° | 3.0° |
| Endpoints moved inward by the margin | −26.28° … +28.44° | −27.96° … +36.12° |
| **Resulting controller interval** (margin-adjusted endpoints ∩ existing controller limits ∩ permitted counts) | **−19.80° … +21.12°** | **−19.80° … +21.12°** |
| What binds | existing controller limits, both sides | existing controller limits, both sides |

On both ankles the measured clearance is wider than the existing controller limits. The resulting interval therefore **equals** the existing
controller interval: this calibration does not narrow it and does not widen it.

## Existing limits (unchanged; tighter mode-specific limits stay in force)

| limit | left ID 5 | right ID 1 | used by |
|---|---|---|---|
| Controller limits (`deploy_config.json` `controller_limits_rad`) | −19.80° … +21.12° | −19.80° … +21.12° | policy targets on the Pi |
| Training limits | −22.80° … +21.12° | −22.80° … +21.12° | simulation training |
| **Motion window** (permitted counts ∩ training limits − 2°, ankle ≥ −19.8°) | **−19.68° … +18.96°** (551–712 counts) | **−19.68° … +18.96°** (412–573 counts) | every powered move, **including homing** |
| Ankle floor constant (`ANKLE_MIN_DEG`) | −19.8° | −19.8° | motion windows (ID 1 overheated at −22.8°) |
| Permitted counts | 542–740 (−26.40° … +21.12°) | 387–586 (−22.80° … +24.96°) | servo-count clamp |
| Raw limit counts (2026-11-19 export) | 529–753 (−29.52° … +24.24°) | 374–599 (−25.92° … +28.08°) | reference only |
| Recovery envelope (`recovery_limits.json`, `--home-only --recover` only) | −30.9° … +19.0°, **not validated** | −27.0° … +19.0°, **not validated** | recovery homing only |
| Home | −12.0° | −12.0° | homing target |

## Observations from the recordings
- **Left forward:** recording began at the endpoint (−29.28°; range seen −29.52° … −29.28°). The operator was already holding the foot there
  when recording began, and confirmed this was intentional on 2026-12-07. This endpoint is 0.24° inside the calibrated mechanical
  dorsiflexion end, −29.52° (raw limit 753 counts).
- **Left back:** the angle passed +53.28° during the recording before the operator settled at the +31.44° endpoint. The endpoint is the
  position at Enter.
- **Right forward:** recording began at +38.88° (the back endpoint) rather than a middle position. The endpoint was captured normally.
- Both back endpoints lie beyond each servo's configured raw limit (+24.24° and +28.08°). They are recorded as measured. Limits that powered
  motion uses are unaffected.

## Reuse in simulation
The V21 loader (`experiments/walk_v21/v21/ankle21.py`) reads the pair from the folder. Each file's `proposed_interval.proposed_usable_rad`
is applied to the final ankle targets, after the stepping reference and the learned correction are combined. The per-tick joint-step limit
stays separate. Verified 2026-12-07: both ankles resolve to −0.345575 … +0.368614 rad (−19.80° … +21.12°).

Evaluate V21 under the Pi protections with this calibration:
```
cd ~/BlueBot-turning-20261127/BlueBot_models_20261123 && PYTHONDONTWRITEBYTECODE=1 .venv/bin/python experiments/walk_v21/v21/pieval21.py --seeds 40 --workers 9 --ankle-dir calibration/ankle_clearance_20261207
```
Train with it. Replace `<run_name>` and `<hours>` with the new run's values:
```
cd ~/BlueBot-turning-20261127/BlueBot_models_20261123 && PYTHONDONTWRITEBYTECODE=1 nohup caffeinate -i .venv/bin/python experiments/walk_v21/v21/train21.py --run <run_name> --hours <hours> --ankle-dir calibration/ankle_clearance_20261207
```
Relative paths, from the repository root:
- `calibration/ankle_clearance_20261207/ankle_clearance_left_id5_20261207_130901.json`
- `calibration/ankle_clearance_20261207/ankle_clearance_right_id1_20261207_130901.json`
- `calibration/ankle_calibration.json`
