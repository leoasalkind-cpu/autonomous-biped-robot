# Blue Bot model package (2026-11-23): physical-testing shortlist

Five controllers, everything needed to rebuild them on another computer, their measured **simulation** results, and the V06-C result for
reference. Nothing here has been validated on the physical robot as a package; nothing was deployed.

| model | folder | status | operating command |
|---|---|---|---|
| Goal V2 | `repo/runs_v2/walk_v2_goal2_5m/best_goal_policy/` | reference baseline (deployed earlier as walk_v2_goal2_pi) | 0.050 m/s |
| V04-A 500K | `repo/runs_v2/v04_A_v2/checkpoints/checkpoint_500k*` | reference (impact-robust) | 0.050 m/s |
| V05-A 450K | `repo/runs_v2/v05_A_cons/checkpoints/checkpoint_450k*` | promoted V05; **frozen base** of both V06 models | 0.065 m/s |
| V06-A2 400K | `repo/runs_v2/v06_A2_startup/checkpoints/checkpoint_400k*` (+ V05-A) | promoted: stable startup (surge -52 %, pitch -2.6 deg) | 0.065 m/s |
| **V06-B3-A 300K** | `repo/runs_v2/v06_B3_A/checkpoints/checkpoint_300k*` (+ V05-A + V06-A2) | **best promoted simulation model** (0.070 m/s mastered, all 10 criteria, locked final) | 0.070 m/s |

**Not promoted:** V06-C (overnight 0.070 -> 0.090) plateaued at 600K steps without mastering 0.075 m/s. Its report and run state are in
`results/V06C_review_NOT_PROMOTED/` and `results/V06C_run_NOT_PROMOTED/`; no V06-C checkpoint is included.

## Layout

| path | contents |
|---|---|
| `MANIFEST.md` / `MANIFEST.json` | every model: status, source checkpoint, files + SHA-256, frozen dependencies + SHA-256, measured simulation performance (locked finals) |
| `SHA256SUMS.txt` | checksum of every file in the package |
| `portable/` | **torch-free** NumPy exports: `<model>/controller.json` (how the parts compose), `*_actor.npz` (weights, observation normalisation, mirror maps), `test_vectors.npz` (10 s of simulated walking: observations, time, the original SB3 actions); `bluebot_portable.py` (the NumPy controllers) |
| `repo/` | minimal mirror of the training project: all Python code (blue_bot_rl, experiment folders, scripts), the MuJoCo model + verified calibration (`repo/models/`), the five models at their original relative paths, and the Pi deploy package code (`repo/deploy/walk_v2_goal2_imu_bus_stage/`, without logs and without the Pi's own hardware_config.json) |
| `calibration/` | servo / simulation calibration REFERENCES: `blue_bot_mujoco_calibration_model_verified.json`, `hardware_config.REFERENCE_COPY.json` (the Mac copy of the Pi's servo map - **never copy it onto the Pi; the Pi's own file is authoritative**), `deploy_config.json` (home pose, limits, reference gait, servos), `floor_limits.json`, `recovery_limits.json` |
| `results/` | review reports (V04, V05, V06-A, V06-A2, V06-B2, V06-B3, V06-C) as REVIEW.md + review.json, postmortems, locked-final lock files, model registry, the V06-B3 startup video clip |
| `env/` | `pip_freeze.txt` (the exact Mac environment), `requirements-*.txt`, `platform.json` (Python 3.12.2, macOS arm64) |
| `tools/` | `verify_package.py`, `relocate.py` |

## On the laptop

```bash
unzip BlueBot_models_20261123.zip && cd BlueBot_models_20261123
python3 tools/verify_package.py                       # needs only numpy: checksums + NumPy rebuild of all five controllers
python3 -m venv .venv && .venv/bin/pip install -r env/pip_freeze.txt     # exact environment (Python 3.12)
.venv/bin/python tools/verify_package.py --sb3 --sim  # + reload the original checkpoints and simulate each controller from repo/
```
`--sb3/--sim` first run `tools/relocate.py`, which points the V06 code at this copy (writes `repo/v06_stable_start/results/V06A_PASSED.json`).
The simulation code then runs unchanged from `repo/`, e.g. `cd repo && ../.venv/bin/python v06_stable_start/v06_video.py --help`.

## How each controller is built

* **Single policies** (Goal V2, V04-A, V05-A): `a = clip(actor(normalize(obs[:106])), -1, 1)`; the joint target is the stepping reference + 0.25 x the
  0.6-filtered residual, as in `repo/deploy/.../bluebot_deploy/controller.py`.
* **V06-A2**: V05-A + startup correction, `a = clip(a_V05A + 1.0 w(t) delta(x), -1, 1)`.
* **V06-B3-A**: V05-A + V06-A2's startup correction (frozen) + cruising residual, `a = clip(a_V05A + 1.0 w(t) delta(x) + 1.0 (1 - w(t)) rho(x), -1, 1)`.
  `w(t)` = 1 to 1.5 s after the start of walking, cosine to 0 at 2.5 s; `x` = [normalised observation (106), w, min(t, 2.5)/2.5, a_V05A (8)].
  Every input exists on the Pi (IMU, servo feedback, command, gait clock, controller time). The Pi controller in `repo/deploy/` runs single
  policies; the composite (three small MLPs + the window) is NOT yet ported to the Pi - `portable/bluebot_portable.py` is the reference
  implementation for that port.
