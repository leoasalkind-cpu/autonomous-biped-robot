# blue_bot_models - published copy of the Mac mini models workspace (2026-12-07)

Source: `~/BlueBot-turning-20261127/BlueBot_models_20261123` on the Mac mini (unchanged; training commands keep using it).
Every relative path below `blue_bot_models/` equals the workspace path (e.g. `experiments/walk_v22/` -> `blue_bot_models/experiments/walk_v22/`).
Everything is SIMULATION work plus Pi deployment code and robot telemetry logs; all `.mp4` files are simulation renders (no real camera footage).

## Contents
11,971 files, 6.78 GB: source, configs, calibration (incl. the 2026-12-07 covers-on ankle calibration), MuJoCo assets, portable NumPy bundles,
checkpoints with their VecNormalize / reward-normaliser files, results, reports, simulation videos, logs. `CHECKSUMS_mac_originals.sha256` = SHA-256 of
every `.zip` / `.pkl` / `.npz` / `.pth` here, computed from the Mac mini originals at copy time.

Key models: V21 best `experiments/walk_v21/runs/v21_20261206/best/v21_48750k.zip` (+ `_vecnormalize.pkl`), V21 final
`experiments/walk_v21/runs/v21_20261206/final/v21_final_48809k.zip`; physical baseline bundle `v19_sess_t17p50` under
`experiments/walk_v13/physical/pi_controller_ism330/artifacts/walkers/`.

## V22 state at copy time
NOT STARTED as a training run: `experiments/walk_v22/` holds its code (`v22/`: common22, env_v22, eval22, train22, supervisor22, clips22,
report22) and the step-1 analytic result `results/retime_reference_sweep.json` (reference-only joint-step sweep). No supervisor, training run,
checkpoint, evaluation or clip exists. Not verified beyond import / smoke level (the env and evaluator ran single episodes on the Mac).

## Not included (path, size, reason)
| item | size | reason |
|---|---|---|
| `.venv/` | 959 MB | machine-local Python environment (rebuild from `env/pip_freeze.txt`) |
| `agent_test_1_using_real_data/` | 25 MB | private real camera / microphone recordings |
| 96 x `*.whl` under `experiments/walk_v11/handoff/**/wheels/` (incl. 3 x torch-2.15.0 138.6 MB) | 693.1 MB | third-party Python wheels (re-downloadable); torch wheels exceed GitHub's 100 MB file limit |
| 3 x `experiments/walk_v11/handoff/**/runtime/cpython-3.12.16+20261110-aarch64-apple-darwin-install_only.tar.gz` | 76.1 MB | bundled third-party Python interpreter (environment payload) |
| `experiments/walk_v11/handoff/_superseded/BlueBot_V11_handoff_20261202_105158.zip` | 351.3 MB | superseded V11 handoff archive; > 100 MB GitHub limit and it bundles 32 third-party wheels |
| `__pycache__/`, `*.pyc`, `.DS_Store`, `*.pid` (2 lock files) | 0.8 MB | caches / machine-local runtime locks |
No nested Git metadata, credentials, private keys or `.env` files were found. Git LFS was not needed: after the exclusions the largest file is 60.8 MB.
Text files mention the Pi's private LAN address and local home paths (deployment scripts / logs); no secrets.
