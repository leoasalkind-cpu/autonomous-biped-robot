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

---

# Update 2026-12-21: everything trained from 12-08 to 12-20 (V13.x → V131)

Synced from the same Mac workspace with `rsync -a` (no deletions; symlinks left as published on 12-07). The repository root now has a
README, the [models lineage tree](../models%20lineage%20tree/) and the reward functions.

## Added to git
About 11,740 files, 3.16 GB:
- the experiment folders of 12-08 … 12-13 (`experiments/*_2026120*`, `*_2026121*`, `walk_v13_2`, `walk_v19_2/3`, additions to `walk_v13`,
  `walk_v22`, `walk_v23`, `physical_campaign`);
- the simulation videos (`experiments/videos_20261209`);
- `speedsters/` (V80 → V131): code, reports, reviews, results, logs, videos, Pi packages.

**Checkpoints kept in git (336 files):**
- every `final`;
- everything in a `best/` or `final/` folder;
- every checkpoint exported as a Pi walker (`artifacts/walkers/<name>`);
- every checkpoint named as a parent or pick in `parent_choice.json`, `final_selection*.json`, `confirm_fresh*.json`, `launch.json`,
  `meta.json` or a walker's `run_family.json`.

## Intermediate checkpoints: in the release, not in git
The other 6,790 checkpoint files (SB3 `.zip` + `_vecnormalize.pkl`, 20.24 GB) of the runs since 12-08 are attached to the release
[`checkpoints-20261221`](https://github.com/leoasalkind-cpu/autonomous-biped-robot/releases/tag/checkpoints-20261221).
- They are packed as one zip per campaign, split into parts of at most 1 GB.
- Each archive keeps the repository paths (`blue_bot_models/...`), so unzipping it in the repository root restores the files in place.
- [`CHECKPOINT_ARCHIVES.md`](CHECKPOINT_ARCHIVES.md) lists the archives with their SHA-256.
- [`CHECKPOINT_ARCHIVES.tsv`](CHECKPOINT_ARCHIVES.tsv) lists every file (archive, path, bytes, SHA-256 of the original).

The checkpoints published on 12-07 (V7 … V22) stay in git as they were.

## Not included in this update (path, size, reason)
| item | size | reason |
|---|---|---|
| `repo_comparison/` | 0.34 GB | a separate project folder used for a code comparison: it holds its own API key file, Python environment and a 111 MB archive |
| `experiments/example_images/*.mov` (2 files) | 109 MB | a phone video and a screen recording (possible private footage) |
| 3 screenshots in `experiments/example_images/` and `speedsters/v120_20261217/example_images/` | 2 MB | third-party images (a newspaper crop of a Muybridge photo series, a figure from a paper, a gait illustration) |
| `experiments/videos_20261209/out/**/*.npz` | 2.2 GB | render caches of the simulation videos (simulated trajectories), regenerable; the composed `.mp4` videos are included |
| `.venv/`, `agent_test_1_using_real_data/`, `__pycache__/`, `.DS_Store`, `*.pid`, `.claude/` | – | as on 12-07: machine-local environment, private recordings, caches, local runtime files |

All new text files were scanned for keys, tokens, private keys and e-mail addresses before publishing; nothing was found. As before,
some scripts and logs mention the Pi's private LAN address and local home paths.
