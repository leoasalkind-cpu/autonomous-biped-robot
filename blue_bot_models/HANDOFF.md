# Blue Bot handoff: MacBook → Mac mini (2026-11-27)

Archive: `BlueBot_MacBook_20261127.tar.gz`. Its top-level folder is `BlueBot_models_20261123/`. Everything here is **simulation only**; nothing has run on the physical robot.

## State at handoff
- **B1/C1 training has NOT started.** There is no `experiments/turn_compare_v1/runs/` folder. You launch it.
- **CMP_VALID and CMP_FINAL are unused.** `experiments/turn_compare_v1/results/seed_ledger.json` does not exist yet. `cmp_compare.py` creates it on first use and enforces the seed rules.
- **Selected A1:** `tip_pilot_3003k`, the final checkpoint of turn_in_place_v1 Pilot A.
  - Copy: `experiments/turn_compare_v1/candidates/A1/`
  - Original: `experiments/turn_in_place_v1/runs/ppo_turn_A/checkpoints/`
  - Why it was chosen: `experiments/turn_compare_v1/results/a1_selection.json`

  | file | SHA-256 |
  |---|---|
  | `tip_pilot_3003k.actor.npz` (deployed policy) | `9339f09fb2246fc85ad290d11e073dd24ded9bd8fb25347ef6fb683bff0a080e` |
  | `tip_pilot_3003k.zip` (SB3 checkpoint) | `ff1fa4ee4db9b854e2b05b9091a6828bce503cf5c80ba9b4c234615e8f1b105e` |

  Caveat: A1's stop rate is probably about 10–15 %, not the 1.7 % measured on its selection seeds. See REPORT.md, Caveats.
- **Protected files:** 362 files (package weights, normalizers, configs, stop_and_stand_v1, and turn_in_place_v1 including Pilot A) match `experiments/turn_compare_v1/integrity/protected_before.json`.
- **Frozen training code:** the 8 files B1/C1 training imports match `integrity/training_code_frozen.json`.

## Software used on the MacBook
| | version |
|---|---|
| macOS | 26.4 (arm64) |
| Python | **3.12.1** (`.venv`; the package itself was built under 3.12.2, see `env/platform.json`) |
| MuJoCo | **4.0.1** |
| numpy | 2.5.5 |
| torch | 2.15.0 |
| gymnasium | 1.4.0 |
| stable-baselines3 | 2.9.2 |
| Pillow | 13.0.0 |
| ffmpeg | 9.0.2 (Homebrew; needed for videos) |

`.venv` is not in the archive. To rebuild it on the Mac mini (Python 3.12, arm64):
```bash
cd ~/Downloads/BlueBot_models_20261123        # or wherever you unpack it; the folder is location-independent
python3.12 -m venv .venv && .venv/bin/pip install -r experiments/turn_compare_v1/handoff/pip_freeze_20261127.txt
brew install ffmpeg                           # only for the .mp4 outputs
```
`pip_freeze_20261127.txt` is the exact package list used here. It matches `env/pip_freeze.txt` and, unlike `env/requirements-mac.txt`, includes Pillow.

## First checks on the Mac mini
```bash
cd <unpacked>/BlueBot_models_20261123
shasum -a 256 -c ~/Desktop/BlueBot_MacBook_20261127.tar.gz.sha256           # run where the archive is
.venv/bin/python experiments/turn_compare_v1/cmp/integrity.py verify          # expect: protected 362 files: ALL MATCH
PYTHONPATH=portable .venv/bin/python experiments/turn_compare_v1/cmp/cmp_preflight.py   # expect: PREFLIGHT OK (10/10)
```
Note: `integrity.py verify` writes `integrity/verify_after.json`, which is expected.

## Reproduce the nominal 15° B/C overlay
From the CSV traces already in the archive (no simulation):
```bash
.venv/bin/python experiments/turn_compare_v1/cmp/dev_probes/bc_overlay.py
# -> experiments/turn_compare_v1/results/plots/bc_overlay_nominal_15.png (+ .json)
```

From scratch, regenerating the traces (deterministic: same cases, same CSVs). The video script refuses to overwrite, so write to a new folder:
```bash
for c in B-scripted C-scripted; do PYTHONPATH=portable .venv/bin/python experiments/turn_compare_v1/cmp/motion_video.py --cand $c --case nominal --out-root /tmp/mv_check; done
.venv/bin/python experiments/turn_compare_v1/cmp/dev_probes/bc_overlay.py --b /tmp/mv_check/B-scripted_nominal/B-scripted_nominal_trace.csv \
    --c /tmp/mv_check/C-scripted_nominal/C-scripted_nominal_trace.csv --out /tmp/mv_check/bc_overlay_nominal_15.png
```
Expected: B and C are identical until **t = 1.22 s**, when B's stop begins. Braking is at 1.22 s (B) and 1.96 s (C); HOLD_HOME at 2.64 s and 3.38 s.

## Next: the ±45° diagnostic (development seeds only, evaluation only)
```bash
PYTHONPATH=portable .venv/bin/python experiments/turn_compare_v1/cmp/dev_probes/lookahead_probe.py --angle 45 --offset 1300
# -> experiments/turn_compare_v1/results/dev_lookahead_probe_45deg.json and results/plots/dev_lookahead_probe_45deg.png
```
- **Seeds:** CMP_DEV at offset 1300, not used before. It never reads CMP_VALID or CMP_FINAL.
- **Size:** 5 lookahead variants × B/C × 6 cells × 6 seeds × left/right, about 720 short episodes. On the MacBook this takes a few minutes with 7 workers.
- **Decision rule** (fixed in the script's docstring). B and C count as distinct arcs only if all three hold:
  1. at half of B's arc length (77.5 mm), B's median heading exceeds C's by at least 4.4°, which is 0.6 × the ideal gap;
  2. at least 75 % of each branch's turns stop nearer their own endpoint;
  3. there are no more protective stops than with the current 80 mm lookahead.
- **Status:** I smoke-tested it on the MacBook with one seed per cell (scratch output only). It has not been run as a diagnostic.

## Launching B1/C1 (when you decide)
The exact command is in `experiments/turn_compare_v1/REPORT.md` under "Launch Phase 1". It runs B1 then C1, 3M steps each, about 1.5–1.75 h each. It uses relative paths, so it works from wherever the folder is. Afterwards, select, render videos and compare (CMP_VALID): see "After training" in the same report.

## Paths that still mention /Users/leo/
There are no symlinks anywhere outside `.venv`, and `.venv` is excluded from the archive. Every training, selection, evaluation, video and comparison script resolves paths relative to its own file. These files still contain `/Users/leo/...`:

| file(s) | what it is | effect on the Mac mini |
|---|---|---|
| `experiments/turn_in_place_v1/tip/dev_probes/*.py` (8 files: 7 × probe_*.py, policy_parity.py) | old one-off DEV probes that hard-code `sys.path` / walker paths | **would break if run** under another user or location. They are in the protected turn_in_place_v1 folder, so they were left unchanged. Not needed for anything above. |
| `experiments/turn_compare_v1/candidates/A1/A1.json` (`source_run`) | provenance record | none: the code reads only its relative `policy` field |
| `experiments/turn_compare_v1/results/**` (review.json, summary.json, preflight logs), `experiments/*/REPORT.md`, `experiments/turn_in_place_v1/runs/ppo_turn_A/config.json`, `experiments/stop_and_stand_v1/runs/**`, `results/**` (model registry, reviews), `repo/runs_v2/**`, `repo/v06_stable_start/results/**` | logs and records written with absolute paths | none: informational only |

If you unpack somewhere other than `~/Downloads/` or under another user name, only the first row matters.

## What is in the archive
- **Package:** models, normalizers, calibration and configs (`portable/`, `calibration/`, `repo/models`, `repo/runs_v2`, `results/`, MANIFEST, SHA256SUMS).
- **Experiments:** all three folders (stop_and_stand_v1, turn_in_place_v1, turn_compare_v1), with their checkpoints, seed definitions, selection records, videos, CSV traces, plots and reports.
  - Seed blocks are defined in `cmp/cmp_sim.py`, plus CMP_VALID in `cmp/cmp_compare.py`.
- **Excluded:** `.venv/`, `__pycache__/` and `*.pyc`, `.DS_Store`, and macOS resource forks.
  - Kept: `portable/__pycache__/bluebot_portable.cpython-312.pyc`. It is part of the SHA-256-protected package set, so integrity verification needs it.
