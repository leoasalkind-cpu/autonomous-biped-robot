# BlueBot V11 handoff (20261202_105409)

Everything needed away from the Mac mini: the 12 evaluated V11 candidates (A25, A50, B1, B2, C1, C2 for each parent), the two frozen parents as controls, both shared-A checkpoints, the frozen controller stack, the simulator code and model, the overnight report and videos, an offline Python 3.12 + exact package wheels, and the Pi inputs. Paths are relative to this folder.

- `MODELS.md`: names, checkpoints, held-out metrics, hashes, lineage. `models.json`: the same, machine-readable.
- `experiments/walk_v11/runs/overnight_p_v9b_6500k__p_v10b_6000k/report.md`: the overnight report (videos in `videos/`).
- `pi/TRIAL_PLAN.md`: Pi install, reset, walk, log retrieval, video pairing.

## Setup (once; offline; Apple Silicon, macOS 14+)

```bash
cd ~/Downloads/BlueBot_V11_handoff_20261202_105409      # wherever you unzipped it
xattr -dr com.apple.quarantine . 2>/dev/null; ./setup_mac.sh
.venv/bin/python tools/verify_bundle.py          # checksums, hashes, Pi tarball, offline Pi check
.venv/bin/python tools/verify_bundle.py --sb3    # + SB3 replay of every checkpoint in the simulator (~2 min)
```

## Workflow 1: 20 s simulation replay + video

```bash
./sim.sh --list
./sim.sh --model v9b_c1 --open
./sim.sh --model v9b_c1 --compare v9b_parent v9b_c2 --open                 # matched episode, rows = models
./sim.sh --model v9b_c1 --grip low --seed 14600007 --placement v7_cad --open
```
Default episode: seed 14600000 (held-out FINAL block), normal grip, v7_shell placement, 1.806 kg, the 20 s Pi profile. Output in `out/`.

## Workflow 2: Pi install and floor trials

Follow `pi/TRIAL_PLAN.md` (MacBook builds and checks the Pi tarball, copies it; Pi extracts, verifies, then reset + walk per trial; MacBook retrieves the logs and pairs the videos).

## Warm starts

Every checkpoint zip contains the policy, value function and optimizer state, with its `_vecnormalize.pkl` and `_config.json` beside it at the same repo-relative path the V11 code uses, so `experiments/walk_v11/v11/v11_train.py` can fork from it unchanged once a training config points at it.

## Tested on the Mac mini before handoff

- Every checkpoint: NumPy port of the full inference path vs the SB3 composite (open loop, 4 episodes x 20 s), closed-loop joint targets with the 1e-7 noise control, the same seed rolled out twice (bitwise identical actions), injected Pi-threshold stops; see `MODELS.md`.
- The ZIP was extracted into a new empty folder; `setup_mac.sh` built `.venv` offline from `runtime/` + `wheels/`; `verify_bundle.py --sb3` and `sim.sh` (20 s, video) ran there with file access confined to the extracted folder.

## Needs the MacBook or the Pi (not testable here)

- Gatekeeper prompts on your MacBook (the `xattr` line above clears the download quarantine).
- Walker registration in the Pi launcher, `robot_joint_reset`, the floor trials and log retrieval (the launcher exists only on the Pi).

