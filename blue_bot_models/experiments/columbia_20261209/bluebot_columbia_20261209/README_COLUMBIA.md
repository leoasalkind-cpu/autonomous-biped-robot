# Blue Bot: Columbia test package, 2026-12-09

This package holds three new presets. Each is a self-contained bundle (walking network, its fixed observation normalisation, controller.json, and the shared base, startup and normalisation files; for V19 also the stop and turn networks). Installing adds them **next to** the existing walkers in `~/bluebot_walk_v13_ism330/artifacts/walkers/`. No launcher file, default walker (Gemini's `v19_sess_w6000k` setup), config or existing bundle is changed.

| preset | parent | status |
|---|---|---|
| `v13_2_strait_7000k` | `v13_cl_str_4000k` | recommended for a floor trial (A/B against the parent) |
| `v19_2_straiter_sym_3000k` | `v19_sess_w6000k` | experimental only |
| `v19_2_straiter_4000k` | `v19_sess_w6000k` | experimental only |

Hashes: `MANIFEST.json` gives, per preset, the **walking-policy hash** (`walking_policy_npz_sha256` plus the source checkpoint and normaliser) separately from the **bundle hash** (`bundle_sha256`, which the launcher prints and the floor gate checks). `SHA256SUMS` covers every file in the package.

## 1. Transfer

The archive on the Mac is `~/BlueBot-turning-20261127/BlueBot_models_20261123/experiments/columbia_20261209/bluebot_columbia_20261209.tar.gz`.

Mac: check the archive before you leave
```
cd ~/BlueBot-turning-20261127/BlueBot_models_20261123/experiments/columbia_20261209 && shasum -a 256 -c bluebot_columbia_20261209.tar.gz.sha256
```

Mac: copy it to the Pi. Set `PI` to the Pi's address on the network you are on; 192.168.1.21 is the home address.
```
PI=leo@192.168.1.21; scp -i ~/.ssh/id_ed25519_bluebot ~/BlueBot-turning-20261127/BlueBot_models_20261123/experiments/columbia_20261209/bluebot_columbia_20261209.tar.gz ~/BlueBot-turning-20261127/BlueBot_models_20261123/experiments/columbia_20261209/bluebot_columbia_20261209.tar.gz.sha256 "$PI":~/
```
(With no network, copy both files to a USB stick and on the Pi run `cp /media/$USER/*/bluebot_columbia_20261209.tar.gz* ~/`.)

## 2. Unpack, verify, install (Pi; nothing moves)

Pi: check the archive hash and unpack
```
cd ~ && sha256sum -c bluebot_columbia_20261209.tar.gz.sha256 && tar -xzf bluebot_columbia_20261209.tar.gz && cd ~/bluebot_columbia_20261209 && sha256sum -c SHA256SUMS --quiet && echo PACKAGE OK
```

Pi: install alongside the existing presets. This refuses while a launcher runs, never overwrites, and checks the installed files, the Pi loader's bundle hash and the launcher's walker list.
```
cd ~/bluebot_columbia_20261209 && bash install_on_pi.sh
```
Expect `INSTALL OK`. A line saying `launcher files: N differ` means the Pi's launcher was edited after 12-06; the bundles are still checked by the next step.

Pi: run each new preset on the simulated bus and IMU with the Pi's own launcher. Nothing moves, and these runs don't count for the floor gate.
```
cd ~/bluebot_columbia_20261209 && bash verify_on_pi.sh
```
Expect `FAKE CHECKS OK`. The `POWERED-PPO GATE: FAIL` line inside a `--fake` log is normal.

## 3. One 5-second torque-off rehearsal per candidate (Pi, Terminal A, nothing moves)

These use the real IMU and servo bus with writes replaced by waits. Expect `POWERED-PPO GATE: PASS`. The floor gate requires each preset's **latest** rehearsal to pass, so run a preset's rehearsal again right before its powered trial.

Pi:
```
cd ~/bluebot_walk_v13_ism330 && python3 ppo_suspended_test.py --walker v13_2_strait_7000k --seconds 5 --command 0.025
```
Pi:
```
cd ~/bluebot_walk_v13_ism330 && python3 ppo_suspended_test.py --walker v19_2_straiter_sym_3000k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
```
Pi:
```
cd ~/bluebot_walk_v13_ism330 && python3 ppo_suspended_test.py --walker v19_2_straiter_4000k --seconds 5 --command 0.025 --script 3:Stop_and_Stand
```
If a gate fails on reads per tick, rest 20 s and rerun it (the bus was busy on 12-06 too).

## 4. Powered floor trials (you launch; same floor workflow, Enter 1 suspended / Enter 2 lowered)

Set `--cover` to the actual cover configuration. The mass is the measured 1.839 kg.

V13 A/B (parent first):
```
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v13_cl_str_4000k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 15
```
```
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v13_2_strait_7000k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 15
```
V19 session (parent, then the children): walk; after at least 3 s press `s`; once `standing at session t = ...` appears press `w` (Walk_Forward from standing); after at least 3 s press `s` again; it holds standing until the end.
```
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_sess_w6000k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 35
```
```
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_2_straiter_sym_3000k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 35
```
```
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker v19_2_straiter_4000k --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 35
```
Every protection is unchanged. Ctrl+C, any safety stop and the power cutoff all end in torque off.

Results summary: `OVERVIEW.md`. Mac-side evidence: `verification/`.
