# V11 floor trials (you install and operate the robot; prepared offline)

Run the **MacBook** blocks in Terminal inside the extracted bundle folder; run the **Pi** blocks on the Pi (`ssh leo@leos-pi.local`). Set the launcher folder once per shell: it is the folder where you ran the V9 / V10 floor trials (`walk_from_home.py`, `./run`).

```bash
PI_DIR='<the folder holding walk_from_home.py on the Pi>'
```

## 1. Build, check and copy the Pi inputs (MacBook)

```bash
.venv/bin/python tools/make_pi_inputs.py
scp pi/BlueBot_V11_Pi_inputs_20261202_105409.tar.gz leo@leos-pi.local:~/
```
`make_pi_inputs.py` must print PASS twice: the tarball sha256 equals the mini's build (`788d6df719dd9d5896ff0ca2734d48c30a63ab56ccedc37fa780d5a0fce7e401`) and the offline Pi check passes.

## 2. Install and check on the Pi (nothing moves)

```bash
mkdir -p ~/bluebot_v11_inputs
tar xzf ~/BlueBot_V11_Pi_inputs_20261202_105409.tar.gz -C ~/bluebot_v11_inputs
python3 ~/bluebot_v11_inputs/pi_check/verify_on_pi.py
```
Expect `ALL PASS`. Then register the V11 walkers with the floor launcher **the same way you registered the V10 walkers**. The launcher (`walk_from_home.py`), its walker registry and `robot_joint_reset` exist only on the Pi, so I could not test this step. The parent controls `v9_b_6500k` and `v10_b_6000k` are already deployed; their files are included unchanged for the identity check. If the launcher cannot resolve a name with its pose, IMU, servo, bus-timing, watchdog and floor checks intact, stop and do not substitute another walker.

| Pi walker | model names | checkpoint inside the archive | expected `policy.model_sha256` |
|---|---|---|---|
| `v9_b_6500k` | v9b_parent | `runs/v9_B/checkpoints/checkpoint_6500k.zip` | `54c07e91ea3b632649640f604ef5199542bddf1fc2fe7a0ad839840ef613b420` |
| `v11_v9b_a25_2500k` | v9b_a25 | `runs/p_v9b_6500k/A25/checkpoints/checkpoint_2500k.zip` | `77983e63bc0c4070893c6b4f96479bdcdb14fdda902b86b5e38f867f3583282d` |
| `v11_v9b_a50_500k` | v9b_a50 | `runs/p_v9b_6500k/A50/checkpoints/checkpoint_500k.zip` | `7f7ed9278aebcc381dc8fe04950fb00b5b5906ba4ea0cd9f74ac5d692e97cbb6` |
| `v11_v9b_b1_2000k` | v9b_b1 | `runs/p_v9b_6500k/B1/checkpoints/checkpoint_2000k.zip` | `6bb7164bb96b4cf16781d3ced818533abf8116e74549c7713eb0899ca009d119` |
| `v11_v9b_b2_3000k` | v9b_b2 | `runs/p_v9b_6500k/B2/checkpoints/checkpoint_3000k.zip` | `6567412b2cb74513d3457b66b54947e8782f65477bab14f5326760ec9581d06e` |
| `v11_v9b_c1_1500k` | v9b_c1 | `runs/p_v9b_6500k/C1/checkpoints/checkpoint_1500k.zip` | `21bf43b045c22690943d0fb55df1392bc2cdcda003340526151f1e0223d1dcf4` |
| `v11_v9b_c2_2000k` | v9b_c2 | `runs/p_v9b_6500k/C2/checkpoints/checkpoint_2000k.zip` | `a47d69407021983cf108da3d77405db3c71eaeb01ce59e8863af17b328e40bdc` |
| `v11_v9b_a25_3000k` | v9b_shared_a | `runs/p_v9b_6500k/A25/checkpoints/checkpoint_3000k.zip` | `f5c4e82886de627bda40f43dac9e540885e91da1059c2d4abd30dfe74a307552` |
| `v10_b_6000k` | v10b_parent | `runs/v10_B/checkpoints/checkpoint_6000k.zip` | `9ae2e99916acbc539f3d039eee5402105d090be96332bbe685db2774dfcd11d9` |
| `v11_v10b_a25_500k` | v10b_a25 | `runs/p_v10b_6000k/A25/checkpoints/checkpoint_500k.zip` | `87198e5b571227bac6d228334c9dc216b9b2f0639c6cc0abfc10c052ebe8eff7` |
| `v11_v10b_a50_1000k` | v10b_a50 | `runs/p_v10b_6000k/A50/checkpoints/checkpoint_1000k.zip` | `f5656c027110cc6626bc785403fea02f88d4021cbc064f6bfda1904a5c62eebf` |
| `v11_v10b_b1_3000k` | v10b_b1 | `runs/p_v10b_6000k/B1/checkpoints/checkpoint_3000k.zip` | `440583aaac341b4383c7544b83afe4df69ac21ca901535eb98fa4eb396f7575b` |
| `v11_v10b_a25_2000k` | v10b_b2, v10b_shared_a | `runs/p_v10b_6000k/A25/checkpoints/checkpoint_2000k.zip` | `0dc952fbdb1f142b03b34ffb27d87e6089aafd06a114ad0c1e80cfb01c00fff9` |
| `v11_v10b_c1_3000k` | v10b_c1 | `runs/p_v10b_6000k/C1/checkpoints/checkpoint_3000k.zip` | `0a89464a7259b1453c5cd4002f73d2eb24ea232869a72cfa103707847500e9cf` |
| `v11_v10b_c2_1500k` | v10b_c2 | `runs/p_v10b_6000k/C2/checkpoints/checkpoint_1500k.zip` | `67938232d6a263aa45d2edc3d7fbda033e7dc0b97ecd5091f02089dce27189ac` |

Optional identity check on the fake bus, only if `--fake` uses the simulated bus as in the V10 plan (it must print the expected sha256):
```bash
cd "$PI_DIR"
WALKER=v11_v9b_c1_1500k
python3 walk_from_home.py --walker $WALKER --fake --floor-speed 0.025 --floor-seconds 20 --cover both --mass-kg 1.806 --surface fake_check
```

## 3. One trial (Pi): choose the walker and surface, reset, walk

Same 20 s profile and protections as every earlier floor trial: one "press Enter" prompt, the automatic pose / IMU / servo / bus-timing / watchdog / floor checks, up to 20 s at 0.025 m/s with the 0.010 m/s² ramp, both covers, 1.806 kg, then the return to crouch. Film in slow motion.

```bash
cd "$PI_DIR"
WALKER=v11_v9b_c1_1500k      # any walker in the table above
SURFACE=parquet              # parquet | regular_mat
./run robot_joint_reset
python3 walk_from_home.py --walker $WALKER --enable-motion --floor-speed 0.025 --floor-seconds 20 --cover both --mass-kg 1.806 --surface $SURFACE
```
A blocked start with zero walking ticks is a blocked attempt: log it, reset again, then retry.

Suggested order (each on parquet, then regular_mat): `v11_v9b_c1_1500k`, `v11_v9b_c2_2000k`, `v9_b_6500k`, `v11_v10b_c1_3000k`, `v11_v10b_c2_1500k`, `v10_b_6000k`.

## 4. Retrieve the logs (MacBook) and pair the videos

```bash
STAMP=$(date +%Y%m%d_%H%M%S)
ssh leo@leos-pi.local "cd $PI_DIR && tar czf - trial_records logs" > ~/Desktop/BlueBot_V11_trials_$STAMP.tar.gz
.venv/bin/python tools/record_trials.py --records ~/Desktop/BlueBot_V11_trials_$STAMP.tar.gz --videos ~/Desktop/<folder with the trial videos>
```
`record_trials.py` lists every V11 trial (walker, surface label, trial ID, walking ticks and seconds, exact stop reason, blocked flag, logged sha256 vs expected) and pairs each with the video recorded closest to its start (within 180 s), appending to `pi/trial_log_recorded.csv`. Check every pairing against the footage, then fill in `pi/insights_<walker>.txt`.

Forward-lean alignment of a trial folder (optional): `.venv/bin/python experiments/walk_v11/v11/pi_lean_align.py --help`.
