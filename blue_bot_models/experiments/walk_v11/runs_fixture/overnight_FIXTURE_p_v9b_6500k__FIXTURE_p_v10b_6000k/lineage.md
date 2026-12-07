# V11 overnight checkpoint lineage

## V9B: run `FIXTURE_p_v9b_6500k`

Parent: FIXTURE (test only): V9-B 6500k `experiments/walk_v9/runs/v9_B/checkpoints/checkpoint_6500k` zip sha256 `54c07e91ea3b632649640f604ef5199542bddf1fc2fe7a0ad839840ef613b420`

Shared A: A25@40k `experiments/walk_v11/runs_fixture/FIXTURE_p_v9b_6500k/A25/checkpoints/checkpoint_40k` sha256 `63c9ab56f5e25d34` (simulation rule (A_rule)), clearance target 25 mm
C1 <- B1 `checkpoint_0k (= its init: no eligible improvement)` (63c9ab56f5e25d34), C2 <- B2 `checkpoint_0k (= its init: no eligible improvement)` (63c9ab56f5e25d34)

| branch | init | init sha256 | fork parity (max action diff) | budget | selected | checkpoints kept |
|---|---|---|---|---|---|---|
| A25 | `experiments/walk_v9/runs/v9_B/checkpoints/checkpoint_6500k.zip` | `54c07e91ea3b6326` | OK 0e+00 | 0.04M | checkpoint_0k | 2 |
| A50 | `experiments/walk_v9/runs/v9_B/checkpoints/checkpoint_6500k.zip` | `54c07e91ea3b6326` | OK 0e+00 | 0.04M | checkpoint_40k | 2 |
| B1 | `experiments/walk_v11/runs_fixture/FIXTURE_p_v9b_6500k/A25/checkpoints/checkpoint_40k.zip` | `63c9ab56f5e25d34` | OK 0e+00 | 0.04M | checkpoint_0k | 2 |
| B2 | `experiments/walk_v11/runs_fixture/FIXTURE_p_v9b_6500k/A25/checkpoints/checkpoint_40k.zip` | `63c9ab56f5e25d34` | OK 0e+00 | 0.04M | checkpoint_0k | 2 |
| C1 | `experiments/walk_v11/runs_fixture/FIXTURE_p_v9b_6500k/A25/checkpoints/checkpoint_40k.zip` | `63c9ab56f5e25d34` | OK 0e+00 | 0.04M | checkpoint_0k | 2 |
| C2 | `experiments/walk_v11/runs_fixture/FIXTURE_p_v9b_6500k/A25/checkpoints/checkpoint_40k.zip` | `63c9ab56f5e25d34` | OK 0e+00 | 0.04M | checkpoint_0k | 2 |

## V10B: run `FIXTURE_p_v10b_6000k`

Parent: FIXTURE (test only): V10-B 6000k `experiments/walk_v10/runs/v10_B/checkpoints/checkpoint_6000k` zip sha256 `9ae2e99916acbc539f3d039eee5402105d090be96332bbe685db2774dfcd11d9`

Shared A: A25@40k `experiments/walk_v11/runs_fixture/FIXTURE_p_v10b_6000k/A25/checkpoints/checkpoint_40k` sha256 `7697c2757c4e0220` (simulation rule (A_rule)), clearance target 25 mm
C1 <- B1 `checkpoint_20k` (b6bb70b51291c38a), C2 <- B2 `checkpoint_0k (= its init: no eligible improvement)` (7697c2757c4e0220)

| branch | init | init sha256 | fork parity (max action diff) | budget | selected | checkpoints kept |
|---|---|---|---|---|---|---|
| A25 | `experiments/walk_v10/runs/v10_B/checkpoints/checkpoint_6000k.zip` | `9ae2e99916acbc53` | OK 0e+00 | 0.04M | checkpoint_0k | 2 |
| A50 | `experiments/walk_v10/runs/v10_B/checkpoints/checkpoint_6000k.zip` | `9ae2e99916acbc53` | OK 0e+00 | 0.04M | checkpoint_0k | 2 |
| B1 | `experiments/walk_v11/runs_fixture/FIXTURE_p_v10b_6000k/A25/checkpoints/checkpoint_40k.zip` | `7697c2757c4e0220` | OK 0e+00 | 0.04M | checkpoint_20k | 2 |
| B2 | `experiments/walk_v11/runs_fixture/FIXTURE_p_v10b_6000k/A25/checkpoints/checkpoint_40k.zip` | `7697c2757c4e0220` | OK 0e+00 | 0.04M | checkpoint_0k | 2 |
| C1 | `experiments/walk_v11/runs_fixture/FIXTURE_p_v10b_6000k/B1/checkpoints/checkpoint_20k.zip` | `b6bb70b51291c38a` | OK 0e+00 | 0.04M | checkpoint_0k | 2 |
| C2 | `experiments/walk_v11/runs_fixture/FIXTURE_p_v10b_6000k/A25/checkpoints/checkpoint_40k.zip` | `7697c2757c4e0220` | OK 0e+00 | 0.04M | checkpoint_40k | 2 |

