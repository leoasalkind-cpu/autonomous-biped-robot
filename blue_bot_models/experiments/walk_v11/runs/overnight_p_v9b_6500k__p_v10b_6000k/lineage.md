# V11 overnight checkpoint lineage

## V9B: run `p_v9b_6500k`

Parent: V9-B 6500k `experiments/walk_v9/runs/v9_B/checkpoints/checkpoint_6500k` zip sha256 `54c07e91ea3b632649640f604ef5199542bddf1fc2fe7a0ad839840ef613b420`

Shared A: A25@3000k `experiments/walk_v11/runs/p_v9b_6500k/A25/checkpoints/checkpoint_3000k` sha256 `f5c4e82886de627b` (simulation rule (A_rule)), clearance target 25 mm
C1 <- B1 `checkpoint_2000k` (6bb7164bb96b4cf1), C2 <- B2 `checkpoint_3000k` (6567412b2cb74513)

| branch | init | init sha256 | fork parity (max action diff) | budget | selected | checkpoints kept |
|---|---|---|---|---|---|---|
| A25 | `experiments/walk_v9/runs/v9_B/checkpoints/checkpoint_6500k.zip` | `54c07e91ea3b6326` | OK 0e+00 | 3.00M | checkpoint_2500k | 6 |
| A50 | `experiments/walk_v9/runs/v9_B/checkpoints/checkpoint_6500k.zip` | `54c07e91ea3b6326` | OK 0e+00 | 3.00M | checkpoint_500k | 6 |
| B1 | `experiments/walk_v11/runs/p_v9b_6500k/A25/checkpoints/checkpoint_3000k.zip` | `f5c4e82886de627b` | OK 0e+00 | 3.00M | checkpoint_2000k | 6 |
| B2 | `experiments/walk_v11/runs/p_v9b_6500k/A25/checkpoints/checkpoint_3000k.zip` | `f5c4e82886de627b` | OK 0e+00 | 3.00M | checkpoint_3000k | 6 |
| C1 | `experiments/walk_v11/runs/p_v9b_6500k/B1/checkpoints/checkpoint_2000k.zip` | `6bb7164bb96b4cf1` | OK 0e+00 | 3.00M | checkpoint_1500k | 6 |
| C2 | `experiments/walk_v11/runs/p_v9b_6500k/B2/checkpoints/checkpoint_3000k.zip` | `6567412b2cb74513` | OK 0e+00 | 3.00M | checkpoint_2000k | 6 |

## V10B: run `p_v10b_6000k`

Parent: V10-B 6000k `experiments/walk_v10/runs/v10_B/checkpoints/checkpoint_6000k` zip sha256 `9ae2e99916acbc539f3d039eee5402105d090be96332bbe685db2774dfcd11d9`

Shared A: A25@2000k `experiments/walk_v11/runs/p_v10b_6000k/A25/checkpoints/checkpoint_2000k` sha256 `0dc952fbdb1f142b` (simulation rule (A_rule)), clearance target 25 mm
C1 <- B1 `checkpoint_3000k` (440583aaac341b43), C2 <- B2 `checkpoint_0k (= its init: no eligible improvement)` (0dc952fbdb1f142b)

| branch | init | init sha256 | fork parity (max action diff) | budget | selected | checkpoints kept |
|---|---|---|---|---|---|---|
| A25 | `experiments/walk_v10/runs/v10_B/checkpoints/checkpoint_6000k.zip` | `9ae2e99916acbc53` | OK 0e+00 | 3.00M | checkpoint_500k | 6 |
| A50 | `experiments/walk_v10/runs/v10_B/checkpoints/checkpoint_6000k.zip` | `9ae2e99916acbc53` | OK 0e+00 | 3.00M | checkpoint_1000k | 6 |
| B1 | `experiments/walk_v11/runs/p_v10b_6000k/A25/checkpoints/checkpoint_2000k.zip` | `0dc952fbdb1f142b` | OK 0e+00 | 3.00M | checkpoint_3000k | 6 |
| B2 | `experiments/walk_v11/runs/p_v10b_6000k/A25/checkpoints/checkpoint_2000k.zip` | `0dc952fbdb1f142b` | OK 0e+00 | 3.00M | checkpoint_0k | 6 |
| C1 | `experiments/walk_v11/runs/p_v10b_6000k/B1/checkpoints/checkpoint_3000k.zip` | `440583aaac341b43` | OK 0e+00 | 3.00M | checkpoint_3000k | 6 |
| C2 | `experiments/walk_v11/runs/p_v10b_6000k/A25/checkpoints/checkpoint_2000k.zip` | `0dc952fbdb1f142b` | OK 0e+00 | 3.00M | checkpoint_1500k | 6 |

