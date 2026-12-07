# V11 models in this bundle

Source: `experiments/walk_v11/runs/overnight_p_v9b_6500k__p_v10b_6000k` (final.json policies + lineage.json). One file set per checkpoint; names that share a checkpoint are aliases.

Held-out FINAL seeds, 20 s Pi profile, both mass placements, low + normal simulated grip (n = episodes). Clearance = median peak of the lowest sole point per expected swing; width = touchdown width / standing width W0; frontal = hip-to-ankle frontal angle at touchdown.

| name | Pi walker | checkpoint | n | score11 | stops | travel m | clear L / R mm | hit25 L / R | kick-drag L / R | slip mm/s | toe-drag share | width/W0 L / R | frontal L / R deg | end drift m |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `v9b_parent` | `v9_b_6500k` | `experiments/walk_v9/runs/v9_B/checkpoints/checkpoint_6500k` | 120 | 0.673 | 0.01 | 0.97 | 9.8 / 8.7 | 0.00 / 0.00 | 0.08 / 0.11 | 15.9 | 0.091 | 0.60 / 0.60 | -12.8 / -13.2 | 0.091 |
| `v9b_a25` | `v11_v9b_a25_2500k` | `experiments/walk_v11/runs/p_v9b_6500k/A25/checkpoints/checkpoint_2500k` | 120 | 0.661 | 0.03 | 1.23 | 11.7 / 10.9 | 0.00 / 0.00 | 0.13 / 0.15 | 15.5 | 0.079 | 0.62 / 0.61 | -12.8 / -13.2 | 0.113 |
| `v9b_a50` | `v11_v9b_a50_500k` | `experiments/walk_v11/runs/p_v9b_6500k/A50/checkpoints/checkpoint_500k` | 120 | 0.646 | 0.03 | 1.05 | 10.5 / 9.6 | 0.00 / 0.00 | 0.05 / 0.06 | 15.5 | 0.085 | 0.60 / 0.59 | -13.0 / -13.4 | 0.095 |
| `v9b_b1` | `v11_v9b_b1_2000k` | `experiments/walk_v11/runs/p_v9b_6500k/B1/checkpoints/checkpoint_2000k` | 120 | 0.697 | 0.02 | 1.41 | 13.0 / 12.1 | 0.00 / 0.00 | 0.16 / 0.19 | 17.2 | 0.077 | 0.61 / 0.62 | -12.8 / -13.1 | 0.104 |
| `v9b_b2` | `v11_v9b_b2_3000k` | `experiments/walk_v11/runs/p_v9b_6500k/B2/checkpoints/checkpoint_3000k` | 120 | 0.665 | 0.05 | 1.33 | 14.0 / 13.8 | 0.00 / 0.00 | 0.24 / 0.31 | 18.8 | 0.080 | 0.71 / 0.71 | -11.5 / -11.7 | 0.121 |
| `v9b_c1` | `v11_v9b_c1_1500k` | `experiments/walk_v11/runs/p_v9b_6500k/C1/checkpoints/checkpoint_1500k` | 120 | 0.727 | 0.02 | 1.52 | 15.0 / 14.2 | 0.00 / 0.00 | 0.12 / 0.15 | 17.4 | 0.071 | 0.68 / 0.68 | -12.2 / -12.5 | 0.105 |
| `v9b_c2` | `v11_v9b_c2_2000k` | `experiments/walk_v11/runs/p_v9b_6500k/C2/checkpoints/checkpoint_2000k` | 120 | 0.733 | 0.01 | 1.45 | 15.8 / 15.0 | 0.00 / 0.00 | 0.23 / 0.31 | 19.7 | 0.070 | 0.72 / 0.73 | -11.2 / -11.3 | 0.130 |
| `v9b_shared_a` | `v11_v9b_a25_3000k` | `experiments/walk_v11/runs/p_v9b_6500k/A25/checkpoints/checkpoint_3000k` | 120 | 0.696 | 0.01 | 1.33 | 12.9 / 12.0 | 0.00 / 0.00 | 0.13 / 0.15 | 16.5 | 0.076 | 0.61 / 0.61 | -12.8 / -13.2 | 0.121 |
| `v10b_parent` | `v10_b_6000k` | `experiments/walk_v10/runs/v10_B/checkpoints/checkpoint_6000k` | 120 | 0.630 | 0.03 | 1.27 | 8.6 / 7.9 | 0.00 / 0.00 | 0.16 / 0.19 | 17.5 | 0.102 | 0.56 / 0.56 | -13.1 / -13.5 | 0.113 |
| `v10b_a25` | `v11_v10b_a25_500k` | `experiments/walk_v11/runs/p_v10b_6000k/A25/checkpoints/checkpoint_500k` | 120 | 0.601 | 0.06 | 1.35 | 9.6 / 9.0 | 0.00 / 0.00 | 0.15 / 0.17 | 17.1 | 0.095 | 0.57 / 0.57 | -13.2 / -13.5 | 0.123 |
| `v10b_a50` | `v11_v10b_a50_1000k` | `experiments/walk_v11/runs/p_v10b_6000k/A50/checkpoints/checkpoint_1000k` | 120 | 0.623 | 0.04 | 1.41 | 10.0 / 9.4 | 0.00 / 0.00 | 0.17 / 0.17 | 17.3 | 0.090 | 0.58 / 0.58 | -13.1 / -13.5 | 0.122 |
| `v10b_b1` | `v11_v10b_b1_3000k` | `experiments/walk_v11/runs/p_v10b_6000k/B1/checkpoints/checkpoint_3000k` | 120 | 0.692 | 0.02 | 1.67 | 13.8 / 13.1 | 0.00 / 0.00 | 0.20 / 0.23 | 19.2 | 0.077 | 0.61 / 0.61 | -12.6 / -13.0 | 0.139 |
| `v10b_b2` | `v11_v10b_a25_2000k` | `experiments/walk_v11/runs/p_v10b_6000k/A25/checkpoints/checkpoint_2000k` | 120 | 0.662 | 0.03 | 1.50 | 11.7 / 10.8 | 0.00 / 0.00 | 0.18 / 0.20 | 18.7 | 0.085 | 0.59 / 0.59 | -12.8 / -13.3 | 0.130 |
| `v10b_c1` | `v11_v10b_c1_3000k` | `experiments/walk_v11/runs/p_v10b_6000k/C1/checkpoints/checkpoint_3000k` | 120 | 0.697 | 0.03 | 1.66 | 15.4 / 14.6 | 0.00 / 0.00 | 0.29 / 0.34 | 20.2 | 0.072 | 0.70 / 0.70 | -11.6 / -11.8 | 0.118 |
| `v10b_c2` | `v11_v10b_c2_1500k` | `experiments/walk_v11/runs/p_v10b_6000k/C2/checkpoints/checkpoint_1500k` | 120 | 0.629 | 0.07 | 1.44 | 13.3 / 12.5 | 0.00 / 0.02 | 0.39 / 0.45 | 21.1 | 0.082 | 0.68 / 0.67 | -12.0 / -12.2 | 0.118 |
| `v10b_shared_a` | `v11_v10b_a25_2000k` | `experiments/walk_v11/runs/p_v10b_6000k/A25/checkpoints/checkpoint_2000k` | 120 | 0.662 | 0.03 | 1.50 | 11.7 / 10.8 | 0.00 / 0.00 | 0.18 / 0.20 | 18.7 | 0.085 | 0.59 / 0.59 | -12.8 / -13.3 | 0.130 |

## Hashes (zip sha256 = what the Pi logs as `policy.model_sha256`)

| Pi walker | names | zip sha256 | vecnormalize sha256 | residual actor (NumPy) sha256 | open-loop NumPy vs SB3 max diff | same seed twice |
|---|---|---|---|---|---|---|
| `v9_b_6500k` | `v9b_parent` | `54c07e91ea3b632649640f604ef5199542bddf1fc2fe7a0ad839840ef613b420` | `a071d02725ef87b4` | `b44f01fa7c03d69d` | 1.7e-07 | 0e+00 |
| `v11_v9b_a25_2500k` | `v9b_a25` | `77983e63bc0c4070893c6b4f96479bdcdb14fdda902b86b5e38f867f3583282d` | `c4c892220634edbb` | `5ae4b11a03df13fc` | 1.6e-07 | 0e+00 |
| `v11_v9b_a50_500k` | `v9b_a50` | `7f7ed9278aebcc381dc8fe04950fb00b5b5906ba4ea0cd9f74ac5d692e97cbb6` | `1661e48706ff07a2` | `d571a8351e5b0a49` | 1.6e-07 | 0e+00 |
| `v11_v9b_b1_2000k` | `v9b_b1` | `6bb7164bb96b4cf16781d3ced818533abf8116e74549c7713eb0899ca009d119` | `eb5e8e2bc15a2963` | `7bec72b4ff195bec` | 1.6e-07 | 0e+00 |
| `v11_v9b_b2_3000k` | `v9b_b2` | `6567412b2cb74513d3457b66b54947e8782f65477bab14f5326760ec9581d06e` | `1c14e7819b798271` | `955c8164c2e0bf95` | 1.8e-07 | 0e+00 |
| `v11_v9b_c1_1500k` | `v9b_c1` | `21bf43b045c22690943d0fb55df1392bc2cdcda003340526151f1e0223d1dcf4` | `563b24a7766b07fd` | `39643b37091e88af` | 2.0e-07 | 0e+00 |
| `v11_v9b_c2_2000k` | `v9b_c2` | `a47d69407021983cf108da3d77405db3c71eaeb01ce59e8863af17b328e40bdc` | `7dc389bbca349d2d` | `a2e4bbac18136a42` | 1.9e-07 | 0e+00 |
| `v11_v9b_a25_3000k` | `v9b_shared_a` | `f5c4e82886de627bda40f43dac9e540885e91da1059c2d4abd30dfe74a307552` | `dc3cb8ac8542ebae` | `fe89069001e6ed25` | 1.8e-07 | 0e+00 |
| `v10_b_6000k` | `v10b_parent` | `9ae2e99916acbc539f3d039eee5402105d090be96332bbe685db2774dfcd11d9` | `c55e099381766115` | `12d2ec30601af221` | 1.7e-07 | 0e+00 |
| `v11_v10b_a25_500k` | `v10b_a25` | `87198e5b571227bac6d228334c9dc216b9b2f0639c6cc0abfc10c052ebe8eff7` | `ef9b7bca5da5f79a` | `d1970815c31690a1` | 1.5e-07 | 0e+00 |
| `v11_v10b_a50_1000k` | `v10b_a50` | `f5656c027110cc6626bc785403fea02f88d4021cbc064f6bfda1904a5c62eebf` | `02d017829ecebc1e` | `aa041e67023afad2` | 1.9e-07 | 0e+00 |
| `v11_v10b_b1_3000k` | `v10b_b1` | `440583aaac341b4383c7544b83afe4df69ac21ca901535eb98fa4eb396f7575b` | `a53e31b6a7c47a60` | `e8a6cb711393f9e2` | 1.7e-07 | 0e+00 |
| `v11_v10b_a25_2000k` | `v10b_b2`, `v10b_shared_a` | `0dc952fbdb1f142b03b34ffb27d87e6089aafd06a114ad0c1e80cfb01c00fff9` | `317c38467c46a864` | `6a9cba48b3a6d6ff` | 1.7e-07 | 0e+00 |
| `v11_v10b_c1_3000k` | `v10b_c1` | `0a89464a7259b1453c5cd4002f73d2eb24ea232869a72cfa103707847500e9cf` | `c88bea7cecb05b25` | `0a234764561663d8` | 2.0e-07 | 0e+00 |
| `v11_v10b_c2_1500k` | `v10b_c2` | `67938232d6a263aa45d2edc3d7fbda033e7dc0b97ecd5091f02089dce27189ac` | `eb314b72e80285ba` | `92870f1618df80ad` | 1.9e-07 | 0e+00 |

Shared NumPy assets (identical for every walker, stored once in `pi/pi_check/_shared/`): `base_norm.npz` 90f18d0aef9bd938, `base_actor.npz` 7123b8bee54a60c9, `startup_actor.npz` 8e07fb1b670624cd.
Frozen controller stack (V05-A 450k base + normaliser, V06-A2 400k startup module), stored once under `repo/runs_v2/`: `checkpoint_450k.zip` 12f817ad29bf, `checkpoint_450k_config.json` 7aba22842057, `checkpoint_450k_curriculum.json` 0aa811477352, `checkpoint_450k_vecnormalize.pkl` d300eb44e625, `checkpoint_400k.zip` 4c365294eb82, `checkpoint_400k_config.json` 8acbebfad2d7, `checkpoint_400k_v06.json` e3970fd16e8e, `checkpoint_400k_vecnormalize.pkl` bc909ef52803.

## Lineage

Full lineage, fork parity and every kept checkpoint: `experiments/walk_v11/runs/overnight_p_v9b_6500k__p_v10b_6000k/lineage.md`.

- **V9B** (run `p_v9b_6500k`): parent V9-B 6500k `54c07e91ea3b`; A25 from `v9_B/checkpoint_6500k` -> selected `checkpoint_2500k`; A50 from `v9_B/checkpoint_6500k` -> selected `checkpoint_500k`; B1 from `A25/checkpoint_3000k` -> selected `checkpoint_2000k`; B2 from `A25/checkpoint_3000k` -> selected `checkpoint_3000k`; C1 from `B1/checkpoint_2000k` -> selected `checkpoint_1500k`; C2 from `B2/checkpoint_3000k` -> selected `checkpoint_2000k`
- **V10B** (run `p_v10b_6000k`): parent V10-B 6000k `9ae2e99916ac`; A25 from `v10_B/checkpoint_6000k` -> selected `checkpoint_500k`; A50 from `v10_B/checkpoint_6000k` -> selected `checkpoint_1000k`; B1 from `A25/checkpoint_2000k` -> selected `checkpoint_3000k`; B2 from `A25/checkpoint_2000k` -> selected `checkpoint_0k`; C1 from `B1/checkpoint_3000k` -> selected `checkpoint_3000k`; C2 from `A25/checkpoint_2000k` -> selected `checkpoint_1500k`
