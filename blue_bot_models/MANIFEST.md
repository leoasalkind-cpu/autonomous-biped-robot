# BlueBot_models_20261123 - manifest

Built 2026-11-23 10:40:52. Simulation results only (no physical validation yet).

| model | status | kind | operating command | source checkpoint |
|---|---|---|---|---|
| **Goal V2** (`goal_v2`) | reference baseline (deployed earlier as deploy/walk_v2_goal2_pi) | single | 0.050 m/s | `runs_v2/walk_v2_goal2_5m/best_goal_policy/final_model.zip` |
| **V04-A 500K** (`v04a_500k`) | reference (V04 impact-robust; passed the V05 gate) | single | 0.050 m/s | `runs_v2/v04_A_v2/checkpoints/checkpoint_500k.zip` |
| **V05-A 450K** (`v05a_450k`) | promoted V05 model; FROZEN BASE of the V06 composites | single | 0.065 m/s | `runs_v2/v05_A_cons/checkpoints/checkpoint_450k.zip` |
| **V06-A2 400K** (`v06a2_400k`) | promoted (stable startup); its startup correction is FROZEN inside V06-B3-A | composite | 0.065 m/s | `runs_v2/v06_A2_startup/checkpoints/checkpoint_400k.zip` |
| **V06-B3-A 300K** (`v06b3a_300k`) | BEST PROMOTED SIMULATION MODEL (passed all 10 mastery criteria at 0.070 m/s on the V06-B3 locked final) | composite | 0.070 m/s | `runs_v2/v06_B3_A/checkpoints/checkpoint_300k.zip` |

**Not promoted:** overnight progressive acceleration plateaued at 600K steps without mastering 0.075 m/s; NO checkpoint of it is included or promoted. Results only: results/V06C_review_NOT_PROMOTED/, results/V06C_run_NOT_PROMOTED/.


## Goal V2 (`goal_v2`)

Status: reference baseline (deployed earlier as deploy/walk_v2_goal2_pi).

| file (repo/...) | sha256 |
|---|---|
| `runs_v2/walk_v2_goal2_5m/best_goal_policy/final_model.zip` | `f8218cc570ecffe05279d50c877266f1623b33432ef944af6ed030f44333b44a` |
| `runs_v2/walk_v2_goal2_5m/best_goal_policy/vecnormalize.pkl` | `e8a7af48f9f2720ac4aae382a422f22b32d1a6da4f586dd6884fbc8f948d29a4` |
| `runs_v2/walk_v2_goal2_5m/best_goal_policy/config_v2.json` | `d15c0db49276892710bbbbb5f438a6f7b0d23c198f251bafa88c5e20299fe048` |
| `runs_v2/walk_v2_goal2_5m/best_goal_policy/curriculum.json` | `c795275711c0410cd21885d1e0984a4d6d4229f21ddf96ff0d41a940fc01c897` |
| `runs_v2/walk_v2_goal2_5m/best_goal_policy/selection.json` | `c167895c10a78543ee0542a9073d3118aa822616c958048e3b5d9b630b2e9cf1` |

Portable export (portable/goal_v2/):

| file | sha256 |
|---|---|
| `actor.npz` | `af5f3cd99d965bce5c9e757f9058c76de36005737b6afaf2fe278d35f93e1a71` |
| `controller.json` | `7d40e986e672c7c93477217d6edc7fc5d0d70198c5df6f046f6e1740af197e50` |
| `test_vectors.npz` | `59570e7d7edcfdf200ef00c7ac4b75aec33d531203cb9776da75964745328711` |

Measured (V06-B3 locked final (V06B3_FINAL seeds, 40 / goal cell), command 0.050):

| metric | legacy | robot |
|---|---|---|
| broke_rate | 0.0021 | 0.0025 |
| cadence_steps_s | 3.3253 | 3.4205 |
| cruise_mps | 0.0564 | 0.0579 |
| cruise_ratio | 1.1286 | 1.1579 |
| ds_med_ms | 43.0000 | 45.0000 |
| hard25_per_td | 0.0019 | 0.0013 |
| ho_rate_p_peak | 36.7137 | 35.3177 |
| peak_p99_bw | 2.2720 | 2.2180 |
| reached_1m | 0.4104 | 0.4367 |
| speed_ratio_p99 | 0.7250 | 0.7309 |
| st_pitch_max | 4.9127 | 8.0976 |
| st_surge_mm_06 | 23.6862 | 40.9223 |
| step_len_mm | 12.0362 | 15.6121 |
| tau_ratio_p99 | 0.4395 | 0.4304 |
| time_to_1m_s | 17.5150 | 17.2214 |
| unsafe_goal | 0.1625 | 0.0620 |
| unsafe_late | 0.0833 | 0.0521 |
| unsafe_stiffslow3 | 0.2333 | 0.0784 |

Measured (V06-B3 locked final (V06B3_FINAL seeds, 40 / goal cell), command 0.070 (matched comparison)):

| metric | legacy | robot |
|---|---|---|
| broke_rate | 0.0021 | 0.0025 |
| cadence_steps_s | 3.2901 | 3.3969 |
| cruise_mps | 0.0694 | 0.0720 |
| cruise_ratio | 0.9914 | 1.0281 |
| ds_med_ms | 43.0000 | 45.2500 |
| hard25_per_td | 0.0019 | 0.0011 |
| ho_rate_p_peak | 35.8448 | 34.9940 |
| peak_p99_bw | 2.2570 | 2.2260 |
| reached_1m | 0.4479 | 0.5012 |
| speed_ratio_p99 | 0.7312 | 0.7393 |
| st_pitch_max | 4.8519 | 8.0576 |
| st_surge_mm_06 | 23.7800 | 41.0861 |
| step_len_mm | 12.9151 | 17.7423 |
| tau_ratio_p99 | 0.4389 | 0.4300 |
| time_to_1m_s | 14.6193 | 14.3432 |
| unsafe_goal | 0.1854 | 0.0844 |
| unsafe_late | 0.0938 | 0.0720 |
| unsafe_stiffslow3 | 0.2667 | 0.1373 |

## V04-A 500K (`v04a_500k`)

Status: reference (V04 impact-robust; passed the V05 gate).

| file (repo/...) | sha256 |
|---|---|
| `runs_v2/v04_A_v2/checkpoints/checkpoint_500k.zip` | `113a951920f95876e09e800b17c619c5736ac3bc54425d91e0cba2e6d9f6b930` |
| `runs_v2/v04_A_v2/checkpoints/checkpoint_500k_vecnormalize.pkl` | `03d863b5c6e4d708fc6d59d6ac8299687fbfa852c24a90961bcfc4f95ed03595` |
| `runs_v2/v04_A_v2/checkpoints/checkpoint_500k_config.json` | `94c46c0bb80f35bda922c2913c9f650f239334812997f252b3761d916565452e` |
| `runs_v2/v04_A_v2/checkpoints/checkpoint_500k_curriculum.json` | `60e2a8645218a98a5599785bf93c1e87b7036d2895b947a8047b0483ea73b200` |

Portable export (portable/v04a_500k/):

| file | sha256 |
|---|---|
| `actor.npz` | `871a314fead236b1e84aad766b54e881eeba22984c5143ad8010e5c1aba2cba2` |
| `controller.json` | `7d40e986e672c7c93477217d6edc7fc5d0d70198c5df6f046f6e1740af197e50` |
| `test_vectors.npz` | `64c041648e1e022ca8fef49a88ee8f8f3e649028a6e9068ecc72f3085f5f0ff6` |

Measured (V06-B3 locked final (V06B3_FINAL seeds, 40 / goal cell), command 0.070 (matched comparison)):

| metric | legacy | robot |
|---|---|---|
| broke_rate | 0.0021 | 0.0000 |
| cadence_steps_s | 3.2593 | 3.3283 |
| cruise_mps | 0.0716 | 0.0736 |
| cruise_ratio | 1.0231 | 1.0519 |
| ds_med_ms | 42.0000 | 45.0000 |
| hard25_per_td | 0.0019 | 0.0009 |
| ho_rate_p_peak | 35.4641 | 34.3731 |
| peak_p99_bw | 2.2650 | 2.2234 |
| reached_1m | 0.4479 | 0.5062 |
| speed_ratio_p99 | 0.7247 | 0.7301 |
| st_pitch_max | 5.0361 | 8.1652 |
| st_surge_mm_06 | 24.2673 | 40.6934 |
| step_len_mm | 14.1425 | 18.0897 |
| tau_ratio_p99 | 0.4325 | 0.4216 |
| time_to_1m_s | 14.2756 | 14.0875 |
| unsafe_goal | 0.1729 | 0.0720 |
| unsafe_late | 0.0938 | 0.0620 |
| unsafe_stiffslow3 | 0.2500 | 0.1176 |

Measured (V05 locked final (V05_FINAL seeds, 40 / cell, legacy start), command 0.050):

| metric | legacy |
|---|---|
| broke_rate | 0.0019 |
| cadence_steps_s | 3.2680 |
| cruise_mps | 0.0568 |
| cruise_ratio | 1.1367 |
| ds_med_ms | 41.0000 |
| hard25_per_td | 0.0013 |
| peak_p99_bw | 2.2580 |
| reached_1m | 0.4062 |
| speed_ratio_p99 | 0.7236 |
| step_len_mm | 13.1303 |
| tau_ratio_p99 | 0.4319 |
| time_to_1m_s | 17.3781 |
| unsafe_all | 0.1596 |
| unsafe_goal | 0.1646 |
| unsafe_late | 0.0885 |

## V05-A 450K (`v05a_450k`)

Status: promoted V05 model; FROZEN BASE of the V06 composites.

| file (repo/...) | sha256 |
|---|---|
| `runs_v2/v05_A_cons/checkpoints/checkpoint_450k.zip` | `12f817ad29bf7bc3722bb99d64a28e720fc032f70d01676c533b737b8c5c5c47` |
| `runs_v2/v05_A_cons/checkpoints/checkpoint_450k_vecnormalize.pkl` | `d300eb44e62578dfad2ca1f8decda046599e90f56b19fa7e327b6ce2cb0150e6` |
| `runs_v2/v05_A_cons/checkpoints/checkpoint_450k_config.json` | `7aba2284205702b25d20a63a24133717c4370f571a953c1f4b229c41a312977c` |
| `runs_v2/v05_A_cons/checkpoints/checkpoint_450k_curriculum.json` | `0aa8114773525cf83aa3530c8f9b7ae543e7f3d5386c27835838d91c00e6fa94` |

Portable export (portable/v05a_450k/):

| file | sha256 |
|---|---|
| `actor.npz` | `40597612fa821a1acf04785ce471dcb23e877296a140041ef0abb84f6c6a1978` |
| `controller.json` | `b1165f79a449f1f4113954df64008dd4b5a830bce22428790108adf86c562e71` |
| `test_vectors.npz` | `6dfcedd09c8273882867247e7a0e6b41c8b547a0dd1e86e4337cedf3e77646a6` |

Measured (V06-B3 locked final (V06B3_FINAL seeds, 40 / goal cell), command 0.070 (matched comparison)):

| metric | legacy | robot |
|---|---|---|
| broke_rate | 0.0000 | 0.0000 |
| cadence_steps_s | 3.2197 | 3.3119 |
| cruise_mps | 0.0724 | 0.0745 |
| cruise_ratio | 1.0338 | 1.0647 |
| ds_med_ms | 42.2500 | 45.0000 |
| hard25_per_td | 0.0020 | 0.0007 |
| ho_rate_p_peak | 35.4198 | 34.4490 |
| peak_p99_bw | 2.2660 | 2.2160 |
| reached_1m | 0.4813 | 0.5385 |
| speed_ratio_p99 | 0.7262 | 0.7295 |
| st_pitch_max | 4.9865 | 7.8872 |
| st_surge_mm_06 | 22.8445 | 39.5766 |
| step_len_mm | 15.4777 | 18.5708 |
| tau_ratio_p99 | 0.4298 | 0.4190 |
| time_to_1m_s | 14.3894 | 13.9908 |
| unsafe_goal | 0.1417 | 0.0546 |
| unsafe_late | 0.0708 | 0.0496 |
| unsafe_stiffslow3 | 0.1917 | 0.0686 |

Measured (V05 locked final (V05_FINAL seeds, 40 / cell, legacy start), command 0.065):

| metric | legacy |
|---|---|
| broke_rate | 0.0000 |
| cadence_steps_s | 3.2135 |
| cruise_mps | 0.0694 |
| cruise_ratio | 1.0683 |
| ds_med_ms | 42.0000 |
| hard25_per_td | 0.0014 |
| peak_p99_bw | 2.2830 |
| reached_1m | 0.4750 |
| speed_ratio_p99 | 0.7296 |
| step_len_mm | 15.4399 |
| tau_ratio_p99 | 0.4281 |
| time_to_1m_s | 15.0347 |
| unsafe_all | 0.1604 |
| unsafe_goal | 0.1604 |
| unsafe_late | 0.0813 |

## V06-A2 400K (`v06a2_400k`)

Status: promoted (stable startup); its startup correction is FROZEN inside V06-B3-A.

| file (repo/...) | sha256 |
|---|---|
| `runs_v2/v06_A2_startup/checkpoints/checkpoint_400k.zip` | `4c365294eb82e2be9b0b748bcbb3f71304bb9557ff15d82df74a689e18bfcdc7` |
| `runs_v2/v06_A2_startup/checkpoints/checkpoint_400k_vecnormalize.pkl` | `bc909ef5280317b65cca7ba2468d097771b5120836250b693131e1fdf61a3afe` |
| `runs_v2/v06_A2_startup/checkpoints/checkpoint_400k_config.json` | `8acbebfad2d79d0563d8acec4e28419dca4aca718278b6f26f8a4d6d55c58b13` |
| `runs_v2/v06_A2_startup/checkpoints/checkpoint_400k_v06.json` | `e3970fd16e8eb792c6000d8ab0481e6e302fdf4cd98c8e3d22920ff6e756fa41` |

Dependency **frozen_base** = `v05a_450k`:

| file | sha256 |
|---|---|
| `runs_v2/v05_A_cons/checkpoints/checkpoint_450k.zip` | `12f817ad29bf7bc3722bb99d64a28e720fc032f70d01676c533b737b8c5c5c47` |
| `runs_v2/v05_A_cons/checkpoints/checkpoint_450k_vecnormalize.pkl` | `d300eb44e62578dfad2ca1f8decda046599e90f56b19fa7e327b6ce2cb0150e6` |
| `runs_v2/v05_A_cons/checkpoints/checkpoint_450k_config.json` | `7aba2284205702b25d20a63a24133717c4370f571a953c1f4b229c41a312977c` |
| `runs_v2/v05_A_cons/checkpoints/checkpoint_450k_curriculum.json` | `0aa8114773525cf83aa3530c8f9b7ae543e7f3d5386c27835838d91c00e6fa94` |

Portable export (portable/v06a2_400k/):

| file | sha256 |
|---|---|
| `base_actor.npz` | `40597612fa821a1acf04785ce471dcb23e877296a140041ef0abb84f6c6a1978` |
| `controller.json` | `3ebd729c0681da10ddee8dca78baeb097f7d35cb981476b188ffe8912dcba733` |
| `startup_actor.npz` | `5340f676e577bf0225cb822bd1188530e848bc6bc77c1ad246a11b1f4b0913b7` |
| `test_vectors.npz` | `dd9a93a44de0f22a155f1416ed94b73f3d5a90993b95a068877ff0d31d6d5954` |

Measured (V06-B3 locked final (V06B3_FINAL seeds, 40 / goal cell), command 0.065):

| metric | legacy | robot |
|---|---|---|
| broke_rate | 0.0021 | 0.0000 |
| cadence_steps_s | 3.1836 | 3.3179 |
| cruise_mps | 0.0697 | 0.0709 |
| cruise_ratio | 1.0718 | 1.0907 |
| ds_med_ms | 43.0000 | 45.0000 |
| hard25_per_td | 0.0015 | 0.0009 |
| ho_rate_p_peak | 31.3000 | 31.2553 |
| peak_p99_bw | 2.2560 | 2.2165 |
| reached_1m | 0.4813 | 0.5608 |
| speed_ratio_p99 | 0.7183 | 0.7235 |
| st_pitch_max | 3.2485 | 5.4311 |
| st_surge_mm_06 | 6.9575 | 18.6252 |
| step_len_mm | 13.8620 | 18.5489 |
| tau_ratio_p99 | 0.4187 | 0.4150 |
| time_to_1m_s | 14.6191 | 14.4140 |
| unsafe_goal | 0.1208 | 0.0422 |
| unsafe_late | 0.0646 | 0.0397 |
| unsafe_stiffslow3 | 0.1667 | 0.0686 |

Measured (V06-B3 locked final (V06B3_FINAL seeds, 40 / goal cell), command 0.070 (matched comparison)):

| metric | legacy | robot |
|---|---|---|
| broke_rate | 0.0000 | 0.0000 |
| cadence_steps_s | 3.1745 | 3.3081 |
| cruise_mps | 0.0729 | 0.0745 |
| cruise_ratio | 1.0415 | 1.0638 |
| ds_med_ms | 43.0000 | 45.5000 |
| hard25_per_td | 0.0017 | 0.0010 |
| ho_rate_p_peak | 31.1994 | 31.1199 |
| peak_p99_bw | 2.2480 | 2.2170 |
| reached_1m | 0.4875 | 0.5558 |
| speed_ratio_p99 | 0.7211 | 0.7261 |
| st_pitch_max | 3.2338 | 5.4027 |
| st_surge_mm_06 | 6.9748 | 18.6605 |
| step_len_mm | 13.4538 | 19.2606 |
| tau_ratio_p99 | 0.4185 | 0.4153 |
| time_to_1m_s | 14.1456 | 13.7913 |
| unsafe_goal | 0.1292 | 0.0571 |
| unsafe_late | 0.0688 | 0.0546 |
| unsafe_stiffslow3 | 0.1750 | 0.0882 |

## V06-B3-A 300K (`v06b3a_300k`)

Status: BEST PROMOTED SIMULATION MODEL (passed all 10 mastery criteria at 0.070 m/s on the V06-B3 locked final).

| file (repo/...) | sha256 |
|---|---|
| `runs_v2/v06_B3_A/checkpoints/checkpoint_300k.zip` | `0943781a29cff7fa5d31d7c4d63a213de62894db63ca1284f84f7e0014196533` |
| `runs_v2/v06_B3_A/checkpoints/checkpoint_300k_vecnormalize.pkl` | `e15d56c587f3f9b91f92259c0095e63239ad588644f651ef69be5d8af9bc78a0` |
| `runs_v2/v06_B3_A/checkpoints/checkpoint_300k_config.json` | `ed9c36921fc0fd3f0ae472999ad65caa796ba2bf94226c20a06a3e2c18757e12` |
| `runs_v2/v06_B3_A/checkpoints/checkpoint_300k_b3.json` | `e12374956d02fd8eb94bc72fcbdb2627609983f82adde091c6940d33c2f06f41` |

Dependency **frozen_base** = `v05a_450k`:

| file | sha256 |
|---|---|
| `runs_v2/v05_A_cons/checkpoints/checkpoint_450k.zip` | `12f817ad29bf7bc3722bb99d64a28e720fc032f70d01676c533b737b8c5c5c47` |
| `runs_v2/v05_A_cons/checkpoints/checkpoint_450k_vecnormalize.pkl` | `d300eb44e62578dfad2ca1f8decda046599e90f56b19fa7e327b6ce2cb0150e6` |
| `runs_v2/v05_A_cons/checkpoints/checkpoint_450k_config.json` | `7aba2284205702b25d20a63a24133717c4370f571a953c1f4b229c41a312977c` |
| `runs_v2/v05_A_cons/checkpoints/checkpoint_450k_curriculum.json` | `0aa8114773525cf83aa3530c8f9b7ae543e7f3d5386c27835838d91c00e6fa94` |

Dependency **frozen_startup** = `v06a2_400k`:

| file | sha256 |
|---|---|
| `runs_v2/v06_A2_startup/checkpoints/checkpoint_400k.zip` | `4c365294eb82e2be9b0b748bcbb3f71304bb9557ff15d82df74a689e18bfcdc7` |
| `runs_v2/v06_A2_startup/checkpoints/checkpoint_400k_vecnormalize.pkl` | `bc909ef5280317b65cca7ba2468d097771b5120836250b693131e1fdf61a3afe` |
| `runs_v2/v06_A2_startup/checkpoints/checkpoint_400k_config.json` | `8acbebfad2d79d0563d8acec4e28419dca4aca718278b6f26f8a4d6d55c58b13` |
| `runs_v2/v06_A2_startup/checkpoints/checkpoint_400k_v06.json` | `e3970fd16e8eb792c6000d8ab0481e6e302fdf4cd98c8e3d22920ff6e756fa41` |

Portable export (portable/v06b3a_300k/):

| file | sha256 |
|---|---|
| `base_actor.npz` | `40597612fa821a1acf04785ce471dcb23e877296a140041ef0abb84f6c6a1978` |
| `controller.json` | `3fceba820acc68552a0d310c0460cb21ed2c6d0920cc3d7548547144cb23e264` |
| `cruise_actor.npz` | `971e5f23c010d4521744bd64eb26b3d0b257a1d88e1e884b8d7a19ae1067b264` |
| `startup_actor.npz` | `5340f676e577bf0225cb822bd1188530e848bc6bc77c1ad246a11b1f4b0913b7` |
| `test_vectors.npz` | `cfff385a223bfeba08994e990ebb31a6a367c40caba19175c3f3dca925e92bdc` |

Measured (V06-B3 locked final (V06B3_FINAL seeds, 40 / goal cell), command 0.070):

| metric | legacy | robot |
|---|---|---|
| broke_rate | 0.0000 | 0.0000 |
| cadence_steps_s | 3.1794 | 3.3112 |
| cruise_mps | 0.0748 | 0.0766 |
| cruise_ratio | 1.0691 | 1.0944 |
| ds_med_ms | 43.0000 | 46.0000 |
| hard25_per_td | 0.0011 | 0.0005 |
| ho_rate_p_peak | 29.9818 | 29.9617 |
| peak_p99_bw | 2.2000 | 2.1665 |
| reached_1m | 0.5104 | 0.5682 |
| speed_ratio_p99 | 0.7129 | 0.7207 |
| st_pitch_max | 3.2378 | 5.4056 |
| st_surge_mm_06 | 6.9748 | 18.6605 |
| step_len_mm | 14.9784 | 20.0820 |
| tau_ratio_p99 | 0.4154 | 0.4125 |
| time_to_1m_s | 13.7327 | 13.5256 |
| unsafe_goal | 0.1187 | 0.0546 |
| unsafe_late | 0.0583 | 0.0521 |
| unsafe_stiffslow3 | 0.1583 | 0.0882 |
