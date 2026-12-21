# Walkers not yet tested on the real robot (12-12), newest first, best first within each day

"Not tested" = no real floor log on the Mac and no physical result in the campaign notes. Already tested (left out):
v13_line_tilt_6258k, v13_cl_str_4000k, v13_cl_wid_4000k, v13_cl_stp_4000k, v14_a_str_5000k, v15_stop_clr_4000k, v16_a_4cm_5000k,
v16_b_4cm_500k, v17_stop_hres_3500k, v18_lref13_1000k, v19_sess_t17p50, v19_sess_w6000k (the agent's walker).

All commands run ON THE PI in `~/bluebot_walk_v13_ism330`. Check whether a walker is installed: `ls ~/bluebot_walk_v13_ism330/artifacts/walkers/ | grep NAME`.
Mass 1.839 kg (robot + converter). Session walkers (`v19_sess_*`, `v19_2_*`) take Stop_and_Stand / Walk_Forward; plain V13 walkers floor max 15 s.

## Install (only the new ones are not on the Pi yet)

12-12 v50 models, from the Mac: `~/Desktop/BlueBot_v50_rug_test_20261212.zip` (folder `pi_install/<name>/`)
12-11 v40 / v41.2, from the Mac: `experiments/f1_speed_20261210/pi_install_<name>/` (also in `~/Desktop/BlueBot_best5_20261211.zip`)

```
# Mac: v50 (example v50_10; same for _6 / _8 / _4)
cd ~/Desktop && unzip -o BlueBot_v50_rug_test_20261212.zip -d BlueBot_v50_rug_test
scp -r BlueBot_v50_rug_test/pi_install/v19_sess_v50_10_friction_steangth_5400k leo@192.168.1.21:~/
# Pi
cd ~/v19_sess_v50_10_friction_steangth_5400k && bash install_on_pi.sh        # add-only, checks sha256, refuses if it exists

# Mac: v41.2 (same for pi_install_v19_sess_v40_38800k / _26400k)
scp -r ~/BlueBot-turning-20261127/BlueBot_models_20261123/experiments/f1_speed_20261210/pi_install_v19_sess_v41p2_40800k leo@192.168.1.21:~/
# Pi
cd ~/pi_install_v19_sess_v41p2_40800k && bash install_on_pi.sh
```

## Every walker: 1) suspended check (robot hanging), 2) floor trial

```
cd ~/bluebot_walk_v13_ism330
python3 ppo_suspended_test.py --walker NAME --seconds 5 --command 0.025 --script 3:Stop_and_Stand          # session walkers
python3 ppo_suspended_test.py --walker NAME --seconds 5 --command 0.025                                    # plain V13 walkers
BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK python3 ppo_suspended_test.py --walker NAME --enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.839 --floor-seconds 30
```
(plain V13 walkers: `--floor-seconds 15`)

## The list

| # | walker (NAME) | made | type | what it is / simulation result | on the Pi? |
|---|---|---|---|---|---|
| 1 | v19_sess_v50_10_friction_steangth_5400k | 12-12 | session | friction 10 model, selection winner; best launch check (31/32); practically the v13 clearance walk | install (v50 zip) |
| 2 | v19_sess_v50_6_friction_steangth_19200k | 12-12 | session | friction 6 model, selection winner (30/32 launches) | install (v50 zip) |
| 3 | v19_sess_v50_8_friction_steangth_7200k | 12-12 | session | friction 8 model, top held-out score (45.4 vs original 43.7, within noise) | install (v50 zip) |
| 4 | v19_sess_v50_4_friction_steangth_5400k | 12-12 | session | friction 4 model (= original in sim) | install (v50 zip) |
| 5 | v19_sess_v41p2_40800k | 12-11 | session | #1 STRAIGHT walker of the 12-11 ranking: drift 3.1 cm/m normal / 5.6 weak-right; but 3.3 s per walk above 13 deg | install (pi_install_v19_sess_v41p2_40800k) |
| 6 | v19_sess_v40_38800k | 12-11 | session | #2 straight (2.5 / 7.6 cm/m) | install (pi_install_v19_sess_v40_38800k) |
| 7 | v19_sess_v40_26400k | 12-11 | session | earlier v40 checkpoint (agent sequences 21/32, weaker) | install (pi_install_v19_sess_v40_26400k) |
| 8 | v13_2_strait_7000k | 12-09 | plain | V13.2 straight child (Columbia package, floor A/B vs v13_cl_str_4000k) | Columbia package (install_on_pi.sh) if missing |
| 9 | v19_2_straiter_sym_3000k | 12-09 | session | V19.2 experimental (Columbia package) | Columbia package if missing |
| 10 | v19_2_straiter_4000k | 12-09 | session | V19.2 experimental (Columbia package) | Columbia package if missing |
| 11 | v19_sess_w4000k | 12-06 | session | V19 walking child 4.0M (own walk weights) | deployed 12-06 |
| 12 | v19_sess_wp1000k | 12-06 | session | walking pilot 1M with the selected turn | deployed 12-06 |
| 13 | v19_sess_v3late | 12-06 | session | the agent recipe with the v13 clearance walk (same walk as tested t17p50) | deployed 12-06 |
| 14 | v19_sess_v4m4693k | 12-06 | session | trained turn V4 4693k (turn test: same walk) | deployed 12-06 |
| 15 | v19_sess_v4m1049k | 12-06 | session | trained turn V4 1049k | deployed 12-06 |
| 16 | v19_sess_p6338k | 12-06 | session | turn pilot 6338k | deployed 12-06 |
| 17 | v19_sess_p1508k | 12-06 | session | turn pilot 1508k | deployed 12-06 |
| 18 | v19_sess_v4m7341k | 12-06 | session | trained turn V4 final (weakest in sim); its last rehearsal FAILED - rerun the suspended check first | deployed 12-06 |
| 19 | v14_b_clr_13000k | 12-05 | plain | V14 clearance curriculum 13M | deployed 12-05 (rehearsal not run) |
| 20 | v14_b_clr_2000k | 12-05 | plain | V14 clearance 2M | deployed 12-05 (rehearsal not run) |
| 21 | v13_cl_clr_3500k | 12-04 | plain | V13 clearance = the parent of v50 / v51 / v52 | deployed 12-04 |
| 22 | v13_cl_spd_4000k | 12-04 | plain | V13 speed lane | deployed 12-04 |
| 23 | v13_al_clr_2500k, v13_al_str_1000k, v13_al_spd_2000k, v13_al_stp_4000k, v13_al_wid_4000k | 12-04 | plain | V13 AL lanes (older tree) | deployed 12-04 |
| 24 | v12_cl_4000k, v12_al_14000k | 12-04 | plain | V12 parents (superseded) | deployed 12-04 |
| - | v17_turn_k3_2500k_p50, v17_turn_k3_2500k | 12-05 | turn | turn walkers; Pi deploy was never finished (Pi went offline) - need the turn adapter, not the commands above | not deployed |
