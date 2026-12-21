# V62 precise forward pitch: target 13 / 14 deg from V60.2, 12-12 (simulation only)

Parent V60.2 g1_2162k (= v19_sess_v60_2_pitch_8_13_2162k walk) (sha256 c813b117d5f9). Per walking tick: pitch_penalty = lambda x 0.5 x (e^2 + e^4), e = (x - T) / 2, x = simulated torso forward pitch + 3.2 deg (what the IMU reads), lambda = 0.604 (= V60.2's positive walking reward per tick: 2 deg off costs one tick of walking reward, 4 deg ten), ramped in with the startup command ramp. The 13 deg stop / 11.5 deg barrier / 12 deg pitch cost / 8-13 band of V60.2's training are replaced by the Pi floor tilt rule (20 deg forward, 15 deg roll / backward). Everything else as V60.2 was trained.

Started 2026-12-12 18:56:23; training deadline 19:00.

| arm | target | best | training: pitch mean / std | mean abs err | within 1 deg | penalty per tick | Pi-rule stops | completed | rug dist m |
|---|---|---|---|---|---|---|---|---|---|
| v62_1_pitch_13 | 13 | g1_77k | 6.8 / 1.0 | 6.19 | 0.00 | 58.96 | 0.00 | 1.00 | 2.12 |
| v62_2_pitch_14 | 14 | g0_134k | 6.7 / 1.0 | 7.28 | 0.00 | 95.37 | 0.00 | 0.90 | 1.60 |

## Rounds

| arm | round | candidate | steps | score cand / best | pitch cand / best | abs err | good | cm/s | falls | decision |
|---|---|---|---|---|---|---|---|---|---|---|
| v62_1_pitch_13 | 1 | g0_57k | 0.06M | 82.4 / 84.0 | 9.6 / 9.6 | 3.38 / 3.42 | 1.00 / 1.00 | 9.57 / 9.56 | 0.00 / 0.00 | rollback |
| v62_1_pitch_13 | 2 | g1_40k | 0.04M | 90.0 / 90.0 | 11.4 / 11.4 | 1.63 / 1.63 | 1.00 / 1.00 | 9.79 / 9.79 | 0.00 / 0.00 | promote |
| v62_1_pitch_13 | 3 | g1_77k | 0.08M | 53.6 / 52.4 | 6.0 / 6.0 | 6.99 / 7.02 | 1.00 / 1.00 | 8.28 / 8.22 | 0.00 / 0.00 | promote |
| v62_2_pitch_14 | 1 | g0_57k | 0.06M | 74.8 / 76.0 | 9.6 / 9.6 | 4.40 / 4.42 | 1.00 / 1.00 | 9.53 / 9.56 | 0.00 / 0.00 | keep |
| v62_2_pitch_14 | 2 | g0_98k | 0.10M | 82.8 / 82.4 | 11.5 / 11.4 | 2.52 / 2.58 | 1.00 / 1.00 | 9.53 / 9.79 | 0.00 / 0.00 | promote |
| v62_2_pitch_14 | 3 | g0_134k | 0.13M | 47.0 / 45.8 | 6.2 / 6.1 | 7.76 / 7.89 | 1.00 / 1.00 | 8.25 / 8.19 | 0.00 / 0.00 | promote |

## FINAL held-out evaluation (identical new seeds 64500000+ for every model; harness: Pi bus, Pi protections, 1.839 kg)

### All 30 s walks (rug x 32, parquet x 16, friction 8 x 16)

| model | score | target | p_mean | p_std | p_abs_err | p_rms_err | p_in05 | p_in1 | p_in2 | p_min | p_max | fall_forward | fall_backward | fall_sideways | dist_m_per_30s | speed_cm_s | v_ss_cm_s | lift_mm | slip_mmps | roll_rms | drift_cm_per_m | head_end_abs_deg | good | startup_stop |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V60.2 parent (vs 13 deg) | 100.8 | 13.00 | 12.09 | 0.72 | 1.01 | 1.17 | 0.25 | 0.51 | 0.93 | 8.33 | 15.96 | 0.00 | 0.00 | 0.00 | 2.51 | 8.38 | 8.63 | 5.42 | 23.16 | 3.46 | 8.11 | 4.79 | 1.00 | 0.00 |
| V60.2 parent (vs 14 deg) | 93.6 | 14.00 | 12.09 | 0.72 | 1.92 | 2.04 | 0.04 | 0.12 | 0.52 | 8.33 | 15.96 | 0.00 | 0.00 | 0.00 | 2.51 | 8.38 | 8.63 | 5.42 | 23.16 | 3.46 | 8.11 | 4.79 | 1.00 | 0.00 |
| v62_1_pitch_13 | 104.2 | 13.00 | 12.12 | 0.72 | 0.98 | 1.15 | 0.27 | 0.53 | 0.94 | 8.36 | 16.14 | 0.00 | 0.00 | 0.00 | 2.53 | 8.45 | 8.70 | 5.49 | 23.38 | 3.47 | 6.64 | 4.81 | 1.00 | 0.00 |
| v62_2_pitch_14 | 98.3 | 14.00 | 12.29 | 0.70 | 1.72 | 1.85 | 0.06 | 0.17 | 0.63 | 8.83 | 15.69 | 0.00 | 0.00 | 0.00 | 2.48 | 8.26 | 8.51 | 5.56 | 23.10 | 3.43 | 6.35 | 4.69 | 1.00 | 0.00 |

### Rug only, 30 s and 60 s

| model | rug 30 s: good / cm/s / pitch / abs err / falls fwd-back | rug 60 s: good (>= 2 m) / cm/s / pitch / abs err / falls fwd-back |
|---|---|---|
| V60.2 parent (vs 13 deg) | 1.00 / 7.49 / 12.0 / 1.04 / 0.00-0.00 | 1.00 / 7.60 / 12.3 / 0.82 / 0.00-0.00 |
| V60.2 parent (vs 14 deg) | 1.00 / 7.49 / 12.0 / 1.99 / 0.00-0.00 | 1.00 / 7.60 / 12.3 / 1.68 / 0.00-0.00 |
| v62_1_pitch_13 | 1.00 / 7.60 / 12.1 / 0.99 / 0.00-0.00 | 1.00 / 7.60 / 12.4 / 0.80 / 0.00-0.00 |
| v62_2_pitch_14 | 1.00 / 7.26 / 12.2 / 1.76 / 0.00-0.00 | 1.00 / 7.39 / 12.5 / 1.48 / 0.00-0.00 |

Stop reasons per model: V60.2 parent (vs 13 deg): {}; V60.2 parent (vs 14 deg): {}; v62_1_pitch_13: {}; v62_2_pitch_14: {}

Stop_and_Stand / restart: see AGENT_V62.md (session launch check, written by prep_v62.py).

## Arm history

- v62_1_pitch_13: status final, best g1_77k; events: 18:56:23 start g0 from V60.2 g1_2162k (= v19_sess_v60_2_pitch_8_13_2162k walk); 18:58:08 stop (rollback after round 1); 18:58:08 start g1 from V60.2 g1_2162k (= v19_sess_v60_2_pitch_8_13_2162k walk)
- v62_2_pitch_14: status final, best g0_134k; events: 18:56:23 start g0 from V60.2 g1_2162k (= v19_sess_v60_2_pitch_8_13_2162k walk)
