# V62 precise forward pitch: target 13 / 14 deg from V60.2, 12-12 (simulation only)

Parent V60.2 g1_2162k (= v19_sess_v60_2_pitch_8_13_2162k walk) (sha256 c813b117d5f9). Per walking tick: pitch_penalty = lambda x 0.5 x (e^2 + e^4), e = (x - T) / 2, x = simulated torso forward pitch + 3.2 deg (what the IMU reads), lambda = 0.604 (= V60.2's positive walking reward per tick: 2 deg off costs one tick of walking reward, 4 deg ten), ramped in with the startup command ramp. The 13 deg stop / 11.5 deg barrier / 12 deg pitch cost / 8-13 band of V60.2's training are replaced by the Pi floor tilt rule (20 deg forward, 15 deg roll / backward). Everything else as V60.2 was trained.

Started 2026-12-12 19:01:09; training deadline 21:01.

| arm | target | best | training: pitch mean / std | mean abs err | within 1 deg | penalty per tick | Pi-rule stops | completed | rug dist m |
|---|---|---|---|---|---|---|---|---|---|
| v62_1_pitch_13 | 13 | g0_6858k | 8.5 / 1.0 | 4.55 | 0.05 | 21.01 | 0.00 | 0.93 | 2.01 |
| v62_2_pitch_14 | 14 | g1_5036k | 8.9 / 1.0 | 5.09 | 0.02 | 26.37 | 0.00 | 0.94 | 1.95 |

## Rounds

| arm | round | candidate | steps | score cand / best | pitch cand / best | abs err | good | cm/s | falls | decision |
|---|---|---|---|---|---|---|---|---|---|---|
| v62_1_pitch_13 | 1 | g0_1600k | 1.60M | 62.5 / 56.9 | 10.0 / 8.2 | 3.27 / 4.89 | 0.84 / 0.91 | 7.15 / 7.16 | 0.03 / 0.00 | promote |
| v62_1_pitch_13 | 2 | g0_3400k | 3.40M | 67.9 / 66.2 | 10.1 / 10.0 | 3.42 / 3.47 | 0.94 / 0.94 | 7.94 / 7.53 | 0.03 / 0.03 | promote |
| v62_1_pitch_13 | 3 | g0_5000k | 5.00M | 52.5 / 55.9 | 9.0 / 9.2 | 4.13 / 3.98 | 0.84 / 0.88 | 7.51 / 7.37 | 0.06 / 0.03 | keep |
| v62_1_pitch_13 | 4 | g0_6858k | 6.86M | 75.5 / 70.0 | 9.6 / 9.8 | 3.53 / 3.37 | 0.94 / 0.88 | 8.11 / 7.83 | 0.00 / 0.03 | promote |
| v62_2_pitch_14 | 1 | g0_1600k | 1.60M | 56.8 / 49.2 | 10.1 / 8.2 | 4.03 / 5.85 | 0.84 / 0.91 | 7.39 / 7.16 | 0.03 / 0.00 | promote |
| v62_2_pitch_14 | 2 | g0_3400k | 3.40M | 57.4 / 62.7 | 10.1 / 10.1 | 4.10 / 4.16 | 0.91 / 0.94 | 7.77 / 7.90 | 0.03 / 0.03 | rollback |
| v62_2_pitch_14 | 3 | g1_3200k | 3.20M | 53.9 / 46.1 | 9.3 / 9.1 | 4.77 / 4.99 | 0.88 / 0.84 | 7.64 / 7.23 | 0.03 / 0.03 | promote |
| v62_2_pitch_14 | 4 | g1_5036k | 5.04M | 64.6 / 62.2 | 10.0 / 9.9 | 4.12 / 4.17 | 0.91 / 0.88 | 7.55 / 7.79 | 0.03 / 0.03 | promote |

## FINAL held-out evaluation (identical new seeds 64500000+ for every model; harness: Pi bus, Pi protections, 1.839 kg)

### All 30 s walks (rug x 32, parquet x 16, friction 8 x 16)

| model | score | target | p_mean | p_std | p_abs_err | p_rms_err | p_in05 | p_in1 | p_in2 | p_min | p_max | fall_forward | fall_backward | fall_sideways | dist_m_per_30s | speed_cm_s | v_ss_cm_s | lift_mm | slip_mmps | roll_rms | drift_cm_per_m | head_end_abs_deg | good | startup_stop |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V60.2 parent (vs 13 deg) | 75.5 | 13.00 | 9.29 | 0.78 | 3.77 | 3.87 | 0.07 | 0.14 | 0.30 | -2.62 | 16.15 | 0.00 | 0.00 | 0.00 | 2.36 | 7.86 | 8.20 | 5.81 | 23.44 | 3.34 | 7.38 | 5.25 | 0.97 | 0.00 |
| V60.2 parent (vs 14 deg) | 68.0 | 14.00 | 9.29 | 0.78 | 4.72 | 4.80 | 0.02 | 0.05 | 0.15 | -2.62 | 16.15 | 0.00 | 0.00 | 0.00 | 2.36 | 7.86 | 8.20 | 5.81 | 23.44 | 3.34 | 7.38 | 5.25 | 0.97 | 0.00 |
| v62_1_pitch_13 | 83.5 | 13.00 | 11.02 | 0.83 | 2.43 | 2.57 | 0.16 | 0.30 | 0.51 | -2.62 | 18.73 | 0.03 | 0.00 | 0.00 | 2.48 | 8.26 | 8.89 | 5.01 | 24.85 | 3.45 | 7.03 | 4.67 | 0.94 | 0.00 |
| v62_2_pitch_14 | 71.2 | 14.00 | 11.32 | 0.86 | 2.92 | 3.04 | 0.12 | 0.23 | 0.41 | -2.62 | 18.71 | 0.06 | 0.00 | 0.00 | 2.26 | 7.55 | 8.64 | 4.76 | 24.58 | 3.34 | 6.26 | 5.44 | 0.88 | 0.05 |

### Rug only, 30 s and 60 s

| model | rug 30 s: good / cm/s / pitch / abs err / falls fwd-back | rug 60 s: good (>= 2 m) / cm/s / pitch / abs err / falls fwd-back |
|---|---|---|
| V60.2 parent (vs 13 deg) | 1.00 / 6.83 / 9.0 / 4.06 / 0.00-0.00 | 0.88 / 6.26 / 7.6 / 5.61 / 0.00-0.06 |
| V60.2 parent (vs 14 deg) | 1.00 / 6.83 / 9.0 / 4.99 / 0.00-0.00 | 0.88 / 6.26 / 7.6 / 6.51 / 0.00-0.06 |
| v62_1_pitch_13 | 0.91 / 7.17 / 10.9 / 2.63 / 0.06-0.00 | 0.88 / 6.99 / 9.1 / 4.50 / 0.06-0.06 |
| v62_2_pitch_14 | 0.81 / 6.08 / 11.1 / 3.16 / 0.12-0.00 | 0.75 / 5.61 / 9.3 / 5.07 / 0.19-0.06 |

Stop reasons per model: V60.2 parent (vs 13 deg): {'ended': 2, 'tilt (Pi rule)': 1, 'heading': 1}; V60.2 parent (vs 14 deg): {'ended': 2, 'tilt (Pi rule)': 1, 'heading': 1}; v62_1_pitch_13: {'tilt (Pi rule)': 4, 'heading': 2}; v62_2_pitch_14: {'ended': 1, 'tilt (Pi rule)': 8, 'heading': 3}

Stop_and_Stand / restart: see AGENT_V62.md (session launch check, written by prep_v62.py).

## Arm history

- v62_1_pitch_13: status final, best g0_6858k; events: 19:01:09 start g0 from V60.2 g1_2162k (= v19_sess_v60_2_pitch_8_13_2162k walk)
- v62_2_pitch_14: status final, best g1_5036k; events: 19:01:09 start g0 from V60.2 g1_2162k (= v19_sess_v60_2_pitch_8_13_2162k walk); 20:02:25 stop (rollback after round 2); 20:02:25 start g1 from g0_1600k
