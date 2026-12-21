# V122 run imitation: overnight result (simulation only)

Teacher expert_v120_A7_run_45cms (built from the Muybridge photo): 43.4 cm/s, 0.70 s cycle, 51 ms flight per step. The student copies it on the realistic simulator (servo delay + Pi bus), reward = imitation + speed (the speed target rises while the student keeps up).

| checkpoint | full 10 s runs | speed (completed runs) | distance | flight steps matched | both feet up | joint error | ticks over Pi step limit | stops |
|---|---|---|---|---|---|---|---|---|
| v122_2000k | 0 % | - | 9 cm | 21 % | 9.8 % | 4.0 deg | 0.00 % | {'broke': 5, 'pi_gyro': 15} |
| v122_10000k | 0 % | - | 13 cm | 18 % | 9.0 % | 4.2 deg | 0.00 % | {'broke': 6, 'pi_gyro': 14} |
| v122_20000k | 0 % | - | 14 cm | 23 % | 8.1 % | 4.1 deg | 0.00 % | {'broke': 5, 'pi_gyro': 15} |
| v122_28000k | 0 % | - | 9 cm | 29 % | 7.2 % | 4.2 deg | 0.00 % | {'broke': 5, 'pi_gyro': 15} |
| v122_36000k | 0 % | - | 12 cm | 17 % | 6.9 % | 4.5 deg | 0.00 % | {'broke': 6, 'pi_gyro': 14} |
| v122_44000k | 0 % | - | 11 cm | 18 % | 7.2 % | 4.6 deg | 0.00 % | {'broke': 6, 'pi_gyro': 14} |
| v122_54000k | 10 % | 46.7 cm/s | 93 cm | 17 % | 7.1 % | 5.0 deg | 0.00 % | {'broke': 5, 'pi_gyro': 13} |
| v122_final_61422k | 0 % | - | 28 cm | 18 % | 7.5 % | 5.0 deg | 0.00 % | {'broke': 6, 'pi_gyro': 14} |

Curriculum events: 23.6M gyro stop -> 5.5 rad/s (completion 0.42); 24.0M gyro stop -> 5.0 rad/s (completion 0.40); 39.2M gyro stop -> 4.5 rad/s (completion 0.40); 47.2M gyro stop -> 4.0 rad/s (completion 0.42)

Progress chart: results/v122_progress.png. Videos: student_v122_2000k.mp4, student_v122_20000k.mp4, student_v122_44000k.mp4, student_v122_54000k.mp4, student_v122_final_61422k.mp4 (+ videos/expert_v120.mp4).

