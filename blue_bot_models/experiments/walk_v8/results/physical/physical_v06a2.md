# V06-A2 400K on the floor, 2026-11-29 (Pi trial records; commanded distance is NOT measured motion)

| run | surface | ticks | commanded distance | video-measured travel | start tilt (static) | walking pitch change | return | return pitch / roll change | min servo V |
|---|---|---|---|---|---|---|---|---|---|
| 20261129_233948_i7rqiq77 | unknown | 250 | 94 mm | (videos not on this Mac) | 2.7 deg | -0.9 .. +11.7 deg | completed | -8.3 .. +12.3 / +1.4 .. +4.6 deg | 11.001 |
| 20261129_234047_0g842r6a | unknown | 250 | 94 mm | (videos not on this Mac) | 9.4 deg | -0.8 .. +19.0 deg | completed | -3.0 .. +6.1 / -1.5 .. +1.0 deg | 11.2 |
| 20261129_234619_3ck1kjur | sticky mat | 250 | 94 mm | (videos not on this Mac) | 8.7 deg | -1.4 .. +9.7 deg | TRIPPED after 0.65 s: Floor attitude check failed: tilt 17.1° (limit 15.0°), rotation 1.17 rad/s (limit 3.0). | -3.3 .. +4.3 / -1.4 .. +12.5 deg | 10.923 |

Parquet log: NOT FOUND: no V06-A2 floor record after 23:46:19 is in this archive (written 23:52) or elsewhere on this Mac; IMG_4120 was recorded after IMG_4118, so its log is presumably on the Pi (bluebot_walk_v06a2_tracked/trial_records, a run started after 23:46). The videos IMG_4118 / IMG_4120 are not on this Mac either.

Return sequence: per 0.1 s, every servo: q_k = q_last + (q_home - q_last) min(k, 15) / 15 (linear 1.5 s ramp from the last walking target), home held to 2.0 s, torque release; floor attitude check (tilt 15 deg, rotation 3 rad/s) active
