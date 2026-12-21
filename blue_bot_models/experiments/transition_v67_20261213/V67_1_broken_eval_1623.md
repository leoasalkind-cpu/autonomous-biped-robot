# V67.1: stopping and standing: the stop network from V17 S_hybrid_res 3500k (the deployed / L1490-bundle stop), V60.2 walking and L1490 turning frozen; phase pitch shaping (brake toward 6, stand 5-7), readiness at the next command

Finished 2026-12-13 16:23:13; training 61.0 min (arms in parallel).

| arm | idea | best | score | parent score | parts (best) | parts (parent) |
|---|---|---|---|---|---|---|
| S1a | k_post 0.15 (deployed runtime), strong pitch penalty (cap 10 / tick) | parent | 0.000 | 0.000 | SW 0.00, SS 0.00, SLR 0.00, stand_in 0.00, stand_mean 10.00, falls 0.00 | SW 0.00, SS 0.00, SLR 0.00, stand_in 0.00, stand_mean 10.00, falls 0.00 |
| S1b | k_post 0.60 (bundle setting: the stop network keeps 60 % authority in the hold, active posture correction), strong | parent | 0.000 | 0.000 | SW 0.00, SS 0.00, SLR 0.00, stand_in 0.00, stand_mean 10.00, falls 0.00 | SW 0.00, SS 0.00, SLR 0.00, stand_in 0.00, stand_mean 10.00, falls 0.00 |
| S1c | k_post 0.15, moderate pitch penalty (cap 3, out-of-band x 0.3) | parent | 0.000 | 0.000 | SW 0.00, SS 0.00, SLR 0.00, stand_in 0.00, stand_mean 10.00, falls 0.00 | SW 0.00, SS 0.00, SLR 0.00, stand_in 0.00, stand_mean 10.00, falls 0.00 |

All candidates: S1a: parent 0.000, ckpt_288k 0.000, ckpt_355k 0.000, ckpt_419k 0.000; S1b: parent 0.000, ckpt_278k 0.000, ckpt_344k 0.000, ckpt_411k 0.000; S1c: parent 0.000, ckpt_269k 0.000, ckpt_329k 0.000, ckpt_392k 0.000
