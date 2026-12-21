# V65 cycle 6 (36 s LATE_SLOW6 profile (train + eval) from R700k (best both-direction network of cycle 5): L left, R right, J both + backward-pitch floor only; S one stop network for both walkers (V60.2 + V63.1))

Finished 2026-12-13 09:25:37; training 60.5 min per track.

| track | idea | best checkpoint | score (2 x rug + others) | parent | success per surface | Pi-rule stops | main failures |
|---|---|---|---|---|---|---|---|
| L | left only from R700k, 36 s profile, no extra shaping | ckpt_1601k | 0.879 | 0.827 | rug 0.84, parquet 0.92, fric8 0.92 | 0.07142857142857142 | {'2:tilt (Pi rule)': 3, 'walk+stop:hold': 2, 'turn L:heading miss': 2, '1:tilt (Pi rule)': 1, 'turn L:hold': 1} |
| R | right only from R700k, 36 s profile, no extra shaping | parent | 0.722 | 0.722 | rug 0.78, parquet 0.75, fric8 0.58 | 0.21428571428571427 | {'2:tilt (Pi rule)': 9, '1:tilt (Pi rule)': 3, 'walk+stop:gyro': 1, 'turn R:heading': 1, 'turn R:gyro': 1} |
| J | both directions from R700k, 36 s profile, extra shaping = backward-pitch floor only (below 2 deg robot-eq; forward cap and drag off) | ckpt_1728k | 0.798 | 0.774 | rug 0.75, parquet 0.75, fric8 1.00 | 0.10714285714285714 | {'1:tilt (Pi rule)': 4, 'turn L:heading': 3, '2:tilt (Pi rule)': 2, 'turn L:heading miss': 1, 'walk+stop:hold': 1, 'turn L:gyro': 1} |
| S | one stop network for both walkers: from S818k, env rank 0 walks V60.2 and rank 1 V63.1; judged after V63.1 walking (V60.2: the FULL run with the parent turn) | parent | 0.979 | 0.979 | rug 1.00, parquet 1.00, fric8 0.92 | 0.017857142857142856 | {'0:tilt (Pi rule)': 1} |

## Per-test scores (joint tracks)

- J parent: L 0.827, R 0.722
- J ckpt_438k: L 0.806, R 0.748
- J ckpt_867k: L 0.811, R 0.764
- J ckpt_1301k: L 0.811, R 0.738
- J ckpt_1728k: L 0.811, R 0.785

## Other direction (one-direction tracks: the selected network and its parent turning the other way)

| network | test | score | rug | parquet | fric8 | failures |
|---|---|---|---|---|---|---|
| XL|ckpt_1601k | R | 0.722 | 0.78125 | 0.5833333333333334 | 0.75 | {'2:tilt (Pi rule)': 8, '1:tilt (Pi rule)': 3, 'walk+stop:gyro': 1, 'turn R:heading': 1, 'turn R:gyro': 1, 'turn R:heading miss': 1} |
| XL|parent | R | 0.722 | 0.78125 | 0.75 | 0.5833333333333334 | {'2:tilt (Pi rule)': 9, '1:tilt (Pi rule)': 3, 'walk+stop:gyro': 1, 'turn R:heading': 1, 'turn R:gyro': 1} |
| XR|parent | L | 0.827 | 0.78125 | 0.75 | 1.0 | {'2:tilt (Pi rule)': 3, '1:tilt (Pi rule)': 3, 'turn L:heading miss': 2, 'walk+stop:hold': 1, 'turn L:heading': 1, 'turn L:hold': 1} |

## FULL sequence (walk, stop, Turn_Left, Turn_Right, walk, stop)

| pair | completed | rug | parquet | fric8 | first failures |
|---|---|---|---|---|---|
| anchor turn (deployed V3) + parent stop | 0.62 | 0.6875 | 0.5 | 0.625 | {'turn L:heading': 2, '1:tilt (Pi rule)': 2, 'walk+stop:hold': 2, '2:tilt (Pi rule)': 2, 'turn L:gyro': 1, 'walk+stop:heading': 1, 'turn L:heading miss': 1, 'sequence:ended early': 1} |
| best J turn + best stop | 0.66 | 0.6875 | 0.625 | 0.625 | {'1:tilt (Pi rule)': 3, '2:tilt (Pi rule)': 2, 'turn L:gyro': 2, '3:tilt (Pi rule)': 1, 'turn R:hold': 1, 'walk+stop:heading': 1, 'turn L:hold': 1} |
| best L turn + best stop | 0.59 | 0.6875 | 0.5 | 0.5 | {'2:tilt (Pi rule)': 4, '3:tilt (Pi rule)': 2, 'turn L:heading miss': 1, 'walk-away+stop:hold': 1, 'walk+stop:heading': 1, 'turn L:heading': 1, 'turn L:gyro': 1, 'sequence:ended early': 1} |
| parent turn + parent stop | 0.56 | 0.5625 | 0.625 | 0.5 | {'2:tilt (Pi rule)': 3, 'walk+stop:hold': 2, 'turn L:gyro': 2, 'turn L:hold': 2, 'turn L:heading': 1, '3:tilt (Pi rule)': 1, 'walk-away+stop:hold': 1, 'walk+stop:heading': 1} |
