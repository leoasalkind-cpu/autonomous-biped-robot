# V65 cycle 4 (all turn tracks from J241k under the 30 s LATE_SLOW4 profile (train + eval); J both, R right, L left without extra shaping; S on V63.1 walking)

Finished 2026-12-13 06:36:11; training 60.5 min per track.

| track | idea | best checkpoint | score (2 x rug + others) | parent | success per surface | Pi-rule stops | main failures |
|---|---|---|---|---|---|---|---|
| L | left only from J241k, 30 s profile, NO extra shaping (w_extra 0: pitch cap / floor / drag off) | ckpt_1490k | 0.821 | 0.727 | rug 0.81, parquet 0.83, fric8 0.83 | 0.14285714285714285 | {'2:tilt (Pi rule)': 5, '1:tilt (Pi rule)': 3, 'turn L:gyro': 1, 'turn L:hold': 1, 'walk+stop:hold': 1} |
| R | right only from J241k, 30 s profile, same recipe (the weaker direction) | parent | 0.728 | 0.728 | rug 0.75, parquet 0.83, fric8 0.58 | 0.125 | {'2:tilt (Pi rule)': 5, 'turn R:heading': 5, 'turn R:heading miss': 2, '1:tilt (Pi rule)': 2, 'walk+stop:hold': 1} |
| J | BOTH directions from J241k, 30 s profile, same recipe (the one-network bundle) | ckpt_327k | 0.777 | 0.728 | rug 0.84, parquet 0.67, fric8 0.83 | 0.14285714285714285 | {'2:tilt (Pi rule)': 6, '1:tilt (Pi rule)': 2, 'turn L:broke': 2, 'turn L:heading': 1, 'walk+stop:hold': 1} |
| S | stop adapted to V63.1 walking (the new recommended walker): prefix walker V63.1 g0_5200k, from S17 3500k, rug-heavy; judged after V63.1 walking | ckpt_818k | 0.963 | 0.948 | rug 0.97, parquet 1.00, fric8 0.92 | 0.03571428571428571 | {'1:tilt (Pi rule)': 2} |

## Per-test scores (joint tracks)

- J parent: L 0.727, R 0.728
- J ckpt_327k: L 0.795, R 0.759
- J ckpt_738k: L 0.759, R 0.738
- J ckpt_1155k: L 0.795, R 0.723
- J ckpt_1564k: L 0.795, R 0.733

## Other direction (one-direction tracks: the selected network and its parent turning the other way)

| network | test | score | rug | parquet | fric8 | failures |
|---|---|---|---|---|---|---|
| XL|ckpt_1490k | R | 0.753 | 0.84375 | 0.6666666666666666 | 0.6666666666666666 | {'2:tilt (Pi rule)': 5, '1:tilt (Pi rule)': 5, 'turn R:heading': 2, 'turn R:heading miss': 1, 'walk+stop:hold': 1} |
| XL|parent | R | 0.728 | 0.75 | 0.8333333333333334 | 0.5833333333333334 | {'2:tilt (Pi rule)': 5, 'turn R:heading': 5, 'turn R:heading miss': 2, '1:tilt (Pi rule)': 2, 'walk+stop:hold': 1} |
| XR|parent | L | 0.727 | 0.75 | 0.75 | 0.6666666666666666 | {'2:tilt (Pi rule)': 7, '1:tilt (Pi rule)': 3, 'turn L:heading': 1, 'turn L:heading miss': 1, 'turn L:gyro': 1, 'turn L:hold': 1, 'turn L:broke': 1, 'walk+stop:hold': 1} |

## FULL sequence (walk, stop, Turn_Left, Turn_Right, walk, stop)

| pair | completed | rug | parquet | fric8 | first failures |
|---|---|---|---|---|---|
| anchor turn (R365, cycle 2) + parent stop | 0.69 | 0.6875 | 0.75 | 0.625 | {'turn L:heading': 3, '2:tilt (Pi rule)': 3, 'walk+stop:hold': 1, 'turn R:heading': 1, 'turn L:gyro': 1, '1:tilt (Pi rule)': 1} |
| best J turn + best stop | 0.62 | 0.6875 | 0.5 | 0.625 | {'turn L:heading': 4, '3:tilt (Pi rule)': 2, 'walk+stop:hold': 1, '2:tilt (Pi rule)': 1, 'walk-away+stop:hold': 1, '1:tilt (Pi rule)': 1, 'walk-away+stop:heading': 1, 'turn L:heading miss': 1} |
| best L turn + best stop | 0.78 | 0.8125 | 0.75 | 0.75 | {'turn L:heading': 2, 'walk+stop:hold': 1, '2:tilt (Pi rule)': 1, '3:tilt (Pi rule)': 1, 'turn L:gyro': 1, '1:tilt (Pi rule)': 1} |
| parent turn + best stop | 0.56 | 0.625 | 0.5 | 0.5 | {'turn L:heading': 4, '3:tilt (Pi rule)': 3, '2:tilt (Pi rule)': 3, 'walk+stop:hold': 1, '1:tilt (Pi rule)': 1, 'turn R:heading': 1, 'turn L:gyro': 1} |
| parent turn + parent stop | 0.62 | 0.625 | 0.625 | 0.625 | {'turn L:heading': 4, 'walk+stop:hold': 1, '1:tilt (Pi rule)': 1, 'turn L:gyro': 1, '3:tilt (Pi rule)': 1, 'turn R:heading': 1, '2:tilt (Pi rule)': 1, 'turn R:heading miss': 1} |
