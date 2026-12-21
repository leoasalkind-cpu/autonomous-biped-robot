# V65 cycle 8 (rug-only training (the physical priority) at 30 s from L1490k (best in the final shared-seed comparison), no extra shaping: L left, R right, J both; no stop track (saturated 4 cycles))

Finished 2026-12-13 12:13:39; training 60.5 min per track.

| track | idea | best checkpoint | score (2 x rug + others) | parent | success per surface | Pi-rule stops | main failures |
|---|---|---|---|---|---|---|---|
| L | left only from L1490k, 30 s, RUG ONLY, no extra shaping | ckpt_268k | 0.801 | 0.796 | rug 0.81, parquet 0.75, fric8 0.83 | 0.08928571428571429 | {'2:tilt (Pi rule)': 3, '1:tilt (Pi rule)': 2, 'walk+stop:hold': 2, 'walk+stop:heading': 2, 'turn L:heading miss': 2, 'turn L:heading': 1} |
| R | right only from L1490k, 30 s, RUG ONLY, no extra shaping | ckpt_1454k | 0.822 | 0.769 | rug 0.81, parquet 0.83, fric8 0.83 | 0.125 | {'1:tilt (Pi rule)': 3, 'turn R:heading miss': 2, '0:tilt (Pi rule)': 2, '2:tilt (Pi rule)': 2, 'walk+stop:heading': 1} |
| J | both directions from L1490k, 30 s, RUG ONLY, no extra shaping | ckpt_697k | 0.814 | 0.783 | rug 0.84, parquet 0.83, fric8 0.92 | 0.08928571428571429 | {'2:tilt (Pi rule)': 3, '1:tilt (Pi rule)': 2, 'walk+stop:hold': 2, 'walk+stop:heading': 2, 'turn L:heading': 1} |

## Per-test scores (joint tracks)

- J parent: L 0.796, R 0.769
- J ckpt_296k: L 0.843, R 0.770
- J ckpt_697k: L 0.858, R 0.770
- J ckpt_1168k: L 0.817, R 0.770
- J ckpt_1625k: L 0.822, R 0.785

## Other direction (one-direction tracks: the selected network and its parent turning the other way)

| network | test | score | rug | parquet | fric8 | failures |
|---|---|---|---|---|---|---|
| XL|ckpt_268k | R | 0.749 | 0.75 | 0.6666666666666666 | 0.8333333333333334 | {'1:tilt (Pi rule)': 3, 'turn R:heading miss': 3, '2:tilt (Pi rule)': 2, '0:tilt (Pi rule)': 2, 'turn R:heading': 2, 'turn R:hold': 1, 'walk+stop:heading': 1} |
| XL|parent | R | 0.769 | 0.75 | 0.8333333333333334 | 0.75 | {'1:tilt (Pi rule)': 5, '0:tilt (Pi rule)': 2, 'turn R:heading miss': 2, 'turn R:heading': 2, 'walk+stop:heading': 1, '2:tilt (Pi rule)': 1} |
| XR|ckpt_1454k | L | 0.780 | 0.8125 | 0.6666666666666666 | 0.8333333333333334 | {'1:tilt (Pi rule)': 4, '2:tilt (Pi rule)': 3, 'walk+stop:heading': 2, 'walk+stop:hold': 1, 'turn L:heading': 1, 'turn L:broke': 1, 'turn L:heading miss': 1} |
| XR|parent | L | 0.796 | 0.84375 | 0.6666666666666666 | 0.8333333333333334 | {'1:tilt (Pi rule)': 3, '2:tilt (Pi rule)': 2, 'walk+stop:hold': 2, 'walk+stop:heading': 2, 'turn L:heading miss': 2, 'turn L:gyro': 1} |

## FULL sequence (walk, stop, Turn_Left, Turn_Right, walk, stop)

| pair | completed | rug | parquet | fric8 | first failures |
|---|---|---|---|---|---|
| anchor turn (deployed V3) + parent stop | 0.50 | 0.5 | 0.5 | 0.5 | {'turn L:heading': 5, '1:tilt (Pi rule)': 4, '2:tilt (Pi rule)': 2, '3:tilt (Pi rule)': 1, 'turn R:heading': 1, 'turn L:heading miss': 1, 'turn L:gyro': 1, 'turn L:hold': 1} |
| best J turn + best stop | 0.50 | 0.625 | 0.25 | 0.5 | {'turn L:heading': 6, '1:tilt (Pi rule)': 2, 'turn R:heading miss': 2, '4:tilt (Pi rule)': 1, '3:tilt (Pi rule)': 1, '2:tilt (Pi rule)': 1, 'turn L:heading miss': 1, 'turn R:heading': 1} |
| best L turn + best stop | 0.62 | 0.6875 | 0.375 | 0.75 | {'turn L:heading': 4, '2:tilt (Pi rule)': 2, 'turn R:heading': 2, 'walk-away+stop:hold': 2, 'turn L:heading miss': 1, '1:tilt (Pi rule)': 1} |
| best R turn + best stop | 0.62 | 0.6875 | 0.375 | 0.75 | {'2:tilt (Pi rule)': 6, 'turn L:heading': 2, 'turn L:heading miss': 1, 'turn L:gyro': 1, '1:tilt (Pi rule)': 1, 'turn R:heading': 1} |
| parent turn + parent stop | 0.59 | 0.625 | 0.5 | 0.625 | {'turn L:heading': 4, '2:tilt (Pi rule)': 4, '3:tilt (Pi rule)': 1, 'sequence:ended early': 1, 'turn L:gyro': 1, 'turn L:heading miss': 1, 'walk-away+stop:hold': 1} |
