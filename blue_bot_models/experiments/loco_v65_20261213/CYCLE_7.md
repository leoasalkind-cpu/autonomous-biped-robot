# V65 cycle 7 (36 s profile: L continues L1601k (left, plain); J continues J1728k (both + backward floor); R right only from J1728k + backward floor; S continues the both-walker stop, judged after V60.2 walking)

Finished 2026-12-13 10:52:07; training 60.5 min per track.

| track | idea | best checkpoint | score (2 x rug + others) | parent | success per surface | Pi-rule stops | main failures |
|---|---|---|---|---|---|---|---|
| L | continue left only from L1601k, 36 s, plain | ckpt_1045k | 0.848 | 0.822 | rug 0.78, parquet 1.00, fric8 0.83 | 0.10714285714285714 | {'1:tilt (Pi rule)': 3, 'walk+stop:hold': 2, 'walk+stop:heading': 2, '2:tilt (Pi rule)': 2, '0:tilt (Pi rule)': 1, 'turn L:heading miss': 1} |
| R | right only from J1728k, 36 s, backward floor only (the change that lifted right turns in cycle 6) | ckpt_480k | 0.770 | 0.712 | rug 0.88, parquet 0.67, fric8 0.67 | 0.125 | {'2:tilt (Pi rule)': 4, 'turn R:heading': 3, '1:tilt (Pi rule)': 3, 'turn R:hold': 1, 'walk+stop:heading': 1} |
| J | continue both directions from J1728k, 36 s, backward floor only | ckpt_293k | 0.765 | 0.757 | rug 0.81, parquet 0.75, fric8 0.92 | 0.07142857142857142 | {'walk+stop:hold': 3, 'walk+stop:heading': 2, '2:tilt (Pi rule)': 2, 'turn L:heading': 2, '0:tilt (Pi rule)': 1, '1:tilt (Pi rule)': 1, 'turn L:gyro': 1} |
| S | continue the both-walker stop (S876k, ranks V60.2 / V63.1), judged after V60.2 walking this time | parent | 0.937 | 0.937 | rug 1.00, parquet 0.92, fric8 0.83 | 0.03571428571428571 | {'walk+stop:heading': 1, '0:tilt (Pi rule)': 1, '1:tilt (Pi rule)': 1} |

## Per-test scores (joint tracks)

- J parent: L 0.801, R 0.712
- J ckpt_293k: L 0.822, R 0.707
- J ckpt_563k: L 0.760, R 0.712
- J ckpt_825k: L 0.781, R 0.728
- J ckpt_1154k: L 0.707, R 0.718

## Other direction (one-direction tracks: the selected network and its parent turning the other way)

| network | test | score | rug | parquet | fric8 | failures |
|---|---|---|---|---|---|---|
| XL|ckpt_1045k | R | 0.696 | 0.8125 | 0.5833333333333334 | 0.5833333333333334 | {'2:tilt (Pi rule)': 7, 'turn R:heading': 3, 'turn R:hold': 2, '1:tilt (Pi rule)': 2, 'walk+stop:heading': 1, 'turn R:heading miss': 1} |
| XL|parent | R | 0.727 | 0.875 | 0.5833333333333334 | 0.5833333333333334 | {'2:tilt (Pi rule)': 8, 'turn R:heading': 2, '1:tilt (Pi rule)': 2, 'walk+stop:heading': 1, 'turn R:heading miss': 1} |
| XR|ckpt_480k | L | 0.801 | 0.8125 | 0.75 | 0.8333333333333334 | {'2:tilt (Pi rule)': 3, 'walk+stop:hold': 2, 'walk+stop:heading': 2, '1:tilt (Pi rule)': 2, '0:tilt (Pi rule)': 1, 'turn L:gyro': 1, 'turn L:broke': 1, 'turn L:heading miss': 1} |
| XR|parent | L | 0.801 | 0.8125 | 0.6666666666666666 | 0.9166666666666666 | {'walk+stop:hold': 3, '2:tilt (Pi rule)': 3, 'turn L:heading': 3, 'walk+stop:heading': 2, '0:tilt (Pi rule)': 1, 'turn L:gyro': 1} |

## FULL sequence (walk, stop, Turn_Left, Turn_Right, walk, stop)

| pair | completed | rug | parquet | fric8 | first failures |
|---|---|---|---|---|---|
| anchor turn (deployed V3) + parent stop | 0.59 | 0.5 | 0.75 | 0.625 | {'turn L:heading': 6, '1:tilt (Pi rule)': 3, 'turn R:heading': 1, '0:tilt (Pi rule)': 1, '2:tilt (Pi rule)': 1, '3:tilt (Pi rule)': 1} |
| best J turn + best stop | 0.62 | 0.6875 | 0.375 | 0.75 | {'turn R:heading': 3, 'turn L:heading': 3, '1:tilt (Pi rule)': 2, 'sequence:ended early': 1, '3:tilt (Pi rule)': 1, '0:tilt (Pi rule)': 1, '2:tilt (Pi rule)': 1} |
| best L turn + best stop | 0.59 | 0.6875 | 0.25 | 0.75 | {'2:tilt (Pi rule)': 3, 'turn R:heading': 2, '1:tilt (Pi rule)': 2, '3:tilt (Pi rule)': 1, 'turn L:gyro': 1, '0:tilt (Pi rule)': 1, 'turn L:heading': 1, 'turn R:hold': 1} |
| best R turn + best stop | 0.56 | 0.625 | 0.25 | 0.75 | {'1:tilt (Pi rule)': 3, '2:tilt (Pi rule)': 2, 'turn R:heading': 2, 'turn L:gyro': 2, '3:tilt (Pi rule)': 2, 'sequence:ended early': 1, '0:tilt (Pi rule)': 1, 'turn R:heading miss': 1} |
| parent turn + parent stop | 0.59 | 0.625 | 0.375 | 0.75 | {'3:tilt (Pi rule)': 3, 'turn L:heading': 3, '2:tilt (Pi rule)': 2, 'sequence:ended early': 2, '0:tilt (Pi rule)': 1, 'turn R:heading': 1, '1:tilt (Pi rule)': 1} |
