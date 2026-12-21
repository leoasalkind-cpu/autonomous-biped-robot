# V65 cycle 5 (all turn tracks from L1490k (cycle 4 left, no shaping) with the extra shaping OFF, 30 s profile; L continues left, R right, J both; S continues S818k on V63.1 walking)

Finished 2026-12-13 08:01:13; training 60.5 min per track.

| track | idea | best checkpoint | score (2 x rug + others) | parent | success per surface | Pi-rule stops | main failures |
|---|---|---|---|---|---|---|---|
| L | continue left only from L1490k, no extra shaping (the cycle-4 winner) | ckpt_1507k | 0.858 | 0.822 | rug 0.84, parquet 0.92, fric8 0.83 | 0.10714285714285714 | {'2:tilt (Pi rule)': 8, 'turn L:heading miss': 4, '1:tilt (Pi rule)': 4, 'walk+stop:hold': 2} |
| R | right only from L1490k, extra shaping OFF (cycle 4: shaping-on R declined) | ckpt_700k | 0.759 | 0.737 | rug 0.69, parquet 0.75, fric8 0.92 | 0.17857142857142858 | {'1:tilt (Pi rule)': 7, '2:tilt (Pi rule)': 3, 'turn R:heading miss': 2, 'turn R:hold': 1, 'walk+stop:heading': 1} |
| J | both directions from L1490k, extra shaping OFF (the one-network bundle) | ckpt_780k | 0.803 | 0.780 | rug 0.84, parquet 0.75, fric8 0.83 | 0.14285714285714285 | {'1:tilt (Pi rule)': 5, '2:tilt (Pi rule)': 3, 'turn L:heading miss': 1, 'walk+stop:hold': 1} |
| S | continue S818k on V63.1 walking (rising in cycle 4), same recipe | parent | 0.942 | 0.942 | rug 0.97, parquet 0.83, fric8 1.00 | 0.03571428571428571 | {'1:tilt (Pi rule)': 2, 'walk+stop:broke': 1} |

## Per-test scores (joint tracks)

- J parent: L 0.822, R 0.737
- J ckpt_357k: L 0.848, R 0.742
- J ckpt_780k: L 0.816, R 0.790
- J ckpt_1212k: L 0.827, R 0.779
- J ckpt_1630k: L 0.821, R 0.737

## Other direction (one-direction tracks: the selected network and its parent turning the other way)

| network | test | score | rug | parquet | fric8 | failures |
|---|---|---|---|---|---|---|
| XL|ckpt_1507k | R | 0.696 | 0.6875 | 0.5 | 0.9166666666666666 | {'2:tilt (Pi rule)': 7, '1:tilt (Pi rule)': 4, 'turn R:heading miss': 3, 'turn R:heading': 1, 'walk+stop:heading': 1, 'turn R:broke': 1} |
| XL|parent | R | 0.737 | 0.6875 | 0.6666666666666666 | 0.9166666666666666 | {'1:tilt (Pi rule)': 7, '2:tilt (Pi rule)': 5, 'turn R:broke': 1, 'turn R:heading miss': 1, 'walk+stop:heading': 1} |
| XR|ckpt_700k | L | 0.895 | 0.875 | 1.0 | 0.8333333333333334 | {'2:tilt (Pi rule)': 4, '1:tilt (Pi rule)': 2, 'walk+stop:hold': 1} |
| XR|parent | L | 0.822 | 0.8125 | 0.8333333333333334 | 0.8333333333333334 | {'2:tilt (Pi rule)': 5, 'turn L:heading miss': 2, '1:tilt (Pi rule)': 2, 'turn L:heading': 1, 'walk+stop:hold': 1} |

## FULL sequence (walk, stop, Turn_Left, Turn_Right, walk, stop)

| pair | completed | rug | parquet | fric8 | first failures |
|---|---|---|---|---|---|
| anchor turn (deployed V3) + parent stop | 0.62 | 0.4375 | 0.75 | 0.875 | {'2:tilt (Pi rule)': 5, 'turn L:heading': 4, '1:tilt (Pi rule)': 3} |
| best J turn + best stop | 0.72 | 0.6875 | 0.75 | 0.75 | {'1:tilt (Pi rule)': 3, '2:tilt (Pi rule)': 2, 'turn R:heading miss': 1, 'turn R:hold': 1, 'turn L:heading miss': 1, '3:tilt (Pi rule)': 1} |
| best L turn + best stop | 0.69 | 0.75 | 0.625 | 0.625 | {'1:tilt (Pi rule)': 3, '3:tilt (Pi rule)': 3, 'turn R:heading miss': 1, 'turn L:heading': 1, 'turn L:heading miss': 1, '2:tilt (Pi rule)': 1} |
| best R turn + best stop | 0.69 | 0.75 | 0.625 | 0.625 | {'1:tilt (Pi rule)': 3, '3:tilt (Pi rule)': 3, '2:tilt (Pi rule)': 2, 'turn L:heading miss': 2} |
| parent turn + parent stop | 0.75 | 0.75 | 0.875 | 0.625 | {'2:tilt (Pi rule)': 3, '1:tilt (Pi rule)': 3, '3:tilt (Pi rule)': 1, 'turn L:heading miss': 1} |
