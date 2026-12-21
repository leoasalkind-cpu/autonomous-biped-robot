# V65 cycle 3 (all turn tracks from the R-lineage net c2 R365 (frozen: L rug 0.69 vs V3 0.44); L left-only, R right-only at lr 1e-4, J both directions; S continues 299k)

Finished 2026-12-13 05:12:55; training 60.5 min per track.

| track | idea | best checkpoint | score (2 x rug + others) | parent | success per surface | Pi-rule stops | main failures |
|---|---|---|---|---|---|---|---|
| L | left only, parent = R-lineage R365 (plan tracking recipe), lr 3e-5 | ckpt_543k | 0.708 | 0.666 | rug 0.54, parquet 1.00, fric8 0.75 | 0.05 | {'turn L:heading': 11, '1:tilt (Pi rule)': 1, '2:tilt (Pi rule)': 1} |
| R | right only from R365, lr 1e-4 (3.3x: are the 1-h updates too small?) | ckpt_232k | 0.624 | 0.592 | rug 0.62, parquet 0.62, fric8 0.62 | 0.15 | {'turn R:heading': 7, '2:tilt (Pi rule)': 4, '1:tilt (Pi rule)': 2, 'walk+stop:gyro': 1, 'turn R:gyro': 1} |
| J | BOTH directions (alternating) from R365, lr 3e-5: the one-network bundle | ckpt_241k | 0.676 | 0.629 | rug 0.54, parquet 1.00, fric8 0.75 | 0.05 | {'turn L:heading': 11, '2:tilt (Pi rule)': 1, '1:tilt (Pi rule)': 1} |
| S | continue c2 S 299k on slippery + extreme floors (same recipe) | parent | 0.937 | 0.937 | rug 1.00, fric2 0.92, fric10 0.83 | 0.05 | {'1:tilt (Pi rule)': 2, 'walk+stop:heading': 1} |

## Per-test scores (joint tracks)

- J parent: L 0.666, R 0.592
- J ckpt_241k: L 0.708, R 0.644
- J ckpt_591k: L 0.708, R 0.592
- J ckpt_940k: L 0.708, R 0.592
- J ckpt_1286k: L 0.645, R 0.613

## Other direction (one-direction tracks: the selected network and its parent turning the other way)

| network | test | score | rug | parquet | fric8 | failures |
|---|---|---|---|---|---|---|
| XL|ckpt_543k | R | 0.624 | 0.625 | 0.5 | 0.75 | {'turn R:heading': 8, '2:tilt (Pi rule)': 3, '1:tilt (Pi rule)': 2, 'walk+stop:gyro': 1, 'turn R:gyro': 1} |
| XL|parent | R | 0.592 | 0.625 | 0.5 | 0.625 | {'turn R:heading': 6, '2:tilt (Pi rule)': 5, 'turn R:gyro': 3, '1:tilt (Pi rule)': 1, 'walk+stop:gyro': 1} |
| XR|ckpt_232k | L | 0.656 | 0.5 | 0.875 | 0.75 | {'turn L:heading': 13, '2:tilt (Pi rule)': 1, 'turn L:broke': 1} |
| XR|parent | L | 0.666 | 0.4583333333333333 | 1.0 | 0.75 | {'turn L:heading': 14, '2:tilt (Pi rule)': 1} |

## FULL sequence (walk, stop, Turn_Left, Turn_Right, walk, stop)

| pair | completed | rug | parquet | fric8 | first failures |
|---|---|---|---|---|---|
| anchor turn (deployed V3) + parent stop | 0.44 | 0.375 | 0.625 | 0.375 | {'turn L:heading': 6, 'turn R:heading': 5, '2:tilt (Pi rule)': 3, '1:tilt (Pi rule)': 2, 'walk+stop:heading': 1, 'turn L:heading miss': 1} |
| best J turn + best stop | 0.53 | 0.5 | 0.5 | 0.625 | {'turn L:heading': 6, '1:tilt (Pi rule)': 3, 'turn R:heading': 3, '2:tilt (Pi rule)': 1, 'walk+stop:heading': 1, 'turn L:heading miss': 1} |
| best L turn + best stop | 0.56 | 0.4375 | 0.75 | 0.625 | {'turn L:heading': 6, 'turn R:heading': 4, '1:tilt (Pi rule)': 2, '2:tilt (Pi rule)': 1, 'walk+stop:heading': 1} |
| best R turn + best stop | 0.53 | 0.5 | 0.5 | 0.625 | {'turn L:heading': 6, '1:tilt (Pi rule)': 3, 'turn R:heading': 2, '2:tilt (Pi rule)': 1, 'walk+stop:heading': 1, 'turn L:gyro': 1, '3:tilt (Pi rule)': 1} |
| parent turn + parent stop | 0.50 | 0.4375 | 0.625 | 0.5 | {'turn L:heading': 7, 'turn R:heading': 3, '1:tilt (Pi rule)': 2, '2:tilt (Pi rule)': 2, 'walk+stop:heading': 1, 'turn L:heading miss': 1} |
