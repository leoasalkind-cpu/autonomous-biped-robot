# V65 cycle 2 (L: R recipe + backward-fall floor + drag penalty 10x lighter; R: continue from c1 ckpt_584k; S: slippery / extreme floors)

Finished 2026-12-13 03:56:41; training 60.5 min per track.

| track | idea | best checkpoint | score (2 x rug + others) | parent | success per surface | Pi-rule stops | main failures |
|---|---|---|---|---|---|---|---|
| L | left only from V3: plan tracking x3 (as R), backward floor P_LO 5 k_lo 1.0, drag k 0.05 (was 0.5) | ckpt_367k | 0.519 | 0.519 | rug 0.29, parquet 1.00, fric8 0.50 | 0.2 | {'turn L:heading': 11, '1:tilt (Pi rule)': 5, '2:tilt (Pi rule)': 3, 'walk+stop:heading': 1, 'walk+stop:hold': 1} |
| R | right: continue c1 ckpt_584k, same recipe | ckpt_365k | 0.551 | 0.509 | rug 0.42, parquet 0.75, fric8 0.62 | 0.125 | {'turn R:heading': 11, '2:tilt (Pi rule)': 4, 'turn R:heading miss': 2, 'turn R:gyro': 1, '1:tilt (Pi rule)': 1} |
| S | stop on slippery + extreme floors: 45 % rug, 45 % friction levels 0/1/2/9/10, drag k 0.1; judged on rug / fric2 / fric10 | ckpt_299k | 0.969 | 0.958 | rug 0.94, fric2 1.00, fric10 1.00 | 0.0 | {'walk+stop:hold': 1} |

## FULL sequence (walk, stop, Turn_Left, Turn_Right, walk, stop)

| pair | completed | rug | parquet | fric8 | first failures |
|---|---|---|---|---|---|
| best L turn + best stop | 0.41 | 0.1875 | 1.0 | 0.25 | {'2:tilt (Pi rule)': 6, 'turn L:heading': 5, 'turn R:heading': 5, '1:tilt (Pi rule)': 2, 'walk+stop:hold': 1} |
| best R turn + best stop | 0.47 | 0.3125 | 0.875 | 0.375 | {'2:tilt (Pi rule)': 7, 'turn L:heading': 6, '1:tilt (Pi rule)': 1, 'turn R:heading': 1, 'walk+stop:hold': 1, 'turn L:heading miss': 1} |
| parent turn + best stop | 0.41 | 0.1875 | 1.0 | 0.25 | {'2:tilt (Pi rule)': 7, 'turn L:heading': 5, 'turn R:heading': 4, '1:tilt (Pi rule)': 2, 'walk+stop:hold': 1} |
| parent turn + parent stop | 0.41 | 0.1875 | 1.0 | 0.25 | {'2:tilt (Pi rule)': 6, 'turn L:heading': 5, 'turn R:heading': 4, '1:tilt (Pi rule)': 3, 'walk+stop:hold': 1} |
