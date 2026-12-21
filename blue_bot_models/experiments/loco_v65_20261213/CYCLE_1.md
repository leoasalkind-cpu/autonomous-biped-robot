# V65 cycle 1 (slow deployable profile + from-rest rug-heavy fine-tunes)

Finished 2026-12-13 02:45:11; training 61.0 min per track.

| track | idea | best checkpoint | score (2 rug + parquet + fric8) / 4 | parent | rug ok | parquet ok | fric8 ok | Pi-rule stops | main failures |
|---|---|---|---|---|---|---|---|---|---|
| L | left only, LATE_SLOW / 0.025, 60 % rug, pitch cap 12 + floor 4, drag penalty | parent | 0.476 | 0.476 | 0.3333333333333333 | 0.875 | 0.375 | 0.3 | {'turn L:heading': 9, '2:tilt (Pi rule)': 6, '1:tilt (Pi rule)': 5, 'walk+stop:hold': 1, '0:tilt (Pi rule)': 1} |
| R | right only, same + plan tracking x3 (w_plan 1.0, free 2 deg) | ckpt_584k | 0.707 | 0.634 | 0.5416666666666666 | 1.0 | 0.75 | 0.1 | {'turn R:heading': 9, '2:tilt (Pi rule)': 3, '1:tilt (Pi rule)': 1, 'walk+stop:hold': 1} |
| S | stop after V60.2 walking, any gait phase + after restarts, 60 % rug, pitch band + drag | parent | 0.990 | 0.990 | 0.9791666666666666 | 1.0 | 1.0 | 0.0 | {'walk+stop:no advance': 1} |

## FULL sequence (walk, stop, Turn_Left, Turn_Right, walk, stop)

| pair | completed | rug | parquet | fric8 | first failures |
|---|---|---|---|---|---|
| best R turn + best stop | 0.38 | 0.25 | 0.625 | 0.375 | {'turn L:heading': 8, 'turn R:heading': 5, '2:tilt (Pi rule)': 4, '3:tilt (Pi rule)': 2, '1:tilt (Pi rule)': 1} |
| parent turn + parent stop | 0.41 | 0.3125 | 0.625 | 0.375 | {'turn L:heading': 9, '2:tilt (Pi rule)': 4, 'turn R:heading': 2, '3:tilt (Pi rule)': 2, 'turn L:heading miss': 1, '1:tilt (Pi rule)': 1} |
