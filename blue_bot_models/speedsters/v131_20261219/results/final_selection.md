# V131 final selection (ranking seeds 12,000,000; trained lead, self pace)

Score = 0.25 hard-floor clean + 0.35 soft floors + 0.10 weak hip + 0.30 disturbance test (full-run shares), among checkpoints with hard-floor end speed >= 0.4 m/s sim. Soft floors: soft_mild (solref 0.03 s, 2 mm) at mu 1.5, rug_soft (0.05 s, 4 mm) at mu 1.6, rug_thick (0.06 s, 6 mm, 6 mm pile) at mu 2.0.

## v131_steps (parent `v130_b_20000k`)

**No checkpoint reached the speed floor; best by score shown (slower than the floor).**

| Checkpoint | Hard floor mu 1.0 / 1.5 / 2.0 (of 96 each) | Soft mild / rug soft / rug thick (of 96 each) | Weak (48) | Disturbance test (96) | push / trip / slip / sag | End speed hard / rug | Score |
|---|---|---|---|---|---|---|---|
| `v130_b_20000k` (parent) | 81 / 86 / 82 | 84 / 41 / 2 | 41 | 42 | 72/93 / 46/72 / 22/22 / 20/24 | 0.409 / 0.301 | 0.587 |
| `v131_steps_final_29430k` **best** | 61 / 81 / 81 | 86 / 57 / 9 | 40 | 40 | 62/86 / 41/61 / 19/19 / 21/22 | 0.395 / 0.338 | 0.587 |

## v131_calm (parent `v130_b_20000k`)

| Checkpoint | Hard floor mu 1.0 / 1.5 / 2.0 (of 96 each) | Soft mild / rug soft / rug thick (of 96 each) | Weak (48) | Disturbance test (96) | push / trip / slip / sag | End speed hard / rug | Score |
|---|---|---|---|---|---|---|---|
| `v130_b_20000k` (parent) | 81 / 86 / 82 | 84 / 41 / 2 | 41 | 42 | 72/93 / 46/72 / 22/22 / 20/24 | 0.409 / 0.301 | 0.587 |
| `v131_calm_final_29408k` **best** | 68 / 83 / 84 | 89 / 66 / 2 | 39 | 41 | 68/93 / 47/68 / 19/19 / 22/27 | 0.422 / 0.358 | 0.604 |

## v131_smooth (parent `v130_b_20000k`)

**No checkpoint reached the speed floor; best by score shown (slower than the floor).**

| Checkpoint | Hard floor mu 1.0 / 1.5 / 2.0 (of 96 each) | Soft mild / rug soft / rug thick (of 96 each) | Weak (48) | Disturbance test (96) | push / trip / slip / sag | End speed hard / rug | Score |
|---|---|---|---|---|---|---|---|
| `v130_b_20000k` (parent) | 81 / 86 / 82 | 84 / 41 / 2 | 41 | 42 | 72/93 / 46/72 / 22/22 / 20/24 | 0.409 / 0.301 | 0.587 |
| `v131_smooth_final_29556k` **best** | 70 / 90 / 85 | 86 / 68 / 22 | 42 | 45 | 65/96 / 47/63 / 24/24 / 21/22 | 0.331 / 0.300 | 0.655 |
