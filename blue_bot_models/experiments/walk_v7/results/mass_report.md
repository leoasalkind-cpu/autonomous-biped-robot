# Mass: V06 in MuJoCo vs the assembled robot

Measured: 1665 g without covers (LiDAR, camera, electronics in) + front cover 74 g + back cover 67 g = **1806 g**. LiDAR + camera + mount = 1665 - 1569 g (21 Nov, no LiDAR/camera) = 96 g.

Model as built: 1686.0 g; torso 841.5 g; legs + feet 844.6 g.

| placement | total g | torso g | legs+feet g | CoM fwd mm | CoM height mm |
|---|---|---|---|---|---|
| model  | 1686.0 | 841.5 | 844.5 | +14.6 | 232.4 |
| cad_scaled 1.66 | 1660.0 | 815.5 | 844.5 | +14.7 | 230.4 |
| cad_scaled 1.711 | 1711.0 | 866.5 | 844.5 | +14.6 | 234.2 |
| cad_scaled 1.76 | 1760.0 | 915.5 | 844.5 | +14.5 | 237.7 |
| cover_shell 1.66 | 1660.0 | 815.5 | 844.5 | +14.6 | 230.3 |
| cover_shell 1.711 | 1711.0 | 866.5 | 844.5 | +14.5 | 234.2 |
| cover_shell 1.76 | 1760.0 | 915.5 | 844.5 | +14.4 | 237.7 |
| v7_shell 1.806 | 1806.0 | 961.5 | 844.5 | +14.2 | 248.1 |
| v7_cad 1.806 | 1806.0 | 961.5 | 844.5 | +14.2 | 248.1 |

Per-episode mass after all randomization (400 resets of each training env):

| env | mean g | sd | p5 | p95 | min | max | CoM fwd mean (p5..p95) mm |
|---|---|---|---|---|---|---|---|
| V06-B3-A (trained) | 1707 | 45 | 1629 | 1782 | 1598 | 1850 | +9.4 (-4.1..+25.4) |
| V7 | 1803 | 48 | 1720 | 1881 | 1687 | 1952 | +9.4 (-5.1..+25.5) |

1,806 g minus: model as built +120 g; V06 nominal centre (1,711) +95 g; V06 nominal max (1,760) +46 g; V06 trained mean +99 g; V06 trained p95 +24 g. Share of V06 training episodes at >= 1,806 g: 1.8 %.
