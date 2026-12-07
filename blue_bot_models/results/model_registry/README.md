# Model registry

One JSON per experiment version, append-only. Each entry records the parents (path + sha256), arms, objective,
PPO settings, evaluation seed sets and gate, and, after evaluation, the selected checkpoints (path + sha256),
locked-final metrics and the V-next eligibility. Post-training scripts update only their own entry.

| id | file | status |
|---|---|---|
| V04 | V04_impact_robust.json | evaluated (V04-A V05-eligible) |
| V05 | V05_safe_acceleration.json | evaluated (V05-A 450K promoted; V05-B stopped at 100k) |
| V06 | V06_stable_start.json | V06-A2 400K (startup) and V06-B3-A 300K (0.070 mastered) promoted; V06-C overnight progressive acceleration prepared |
