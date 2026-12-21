# v19_sess_v103_w1_g0_46400k: v103 (SIMULATION-CHECKED, not yet walked on the robot)

Recipe of the agent bundle v19_sess_v3late (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart, V3 turn LATE) with
ONLY the walk policy replaced by v103. Bundle sha256 e65b69214fdb8254b573770e384b7202c89eade9ed73bb4e59019fbd4c197f7b. Exported networks reproduce the checkpoints on a simulated
presentation sequence (max action difference 1.6e-07).

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Rug / floor test: launch it like the other session walkers (`ppo_suspended_test.py --walker v19_sess_v103_w1_g0_46400k ...`).
3. Agent: `"walker_bundle": "v19_sess_v103_w1_g0_46400k"` in agent.local.json, restart the agent server. Back: walker_bundle = v19_sess_w6000k.

