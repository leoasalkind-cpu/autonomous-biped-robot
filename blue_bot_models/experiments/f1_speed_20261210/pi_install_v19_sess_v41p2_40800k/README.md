# v19_sess_v41p2_40800k: v41.2 as the agent's walker (SIMULATION-CHECKED, not yet walked on the robot)

Same recipe as the agent's current walker v19_sess_w6000k (V17 hybrid stop for Stop_and_Stand, standing hold, Walk_Forward restart from
the hold, V3 turn LATE 14 s), with ONLY the walk policy replaced by v41.2 40.8M. Bundle sha256 b50150b56ad750bff1ee7eb96217dbb21a03bc790844c2ec63dacb4ea4ba02f2.

1. Pi: copy this folder over, then `bash install_on_pi.sh` (add-only; checks sha256).
2. Pi: in the agent's `agent.local.json` set `"walker_bundle": "v19_sess_v41p2_40800k"` (optionally `"walker_bundle_sha256": "b50150b56ad750bff1ee7eb96217dbb21a03bc790844c2ec63dacb4ea4ba02f2"`),
   then `~/bluebot-peripherals/launce_blue_bot_agent_server --restart`. The launcher prints the walker command for the configured bundle
   (`ppo_suspended_test.py --walker v19_sess_v41p2_40800k ... --script 3:Stop_and_Stand`). To go back: set walker_bundle to v19_sess_w6000k again.
3. A first powered session with a short rehearsal is recommended (Enter 1 / Enter 2 stay with you).

Simulated agent sequence (walk 10 s -> Stop_and_Stand -> hold 3 s -> Walk_Forward 5 s -> Stop_and_Stand -> hold 2 s), 1.839 kg, parquet,
32 starts per robot, same stop / stand policy:

| walker | robot | walk 10 s ok | stopped and standing | hold ok | restart ok | 2nd stop standing | 2nd hold ok | whole sequence ok |
|---|---|---|---|---|---|---|---|---|
| v41.2 40.8M | nominal | 27/32 | 27 | 27 | 24 | 24 | 24 | **24/32** |
| v41.2 40.8M | weakR | 26/32 | 26 | 26 | 25 | 25 | 25 | **25/32** |
| v19_sess_w6000k (agent today) | nominal | 26/32 | 26 | 26 | 26 | 26 | 26 | **26/32** |
| v19_sess_w6000k (agent today) | weakR | 24/32 | 24 | 24 | 23 | 23 | 23 | **23/32** |

Export check: the exported walk / stop / turn networks reproduce the checkpoints on a simulated presentation sequence (max action
difference 3.2e-07); Pi session code used for the export = Mac mirror, same files as the 12-10
Pi snapshot: {'session.py': False, 'stop.py': True, 'turn.py': True, 'composite.py': True}.
