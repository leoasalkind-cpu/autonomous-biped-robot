# V53 preparation for the physical test (12-12, simulation + export only)

Every arm is exported (user 12-12: test every finished model on the robot, whatever the simulation says).

| model | bundle | which checkpoint | sha256 | export parity |
|---|---|---|---|---|
| v53_one_controller | v19_sess_v53_one_controller_4560k | best in selection | 38cabe9e1346 | 2.9e-07 |
| v53_two_controllers | v19_sess_v53_two_controllers_1357k | best in selection | fc9486d7aee7 | 2.8e-07 |

## Stopping capabilities: session launch check (parquet, 32 starts per robot)

| walker | robot | first launch ok (5 s) | stopped + standing | restart ok of reached | whole sequence |
|---|---|---|---|---|---|
| v53_one_controller (g1_4560k) | nominal | 25/32 | 23 | 22/23 | 22/32 |
| v53_one_controller (g1_4560k) | weakR | 25/32 | 21 | 18/21 | 18/32 |
| v53_two_controllers (g2_1357k) | nominal | 28/32 | 28 | 28/28 | 28/32 |
| v53_two_controllers (g2_1357k) | weakR | 28/32 | 26 | 26/26 | 26/32 |
| parent v52_lock_off g2_2187k | nominal | 30/32 | 29 | 29/29 | 29/32 |
| parent v52_lock_off g2_2187k | weakR | 28/32 | 28 | 27/28 | 27/32 |
