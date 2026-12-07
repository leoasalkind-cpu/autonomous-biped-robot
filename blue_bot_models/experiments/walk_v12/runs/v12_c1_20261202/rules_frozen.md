# V12 rules (frozen before training)

Run `v12_c1_20261202`, frozen 2026-12-02T12:19:52.

## Ladders (H mm, swing lift mm)

- AL: [(25.0, 0)]
- CL: [(20, 0)]
- AC: [(20, 0)]

## Graduation (DEV, every grip)

```json
{
 "weak_hitH_min": 0.7,
 "weak_fwd_landing_min": 0.8,
 "weak_toe_share_max": 0.1,
 "slip_ratio_max": 1.2,
 "slip_allow_mmps": 3.0,
 "stop_increase_max": 0.05,
 "_doc": "per grip (low and normal both required): weaker foot's share of established swings (t >= 1 s) whose lowest sole point peaks >= H; weaker foot's share of expected swings whose next touchdown is an alternating load-bearing (>= 0.5 BW) landing ahead of the other foot and of its own hip with torso progress (gate 'forward step'); worse foot's swing toe-contact share (< 1 mm); loaded-foot slip <= parent x slip_ratio_max + slip_allow; stops <= parent + stop_increase_max."
}
```

## Feasibility diagnosis

kinematic ceiling with the swing lift + the policy authority: 32.6 mm (the swing knee reaches its 67.7 deg limit along the reference IK; more lift does not raise the foot further); servo-speed-limited free-air reach of reference + lift saturates at 17.1 mm; the untrained parent trips the hardware-protection stop (impact / loaded overspeed) at 0.54 of episodes with a 20 mm lift.

## Selection

best checkpoint per arm: highest mean score12 over the low and normal DEV grips among ELIGIBLE monitored checkpoints (stops <= parent + max_stop_increase per grip, travel >= min_travel_frac x parent). score12 = score11's weights with clear_q on the COMMON 25 mm basis (gated) and align_q12 (V12 bands incl. the through-stance common-mode lean) so every arm is ranked on the same scale; checkpoint_0k = the parent.

## score12

evaluation only: 0.25 prog_q + 0.20 clear_q(25 mm, weaker foot, gated) + 0.15 straight_q + 0.10 align_q12 + 0.15 bilateral + 0.15 grip_q - 1.0 stopped
