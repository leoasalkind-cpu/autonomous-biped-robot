"""Configuration of Blue Bot Walking v2 (reference-guided residual PPO). A run saves it as config_v2.json.

The physical model, servo model, sensors and limits are v1's (blue_bot_rl.config.EnvConfig, used as
`base`); v2 adds the reference, the residual action, the reliance curriculum and its own reward weights.
"""
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from blue_bot_rl.config import EnvConfig
from blue_bot_rl.v2.reference import ReferenceParams

PROJECT = Path(__file__).resolve().parents[2]
DEFAULT_REFERENCE = PROJECT / 'models' / 'v2' / 'stepping_reference.json'


@dataclass
class ResidualConfig:
    residual_scale: float = 0.25        # rad per unit action (added to the reference target)
    residual_filter: float = 0.6        # low-pass on the residual action (1 = none)
    # reliance on the reference: target = home + ref_amp * (ref - home) + residual
    ref_amp_start: float = 1.0
    ref_amp_min: float = 0.5
    imitation_start: float = 1.0        # multiplier on the imitation reward
    imitation_min: float = 0.2
    reliance_curriculum: bool = True
    reliance_step: float = 0.05
    reliance_window: int = 20           # episodes per curriculum decision (per worker)
    reliance_success: float = 0.8       # share of successful episodes needed to reduce reliance
    # command curriculum: stepping in place first, then 0.05 m/s
    speed_target: float = 0.05
    speed_level_start: float = 0.0      # 0 = in place, 1 = speed_target
    speed_curriculum: bool = True
    # training command sampling. False = always speed_level x speed_target (walk_v2_5m: never saw 0 m/s after
    # ~0.9M steps, so it walks when told to stop). True = zero_command_prob at 0 m/s, else uniform [0, top].
    mixed_commands: bool = False
    zero_command_prob: float = 0.3
    speed_step: float = 0.1
    # what counts as a successful episode (for both curricula)
    success_min_seconds_frac: float = 1.0
    success_step_rate_frac: float = 0.7   # real alternating steps >= this x scheduled step rate
    success_min_clear_mm: float = 8.0
    success_max_lateral_m: float = 0.10
    success_speed_frac: float = 0.5       # forward speed >= this x command (when command > 0)


@dataclass
class RewardsV2:
    """reward = (alive + sum(task)) * exp(-sum(penalties)) [+ termination]"""
    alive: float = 0.3
    termination: float = -10.0
    # task terms
    imitation: float = 1.0               # exp(-mean((q - q_ref)^2) / imitation_sigma2), x imitation weight
    imitation_sigma2: float = 0.02
    contact_match: float = 0.6           # scheduled stance foot loaded, scheduled swing foot unloaded
    clearance: float = 0.8               # swing sole reaches the scheduled lift
    clearance_sigma: float = 0.006
    step_event: float = 3.0              # per real ALTERNATING touchdown (sparse)
    tracking: float = 1.0                # cycle-averaged forward speed vs command
    tracking_sigma: float = 0.03         # m/s
    upright: float = 0.4
    # penalties (positive; reward *= exp(-sum))
    slip: float = 20.0                   # (load share x contact-point speed)^2 summed [m/s]^2
    lateral_offset: float = 20.0         # [m]^2 from the commanded line
    lateral_velocity: float = 4.0        # cycle-averaged [m/s]^2
    yaw: float = 1.0                     # heading error^2 [rad^2]
    orientation: float = 2.0             # torso tilt (gravity xy)^2
    ang_vel_xy: float = 0.02
    leg_collision: float = 2.0           # per leg-leg contact
    joint_limits: float = 5.0            # within 5 % of the TRAINING limits
    servo_load: float = 0.5              # (tau / stall)^2
    servo_overload: float = 30.0
    backdrive: float = 5.0
    impact: float = 2.0
    impact_threshold: float = 1.5        # x body weight
    action_rate: float = 0.3             # residual action rate
    residual: float = 0.1                # mean residual action^2 (stay near the reference early)


@dataclass
class V2Config:
    base: EnvConfig = field(default_factory=EnvConfig)
    reference: ReferenceParams = field(default_factory=ReferenceParams)
    residual: ResidualConfig = field(default_factory=ResidualConfig)
    rewards: RewardsV2 = field(default_factory=RewardsV2)
    stage: str = 'v2_inplace_to_005'
    reference_source: str = ''
    impact_filter_ms: int = 5           # moving average used for the impact stop / penalty
    # hardware-stop thresholds (v1 values; NOT physical limits, kept unchanged)
    break_impact_bw: float = 3.0
    # robust fine-tuning (blue_bot_rl/v2/env_robust.py): single-bus feedback/delay model etc. Empty = plain v2.
    robust: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        return cls(base=EnvConfig.from_dict(d.pop('base')),
                   reference=ReferenceParams.from_dict(d.pop('reference')),
                   residual=ResidualConfig(**d.pop('residual')),
                   rewards=RewardsV2(**d.pop('rewards')), **d)

    @classmethod
    def load(cls, run):
        return cls.from_dict(json.loads((Path(run) / 'config_v2.json').read_text()))


def default_config(reference_path=None):
    """v2 defaults: v1's nominal physics (stage-1 settings: straight, no randomization) + the validated
    reference."""
    from blue_bot_rl.training import apply_stage
    cfg = V2Config()
    apply_stage(cfg.base, 'walk')
    path = Path(reference_path) if reference_path else DEFAULT_REFERENCE
    if path.exists():
        cfg.reference = ReferenceParams.load(path)
        cfg.reference_source = str(path.relative_to(PROJECT)) if path.is_relative_to(PROJECT) else str(path)
    cfg.base.command.gait_period = cfg.reference.period
    cfg.base.command.gait_period_fast = cfg.reference.period
    cfg.base.command.swing_ratio = cfg.reference.swing_frac
    cfg.base.command.swing_height = cfg.reference.lift_m
    return cfg
