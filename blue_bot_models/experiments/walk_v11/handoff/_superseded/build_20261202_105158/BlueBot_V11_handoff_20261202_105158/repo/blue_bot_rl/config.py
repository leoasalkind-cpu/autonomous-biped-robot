"""Configuration of the Blue Bot walking task. Every tunable number lives here; a run saves its
EnvConfig as runs/<name>/config.json.

Adapted from "Juan learns to walk" (biped_rl/tasks/locomotion/env_cfg.py), Copyright 2026 Isaac Velez
Aguirre, Apache-2.0. Modified for Blue Bot: robot description from blue_bot_rl.robot, speed-relative
velocity tracking (a 0.05 m/s command), a stepping gate, leg-collision and joint-speed terms, a
realistic nominal servo delay, and Blue Bot's own curriculum.
"""
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from blue_bot_rl import robot as R


@dataclass
class RobotConfig:
    model_path: str = str(R.TRAINING_MODEL.relative_to(R.PROJECT))   # relative to the project
    calibration_path: str = ''          # '' = the Pi path, else models/ copy
    stall_torque: float = R.STALL_TORQUE
    no_load_speed: float = R.NO_LOAD_SPEED
    kp: float = R.KP
    kd: float = R.KD
    # Nominal (non-randomized) servo timing. Juan's nominal robot had none; a real bus servo always lags,
    # so even stage 1 trains with the lower end of the realistic range (Juan: 25-59 ms randomized,
    # 70-90 ms measured on his robot).
    # Joint armature (reflected servo rotor inertia) [kg m^2]. 0 = keep the model's value (5e-5). Juan's
    # model uses 0.001 for the same HTD-35H; neither is measured. Changing it is a physics decision.
    armature: float = 0.0
    nominal_latency_s: float = 0.010
    nominal_action_delay_steps: int = 1


@dataclass
class CommandConfig:
    lateral_range: tuple = (-0.10, 0.10)
    yaw_rate_range: tuple = (-0.5, 0.5)
    backward_speed: float = 0.05
    stand_prob: float = 0.1
    turn_in_place_prob: float = 0.2
    backward_prob: float = 0.1
    sideways_prob: float = 0.1
    straight_prob: float = 0.3
    resample_interval: tuple = (2.0, 8.0)
    speed_range: tuple = (0.05, 0.05)   # stage "walk": exactly 0.05 m/s
    speed_curriculum: bool = False      # raise the top speed while it is tracked safely (stage "speed")
    speed_limit: float = 0.40           # curriculum ceiling [m/s]
    curriculum_step: float = 0.025
    gait_period: float = 0.8            # s per left+right cycle at slow speeds
    gait_period_fast: float = 0.5
    fast_speed: float = 0.4
    swing_ratio: float = 0.45
    swing_height: float = 0.020         # target sole clearance [m] (Juan 0.025; Blue's ankle travel is smaller)


@dataclass
class RewardWeights:
    """reward = (alive + tracking * step_gate * sum(task terms)) * exp(-sum(penalties)) [+ termination]

    * tracking in [0, 1], on the speed error RELATIVE to the command (floor 0.05 m/s): standing still
      at a 0.05 m/s command scores ~0.1, not ~0.9 as an absolute kernel would.
    * step_gate in [0.2, 1]: full only while both feet lifted off within the last 1.25 gait cycles
      and the last two touchdowns alternated. Sliding or shuffling forward keeps it at 0.2.
    """
    # --- task terms (x tracking x step_gate) ---
    tracking_vel: float = 2.0
    tracking_rel_sigma2: float = 0.25     # exp(-(err/v)^2 / s2): standing (err/v = 1) -> 0.018
    tracking_broad_rel_sigma2: float = 1.0
    tracking_broad_share: float = 0.3     # gradient out of standing still (creeping beats standing)
    tracking_speed_floor: float = 0.05    # m/s: normalizer for small commands
    tracking_lat_yaw: float = 0.5
    heading: float = 1.0
    gait_contact: float = 1.0             # stance foot on the ground, swing foot in the air (alternation)
    feet_clearance: float = 0.5           # swing sole reaches swing_height
    step_gate_min: float = 0.2
    # --- survival ---
    alive: float = 0.2
    termination: float = -10.0
    # --- penalties (positive; reward *= exp(-sum)) ---
    path_offset: float = 2.0              # sideways drift from the commanded straight line [m^2]
    lateral_velocity: float = 4.0         # sideways speed [m/s]^2 (when no sideways command)
    stand_still: float = 1.5              # moving < 50% of a walking command
    stand_pose: float = 20.0
    orientation: float = 2.0
    ang_vel_xy: float = 0.05
    lin_vel_z: float = 0.5
    base_height: float = 50.0
    knee_hyperextension: float = 5.0      # knee < 0 (bent backwards) [rad]
    hip_roll: float = 1.0
    hip_roll_inward: float = 5.0
    action_rate: float = 0.5
    action_acc: float = 0.2
    joint_acc: float = 1e-6
    joint_speed: float = 0.5              # mean (|qd| / no-load speed)^2
    servo_load: float = 0.5               # (tau / stall)^2
    servo_saturation: float = 1.0
    servo_overload: float = 30.0
    backdrive: float = 5.0
    joint_limits: float = 5.0             # within 5% of the TRAINING limits
    energy: float = 0.01
    impact: float = 3.0
    impact_threshold: float = 1.5
    foot_slip: float = 3.0
    feet_distance: float = 5.0
    min_feet_distance: float = 0.085      # m sideways (home 0.131; shoes 70 mm wide touch at 0.070)
    leg_collision: float = 2.0            # per leg-leg contact this step
    gait_mismatch: float = 0.5
    footstep: float = 1.0
    reversals: float = 0.1
    symmetry: float = 3.0
    # --- hardware limits: end the episode like a fall ---
    break_impact: float = 3.0
    break_joint_speed: float = 1.3
    break_requires_load: float = 0.5
    break_leg_penetration: float = 0.004  # m: legs interpenetrating this deep = a real collision
    safe_torque: float = 0.8
    safe_joint_speed: float = 1.0
    safe_impact: float = 2.0


@dataclass
class RandomizationConfig:
    """Same structure and ranges as Juan's (same servo model, similar size), except where noted.
    Blue Bot's real mass, friction and IMU mounting are NOT measured yet: these are assumptions."""
    enabled: bool = False
    friction: tuple = (0.5, 1.2)
    floor_tilt_deg: float = 3.0
    mass_scale: tuple = (0.9, 1.1)
    total_mass_scale: tuple = (1.0, 1.15)     # model 1.686 kg (CAD), real mass unknown
    torso_mass_scale: tuple = (1.0, 1.25)
    com_offset: float = 0.015
    servo_strength: tuple = (0.85, 1.13)
    kp_scale: tuple = (0.7, 1.3)
    kd_scale: tuple = (0.7, 1.3)
    armature_scale: tuple = (0.5, 1.5)
    frictionloss_scale: tuple = (0.5, 2.0)
    backlash: tuple = (0.0, 0.017)
    joint_resolution: float = R.JOINT_RESOLUTION
    joint_offset: float = 0.03
    latency: tuple = (0.005, 0.019)
    action_delay_steps: tuple = (1, 2)
    obs_delay_steps: tuple = (0, 1)
    imu_tilt_bias_deg: float = 2.5
    gyro_bias: float = 0.02
    gyro_vibration: tuple = (0.0, 1.2)
    gyro_vibration_hz: tuple = (14.0, 20.0)
    gyro_lowpass_hz: float = 4.0
    noise_gravity: float = 0.03
    noise_gyro: float = 0.1
    noise_yaw: float = 0.03
    noise_joint_pos: float = 0.01
    noise_joint_vel: float = 0.5
    reset_joint_scale: tuple = (1.0, 1.0)
    reset_lin_vel: float = 0.0
    reset_ang_vel: float = 0.0
    push_interval: tuple = (2.0, 4.0)
    push_velocity: float = 0.0
    push_curriculum: bool = False
    push_start: float = 0.05
    push_step: float = 0.02
    push_window: int = 10
    push_success: float = 0.9
    physics_curriculum: bool = False
    difficulty_start: float = 0.0
    difficulty_step: float = 0.05
    difficulty_window: int = 20
    difficulty_success: float = 0.8


@dataclass
class EnvConfig:
    robot: RobotConfig = field(default_factory=RobotConfig)
    command: CommandConfig = field(default_factory=CommandConfig)
    rewards: RewardWeights = field(default_factory=RewardWeights)
    randomization: RandomizationConfig = field(default_factory=RandomizationConfig)
    control_hz: float = 50.0
    action_scale: float = 0.5
    action_filter: float = 0.5
    history: int = 3
    episode_seconds: float = 20.0
    stage: str = 'walk'

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        nested = {'robot': RobotConfig, 'command': CommandConfig,
                  'rewards': RewardWeights, 'randomization': RandomizationConfig}

        def tup(v):
            return tuple(map(tup, v)) if isinstance(v, list) else v

        return cls(**{k: nested[k](**{kk: tup(vv) for kk, vv in v.items()}) if k in nested else v
                      for k, v in d.items()})

    @classmethod
    def load(cls, run):
        return cls.from_dict(json.loads((Path(run) / 'config.json').read_text()))
