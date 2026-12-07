"""Blue Bot: the robot description the RL environment uses. SIMULATION ONLY.

Everything physical comes from two verified inputs (read-only):
  * simulation/blue_bot_juan_physical_limits.xml  - Blue Bot's MJCF with the verified permitted ranges
  * ~/blue_bot_calibration/exports/blue_bot_mujoco_calibration_model_verified.json - servo ID <-> joint

Conventions
-----------
Model world/torso frame: forward = -Y, up = +Z, so the robot's LEFT = +X.
The MJCF chain named left_* is the PHYSICAL RIGHT leg and right_* the PHYSICAL LEFT leg (verified by
geometry). The MJCF names are kept; this module maps physical joints to them.

Policy / actuator order is PHYSICAL (same layout as Juan's policy):
    0 L hip roll, 1 L hip pitch, 2 L knee, 3 L ankle, 4 R hip roll, 5 R hip pitch, 6 R knee, 7 R ankle
Joint angle signs are the MJCF's own (verified by perturbation, same for both legs):
    hip pitch / knee / ankle  + = segment swings backward (knee + = bends, ankle + = toes down)
    hip roll                  + = leg swings to the robot's RIGHT (right leg outward, left leg inward)
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np

# All paths are relative to this project folder, so it runs from anywhere (Pi, Mac, cloud). The verified
# calibration and the source MJCF are bundled in models/; BLUE_BOT_CALIBRATION may point elsewhere.
PROJECT = Path(__file__).resolve().parents[1]
MODELS = PROJECT / 'models'
SOURCE_MODEL = MODELS / 'source' / 'blue_bot_juan_physical_limits.xml'
TRAINING_MODEL = MODELS / 'blue_bot_rl.xml'
CALIBRATION_COPY = MODELS / 'blue_bot_mujoco_calibration_model_verified.json'
CALIBRATION = Path(os.environ['BLUE_BOT_CALIBRATION']) if os.environ.get('BLUE_BOT_CALIBRATION') else CALIBRATION_COPY
# Where the originals live on the Pi (only build_model.py --refresh-from-pi reads these).
PI_SOURCE_MODEL = Path('/home/leo/autonomous-biped-robot/simulation/blue_bot_juan_physical_limits.xml')
PI_CALIBRATION = Path('/home/leo/blue_bot_calibration/exports/blue_bot_mujoco_calibration_model_verified.json')
MODEL_ARMATURE = 5e-5   # kg m^2 per actuated joint in Blue Bot's MJCF (checked by validate_model.py)

PHYSICAL_JOINTS = ('left_hip_roll', 'left_hip_pitch', 'left_knee', 'left_ankle',
                   'right_hip_roll', 'right_hip_pitch', 'right_knee', 'right_ankle')
# The verified mapping (servo ID, MJCF joint). Training refuses to start if the calibration file disagrees.
VERIFIED_MAP = {
    'right_ankle': (1, 'left_ankle'), 'right_knee': (2, 'left_knee'),
    'right_hip_pitch': (3, 'left_hip_pitch'), 'right_hip_roll': (4, 'left_hip_roll'),
    'left_ankle': (5, 'right_ankle'), 'left_knee': (6, 'right_knee'),
    'left_hip_pitch': (7, 'right_hip_pitch'), 'left_hip_roll': (8, 'right_hip_roll'),
}
FOOT_BODIES = ('right_foot', 'left_foot')                  # MJCF bodies of the PHYSICAL (left, right) feet
LEG_ROOTS = ('right_hip_carrier', 'left_hip_carrier')      # MJCF bodies of the PHYSICAL (left, right) legs
ROOT_BODY = 'torso'
KNEE_JOINTS = ('left_knee', 'right_knee')                  # physical names
HIP_ROLL_JOINTS = ('left_hip_roll', 'right_hip_roll')
# (physical left joint, physical right joint, sign): -1 where mirroring the motion flips the angle.
MIRROR_PAIRS = (('left_hip_roll', 'right_hip_roll', -1), ('left_hip_pitch', 'right_hip_pitch', 1),
                ('left_knee', 'right_knee', 1), ('left_ankle', 'right_ankle', 1))

# Robot frame (x forward, y left, z up) expressed in the torso body frame: columns are the robot axes.
BODY_FROM_ROBOT = np.array([[0.0, 1.0, 0.0],
                            [-1.0, 0.0, 0.0],
                            [0.0, 0.0, 1.0]])
FORWARD_BODY = BODY_FROM_ROBOT[:, 0]   # (0, -1, 0)

# Home crouch (deg, physical names). Feet flat needs hip + knee + ankle = 0 (all pitch axes parallel,
# verified). Shallower than Juan's -22.9/+45.8/-22.9, which puts Blue's right ankle past its safe limit.
HOME_DEG = {'hip_roll': 0.0, 'hip_pitch': -12.0, 'knee': 24.0, 'ankle': -12.0}

# Hiwonder HTD-35H (the servo on both Juan and Blue Bot). Published: stall torque, no-load speed.
# kp/kd/delays are Juan's estimates and measurements for the SAME servo model, NOT measured on Blue Bot.
STALL_TORQUE = 3.43         # Nm (35 kg*cm at 11.1 V)
NO_LOAD_SPEED = 5.8         # rad/s (0.18 s / 60 deg)
KP = 15.0                   # Nm/rad, estimate
KD = 0.2                    # Nm*s/rad, estimate
MEASURED_KP_JUAN = 30.0     # fitted on Juan's real servos
MEASURED_DELAY_STEPS_JUAN = (3, 4)
JOINT_RESOLUTION = math.radians(0.24)   # Blue's calibration: 0.24 deg per count
KNEE_MIN_DEG = 0.0          # training never commands a knee past straight (no hyperextension)


def load_calibration(path: Path | None = None) -> dict:
    """The verified calibration export bundled in models/ (or `path` / $BLUE_BOT_CALIBRATION)."""
    p = Path(path) if path else CALIBRATION
    if not p.is_absolute():
        p = PROJECT / p
    if not p.exists():
        raise FileNotFoundError(f'verified calibration not found: {p}')
    cal = json.loads(p.read_text())
    if not cal.get('complete'):
        raise ValueError('calibration export is not complete')
    by_phys = {j['physical_joint']: j for j in cal['joints']}
    for phys, (sid, mjcf) in VERIFIED_MAP.items():
        j = by_phys.get(phys)
        if j is None or j['servo_id'] != sid or j['mjcf_joint'] != mjcf:
            raise ValueError(f'calibration mapping for {phys} differs from the verified mapping '
                             f'(expected ID {sid} -> {mjcf}, got {j and (j["servo_id"], j["mjcf_joint"])})')
    return cal


class BlueBotSpec:
    """Joint table in policy (physical) order, limits and home pose."""

    def __init__(self, calibration_path: Path | None = None):
        cal = load_calibration(calibration_path)
        self.calibration = cal
        by_phys = {j['physical_joint']: j for j in cal['joints']}
        self.physical = list(PHYSICAL_JOINTS)
        self.mjcf = [by_phys[p]['mjcf_joint'] for p in self.physical]
        self.servo_id = [by_phys[p]['servo_id'] for p in self.physical]
        self.direction_sign = [by_phys[p]['direction_sign'] for p in self.physical]
        self.permitted_rad = np.radians([by_phys[p]['permitted_qpos_deg'] for p in self.physical])
        self.mirror = [(self.physical.index(a), self.physical.index(b), s) for a, b, s in MIRROR_PAIRS]
        self.training_rad, self.asymmetry = self._symmetric_training_limits()
        kind = lambda p: p.split('_', 1)[1]
        self.home_rad = np.radians([HOME_DEG[kind(p)] for p in self.physical])
        lo, hi = self.training_rad.T
        if np.any(self.home_rad < lo) or np.any(self.home_rad > hi):
            raise ValueError('home pose is outside the training limits')

    def _symmetric_training_limits(self):
        """Command limits for training: the intersection of each joint's verified permitted range with
        its mirror partner's (mirrored), so the simulated robot is left-right symmetric and never
        exceeds either physical leg; knees additionally never below straight. Only ever NARROWER than
        the verified permitted ranges. Returns (limits rad (8, 2), asymmetry report)."""
        lim = self.permitted_rad.copy()
        report = []
        for left, right, s in self.mirror:
            a, b = self.permitted_rad[left], self.permitted_rad[right]
            b_as_left = np.sort(s * b)              # right leg's range seen as a left-leg range
            lo, hi = max(a[0], b_as_left[0]), min(a[1], b_as_left[1])
            lim[left] = (lo, hi)
            lim[right] = np.sort(s * np.array([lo, hi]))
            report.append({'pair': (self.physical[left], self.physical[right]),
                           'left_permitted_deg': np.degrees(a).round(2).tolist(),
                           'right_permitted_deg': np.degrees(b).round(2).tolist(),
                           'max_mismatch_deg': round(float(np.degrees(np.abs(a - b_as_left)).max()), 2),
                           'training_left_deg': np.degrees([lo, hi]).round(2).tolist(),
                           'training_right_deg': np.degrees(lim[right]).round(2).tolist()})
        for name in KNEE_JOINTS:
            i = self.physical.index(name)
            lim[i, 0] = max(lim[i, 0], math.radians(KNEE_MIN_DEG))
        return lim, report

    def table(self):
        rows = []
        for i, p in enumerate(self.physical):
            rows.append({'index': i, 'physical': p, 'mjcf': self.mjcf[i], 'servo_id': self.servo_id[i],
                         'servo_direction_sign': self.direction_sign[i],
                         'permitted_deg': np.degrees(self.permitted_rad[i]).round(2).tolist(),
                         'training_deg': np.degrees(self.training_rad[i]).round(2).tolist(),
                         'home_deg': round(float(np.degrees(self.home_rad[i])), 2)})
        return rows
