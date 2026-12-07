"""turn_90_v2 shared pieces (SIMULATION ONLY; never talks to the robot).

STARTING POINTS (read-only): P90 step 0 = runs/P90/checkpoints/p90_0k (A1's turn policy + the turn_90_v1 pivot controller) and C90
step 0 = runs/C90/checkpoints/c90_0k (C2's arc policy + the turn_90_v1 arc controller), both under experiments/turn_90_v1. Nothing
under turn_90_v1, turn_compare_v1 or any earlier experiment is written; their scorer, plant, controllers and metrics are imported.

HARDWARE: every run uses the EXISTING hardware assumptions (hardware_profiles/baseline_existing.json: the BNO055 fused-heading model,
gyro / gravity / servo-position noise, quantisation and delays exactly as in the plant). The newly arrived IMU / controller boards are
NOT modelled: hardware_profiles/new_hardware_UNIDENTIFIED.json is a placeholder, never loaded by a run (assert_baseline_hardware).

SEED BLOCKS (new; disjoint from turn_90_v1's 500M-600M and from everything earlier, < 400M). T90_FINAL (502.0M) stays reserved for the
locked comparison of the final turn_90 models: no turn_90_v2 code reads it.
    T91_DEV      probes, diagnostics, step-zero checks (offsets booked in results/dev_seed_ledger.json)   700.0M
    T91_SELECT   C91 training gates + checkpoint selection                                               701.0M
    T91_CONFIRM  independent confirmation of the selected C91 checkpoint vs step 0                        702.0M
    T91_AUDIT    reward-check episodes (training environment, frozen policy)                             703.0M
    T91_TRAIN    C91 training episodes                                                                   710.0M - 750.0M
"""
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent                                             # experiments/turn_90_v2
PKG = EXP.parents[1]
V1 = PKG / 'experiments' / 'turn_90_v1'
V1T = V1 / 't90'
for _p in (str(V1T), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import t90_common as C0  # noqa: E402  (adds turn_compare_v1/cmp + phase2 to sys.path)
import cmp_sim as CS  # noqa: E402

RESULTS = EXP / 'results'
RUNS = EXP / 'runs'
HW = EXP / 'hardware_profiles'
LEDGER = RESULTS / 'dev_seed_ledger.json'
SEEDS = {'T91_DEV': 700_000_000, 'T91_SELECT': 701_000_000, 'T91_CONFIRM': 702_000_000, 'T91_AUDIT': 703_000_000,
         'T91_TRAIN': 710_000_000}
TRAIN_SPAN = 40_000_000
BLOCK_SPAN = 6 * 1000
RESERVED = {'T90_FINAL': (C0.SEEDS['T90_FINAL'], C0.SEEDS['T90_FINAL'] + C0.BLOCK_SPAN)}
STEP0 = {'P90': V1 / 'runs' / 'P90' / 'checkpoints' / 'p90_0k', 'C90': V1 / 'runs' / 'C90' / 'checkpoints' / 'c90_0k'}
STEP0_SHA = {}      # filled by t91_integrity.record (results/step0_hashes.json)
HEAD_TOL_DEG, HOLD_S = C0.HEAD_TOL_DEG, C0.HOLD_S
outcome, hold_checks, summarise, wilson, _q = C0.outcome, C0.hold_checks, C0.summarise, C0.wilson, C0._q


def seed_list(block, cell, n, offset=0):
    assert block in SEEDS and block != 'T90_FINAL'
    assert 0 <= offset and offset + n <= 1000, (offset, n)
    base = SEEDS[block] + 1000 * CS.CELL_NAMES.index(cell) + offset
    return list(range(base, base + n))


def assert_blocks():
    b = {k: (v, v + (TRAIN_SPAN if k == 'T91_TRAIN' else BLOCK_SPAN)) for k, v in SEEDS.items()}
    b['turn_90_v1 (all blocks, incl. reserved T90_FINAL)'] = (C0.SEEDS['T90_DEV'], C0.SEEDS['T90_TRAIN'] + C0.TRAIN_SPAN)
    b['older (all earlier experiments)'] = (0, C0.OLDER_END)
    ks = list(b)
    for i, x in enumerate(ks):
        for y in ks[i + 1:]:
            assert b[x][1] <= b[y][0] or b[y][1] <= b[x][0], f'seed blocks overlap: {x} {b[x]} / {y} {b[y]}'
    return b


def assert_not_final(seed):
    lo, hi = RESERVED['T90_FINAL']
    assert not (lo <= int(seed) < hi), f'seed {seed} is in the reserved T90_FINAL block'


def book_dev(what, offset, n, items, angles):
    RESULTS.mkdir(parents=True, exist_ok=True)
    L = json.loads(LEDGER.read_text()) if LEDGER.exists() else {'block': 'T91_DEV', 'uses': []}
    for u in L['uses']:
        overlap = not (offset + n <= u['offset'] or u['offset'] + u['n_per_cell'] <= offset)
        assert not overlap or u['what'] == what, f"T91_DEV offsets {offset}+{n} already used for {u['what']!r}"
    L['uses'].append({'what': what, 'offset': offset, 'n_per_cell': n, 'items': list(items), 'angles_deg': list(angles),
                      'time': time.strftime('%Y-%m-%dT%H:%M:%S')})
    LEDGER.write_text(json.dumps(L, indent=1))


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


# ---------------------------------------------------------------------------------------------------- hardware profile
def current_hardware():
    """the sensor / timing assumptions the plant actually uses, read from the plant code (not typed in by hand)."""
    import tip_sim as TS
    import blue_bot_rl.robot as BR
    cfgs = {}
    for cell in ('nominal', 'rand'):                 # the configuration objects the plant really builds (no episode is run)
        rc = CS.TurnPlant(cell, 1).env.cfg.randomization
        cfgs[cell] = rc
    r = cfgs['rand']
    f = lambda k: (list(v) if isinstance(v := getattr(r, k), tuple) else v)
    return {'imu_heading': {'model': 'BNO055 fused heading: true yaw x (1 + scale) + drift x t + white noise, per-episode random',
                            'scale_max': TS.IMU['scale'], 'drift_deg_per_min_max': TS.IMU['drift_deg_min'], 'noise_deg': TS.IMU['noise_deg']},
            'gyro': {'noise_rad_s': f('noise_gyro'), 'bias_rad_s': f('gyro_bias'), 'vibration_rms_rad_s': f('gyro_vibration'),
                     'vibration_hz': f('gyro_vibration_hz'), 'lowpass_hz': f('gyro_lowpass_hz')},
            'gravity': {'noise': f('noise_gravity')},
            'servo_position': {'resolution_deg': math.degrees(BR.JOINT_RESOLUTION), 'noise_rad': f('noise_joint_pos')},
            'servo_speed_in_obs': {'noise_rad_s': f('noise_joint_vel'),
                                   'pi_source': 'finite difference of successive servo positions (dry_run.py); no servo speed register is read'},
            'delays_steps': {'obs': f('obs_delay_steps'), 'action': f('action_delay_steps')},
            'noise_enabled': {c: bool(v.enabled) for c, v in cfgs.items()}, 'control_hz': 50}


def assert_baseline_hardware():
    base = json.loads((HW / 'baseline_existing.json').read_text())
    cur = json.loads(json.dumps(current_hardware()))
    assert base['assumptions'] == cur, 'the plant hardware assumptions differ from hardware_profiles/baseline_existing.json'
    return base['id']


def write_hardware_profiles():
    HW.mkdir(parents=True, exist_ok=True)
    p = HW / 'baseline_existing.json'
    if not p.exists():
        p.write_text(json.dumps({'id': 'baseline_existing', 'status': 'ACTIVE: every turn_90_v2 run uses exactly this',
                                 'source': 'read from the unchanged plant code (tip_sim.IMU, blue_bot_rl.config.RandomizationConfig, robot.py)',
                                 'pi_signals': PI_SIGNALS, 'assumptions': current_hardware()}, indent=1))
    q = HW / 'new_hardware_UNIDENTIFIED.json'
    if not q.exists():
        q.write_text(json.dumps({
            'id': 'new_hardware', 'status': 'PLACEHOLDER - NOT USED BY ANY RUN. Fill in only after the boards are identified and measured.',
            'to_identify': {'imu_board': None, 'imu_chip': None, 'controller_board': None, 'firmware': None, 'interfaces': None},
            'to_measure': ['heading scale error over +-90 / +-180 deg turns (several repeats, both directions)', 'heading drift deg/min at rest',
                           'heading noise deg (standing still)', 'gyro noise rad/s, bias, vibration spectrum while stepping',
                           'gravity-vector noise', 'sample rate and age of each reading at the 50 Hz control tick', 'servo position read rate',
                           'whether the new controller board can read servo load / current or foot contact (would change what a settle rule can use)'],
            'assumptions': None}, indent=1))


PI_SIGNALS = {
    'observable_on_pi': {
        'imu_gravity_robot': 'BNO055 gravity vector -> unit down vector in the robot frame (tilt); filtered by ImuFilter',
        'imu_gyro_robot': 'BNO055 gyro (rad/s, robot frame); sim: + bias, noise, gait vibration, 4 Hz low-pass',
        'imu_heading': 'BNO055 NDOF fused heading (yaw_source "bno055", the default) - or optional yaw integrated from gyro . up '
                       '(yaw_source "gyro"); the plant models the fused heading',
        'servo_position': 'HTD-35H position counts (cmd 28), 0.24 deg per count; sim: + 0.01 rad noise',
        'servo_speed': 'NOT read from the servos: finite difference of successive positions (quantised: one count per 20 ms tick = 0.21 rad/s)',
        'servo_temperature_voltage': 'cmd 26 / 27, round robin, one transaction every 0.1 s (not usable for control)',
        'own_commands': 'joint targets the controller sent, its own state machine, odometry from its own commands'},
    'not_observable_on_pi': {
        'foot_contact_or_load': 'no foot switches / force sensors; the HTD-35H read set has no load or current register in the deploy code',
        'foot_speed_or_slide': 'no sensor measures sole motion over the floor',
        'torso_position_or_velocity': 'no position sensor; odometry is open-loop from the commands',
        'true_heading': 'only the IMU estimate'},
    'derived_proxies_considered': {
        'foot_motion_proxy': 'joint stillness from servo positions (window mean change) + gyro quiet: with all joints still and no body '
                             'rotation, both soles are fixed relative to the torso; they can still slide together (unobservable)',
        'load_proxy': 'stance symmetry from servo tracking error (commanded target - measured position) on hip-roll / knee / ankle: '
                      'a loaded leg deflects its servos under the P controller; validated against simulated foot load in p90_signals'}}
