"""Hardware-model parameter files (models/hardware/*.json) -> run configuration.

All sim-to-real assumptions that physical logs may revise live in ONE versioned JSON file, so they can be updated
(scripts/v3_update_hardware_model.py) before launching a run without editing environment code. apply_hardware_model()
writes the values into the places the environment already reads (cfg.robust, cfg.base.randomization, the goal dict)
and records the file name + content in cfg.robust['hardware_model'] for provenance. The ankle floor is a physical
limit and is NOT taken from the file.
"""
import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
DEFAULT_HW = PROJECT / 'models' / 'hardware' / 'hw_model_v3_initial.json'


def load_hardware_model(path=None):
    p = Path(path) if path else DEFAULT_HW
    hw = json.loads(p.read_text())
    hw['_path'] = str(p.relative_to(PROJECT)) if p.is_relative_to(PROJECT) else str(p)
    return hw


def apply_hardware_model(cfg2, hw):
    b, s, body, sen, gr, bf = hw['bus'], hw['servo'], hw['body'], hw['sensors'], hw['ground'], hw['backfall_fit']
    tup = lambda v: tuple(float(x) for x in v)
    rb = cfg2.robust
    rb.update({'dead_ms': tup(b['dead_ms']), 'reads_per_tick': tup(b['reads_per_tick']), 'compute_ms': tup(b['compute_ms']),
               'imu_stale_prob': float(b['imu_stale_prob']), 'frictionloss_nm': tup(s['frictionloss_nm'])})
    rc = cfg2.base.randomization
    rc.kp_scale, rc.kd_scale, rc.servo_strength = tup(s['kp_scale']), tup(s['kd_scale']), tup(s['servo_strength'])
    rc.backlash, rc.armature_scale = tup(s['backlash_rad']), tup(s['armature_scale'])
    rc.mass_scale, rc.total_mass_scale, rc.torso_mass_scale = tup(body['mass_scale']), tup(body['total_mass_scale']), tup(body['torso_mass_scale'])
    rc.com_offset = float(body['com_offset_m'])
    rc.joint_offset, rc.imu_tilt_bias_deg = float(sen['joint_offset_rad']), float(sen['imu_tilt_bias_deg'])
    rc.gyro_bias, rc.gyro_vibration = float(sen['gyro_bias']), tup(sen['gyro_vibration'])
    rc.friction, rc.floor_tilt_deg = tup(gr['friction']), float(gr['floor_tilt_deg'])
    g = rb.setdefault('goal', {})
    g.update({'com_back_mm': tup(body['com_back_mm']), 'com_fwd_mm': float(body['com_fwd_mm']),
              'ankle_lo_deg': tup(sen['ankle_lo_deg']), 'ankle_hi_deg': tup(sen['ankle_hi_deg']),
              'imu_pitch_deg': tup(sen['imu_pitch_deg']),
              'backfall': {k: float(bf[k]) for k in ('com_mm', 'ankle_deg', 'imu_pitch_deg', 'kp_scale', 'frictionloss_nm')}})
    rb['hardware_model'] = {'path': hw.get('_path'), 'name': hw.get('name'), 'content': {k: v for k, v in hw.items() if k != '_path'}}
    return cfg2
