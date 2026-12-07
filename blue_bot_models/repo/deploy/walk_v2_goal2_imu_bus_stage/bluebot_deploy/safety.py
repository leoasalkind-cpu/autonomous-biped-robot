"""Per-tick safety checks. Returns (faults, warnings). Any fault means: in dry-run, log it and mark the tick
invalid; in a future motion mode, trigger safe_stop (see motion_gate.py)."""
import math

import numpy as np


class SafetyMonitor:
    def __init__(self, cfg, servo_map):
        self.s = cfg['safety']
        self.map = servo_map
        self.prev_target = None
        self.temp_limits = []
        for sid in servo_map.ids:
            o = self.s['temp_overrides'].get(str(int(sid)), {})
            self.temp_limits.append((o.get('warn_c', self.s['temp_warn_c']), o.get('fault_c', self.s['temp_fault_c'])))

    def startup(self, counts):
        """Joint-mapping check before the first tick: every servo answers, readings inside the measured
        mechanical range (raw limits +- tolerance), and the robot near the trained home crouch."""
        faults = []
        tol = self.s['mapping_tolerance_counts']
        for i, c in enumerate(counts):
            name, sid = self.map.names[i], int(self.map.ids[i])
            if c is None:
                faults.append(f'no response from servo {sid} ({name})')
                continue
            lo, hi = sorted(self.map.raw_counts[i])
            if not lo - tol <= c <= hi + tol:
                faults.append(f'servo {sid} ({name}) reads {c} counts, outside its measured range {lo:.0f}..{hi:.0f}: '
                              f'wrong ID/mapping or calibration changed')
        return faults

    def home_error(self, q, home):
        err = np.abs(np.asarray(q) - home)
        bad = [f'{self.map.names[i]} {math.degrees(err[i]):.0f} deg from home' for i in np.flatnonzero(err > self.s['startup_max_home_error_rad'])]
        return bad

    def tick(self, now, imu, servos, action_raw, target_q, counts, events):
        faults, warns = [], []
        # sensors
        sp = self.s.get('imu_split')
        if imu is not None and sp and 'gyro_stamp' in imu:
            # SPLIT FRESHNESS (imu_freshness.json): orientation = last trusted gravity propagated by the gyro
            g_age, w_age = now - imu['stamp'], now - imu['gyro_stamp']
            if w_age > sp['gyro_max_age_s']:
                faults.append(f'stale IMU gyro ({1000 * w_age:.0f} ms; trusted gravity {1000 * g_age:.0f} ms)')
            if g_age > sp['gravity_max_age_s']:
                faults.append(f'stale IMU gravity ({1000 * g_age:.0f} ms > {1000 * sp["gravity_max_age_s"]:.0f} ms)')
            if imu.get('rot_since_gravity_deg', 0.0) > sp['max_rotation_since_gravity_deg']:
                faults.append(f'IMU low confidence ({imu["rot_since_gravity_deg"]:.0f} deg rotated since trusted gravity)')
        if imu is None or (not (sp and 'gyro_stamp' in imu) and now - imu['stamp'] > self.s['imu_max_age_s']):
            faults.append(f'stale IMU ({"none" if imu is None else f"{1000 * (now - imu["stamp"]):.0f} ms"})')
        if imu is not None:
            g = np.asarray(imu['gravity_robot'])
            tilt = math.degrees(math.acos(float(np.clip(-g[2] / max(np.linalg.norm(g), 1e-9), -1, 1))))
            if tilt > self.s['max_tilt_deg']:
                faults.append(f'tilt {tilt:.0f} deg')
        for i, sv in enumerate(servos):
            sid, name = int(self.map.ids[i]), self.map.names[i]
            if sv is None or sv.get('counts') is None:
                faults.append(f'missing response servo {sid} ({name})')
                continue
            if now - sv['stamp'] > self.s['servo_max_age_s']:
                faults.append(f'stale servo {sid} ({name}) {1000 * (now - sv["stamp"]):.0f} ms')
            t = sv.get('temp_c')
            warn_c, fault_c = self.temp_limits[i]
            if 'temp_stamp' in sv:            # sources that report temperature must keep it fresh (overheat protection)
                ts = sv['temp_stamp']
                if t is None or ts is None:
                    faults.append(f'no temperature reading servo {sid} ({name})')
                elif now - ts > self.s.get('temp_max_age_s', 3.0):
                    faults.append(f'stale temperature servo {sid} ({name}) {now - ts:.1f} s')
            if sv.get('vin_stamp') is not None and now - sv['vin_stamp'] > self.s.get('vin_max_age_s', 3.0):
                warns.append(f'stale supply voltage servo {sid} {now - sv["vin_stamp"]:.1f} s')
            if t is not None:
                if t >= fault_c:
                    faults.append(f'servo {sid} ({name}) {t:.0f} C >= {fault_c:.0f} C')
                elif t >= warn_c:
                    warns.append(f'servo {sid} ({name}) {t:.0f} C')
            v = sv.get('vin_v')
            if v is not None and v < self.s['vin_min_v']:
                warns.append(f'servo {sid} supply {v:.1f} V')
        # output
        if not (np.all(np.isfinite(action_raw)) and np.all(np.isfinite(target_q))):
            faults.append('non-finite policy output')
        if np.any(np.abs(action_raw) > 3.0):
            warns.append(f'policy pre-clip action {np.abs(action_raw).max():.1f} (far outside [-1, 1])')
        if self.prev_target is not None:
            step = np.abs(np.asarray(target_q) - self.prev_target).max()
            if step > self.s['max_target_step_rad']:
                faults.append(f'target jump {math.degrees(step):.1f} deg in one tick')
        self.prev_target = np.asarray(target_q).copy()
        for e in events:
            warns.append(f'limit: {e}')
        return faults, warns
