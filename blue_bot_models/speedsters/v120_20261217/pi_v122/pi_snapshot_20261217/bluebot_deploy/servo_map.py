"""Physical joint order <-> servo IDs and rad <-> counts, from the verified calibration export.

    counts = neutral + direction_sign * degrees(q) / 0.24        q = direction_sign * (counts - neutral) * 0.24 deg
Physical order: 0 L hip roll, 1 L hip pitch, 2 L knee, 3 L ankle, 4 R hip roll, 5 R hip pitch, 6 R knee, 7 R ankle
(servo IDs 8, 7, 6, 5, 4, 3, 2, 1). The MJCF names are swapped (MJCF left_* = physical RIGHT); q is in the MJCF
sign convention of the physical joint's MJCF joint, exactly what the policy was trained on.
"""
import math

import numpy as np


class ServoMap:
    def __init__(self, cfg):
        s = cfg['servos']
        self.names = [x['physical_joint'] for x in s]
        if self.names != cfg['joint_order_physical']:
            raise ValueError('servo table is not in the physical joint order')
        self.ids = np.array([x['servo_id'] for x in s])
        self.sign = np.array([x['direction_sign'] for x in s], float)
        self.neutral = np.array([x['neutral_counts'] for x in s], float)
        self.perm_counts = np.array([x['permitted_counts'] for x in s], float)
        self.raw_counts = np.array([x['raw_limit_counts'] for x in s], float)
        self.dpc = float(cfg['degrees_per_count'])
        lim = np.array(cfg['training_limits_rad'])
        self.lo, self.hi = lim[:, 0], lim[:, 1]
        self.roll_out_sign = np.array(cfg['roll_out_sign'])
        self.max_inward = math.radians(cfg['safety']['max_combined_inward_roll_deg'])

    def counts_to_rad(self, counts):
        return self.sign * (np.asarray(counts, float) - self.neutral) * math.radians(self.dpc)

    def rad_to_counts(self, q):
        return self.neutral + self.sign * np.degrees(np.asarray(q, float)) / self.dpc

    def by_id(self, values_by_id):
        """{servo_id: value} -> array in physical order (None where missing)."""
        return [values_by_id.get(int(i)) for i in self.ids]

    def safe_targets(self, q):
        """Joint targets (rad) -> (integer servo counts in physical order, list of limit events).
        Order: training limits (rad) -> combined inward hip-roll cap -> permitted counts (integer)."""
        events = []
        q = np.asarray(q, float).copy()
        c = np.clip(q, self.lo, self.hi)
        if np.any(c != q):
            events.append('training_limit')
        q = c
        inward = -self.roll_out_sign[[0, 1]] * q[[0, 4]]       # + = leg swings toward the other leg
        tot = float(np.clip(inward, 0, None).sum())
        if tot > self.max_inward:
            k = self.max_inward / tot
            for leg, i in enumerate((0, 4)):
                if inward[leg] > 0:
                    q[i] *= k
            events.append('hip_collision_cap')
        counts = np.rint(self.rad_to_counts(q))
        cc = np.clip(counts, self.perm_counts.min(axis=1), self.perm_counts.max(axis=1))
        if np.any(cc != counts):
            events.append('permitted_counts')
        return cc.astype(int), q, events
