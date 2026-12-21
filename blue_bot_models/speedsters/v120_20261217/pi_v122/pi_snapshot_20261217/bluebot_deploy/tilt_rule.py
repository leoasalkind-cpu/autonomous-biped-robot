"""Floor tilt watchdog rule (2026-12-08): ONE function used by every walker's floor loop (ppo_suspended_test.py) and by
imu_controller_check.py. Direction-dependent boundary on the TOTAL tilt (angle between the torso's up axis and vertical):

    boundary = base + (forward - base) * forward_share,   capped at TILT_CAP_DEG (20 deg since 2026-12-11; was 15.5)
    forward_share = max(g_x, 0)^2 / (g_x^2 + g_y^2)         (g = unit gravity in the robot frame, x forward, y left)

  pure forward pitch (nose down)  forward_share 1 -> `forward`  (20 deg since 2026-12-11; was 15.5)
  pure roll, either side          forward_share 0 -> `base`     (15.0 deg)
  backward pitch (any roll)       g_x <= 0        -> `base`     (15.0 deg)
  diagonal forward lean           in between: the roll part of the lean takes back its share of the extra 0.5 deg
                                  (45 deg between forward and sideways: 15.25 deg)

The fault fires when total tilt > boundary (strictly greater, as before). base = floor_limits.json max_tilt_deg,
forward = floor_limits.json max_forward_tilt_deg (absent = base: the old uniform rule). Refused (ValueError) unless
base <= forward <= TILT_CAP_DEG. The standing / static / start tilt checks and SafetyMonitor's own limit do not use
this rule and are unchanged."""
import math

TILT_CAP_DEG = 20.0          # hard cap on the total tilt in any direction (not configurable); 15.5 until 2026-12-11,
                             # raised to 20 at the operator's request (forward pitch 20 deg; roll / back stay at max_tilt_deg)


class TiltRule:
    def __init__(self, base_deg, forward_deg=None):
        base = float(base_deg)
        fwd = base if forward_deg is None else float(forward_deg)
        if not (0.0 < base <= fwd <= TILT_CAP_DEG):
            raise ValueError(f'floor tilt rule refused: need 0 < max_tilt_deg ({base}) <= max_forward_tilt_deg ({fwd}) '
                             f'<= {TILT_CAP_DEG} deg')
        self.base, self.forward = base, fwd

    @classmethod
    def from_limits(cls, floor):
        """floor_limits.json dict -> rule."""
        return cls(floor['max_tilt_deg'], floor.get('max_forward_tilt_deg'))

    def evaluate(self, gravity_robot):
        """gravity_robot (down direction, robot frame; any length) -> dict: tilt_deg, boundary_deg, pitch_deg (+ forward),
        roll_deg (+ right side down), forward_share. Pure math, ~10 us: called every floor tick."""
        gx, gy, gz = (float(v) for v in gravity_robot)
        n = math.sqrt(gx * gx + gy * gy + gz * gz)
        if not n > 1e-9 or not math.isfinite(n):
            return {'tilt_deg': float('nan'), 'boundary_deg': self.base, 'pitch_deg': float('nan'), 'roll_deg': float('nan'),
                    'forward_share': 0.0}
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, -gz / n))))
        h2 = gx * gx + gy * gy
        share = (gx * gx / h2) if (gx > 0.0 and h2 > 0.0) else 0.0
        boundary = min(self.base + (self.forward - self.base) * share, TILT_CAP_DEG)
        return {'tilt_deg': tilt, 'boundary_deg': boundary, 'pitch_deg': math.degrees(math.atan2(gx, -gz)),
                'roll_deg': math.degrees(math.atan2(-gy, -gz)), 'forward_share': share}

    def check(self, gravity_robot):
        """-> (evaluate() dict, fault text or None). A non-finite tilt is a fault (cannot be judged)."""
        e = self.evaluate(gravity_robot)
        if not math.isfinite(e['tilt_deg']):
            return e, 'floor: tilt unknown (invalid gravity vector)'
        if e['tilt_deg'] > e['boundary_deg']:
            return e, (f"floor: tilt {e['tilt_deg']:.2f} deg > {e['boundary_deg']:.2f} (pitch {e['pitch_deg']:+.1f}, "
                       f"roll {e['roll_deg']:+.1f}, forward share {e['forward_share']:.2f})")
        return e, None

    def text(self):
        if self.forward == self.base:
            return f'floor tilt rule: total tilt > {self.base:g} deg in every direction (cap {TILT_CAP_DEG:g})'
        return (f'floor tilt rule: total tilt > boundary; boundary {self.forward:g} deg for pure forward pitch, {self.base:g} deg for '
                f'pure roll and any backward lean, diagonal forward lean {self.base:g} + {self.forward - self.base:g} x forward share '
                f'(g_x^2 / (g_x^2 + g_y^2); 45 deg diagonal {self.base + 0.5 * (self.forward - self.base):g} deg); total capped at '
                f'{TILT_CAP_DEG:g} deg')

    def record(self):
        return {'base_deg': self.base, 'forward_deg': self.forward, 'cap_deg': TILT_CAP_DEG,
                'formula': 'boundary = base + (forward - base) * max(g_x,0)^2/(g_x^2+g_y^2), min cap; fault if tilt > boundary'}
