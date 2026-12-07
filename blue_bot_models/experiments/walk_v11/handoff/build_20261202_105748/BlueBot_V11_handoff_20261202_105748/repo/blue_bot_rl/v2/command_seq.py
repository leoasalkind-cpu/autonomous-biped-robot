"""Pure-Python building blocks for Goal V3 velocity control (no MuJoCo; the same code can run on the robot).

GaitGate         fades the stepping reference out to the static home crouch when the speed command has been 0 for
                 `hold_s`, and back in when walking resumes (scale s in [0, 1] multiplies the reference amplitude).
                 Stopped = both feet on the floor in the crouch the robot already holds statically - not stepping in
                 place (Goal V2 stepped in place at 0 m/s and crept 18 cm forward / 12 cm sideways after stopping).
CommandSequence  randomized speed-command sequences within [0, v_max]: stand -> walk -> stand, slow -> fast -> slow,
                 walk -> stop -> walk, with random segment durations, stop-hold intervals and acceleration limits.
                 Commands always change through an acceleration limit (never a step), like a navigation layer would.
"""
import math


class GaitGate:
    def __init__(self, hold_s=0.4, fade_s=0.8, eps=1e-3, start=1.0):
        self.hold_s, self.fade_s, self.eps = hold_s, fade_s, eps
        self.s = float(start)
        self.zero_t = hold_s if start <= 0.0 else 0.0     # starting closed = already stopped (no flicker open)

    def step(self, cmd, dt):
        if abs(cmd) <= self.eps:
            self.zero_t += dt
        else:
            self.zero_t = 0.0
        want = 0.0 if self.zero_t >= self.hold_s else 1.0
        rate = dt / max(self.fade_s, 1e-6)
        self.s = min(1.0, self.s + rate) if want > self.s else max(0.0, self.s - rate) if want < self.s else self.s
        return self.s

    @property
    def standing(self):
        return self.s <= 0.0


class CommandSequence:
    """Piecewise speed targets, each reached through an acceleration limit. Patterns (sampled per episode):
      stand_walk_stand : 0 -> v -> 0
      speed_changes    : v1 -> v2 -> v3 (all > 0), then 0
      walk_stop_walk   : v1 -> 0 (hold) -> v2 -> 0
      random           : 3-6 segments, each 0 with probability 0.3 else U(v_min, v_max)
    """
    PATTERNS = ('stand_walk_stand', 'speed_changes', 'walk_stop_walk', 'random')

    def __init__(self, rng, seconds, v_max=0.05, v_min=0.01, accel=(0.005, 0.02), seg_s=(2.0, 8.0), hold_s=(1.0, 4.0),
                 lead_s=(0.5, 2.0), pattern=None, weights=(0.3, 0.2, 0.3, 0.2)):
        self.v_max = v_max
        self.pattern = pattern or self.PATTERNS[int(rng.choice(len(self.PATTERNS), p=weights))]
        self.accel = float(rng.uniform(*accel))
        u = lambda r: float(rng.uniform(*r))
        v = lambda: float(rng.uniform(v_min, v_max))
        segs = [(0.0, u(lead_s))]                       # always start standing (as the robot does)
        if self.pattern == 'stand_walk_stand':
            segs += [(v(), u(seg_s) * 1.5), (0.0, u(hold_s) + 1.0)]
        elif self.pattern == 'speed_changes':
            segs += [(v(), u(seg_s)), (v(), u(seg_s)), (v(), u(seg_s)), (0.0, u(hold_s) + 1.0)]
        elif self.pattern == 'walk_stop_walk':
            segs += [(v(), u(seg_s)), (0.0, u(hold_s) + 1.0), (v(), u(seg_s)), (0.0, u(hold_s) + 1.0)]
        else:
            for _ in range(int(rng.integers(3, 7))):
                segs.append((0.0 if rng.uniform() < 0.3 else v(), u(seg_s)))
            segs.append((0.0, u(hold_s) + 1.0))
        total = sum(d for _, d in segs)
        if total < seconds:                              # fill the episode by holding the final stop
            segs[-1] = (segs[-1][0], segs[-1][1] + seconds - total)
        self.segments = segs
        self.t, self.v, self.i, self.seg_t = 0.0, 0.0, 0, 0.0

    def target(self):
        return self.segments[min(self.i, len(self.segments) - 1)][0]

    def step(self, dt):
        self.t += dt
        self.seg_t += dt
        while self.i < len(self.segments) - 1 and self.seg_t >= self.segments[self.i][1]:
            self.seg_t -= self.segments[self.i][1]
            self.i += 1
        want = self.target()
        dv = max(-self.accel * dt, min(self.accel * dt, want - self.v))
        self.v = max(0.0, min(self.v_max, self.v + dv))
        if abs(self.v) < 1e-9:
            self.v = 0.0
        return self.v

    def distance(self):
        """Integral of the command so far is tracked by the env; this returns the planned total (for reports)."""
        return sum(v * d for v, d in self.segments)


def ideal_stop_distance(v, decel):
    return v * v / (2.0 * decel) if decel > 0 else math.inf
