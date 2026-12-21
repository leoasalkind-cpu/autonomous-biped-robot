"""V67 pitch map + phase targets + the pitch penalty (shared by the training envs and the evaluation; SIMULATION ONLY).

SIM -> ROBOT PITCH MAP (calib_v67: V60.2 + V17 stop + L1490, LATE_SLOW4, rug, 24 sequences vs the user's two physical attempts 12-13):
  phase                       physical (att. 1 / 2)      simulation (sim + 3.2 + CAL)      difference
  walking, at S               9.76 / 6.33  (mean 8.0)     10.5 / 11.1                       ~ -2.8 (2 instantaneous samples: not used)
  braking rebound after S     +3.0 / +6.2               +0.4 / +0.6                        sim under-predicts the rebound by ~4 deg
  standing (mean)             11.61 / 7.12 (mean 9.4)     6.3 / 6.1                         +3.1
  at Turn_Left                11.61 / 7.10               6.4 / 6.1                         +3.1
  first 1.5 s of the turn     +8.6 / +8.3 excursion       +6.3 (L) / +7.5 (R)              peak +4.7 (= +3.1 carried + 1.6 larger excursion)
So no fixed offset fits every phase: walking is left at the V63 / V65 calibration (CAL), and a time-dependent correction OFFSET(phase, t) is
added from the stop request on (smoothly up to +3.1 within 1.5 s: the physical forward lean after braking), carried into the turn
start (+3.1 rising to +4.7 in the first second: the larger physical excursion), then decaying to 0 by 6 s into the turn (continuous turning =
walking calibration) or over the first 3 s of a Walk_Forward restart. Two physical attempts only: a first estimate, to be refit from the
next ppo_floor logs (pitch at S / during the hold / first seconds after L or R).

TARGETS (robot-equivalent, smooth in time, never an instantaneous jump):
  walk 10 +- 2;  brake: from the pitch at the request toward 6 over 1.5 s (band 2 -> 1);  stand 6 +- 1;
  turn: 7 +- 1 for the first 3 s, then 7 -> 10 and band 1 -> 2 over 3-6 s, then 10 +- 2;  after the turn: toward 6 like a stop, 6 +- 1;
  restart (Walk_Forward from standing): 6 -> 10 and band 1 -> 2 over 3 s.
PENALTY per learner tick (x weight W of the run):
  e = (p - target) / half_band, v = max(0, |e| - 1), streak = consecutive ticks with v > 0 (x (1 + streak / 25), max x 3 on the v terms)
  w1 e^2 + w2 e^4 + (w3 v^2 + w4 v^4) x streak factor
  + predictive: v at p + rate x TAU (TAU 0.15 s = 70-90 ms servo delay + feedback age): wp x v_pred^2
  + boundary approach: |e| > 0.7 and moving outward: wb x (|e| - 0.7) x |rate| / 20
  + pitch rate above a phase threshold (40 deg/s walking / turning, 25 transitions, 5 standing): wr x (excess / threshold)^2
  + pitch acceleration above 800 deg/s^2: wa x (excess / 800)^2
  + residual angular velocity in the first 1 s of a standing hold: ws x (|pitch rate| + |roll rate|) / 5
  v is capped at 3 half-bands and the tick total is soft-saturated at CAP (default 10 per tick = ~10x the walking / stop reward per
  tick; measured in the smoke test: without it one leaning stand cost -9e6 per episode, far beyond what PPO's value function can fit).
"""
import math

STAND_OFF, TURN_EXTRA = 3.1, 1.6
TAU = 0.15
W_DEFAULT = {'w1': 0.05, 'w2': 0.05, 'w3': 1.0, 'w4': 1.0, 'wp': 0.5, 'wb': 0.5, 'wr': 0.3, 'wa': 0.1, 'ws': 0.2, 'cap': 10.0}
V_CAP = 3.0                                   # out-of-band depth used by the quartic terms (3 half-bands); beyond it the cap below holds
BANDS = {'walk': (8.0, 12.0), 'stand': (5.0, 7.0), 'turn_init': (6.0, 8.0), 'turn': (8.0, 12.0), 'turn_stand': (5.0, 7.0)}


def smooth(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


def offset(ph, ts, t_req=None):
    """sim -> robot correction (deg) added to sim + 3.2 + CAL. ts = time since the segment start (= since the command); t_req = request time"""
    if ph == 'walk':
        return 0.0
    if ph == 'restart':
        return STAND_OFF * (1.0 - smooth(ts / 3.0))
    if ph in ('brake', 'stand', 'turn_brake', 'turn_stand'):
        return STAND_OFF * smooth((ts - (t_req or 0.0)) / 1.5)
    if ph in ('turn_init', 'turn'):
        if ts < 1.0:
            return STAND_OFF + TURN_EXTRA * smooth(ts)
        return (STAND_OFF + TURN_EXTRA) * (1.0 - smooth((ts - 1.0) / 5.0))
    return 0.0


def target(ph, ts, t_req=None, p_req=None):
    """(target deg, half band deg) at this tick"""
    if ph == 'walk':
        return 10.0, 2.0
    if ph == 'restart':
        u = smooth(ts / 3.0)
        return 6.0 + 4.0 * u, 1.0 + u
    if ph in ('brake', 'stand', 'turn_brake', 'turn_stand'):
        u = smooth((ts - (t_req or 0.0)) / 1.5)
        p0 = 10.0 if p_req is None else min(max(p_req, 4.0), 14.0)
        return p0 + (6.0 - p0) * u, 2.0 - u
    if ph in ('turn_init', 'turn'):
        u = smooth((ts - 3.0) / 3.0)
        return 7.0 + 3.0 * u, 1.0 + u
    return 10.0, 2.0


def rate_free(ph, ts_stand=None):
    if ph in ('stand', 'turn_stand'):
        return 5.0
    if ph in ('brake', 'turn_brake', 'turn_init', 'restart'):
        return 25.0
    return 40.0


class Shaper:
    """per-episode state + per-tick penalty (negative reward). Call reset() at episode start, tick(...) every learner tick."""

    def __init__(self, w=None, scale=1.0):
        self.w = dict(W_DEFAULT, **(w or {}))
        self.scale = float(scale)
        self.reset()

    def reset(self):
        self.streak, self.prev_rate, self.stand_t0 = 0, None, None
        self.acc = {'band': 0.0, 'out': 0.0, 'pred': 0.0, 'bound': 0.0, 'rate': 0.0, 'accel': 0.0, 'settle': 0.0, 'ticks': 0, 'out_ticks': 0,
                    'in_band_ticks': 0, 'stand_ticks': 0, 'stand_in': 0}

    def tick(self, p, rate, roll_rate, ph, ts, t_req=None, p_req=None, dt=0.02):
        """p = robot-equivalent pitch (deg, offset included), rate / roll_rate deg/s. Returns the (negative) shaping reward."""
        W, A = self.w, self.acc
        T, hb = target(ph, ts, t_req, p_req)
        e = (p - T) / hb
        v = min(V_CAP, max(0.0, abs(e) - 1.0))
        self.streak = self.streak + 1 if v > 0.0 else 0
        sf = min(3.0, 1.0 + self.streak / 25.0)
        c_band = W['w1'] * e * e + W['w2'] * e ** 4
        c_out = (W['w3'] * v * v + W['w4'] * v ** 4) * sf
        ep = (p + rate * TAU - T) / hb
        vp = min(V_CAP, max(0.0, abs(ep) - 1.0))
        c_pred = W['wp'] * vp * vp
        c_bound = W['wb'] * (abs(e) - 0.7) * abs(rate) / 20.0 if (abs(e) > 0.7 and e * rate > 0.0) else 0.0
        fr = rate_free(ph)
        c_rate = W['wr'] * (max(0.0, abs(rate) - fr) / fr) ** 2
        c_acc = 0.0
        if self.prev_rate is not None:
            acc = abs(rate - self.prev_rate) / dt
            c_acc = W['wa'] * (max(0.0, acc - 800.0) / 800.0) ** 2
        self.prev_rate = rate
        c_set = 0.0
        if ph in ('stand', 'turn_stand'):
            if self.stand_t0 is None:
                self.stand_t0 = ts
            if ts - self.stand_t0 <= 1.0:
                c_set = W['ws'] * (abs(rate) + abs(roll_rate)) / 5.0
            A['stand_ticks'] += 1
            A['stand_in'] += int(5.0 <= p <= 7.0)
        else:
            self.stand_t0 = None
        A['ticks'] += 1
        A['out_ticks'] += int(v > 0.0)
        A['in_band_ticks'] += int(v == 0.0)
        raw = c_band + c_out + c_pred + c_bound + c_rate + c_acc + c_set
        cap = float(W['cap'])
        tot = cap * math.tanh(raw / cap) if cap > 0 else raw            # soft saturation: at most `cap` per tick (PPO stability)
        k_ = tot / raw if raw > 1e-12 else 1.0
        for k, c in (('band', c_band), ('out', c_out), ('pred', c_pred), ('bound', c_bound), ('rate', c_rate), ('accel', c_acc), ('settle', c_set)):
            A[k] -= self.scale * c * k_
        return -self.scale * tot


def readiness(p, rate):
    """posture at the moment a hold ends (the next command): 1 at 6 deg and still, 0 beyond +-2 deg or 10 deg/s"""
    return max(0.0, 1.0 - abs(p - 6.0) / 2.0) * max(0.0, 1.0 - abs(rate) / 10.0)
