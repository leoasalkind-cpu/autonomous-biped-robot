"""V66 forward-pitch BAND 8-12 deg centred at 10 (robot-equivalent) from V60.2 g1_2162k, 12-13 13:10 (SIMULATION ONLY, Mac). Shared definitions.
User 12-13 ~13:05: parent = the V60.2 forward walking policy inside v19_sess_v65c4_L1490 (just physically tested); highest priority:
forward torso pitch between 8 and 12 deg, centred at 10; preserve foot clearance and forward progress; 60 min, all Mac compute.
V66 = the V63 recipe (copied unchanged: V62 env + Pi bus A + calibrated pitch + clearance preservation) with T = 10 PLUS a band term on
the robot-equivalent pitch outside [8, 12]: band_penalty = lambda_pitch x band_k x (d^2 + d^3), d = deg outside the band, at every
walking tick (ramped like the pitch term). Two arms, identical except band_k: v66_1 (band_k 2) / v66_2 (band_k 8).
--- V63 description (unchanged recipe) ---

User 12-13 ~00:30: two models from EXACTLY the V60.2 walking residual g1_2162k (bundle v19_sess_v60_2_pitch_8_13_2162k; best physical
walker: ~1 m on the rug, minimal assistance, ~10 deg physical pitch, sometimes needs help against falling BACKWARD). V62.1 (13 deg) leaned
too far forward on the robot (forward tilt stops) and lost foot lift (5.8 -> 5.0 mm). Controlled experiment, only the target differs:
  v66_1_pitch_10   T = 10.0 deg        v66_2_pitch_11   T = 11.0 deg      (same seed, budget, coefficients, randomisation)

TRAINING ENV = the V62 env (V60.2's own training env with the V62 conflict resolution) + THE MEASURED PI SERVO-BUS MODEL (config A = one
controller, 8 servos, ~16 Hz per servo, feedback age ~32 ms; dual_controller_20261211/dual_env.py, as V53 'one controller'), so training
sees the same actuation / feedback timing as the evaluation harness and the robot.

PITCH (as V62): x = signed forward pitch of the simulated torso in DEGREES (math.degrees(atan2(g_x, -g_z)) of the body-frame gravity) +
3.2 deg (measured robot-vs-sim standing offset = what the IMU reads); e = (x - T) / 2; pitch_penalty = lambda_pitch x 0.5 x (e^2 + e^4)
x ramp at every walking tick; ramp = startup command ramp (cmd / 0.025). lambda_pitch = V60.2's median positive walking reward per steady
tick measured in THIS env (measure_v66.py -> results/baseline_v66.json); the same for both arms.

FOOT CLEARANCE (new; per foot, per step, matched to V60.2 in this env on the same surface class rug / hard):
  a step = an unloaded swing (foot load <= 5 % body weight) of >= 3 ticks ending in touchdown (the V62 harness definition)
  lift_mm  = rise of the foot body during the swing above its lift-off height        (= the V62 evaluation "lift_mm", direct comparison)
  apex_mm  = highest point of the LOWEST sole point above the floor / pile top        (= actual foot-to-ground clearance)
  deficit  = max(0, ref_lift - lift_mm, ref_apex - apex_mm)   [mm; refs = V60.2 per-foot medians, same surface class]
  clearance_penalty = lambda_clear x deficit^2 x (1 + 0.25 x (streak - 1), max x2 after 5 low steps in a row)   at each touchdown
  lambda_clear = lambda_pitch x 50 / f_steps (f_steps = V60.2 touchdowns per second): 1 mm too low on EVERY step costs as much as 2 deg
      pitch error at every tick (= one tick of walking reward per tick); 2 mm costs 4x
  + premature contact: swing shorter than 75 % of V60.2's median swing  -> lambda_clear x (shortfall / 10 %)^2 per step
  + left / right asymmetry: |EMA lift L - EMA lift R| beyond V60.2's asymmetry + 0.5 mm -> lambda_clear x excess^2 per step
  + high-stepping guard (no reward for lift above the reference): lift > ref + 6 mm -> 0.1 x lambda_clear x excess^2 per step
  + dragging: a lightly loaded foot (5-30 % weight) sliding > V_DRAG while the other foot carries > 50 %: DRAG_K x lambda_pitch per tick
  + flight (both feet unloaded = hopping / jumping): FLIGHT_K x lambda_pitch per tick
  Stance, toe-off and landing are never penalised (only completed swings, light-load sliding and flight). All ramped like the pitch term.
  Shorter steps / slowing down / standing still are not a way out: the V13 progress + velocity reward stays, and selection never promotes
  a candidate slower than 0.9 x the incumbent or with steps shorter than 0.9 x V60.2's.
CONFLICTS RESOLVED (as V62, isolated here): V50 13 deg stop + 11.5 deg barrier -> the Pi floor tilt rule (15 + 5 x forward share, cap 20)
  as termination + barrier 2 deg below it; env tilt stop 15 -> 20; VLine pitch cost above 12 deg OFF; V60 8-13 band OFF; stop-charge cap
  50k -> 2e6 and the V50 rate charge on 'pi_tilt' (so ending a walk early never saves accumulated pitch / clearance penalties).
UNCHANGED: V13 clearance reward (progress / velocity, clearance, slip, straightness, heading), V50 gait bands vs the v50_8 gait (k 3),
V60 longitudinal stability terms, adaptive KL anchor, realistic start, 1.839 kg, 0.025 m/s + ramp, 50 % rug / 50 % friction 4-10, domain
randomisation, PPO settings. Stop / turn networks are separate in the session bundle (not retrained)."""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
V62D = EXP / 'pitch_v62_20261212'
for p in (str(V62D), str(EXP / 'pitch_v60_20261212'), str(EXP / 'friction_v50_20261212'), str(EXP / 'dual_controller_20261211'),
          str(EXP / 'surface_20261209')):
    if p not in sys.path:
        sys.path.insert(0, p)
import v62 as V62  # noqa: E402

V60, V5, L = V62.V60, V62.V5, V62.L
RUNS = Path(os.environ.get('V66_RUNS', str(HERE / 'runs')))
RES = HERE / 'results'
START, START_SHA = V62.START, V62.START_SHA
START_LABEL = 'V60.2 g1_2162k (= v19_sess_v60_2_pitch_8_13_2162k walk)'
OFFSET, CMD, TILT_RULE, STOP_CAP = V62.OFFSET, V62.CMD, V62.TILT_RULE, V62.STOP_CAP
pi_boundary, pitch_penalty = V62.pi_boundary, V62.pitch_penalty
BUS = 'A'
SEED = 66000000                              # identical for both arms (controlled experiment)
BAND = (8.0, 12.0)                           # robot-equivalent forward pitch band (user 12-13 13:05), centre 10 = target
ARMS = {
    'v66_1_band_8_12': {'target': 10.0, 'band_k': 2.0, 'seed': SEED},
    'v66_2_band_8_12_strong': {'target': 10.0, 'band_k': 8.0, 'seed': SEED},
}


def band_penalty(x, lam, k):
    d = max(0.0, BAND[0] - x, x - BAND[1])
    return lam * k * (d * d + d ** 3)
_B = V60.ARMS['v60_2_pitch_8_13']
for _a in ARMS.values():
    _a.update(family='v60_2', beta=_B['beta'], gait_k=_B['gait_k'], scale=1.0, start=str(START), anchor_ref=_B['anchor_ref'], share=_B['share'],
              band=(_a['target'], _a['target']))
FAM = {'v60_2': {'start': START, 'label': 'parent V60.2 g1_2162k', 'bundle': 'v19_sess_v60_2_pitch_8_13_2162k'}}
ANCHOR = V60.ANCHOR
LEVELS, WALK_S, TILT, PITCH = V60.LEVELS, V60.WALK_S, V60.TILT, {'start_s': 0.0}
LIGHT, LOADED, MIN_SWING = 0.05, 0.30, 3     # foot load thresholds (x body weight), minimum swing ticks (60 ms) = the Meter definitions
V_DRAG = 0.10                                # m/s: light-load foot sliding faster than this while the other foot carries the robot
DRAG_K, FLIGHT_K = 1.0, 2.0                  # x lambda_pitch per tick
EMA_A, SLOW_A, HIGH_MARGIN, ASYM_MARGIN = 0.15, 0.05, 6.0, 2.0
DRAG_TAU, DRAG_EXCESS = 100.0, 1.25           # drag counts only while the 2 s running drag share > 1.25 x V60.2's on that surface class
PHYS_REF = 10.0                              # V60.2's measured physical mean forward pitch on the rug (user 12-13: ~10 deg)
BASE = json.loads((RES / 'baseline_v66.json').read_text()) if (RES / 'baseline_v66.json').exists() else {}
LAMBDA = float(BASE.get('lambda_pitch', 0.0))
LAMC = float(BASE.get('lambda_clear', 0.0))
F_STEPS = float(BASE.get('f_steps', 4.0))
CAL_TRAIN = float(BASE.get('cal_train', 0.0))  # robot calibration: x = sim pitch + 3.2 + CAL_TRAIN, so that V60.2 reads PHYS_REF on the rug


def huber2(d, k=4.0):
    """d^2 up to k mm, then linear (keeps one bad walk from swamping the return)"""
    return d * d if d <= k else k * k + 2.0 * k * (d - k)


class ClearTracker:
    """per-foot clearance bookkeeping (shared by the env and measure_v66.py). References = V60.2 in this env on the same surface class:
    per-foot MEAN lift / apex / swing ticks, p25 lift / apex, L-R lift asymmetry. Smoothed per-step metrics, updated at each touchdown:
      ema  (alpha EMA_A, ~ the last 6 steps of that foot) of lift, apex, swing ticks - initialised AT the V60.2 reference (neutral start)
      slow (alpha SLOW_A, ~ 20 steps) of lift, for the asymmetry
    Costs PER TICK from the current smoothed values (so taking fewer / slower steps never lowers them), x lambda_clear x f_steps / 50
    (= lambda_pitch: a 1 mm clearance deficit sustained costs one tick of walking reward per tick, like a 2 deg pitch error):
      deficit^2 averaged over the feet (deficit = max(0, ref_lift - ema_lift, ref_apex - ema_apex), mm; linear beyond 4 mm)
      + premature contact: (max(0, 0.9 - ema_air / ref_air) / 0.1)^2
      + asymmetry: max(0, |slow_L - slow_R| - (ref_asym + ASYM_MARGIN))^2
      + high stepping: 0.1 x max(0, ema_lift - (ref_lift + HIGH_MARGIN))^2
    Per touchdown: a streak of raw steps below V60.2's p25 (lift or apex): lambda_clear x (streak - 2) for 3+ in a row (max 5)."""

    def __init__(self, ref, asym, lamc, f_steps):
        self.ref, self.asym, self.lamc = ref or {}, asym or {}, float(lamc)
        self.k = float(lamc) * float(f_steps) / 50.0
        self.ema = [None, None]
        self.slow = [None, None]
        self.streak = [0, 0]
        self.d = [0.0, 0.0]

    def touchdown(self, leg, lift, apex, air, cls_):
        """returns (streak cost, deficit of this foot after the update)"""
        R = self.ref.get(cls_)
        if not R:
            return 0.0, 0.0
        rf = R[leg]
        if self.ema[leg] is None:
            self.ema[leg] = [rf['lift_mean'], rf['apex_mean'], rf['air_mean']]
            self.slow[leg] = rf['lift_mean']
        E = self.ema[leg]
        E[0] += EMA_A * (lift - E[0])
        E[1] += EMA_A * (apex - E[1])
        E[2] += EMA_A * (air - E[2])
        self.slow[leg] += SLOW_A * (lift - self.slow[leg])
        self.d[leg] = max(0.0, rf['lift_mean'] - E[0], rf['apex_mean'] - E[1])
        self.streak[leg] = self.streak[leg] + 1 if (lift < rf['lift_p25'] or apex < rf['apex_p25']) else 0
        return self.lamc * min(max(self.streak[leg] - 2, 0), 5), self.d[leg]

    def tick_cost(self, cls_):
        """(clear, premature, high, asym) per tick from the current smoothed values"""
        R = self.ref.get(cls_)
        if not R:
            return 0.0, 0.0, 0.0, 0.0
        c1 = c2 = c3 = 0.0
        for leg in (0, 1):
            if self.ema[leg] is None:
                continue
            rf, E = R[leg], self.ema[leg]
            c1 += 0.5 * huber2(self.d[leg])
            c2 += 0.5 * (max(0.0, 0.9 - E[2] / max(rf['air_mean'], 1.0)) / 0.1) ** 2
            c3 += 0.5 * 0.1 * max(0.0, E[0] - (rf['lift_mean'] + HIGH_MARGIN)) ** 2
        c4 = 0.0
        if self.slow[0] is not None and self.slow[1] is not None:
            c4 = max(0.0, abs(self.slow[0] - self.slow[1]) - (float(self.asym.get(cls_, 0.0)) + ASYM_MARGIN)) ** 2
        return self.k * c1, self.k * c2, self.k * c3, self.k * c4


def gait_ref(arm=None):
    return V60.gait_ref('v60_2_pitch_8_13')


def cfg_d(arm=None):
    return V62.cfg_d()


def _new_q():
    return {'n': 0, 'pen': 0.0, 'barrier': 0.0, 'x': [], 'ramp': [], 'c_clear': 0.0, 'c_prem': 0.0, 'c_asym': 0.0, 'c_high': 0.0,
            'c_drag': 0.0, 'c_flight': 0.0, 'steps': [], 'drag_ticks': 0, 'flight_ticks': 0, 'cur': [None, None], 'fxy': None,
            'trk': None, 'pos': 0.0, 'pos_ticks': 0, 'prev_sum': None, 'drag_ema': 0.0}


def make_env(cd, arm, rank, seed, ref, lam=None, lamc=None, measure=False):
    """measure=True: penalties computed but NOT applied (baseline measurement of V60.2); per-step data returned in info['line']['v66']."""
    B = ARMS[arm]
    T = float(B['target'])
    lam = LAMBDA if lam is None else float(lam)
    lamc = LAMC if lamc is None else float(lamc)
    cal = 0.0 if measure else CAL_TRAIN
    base_init = V60.make_env(cd, 'v60_2_pitch_8_13', rank, seed, ref)

    def _init():
        import dual_env as DE
        import surf
        mon = base_init()                                                 # the V60.2 training env (v50_8 family), built in this worker
        inner = mon.env
        cls = type(inner)
        V5.TILT['limit_deg'] = 99.0                                       # V50 hard 13 deg stop OFF (the Pi rule below replaces it)
        V5.TILT['barrier_from_deg'] = 99.0                                # V50 barrier from 11.5 OFF (Pi-rule barrier below)
        V5.STOPC['cap'] = STOP_CAP
        inner.pitch_on = False                                            # line VLine cost above 12 deg OFF
        inner.band = (-1e9, 1e9)                                          # V60 band cost OFF
        DE.install(inner.env)                                             # measured Pi servo bus (this worker process only)
        DE.STATE['cfg'] = BUS
        gid = surf.geoms(inner.env)[0]
        REF = BASE.get('ref') or {}
        ASYM = BASE.get('asym') or {}
        DRAG0 = (BASE.get('rates') or {})

        class V66(cls):
            def step(self, action):
                obs, r, term, trunc, info = cls.step(self, action)
                e = self.env
                Q = self.Q63
                Q['n'] += 1
                tt = 0.02 * Q['n']
                _, pe, ro = V5.tilt_est(e)                                # degrees; pe = sim pitch + 3.2 (signed), ro = roll
                pe = pe + cal                                             # robot-equivalent pitch (V60.2 = PHYS_REF on the rug)
                ti = math.hypot(pe, ro)                                   # Pi rule on the robot-equivalent tilt (stricter, not weaker)
                cmd = float(getattr(e.command, 'forward', CMD) or 0.0)
                ramp = min(1.0, max(0.0, cmd / CMD))
                pp = (pitch_penalty(pe, T, lam) + band_penalty(pe, lam, float(B.get('band_k', 0.0)))) * ramp
                bnd = pi_boundary(pe, ro)
                cb = -TILT_RULE['barrier_k'] * max(0.0, ti - (bnd - TILT_RULE['barrier_margin'])) ** 2
                Q['pen'] += pp
                Q['barrier'] += cb
                Q['x'].append(pe)
                Q['ramp'].append(ramp)
                # ---- positive V13 walking reward per tick (for the lambda measurement / monitoring)
                cur = getattr(self.r9, 'sum', None) or {}
                ps = sum(float(cur.get(k, 0.0)) for k in ('progress', 'grip', 'straight', 'steps'))
                if Q['prev_sum'] is not None and tt >= 3.0 and ramp >= 0.999:
                    Q['pos'] += ps - Q['prev_sum']
                    Q['pos_ticks'] += 1
                Q['prev_sum'] = ps
                # ---- foot clearance
                cc = 0.0
                loads = e.foot_forces() / max(float(e.weight), 1e-6)
                fb = e.foot_bodies
                fxy = np.array([e.data.xpos[b][:2] for b in fb])
                pts, _ = e.soles()
                mg = float(e.model.geom_margin[gid])
                cls_ = 'rug' if getattr(self, 'lvl', None) == 'rug' else 'hard'
                R = REF.get(cls_)
                drag_now = False
                for leg in (0, 1):                                        # leg 0 = MJCF right chain = PHYSICAL LEFT
                    fz = float(e.data.xpos[fb[leg]][2])
                    zs = 1000.0 * (float(pts[leg][2]) - mg)
                    c = Q['cur'][leg]
                    if loads[leg] <= LIGHT:
                        if c is None:
                            Q['cur'][leg] = [1, fz, fz, zs]
                        else:
                            c[0] += 1
                            c[2] = max(c[2], fz)
                            c[3] = max(c[3], zs)
                        continue
                    if c is not None and c[0] >= MIN_SWING and tt > 0.5:   # touchdown after a real swing
                        lift, apex, air = 1000.0 * (c[2] - c[1]), c[3], c[0]
                        rec = [leg, round(lift, 3), round(apex, 3), air, round(tt, 2), cls_, 0.0]
                        if R:
                            if Q['trk'] is None:
                                Q['trk'] = ClearTracker(REF, ASYM, lamc, F_STEPS)
                            c5, d = Q['trk'].touchdown(leg, lift, apex, air, cls_)
                            Q['c_clear'] += c5 * ramp
                            cc += c5 * ramp
                            rec[6] = round(d, 3)
                        Q['steps'].append(rec)
                    Q['cur'][leg] = None
                    if loads[leg] <= LOADED and loads[1 - leg] > 0.5 and Q['fxy'] is not None:
                        if float(np.linalg.norm(fxy[leg] - Q['fxy'][leg])) / 0.02 > V_DRAG:
                            drag_now = True
                if tt > 0.5:                                              # drag share of ticks, running over ~2 s
                    Q['drag_ticks'] += int(drag_now)
                    Q['drag_ema'] += (float(drag_now) - Q['drag_ema']) / DRAG_TAU
                    f0 = float((DRAG0.get(cls_) or {}).get('drag_share', 1.0))
                    if drag_now and Q['drag_ema'] > DRAG_EXCESS * f0:     # only dragging beyond V60.2's own share is penalised
                        cd_ = DRAG_K * lam * ramp
                        Q['c_drag'] += cd_
                        cc += cd_
                if Q['trk'] is not None:                                  # per-tick clearance costs from the smoothed per-foot values
                    c1, c2, c3, c4 = Q['trk'].tick_cost(cls_)
                    Q['c_clear'] += c1 * ramp
                    Q['c_prem'] += c2 * ramp
                    Q['c_high'] += c3 * ramp
                    Q['c_asym'] += c4 * ramp
                    cc += (c1 + c2 + c3 + c4) * ramp
                if loads[0] <= LIGHT and loads[1] <= LIGHT and tt > 0.5:
                    Q['flight_ticks'] += 1
                    cf = FLIGHT_K * lam * ramp
                    Q['c_flight'] += cf
                    cc += cf
                Q['fxy'] = fxy
                cst = -pp + cb - cc
                stop = None
                if measure:
                    cst = 0.0
                self.G['extra'] += cst                                    # the V50 stop charge covers pitch + clearance penalties
                if not (term or trunc) and ti > bnd:                      # the Pi floor tilt rule = training termination
                    stop = 'pi_tilt'
                    term = True
                    G = self.G
                    ch = float(self.r9.stop_charge()) if hasattr(self.r9, 'stop_charge') else 0.0
                    wt = int(round(WALK_S / 0.02))
                    rate = min(0.0, G['extra'] / max(G['n'], 1), getattr(self, '_ema50', 0.0))
                    cs = max(rate * max(0, wt - G['n']), -STOP_CAP) if G['n'] < wt - 5 else 0.0
                    G['cost_stop'] += -50.0 + ch + cs
                    cst += -50.0 + ch + cs
                r = float(r) + cst
                if term or trunc:
                    info = dict(info)
                    ln = dict(info.get('line') or {})
                    if stop:
                        ln['stop'] = stop
                    X = np.asarray(Q['x'])
                    W = np.asarray(Q['ramp']) >= 0.999
                    xs = X[W] if W.any() else X
                    err = xs - T
                    S_ = [s for s in Q['steps'] if s[4] >= 3.0]
                    lifts = [[s[1] for s in S_ if s[0] == lg] for lg in (0, 1)]
                    apexs = [[s[2] for s in S_ if s[0] == lg] for lg in (0, 1)]
                    md = lambda v: float(np.median(v)) if v else None  # noqa: E731
                    ln['v66'] = {'target': T, 'lambda': lam, 'lambda_clear': lamc, 'surface': cls_,
                                 'pitch_mean': float(np.mean(xs)) if len(xs) else None, 'pitch_std': float(np.std(xs)) if len(xs) else None,
                                 'abs_err': float(np.mean(np.abs(err))) if len(xs) else None, 'rms_err': float(np.sqrt(np.mean(err ** 2))) if len(xs) else None,
                                 'in05': float(np.mean(np.abs(err) <= 0.5)) if len(xs) else None, 'in1': float(np.mean(np.abs(err) <= 1.0)) if len(xs) else None,
                                 'in2': float(np.mean(np.abs(err) <= 2.0)) if len(xs) else None, 'pitch_min': float(np.min(X)) if len(X) else None,
                                 'pitch_max': float(np.max(X)) if len(X) else None, 'pen_sum': Q['pen'], 'barrier_sum': Q['barrier'], 'stop_pitch': float(pe),
                                 'ticks': Q['n'], 'lift_med': [md(lifts[0]), md(lifts[1])], 'apex_med': [md(apexs[0]), md(apexs[1])],
                                 'lift_mean': [float(np.mean(v)) if v else None for v in lifts],
                                 'low_share': float(np.mean([s[6] > 0.5 for s in S_])) if S_ else None, 'n_steps': len(S_),
                                 'c_clear': Q['c_clear'], 'c_prem': Q['c_prem'], 'c_asym': Q['c_asym'], 'c_high': Q['c_high'], 'c_drag': Q['c_drag'],
                                 'c_flight': Q['c_flight'], 'drag_ticks': Q['drag_ticks'], 'flight_ticks': Q['flight_ticks'],
                                 'pos_per_tick': Q['pos'] / Q['pos_ticks'] if Q['pos_ticks'] else None, 'pos_ticks': Q['pos_ticks']}
                    if measure:
                        ln['v66']['steps'] = Q['steps']
                        ln['v66']['x'] = [round(float(v), 3) for v in xs[::5]]
                    info['line'] = ln
                return obs, r, term, trunc, info

            def reset(self, *a, **k):
                self.Q63 = _new_q()
                return cls.reset(self, *a, **k)
        inner.__class__ = V66
        inner.Q63 = _new_q()
        mon.reset(seed=seed + rank)
        return mon
    return _init


if __name__ == '__main__':
    print(json.dumps({'arms': ARMS, 'lambda': LAMBDA, 'lambda_clear': LAMC, 'tilt_rule': TILT_RULE, 'start': str(START), 'bus': BUS,
                      'base': {k: v for k, v in BASE.items() if k != 'walks'}}, indent=1, default=str))
