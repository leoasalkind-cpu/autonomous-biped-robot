#!/usr/bin/env python3
"""V66 evaluation (SIMULATION ONLY): the friction-study harness through eval_v50 (Pi servo bus A, 1.839 kg, the Pi's protections and its
floor tilt rule on the simulated gravity, command 0.025 m/s ramped like the Pi). Per walk, from the simulated robot:
PITCH  robot-equivalent forward pitch = harness pitch (sim + 3.2) + CAL_EVAL (V60.2's rug mean in this harness -> its physical ~10 deg,
       results/cal_eval_v66.json; the V62-comparable harness value is kept as raw_mean). Steady state = t >= 3 s (after the 2.5 s ramp),
       startup = t < 3 s. Mean / median / std / |err| / RMS / within +-0.5 / 1 / 2 deg / min / max / time above 15 / 17 / 19 deg.
       Fall direction of tilt / fall stops by the pitch at the stop.
FEET   per foot (physical left = MJCF leg 0): per-step LIFT (V62 harness definition: rise of the foot body during the swing above its
       lift-off height) and per-step APEX = actual foot-to-ground clearance (lowest sole point above the floor / pile top at its highest);
       mean, median, p10, p90 per step; scuff = a swing that never cleared 3 mm; slip mm/s under load; step length; steps per second.
OTHER  distance, speed, steady speed, drift, heading, roll, mechanical power (sum |actuator force x velocity|), flight ticks, push tests
       (forward / backward push of 0.10 m/s at t = 10 s on the rug): recovered (no protective stop within 5 s), peak pitch excursion,
       time back within +-2 deg of the 2 s pre-push mean."""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
for p in (str(EXP / 'friction_v50_20261212'), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import eval_v50 as EV  # noqa: E402

ED = EV.ED
_prev = ED._metrics
_prev_push = ED._push
STEADY_S = 3.0
FALL_WORDS = ('tilt', 'fell', 'broke', 'gyro')
_CF = HERE / 'results' / 'cal_eval_v66.json'
CAL_EVAL = float(json.loads(_CF.read_text())['cal_eval']) if _CF.exists() else 0.0
PUSH_T, PUSH_MPS = 10.0, 0.10
_PATCHED = {}


def _patch_meter():
    if _PATCHED:
        return
    for p in (EXP / 'overnight_20261208', EXP / 'surface_20261209', EXP / 'v13_line_20261209', EXP / 'dual_controller_20261211'):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import evalc as E
    import surf
    Base = E.Meter if getattr(E.Meter, '_surf', False) else surf.meter_class()

    class MeterV66(Base):
        _surf = True

        def __init__(self, e):
            super().__init__(e)
            self.pw, self.flight = [], 0

        def tick(self, t):
            super().tick(t)
            e = self.e
            try:
                self.pw.append(float(np.sum(np.abs(e.data.actuator_force * e.data.actuator_velocity))))
            except Exception:                                              # noqa: BLE001
                pass
            ld = e.foot_forces() / max(float(e.weight), 1e-6)
            if ld[0] <= 0.05 and ld[1] <= 0.05 and t > 0.5:
                self.flight += 1
    E.Meter = MeterV66
    _PATCHED['ok'] = True


def _push(env, M, task, t, done):
    p = task.get('push')
    if p and p.get('dir') == 'fwd':
        if not done and t >= p['t']:
            env.data.qvel[0:2] += float(p['sign']) * float(p['mps']) * M.fwd
            return True
        return done
    return _prev_push(env, M, task, t, done)


def _q(v, q):
    return float(np.percentile(v, q)) if len(v) else None


def _metrics(E, DE, env, M, task, stop, t, track, push_ok):
    out = _prev(E, DE, env, M, task, stop, t, track, push_ok)
    tt = np.asarray(M.T['t'], float)
    raw = np.asarray(M.T['pitch'], float) + ED.OFFSET
    pa = raw + CAL_EVAL
    ro = np.asarray(M.T['roll'], float)
    T = float(task.get('target') or 10.0)
    st, su = tt >= STEADY_S, tt < STEADY_S
    xs = pa[st]
    err = xs - T
    n = len(xs)
    out.update({'target': T, 'cal_eval': CAL_EVAL, 'raw_mean': float(np.mean(raw[st])) if n else None,
                'p_mean': float(np.mean(xs)) if n else None, 'p_median': float(np.median(xs)) if n else None, 'p_std': float(np.std(xs)) if n else None,
                'p_abs_err': float(np.mean(np.abs(err))) if n else None, 'p_rms_err': float(np.sqrt(np.mean(err ** 2))) if n else None,
                'p_in05': float(np.mean(np.abs(err) <= 0.5)) if n else None, 'p_in1': float(np.mean(np.abs(err) <= 1.0)) if n else None,
                'p_in2': float(np.mean(np.abs(err) <= 2.0)) if n else None, 'p_min': float(np.min(xs)) if n else None, 'p_max': float(np.max(xs)) if n else None,
                'p_above15': float(np.mean(xs > 15.0)) if n else None, 'p_above17': float(np.mean(xs > 17.0)) if n else None,
                'p_above19': float(np.mean(xs > 19.0)) if n else None,
                'su_p_mean': float(np.mean(pa[su])) if su.any() else None, 'su_p_max': float(np.max(pa[su])) if su.any() else None,
                'su_p_min': float(np.min(pa[su])) if su.any() else None, 'startup_fail': bool(stop) and t < STEADY_S,
                'stop_pitch': float(pa[-1]) if len(pa) else None, 'stop_roll': float(ro[-1]) if len(ro) else None})
    out['p_trace'] = [round(float(v), 2) for v in xs[::5]]
    s = str(out.get('stop') or '')
    if s and any(w in s for w in FALL_WORDS):
        p_, r_ = float(raw[-1]) if len(raw) else 0.0, out['stop_roll'] or 0.0      # direction from the harness pitch (as V62)
        out['fall_dir'] = 'forward' if p_ > 2.0 and abs(p_) >= abs(r_) else ('backward' if p_ < -2.0 and abs(p_) >= abs(r_) else 'sideways')
    else:
        out['fall_dir'] = None
    K = getattr(M, 'k', {}) or {}
    feet = []
    for leg in (0, 1):
        li = 1000.0 * np.asarray(M.lift[leg], float)
        ap = np.asarray((K.get('apex_mm') or [[], []])[leg], float)
        sw = len(ap)
        feet.append({'n_steps': int(len(li)), 'lift_mean': float(li.mean()) if len(li) else None, 'lift_median': float(np.median(li)) if len(li) else None,
                     'lift_p10': _q(li, 10), 'lift_p90': _q(li, 90), 'apex_mean': float(ap.mean()) if sw else None,
                     'apex_median': float(np.median(ap)) if sw else None, 'apex_p10': _q(ap, 10), 'apex_p90': _q(ap, 90),
                     'scuff_share': (float((K.get('scuff_events') or [0, 0])[leg]) / sw) if sw else None,
                     'lift_list': [round(float(v), 2) for v in li], 'apex_list': [round(float(v), 2) for v in ap]})
    out['feet'] = feet
    out['steps_per_s'] = (len(M.steps[0]) + len(M.steps[1])) / max(t, 1e-6)
    out['power_w'] = float(np.mean(M.pw)) if getattr(M, 'pw', None) else None
    out['flight_share'] = float(getattr(M, 'flight', 0)) / max(len(tt), 1)
    p = task.get('push')
    if p:
        pt = float(p['t'])
        pre = pa[(tt >= pt - 2.0) & (tt < pt)]
        post = (tt >= pt) & (tt <= pt + 4.0)
        out['push_dir'] = ('forward' if p.get('sign', 1) > 0 else 'backward') if p.get('dir') == 'fwd' else 'lateral'
        if len(pre) and post.any():
            m0 = float(np.mean(pre))
            dv = pa[post] - m0
            out['push_peak_dev'] = float(np.max(np.abs(dv)))
            back = None
            tp = tt[post]
            for i in range(len(dv)):
                if tp[i] > pt + 0.2 and np.all(np.abs(dv[i:i + 25]) <= 2.0) and i + 25 <= len(dv):
                    back = float(tp[i] - pt)
                    break
            out['push_back_s'] = back
        out['push_reached'] = bool(t >= pt)
    return out


ED._metrics = _metrics
ED._push = _push


def walk(task):
    _patch_meter()
    return EV.walk(task)


def task(model, zipf, surface, seed, target=10.0, walk_s=30.0, robot='nominal', push=None):
    return dict(EV.task(model, zipf, surface, seed), target=float(target), walk_s=float(walk_s), robot=robot, push=push)


def push_spec(sign):
    return {'t': PUSH_T, 'mps': PUSH_MPS, 'dir': 'fwd', 'sign': float(sign)}


def run_tasks(T, workers=10, out_jsonl=None):
    import multiprocessing as mp
    R = []
    fh = open(out_jsonl, 'a') if out_jsonl else None
    with mp.get_context('spawn').Pool(workers, maxtasksperchild=40) as p:
        for r in p.imap_unordered(walk, T, chunksize=1):
            R.append(r)
            if fh:
                fh.write(json.dumps(r, default=float) + '\n')
                fh.flush()
    if fh:
        fh.close()
    return R


def good(r):
    need = 1.0 * float(r.get('walk_s', 30.0)) / 30.0
    return bool(r.get('completed')) and (r.get('dist_m') or 0.0) >= need


def _pool(R, leg, key):
    v = [x for r in R for x in ((r.get('feet') or [{}, {}])[leg].get(key) or [])]
    return np.asarray(v, float)


def feet_summary(R):
    out = []
    for leg in (0, 1):
        li, ap = _pool(R, leg, 'lift_list'), _pool(R, leg, 'apex_list')
        sw = [r['feet'][leg] for r in R if r.get('feet')]
        nsc = sum((f.get('scuff_share') or 0.0) * len(f.get('apex_list') or []) for f in sw)
        out.append({'n_steps': int(len(li)), 'lift_mean': float(li.mean()) if len(li) else None, 'lift_median': float(np.median(li)) if len(li) else None,
                    'lift_p10': _q(li, 10), 'lift_p90': _q(li, 90), 'apex_mean': float(ap.mean()) if len(ap) else None,
                    'apex_median': float(np.median(ap)) if len(ap) else None, 'apex_p10': _q(ap, 10), 'apex_p90': _q(ap, 90),
                    'scuff_share': float(nsc / max(len(ap), 1))})
    return out


def summarize(R):
    R = [r for r in R if 'error' not in r]
    if not R:
        return None
    m = lambda k: float(np.mean([r[k] for r in R if r.get(k) is not None])) if any(r.get(k) is not None for r in R) else None  # noqa: E731
    comp = [r for r in R if r.get('completed')]
    slips = [v for r in R for v in (r.get('slip_mmps') or []) if v is not None]
    steps = [v for r in R for v in (r.get('step_mm') or []) if v is not None]
    d30 = [r['dist_m'] * 30.0 / float(r.get('walk_s', 30.0)) for r in R]
    falls = [r for r in R if r.get('fall_dir')]
    pushes = [r for r in R if r.get('push_dir') in ('forward', 'backward')]
    F = feet_summary(R)
    out = {'n': len(R), 'good': float(np.mean([good(r) for r in R])), 'completed': len(comp) / len(R), 'one_m': float(np.mean([(r.get('dist_m') or 0) >= 1.0 for r in R])),
           'dist_m': float(np.mean([r['dist_m'] for r in R])), 'dist_m_per_30s': float(np.mean(d30)),
           'speed_cm_s': float(np.mean([100 * r['dist_m'] / float(r.get('walk_s', 30.0)) for r in R])),
           'v_ss_cm_s': float(100 * np.mean([r['v_ss'] for r in comp if r.get('v_ss') is not None])) if any(r.get('v_ss') is not None for r in comp) else None,
           'p_mean': m('p_mean'), 'p_median': m('p_median'), 'p_std': m('p_std'),
           'p_between_sd': float(np.std([r['p_mean'] for r in R if r.get('p_mean') is not None])) if any(r.get('p_mean') is not None for r in R) else None,
           'p_abs_err': m('p_abs_err'), 'p_rms_err': m('p_rms_err'), 'p_in05': m('p_in05'), 'p_in1': m('p_in1'), 'p_in2': m('p_in2'),
           'p_min': float(np.min([r['p_min'] for r in R if r.get('p_min') is not None])) if any(r.get('p_min') is not None for r in R) else None,
           'p_max': float(np.max([r['p_max'] for r in R if r.get('p_max') is not None])) if any(r.get('p_max') is not None for r in R) else None,
           'p_above15': m('p_above15'), 'p_above17': m('p_above17'), 'p_above19': m('p_above19'), 'raw_mean': m('raw_mean'),
           'su_p_mean': m('su_p_mean'), 'su_p_max': m('su_p_max'), 'su_p_min': m('su_p_min'),
           'startup_fail': float(np.mean([bool(r.get('startup_fail')) for r in R])),
           'fall_forward': float(np.mean([r.get('fall_dir') == 'forward' for r in R])), 'fall_backward': float(np.mean([r.get('fall_dir') == 'backward' for r in R])),
           'fall_sideways': float(np.mean([r.get('fall_dir') == 'sideways' for r in R])), 'fall_share': len(falls) / len(R),
           'drift_cm_per_m': float(np.median([abs(r['lat_end_cm']) / max(r['dist_m'], 0.1) for r in comp])) if comp else 30.0,
           'head_end_abs_deg': float(np.median([abs(r['head_end_deg']) for r in R if r.get('head_end_deg') is not None])) if R else None,
           'roll_rms': m('roll_rms'), 'slip_mmps': float(np.mean(slips)) if slips else None, 'step_mm': float(np.mean(steps)) if steps else None,
           'steps_per_s': m('steps_per_s'), 'power_w': m('power_w'), 'flight_share': m('flight_share'),
           'feet': F, 'lift_mean': float(np.mean([f['lift_mean'] for f in F if f['lift_mean'] is not None])) if F else None,
           'apex_mean': float(np.mean([f['apex_mean'] for f in F if f['apex_mean'] is not None])) if F else None,
           'scuff_share': float(np.mean([f['scuff_share'] for f in F])) if F else None,
           'push_n': len(pushes), 'push_recovered': float(np.mean([bool(r.get('push_recovered')) for r in pushes])) if pushes else None,
           'push_fwd_recovered': float(np.mean([bool(r.get('push_recovered')) for r in pushes if r['push_dir'] == 'forward'])) if any(r['push_dir'] == 'forward' for r in pushes) else None,
           'push_back_recovered': float(np.mean([bool(r.get('push_recovered')) for r in pushes if r['push_dir'] == 'backward'])) if any(r['push_dir'] == 'backward' for r in pushes) else None,
           'push_peak_dev': float(np.mean([r['push_peak_dev'] for r in pushes if r.get('push_peak_dev') is not None])) if any(r.get('push_peak_dev') is not None for r in pushes) else None,
           'push_back_s': float(np.median([r['push_back_s'] for r in pushes if r.get('push_back_s') is not None])) if any(r.get('push_back_s') is not None for r in pushes) else None,
           'stops': dict(Counter(r['stop'] for r in R if r.get('stop')))}
    return out


def clearance_gate(s, base, tol=0.1):
    """per foot: mean LIFT and mean APEX >= the matched V60.2 value - tol (mm). Returns (ok, total deficit mm over feet and measures)."""
    if not s or not base:
        return False, 99.0
    d = 0.0
    for leg in (0, 1):
        for k in ('lift_mean', 'apex_mean'):
            c, b = s['feet'][leg].get(k), base['feet'][leg].get(k)
            if c is None or b is None:
                return False, 99.0
            d += max(0.0, b - c)
    ok = all((s['feet'][leg][k] or 0) >= (base['feet'][leg][k] or 0) - tol for leg in (0, 1) for k in ('lift_mean', 'apex_mean'))
    return ok, d


def score(s, base=None):
    """selection score in the user's priority order: walking without falling, clearance (vs the matched V60.2), pitch accuracy,
    forward displacement, push recovery, heading drift"""
    if s is None:
        return -1e9
    sc = 100 * s['good'] - 60 * s['fall_share'] + 10 * s['dist_m_per_30s'] - 8 * float(s['p_abs_err'] if s['p_abs_err'] is not None else 10.0) \
        + 80 * float(s['p_in2'] if s.get('p_in2') is not None else 0.0) \
        - 2 * min(s['drift_cm_per_m'], 30.0)
    if s.get('push_recovered') is not None:
        sc += 20 * s['push_recovered']
    if base is not None:
        sc -= 30 * clearance_gate(s, base)[1]
    return sc


def by_model(R):
    out = {}
    for mdl in sorted({r['model'] for r in R}):
        X = [r for r in R if r['model'] == mdl]
        out[mdl] = {'all': summarize(X), 'by': {k: summarize([r for r in X if key(r) == k]) for k in sorted({key(r) for r in X})}}
    return out


def key(r):
    k = f"{r['surface']}|{int(float(r.get('walk_s', 30)))}s"
    if r.get('robot') and r['robot'] != 'nominal':
        k += f"|{r['robot']}"
    if r.get('push_dir'):
        k += f"|push_{r['push_dir']}"
    return k


def retarget(R, T):
    """recompute the per-walk pitch-error metrics against another target from the stored steady pitch traces (every 5th tick)"""
    out = []
    for r in R:
        r = dict(r)
        x = np.asarray(r.get('p_trace') or [], float)
        if len(x):
            e = x - float(T)
            r.update({'target': float(T), 'p_abs_err': float(np.mean(np.abs(e))), 'p_rms_err': float(np.sqrt(np.mean(e ** 2))),
                      'p_in05': float(np.mean(np.abs(e) <= 0.5)), 'p_in1': float(np.mean(np.abs(e) <= 1.0)), 'p_in2': float(np.mean(np.abs(e) <= 2.0))})
        out.append(r)
    return out
