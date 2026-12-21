#!/usr/bin/env python3
"""V62 evaluation (SIMULATION ONLY): the friction-study harness through eval_v50 (bus A, 1.839 kg, the Pi's protections incl. its floor
tilt rule, command 0.025 m/s ramped like the Pi) + per walk, from the simulated torso orientation (est pitch = sim pitch + 3.2):
  pitch mean / std / min / max, mean |pitch - target|, RMS error, share of time within +-0.5 / 1 / 2 deg of the target (after the 2.5 s
  command ramp), fall direction of any tilt / fall stop (forward / backward / sideways by the pitch at the stop), startup stop (first 3 s).
Rows also carry the harness's own: completed, stop, distance, speeds, sideways drift, heading at the end, roll RMS, foot lift / slip /
step per foot. 30 s and 60 s walks (task walk_s).
SCORE (selection; sustained forward walking first, then precision):
  good = completed (no protective stop) AND >= 1.0 m in 30 s (>= 2.0 m in 60 s)
  S = 100 x good + 10 x mean distance per 30 s (m) - 2 x median drift (cm/m) - 8 x mean |pitch error| (deg) - 50 x fall share
  plus, in the rounds, a candidate is never promoted if its mean distance is < 0.9 x the incumbent's (pitch accuracy bought by slowing down)."""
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
RAMP_S = 2.5
FALL_WORDS = ('tilt', 'fell', 'broke', 'gyro')


def _metrics(E, DE, env, M, task, stop, t, track, push_ok):
    out = _prev(E, DE, env, M, task, stop, t, track, push_ok)
    tt = np.asarray(M.T['t'], float)
    pa = np.asarray(M.T['pitch'], float) + ED.OFFSET
    ro = np.asarray(M.T['roll'], float)
    T = float(task.get('target') or 13.0)
    sel = tt >= RAMP_S
    xs = pa[sel] if sel.any() else pa
    err = xs - T
    out.update({'target': T, 'p_mean': float(np.mean(xs)) if len(xs) else None, 'p_std': float(np.std(xs)) if len(xs) else None,
                'p_abs_err': float(np.mean(np.abs(err))) if len(xs) else None, 'p_rms_err': float(np.sqrt(np.mean(err ** 2))) if len(xs) else None,
                'p_in05': float(np.mean(np.abs(err) <= 0.5)) if len(xs) else None, 'p_in1': float(np.mean(np.abs(err) <= 1.0)) if len(xs) else None,
                'p_in2': float(np.mean(np.abs(err) <= 2.0)) if len(xs) else None, 'p_min': float(np.min(pa)) if len(pa) else None,
                'p_max': float(np.max(pa)) if len(pa) else None, 'stop_pitch': float(pa[-1]) if len(pa) else None, 'stop_roll': float(ro[-1]) if len(ro) else None})
    s = str(out.get('stop') or '')
    if s and any(w in s for w in FALL_WORDS):
        p_, r_ = out['stop_pitch'] or 0.0, out['stop_roll'] or 0.0
        out['fall_dir'] = 'forward' if p_ > 2.0 and abs(p_) >= abs(r_) else ('backward' if p_ < -2.0 and abs(p_) >= abs(r_) else 'sideways')
    else:
        out['fall_dir'] = None
    return out


ED._metrics = _metrics


def walk(task):
    return EV.walk(task)


def task(model, zipf, surface, seed, target=13.0, walk_s=30.0, robot='nominal'):
    return dict(EV.task(model, zipf, surface, seed), target=float(target), walk_s=float(walk_s), robot=robot)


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


def summarize(R):
    R = [r for r in R if 'error' not in r]
    if not R:
        return None
    m = lambda k: float(np.mean([r[k] for r in R if r.get(k) is not None])) if any(r.get(k) is not None for r in R) else None  # noqa: E731
    comp = [r for r in R if r.get('completed')]
    lifts = [v for r in R for v in (r.get('lift_mm') or []) if v is not None]
    slips = [v for r in R for v in (r.get('slip_mmps') or []) if v is not None]
    d30 = [r['dist_m'] * 30.0 / float(r.get('walk_s', 30.0)) for r in R]
    falls = [r for r in R if r.get('fall_dir')]
    return {'n': len(R), 'good': float(np.mean([good(r) for r in R])), 'completed': len(comp) / len(R),
            'dist_m_per_30s': float(np.mean(d30)), 'speed_cm_s': float(np.mean([100 * r['dist_m'] / float(r.get('walk_s', 30.0)) for r in R])),
            'v_ss_cm_s': float(100 * np.mean([r['v_ss'] for r in comp if r.get('v_ss') is not None])) if any(r.get('v_ss') is not None for r in comp) else None,
            'p_mean': m('p_mean'), 'p_std': m('p_std'), 'p_abs_err': m('p_abs_err'), 'p_rms_err': m('p_rms_err'),
            'p_in05': m('p_in05'), 'p_in1': m('p_in1'), 'p_in2': m('p_in2'),
            'p_min': float(np.min([r['p_min'] for r in R if r.get('p_min') is not None])) if R else None,
            'p_max': float(np.max([r['p_max'] for r in R if r.get('p_max') is not None])) if R else None,
            'fall_forward': float(np.mean([r.get('fall_dir') == 'forward' for r in R])), 'fall_backward': float(np.mean([r.get('fall_dir') == 'backward' for r in R])),
            'fall_sideways': float(np.mean([r.get('fall_dir') == 'sideways' for r in R])), 'fall_share': len(falls) / len(R),
            'startup_stop': float(np.mean([bool(r.get('startup_stop')) for r in R])),
            'drift_cm_per_m': float(np.median([abs(r['lat_end_cm']) / max(r['dist_m'], 0.1) for r in comp])) if comp else 30.0,
            'head_end_abs_deg': float(np.median([abs(r['head_end_deg']) for r in R if r.get('head_end_deg') is not None])) if R else None,
            'roll_rms': m('roll_rms'), 'lift_mm': float(np.mean(lifts)) if lifts else None, 'slip_mmps': float(np.mean(slips)) if slips else None,
            'stops': dict(Counter(r['stop'] for r in R if r.get('stop')))}


def score(s):
    if s is None:
        return -1e9
    return (100 * s['good'] + 10 * s['dist_m_per_30s'] - 2 * min(s['drift_cm_per_m'], 30.0) - 8 * float(s['p_abs_err'] or 10.0) - 50 * s['fall_share'])


def by_model(R, bands=None):
    out = {}
    for mdl in sorted({r['model'] for r in R}):
        X = [r for r in R if r['model'] == mdl]
        s = summarize(X)
        out[mdl] = {'all': s, 'score': score(s), 'by': {f"{sf}|{int(ws)}s": summarize([r for r in X if r['surface'] == sf and float(r.get('walk_s', 30)) == ws])
                                                       for sf, ws in sorted({(r['surface'], float(r.get('walk_s', 30))) for r in X})}}
    return out
