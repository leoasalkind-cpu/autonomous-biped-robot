#!/usr/bin/env python3
"""V60 evaluation (SIMULATION ONLY): the friction-study harness through eval_v50 (bus A, 1.839 kg, Pi protections, 30 s walks, tilt_max)
+ per walk pitch_walk_mean = mean estimated forward pitch (sim + 3.2) after the first 2 s of walking (launch excluded).
Score for a pitch arm = eval_v50.score (100 good + 10 dist - 2 drift - 50 tilt>13) - 10 x mean |pitch outside the arm's band| (deg)
- stability: 5 x (surge pitch std - 1 deg)+ - 5 x (surge speed std - 1.5 cm/s)+ - 0.2 x (pitch rate p95 - 45 deg/s)+  (medians over walks;
surge = std of 0.5 s block means after 2 s; pitch rate from the 0.1 s low-passed est pitch).
Pool workers import THIS module (walk() lives here), so the pitch patch is active in them."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
for p in (str(EXP / 'friction_v50_20261212'), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import eval_v50 as EV  # noqa: E402
START_S = 2.0                                                             # = v60.PITCH['start_s'] (v60 not imported: keeps the training
                                                                          #   stack / 1.839 kg install out of the evaluation workers)


def band_err(p, band):
    return max(0.0, band[0] - p) + max(0.0, p - band[1])

ED = EV.ED
_prev = ED._metrics
K_PITCH = 10.0                                                            # 12-12 user: penalize outside [min, 13] heavily


def _metrics(E, DE, env, M, task, stop, t, track, push_ok):
    out = _prev(E, DE, env, M, task, stop, t, track, push_ok)
    pa = np.asarray(M.T['pitch'], float) + ED.OFFSET
    w = pa[int(round(START_S / 0.02)):]
    out['pitch_walk_mean'] = float(np.mean(w)) if len(w) else None
    tt, xx = np.asarray(M.T['t'], float), np.asarray(M.T['x'], float)     # 12-12 longitudinal stability (surges / lunges)
    sel = tt >= START_S
    if sel.sum() > 30:
        ts, ps, xs = tt[sel], pa[sel], xx[sel]
        dt = float(np.median(np.diff(ts)))
        f = np.empty_like(ps)
        f[0] = ps[0]
        for i in range(1, len(ps)):
            f[i] = f[i - 1] + (dt / 0.1) * (ps[i] - f[i - 1])
        out['pitch_rate_p95'] = float(np.percentile(np.abs(np.diff(f) / dt), 95))
        nb = int(round(0.5 / dt))
        k = len(ps) // nb
        if k >= 3:
            out['surge_pitch_std'] = float(np.std(ps[:k * nb].reshape(k, nb).mean(axis=1)))
            vb = (xs[nb - 1:k * nb:nb] - np.concatenate([[xs[0]], xs[nb - 1:k * nb - nb:nb]])) / (nb * dt)
            out['surge_speed_std'] = float(np.std(vb[1:])) if len(vb) > 2 else None
    return out


ED._metrics = _metrics


def walk(task):
    return EV.walk(task)


def task(model, zipf, surface, seed, robot='nominal'):
    return dict(EV.task(model, zipf, surface, seed), robot=robot)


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


def summarize(R, band=None):
    R = [r for r in R if 'error' not in r]
    s = EV.summarize(R)
    if s is None:
        return None
    pm = [r['pitch_walk_mean'] for r in R if r.get('pitch_walk_mean') is not None]
    s['pitch_mean'] = float(np.mean(pm)) if pm else None
    s['speed_mps'] = float(np.mean([r['dist_m'] / 30.0 for r in R]))
    for kk in ('pitch_rate_p95', 'surge_pitch_std', 'surge_speed_std'):
        vv = [r[kk] for r in R if r.get(kk) is not None]
        s[kk] = float(np.median(vv)) if vv else None
    if band is not None:
        s['band'] = list(band)
        s['band_err'] = float(np.mean([band_err(p, band) for p in pm])) if pm else None
        s['in_band'] = float(np.mean([band_err(p, band) == 0.0 for p in pm])) if pm else None
    return s


def score(s):
    if s is None:
        return -1e9
    stab = (5.0 * max(0.0, (s.get('surge_pitch_std') or 0.0) - 1.0) + 5.0 * max(0.0, 100.0 * (s.get('surge_speed_std') or 0.0) - 1.5)
            + 0.2 * max(0.0, (s.get('pitch_rate_p95') or 0.0) - 45.0))             # 12-12: surges / lunges (excess over normal stepping)
    return EV.score(s) - K_PITCH * float(s.get('band_err') or 0.0) - stab


def by_model(R, bands):
    out = {}
    for m in sorted({r['model'] for r in R}):
        X = [r for r in R if r['model'] == m]
        b = bands.get(m)
        s = summarize(X, b)
        out[m] = {'all': s, 'score': score(s), 'by': {f'{sf}|{rb}': summarize([r for r in X if r['surface'] == sf and r.get('robot', 'nominal') == rb], b)
                                                       for sf, rb in sorted({(r['surface'], r.get('robot', 'nominal')) for r in X})}}
    return out
