"""V06-A2 evaluation (SIMULATION ONLY): v06_eval (the V05 evaluator + robot / legacy start protocols + composite policies +
startup metrics) plus HANDOVER metrics over the correction's fade-out (1.4-3.0 s):
  ho_rate_p_peak / ho_rate_r_peak  peak |pitch| / |roll| rate        ho_pitch_range / ho_roll_range  excursion
  ho_osc_p / ho_osc_r              half-oscillations of pitch / roll rate beyond +-15 deg/s
New seed sets, disjoint from every earlier set (V06 5.0-5.9M): V06A2_PROBE 6.0M (diagnosis), V06A2_DEV 6.1M,
V06A2_SELECT 6.3M, V06A2_FINAL 6.6M (locked).
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
V6 = HERE.parent
for p in (str(V6), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import v06_common as C  # noqa: E402
import v06_eval as VV  # noqa: E402

C.SEEDS.update({'V06A2_PROBE': 6_000_000, 'V06A2_DEV': 6_100_000, 'V06A2_SELECT': 6_300_000, 'V06A2_FINAL': 6_600_000})
HO = (1.4, 3.0)
HO_KEYS = ['ho_rate_p_peak', 'ho_rate_r_peak', 'ho_pitch_range', 'ho_roll_range', 'ho_osc_p', 'ho_osc_r']
V06A_350K = V6.parent / 'runs_v2' / 'v06_A_startup' / 'checkpoints' / 'checkpoint_350k.zip'


def ho_metrics(rec):
    t = np.asarray(rec.get('t', []), float)
    k = (t >= HO[0]) & (t <= HO[1] + 1e-9)
    if k.sum() < 5:
        return {key: float('nan') for key in HO_KEYS}
    rp, rr = np.asarray(rec['rate_p'])[k], np.asarray(rec['rate_r'])[k]
    p, r = np.asarray(rec['pitch'])[k], np.asarray(rec['roll'])[k]
    return {'ho_rate_p_peak': float(np.abs(rp).max()), 'ho_rate_r_peak': float(np.abs(rr).max()), 'ho_pitch_range': float(np.ptp(p)),
            'ho_roll_range': float(np.ptp(r)), 'ho_osc_p': float(C._osc(rp, 15.0)), 'ho_osc_r': float(C._osc(rr, 15.0))}


def run_episode(task):
    row = VV.run_episode(task)
    row.update(ho_metrics(VV._CUR.get('rec', {})))
    return row


def evaluate(policies, seeds, pool, start='legacy', cells=None, seconds_goal=32.0, seconds_seq=27.0):
    """identical to v06_eval.evaluate, through this module's run_episode (adds the handover metrics)."""
    cells = cells or list(seeds)
    tasks = []
    for n, (pol, ref, v) in policies.items():
        for c in cells:
            case, mass, stress, kind = VV.CELLS[c]
            if kind == 'sequence' and abs(v - VV.V5.BASE_V) > 1e-12:
                continue
            for s in seeds[c]:
                tasks.append(dict(tag=n, policy=pol, ref=ref, arch='base', case=case, mass=mass, stress=stress, task=kind, seed=s, cell=c,
                                  target=1.0, vmax=float(v), start=start, seconds=seconds_seq if kind == 'sequence' else seconds_goal))
    rows = pool.map(run_episode, tasks, chunksize=1)
    return {n: {c: sorted([r for r in rows if r['tag'] == n and r['cell'] == c], key=lambda r: r['seed'])
                for c in cells if any(r['tag'] == n and r['cell'] == c for r in rows)} for n in policies}


def summarize(res, v_of):
    S = VV.summarize(res, v_of)
    for n, by in res.items():
        goal = [r for c, rows in by.items() if VV.CELLS[c][3] == 'goal' for r in rows]
        for k in HO_KEYS:
            vals = [r[k] for r in goal if k in r and np.isfinite(r[k])]
            S[n][k] = float(np.mean(vals)) if vals else float('nan')
    return S


def seed_set(name, n, cells=None, offset=0):
    return VV.seed_set(name, n, cells, offset)
