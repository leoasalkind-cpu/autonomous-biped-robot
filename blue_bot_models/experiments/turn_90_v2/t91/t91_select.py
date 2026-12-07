#!/usr/bin/env python3
"""C91 checkpoint selection (T91_SELECT) and independent confirmation (T91_CONFIRM). SIMULATION ONLY; T90_FINAL is never read.

    PYTHONPATH=portable .venv/bin/python experiments/turn_90_v2/t91/t91_select.py select  --run experiments/turn_90_v2/runs/C91
    PYTHONPATH=portable .venv/bin/python experiments/turn_90_v2/t91/t91_select.py confirm --run experiments/turn_90_v2/runs/C91
SELECT (rule fixed before training; t91_settings.SELECT):
  1 shortlist   step 0 + the top_k trained gates by +-90 success (ties: fewer stops, then earlier)
  2 re-evaluate on FRESH T91_SELECT pairs (offset 100; +-90 n90 seeds x 6 cells x L/R = 240 starts; +-45 / +-15 nreg seeds)
  3 eligible    +-90 stop rate <= step 0 + stop_tol; clearance p95 <= step 0 + clearance_tol; 45 / 15 success >= step 0 - reg_success_tol
                and stops <= step 0 + reg_stop_tol; worse direction >= combined - side_gap
  4 choose      the eligible checkpoint with the highest +-90 success (ties: fewer stops, shorter time to the qualifying hold, earlier)
CONFIRM (only if a TRAINED checkpoint was chosen): the chosen checkpoint and step 0 on the SAME fresh T91_CONFIRM pairs (n90 30 ->
  360 starts at +-90, nreg 10 at 45 / 15). IMPROVEMENT is declared only if all hold: paired +-90 success gain with a one-sided exact
  McNemar p < alpha; +-90 stop rate <= step 0 + stop_tol; 45 and 15 deg success >= step 0 - reg_success_tol; each direction's +-90
  success >= step 0's - side_tol. Otherwise the result is recorded as "no improvement declared" (the checkpoint is still kept).
OUTPUT results/C91_selection.json, results/C91_confirmation.json, candidates/C91/ (the chosen checkpoint, copied). Never overwrites.
"""
import argparse
import json
import math
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t91_common as C  # noqa: E402
import t91_settings as S  # noqa: E402
import t91_train as TR  # noqa: E402


def gate_rank(g):
    b = g['90']['both']
    return (-b['success_rate'], b['stop_rate'], g['steps'])


def why_not(e, z, X=None):
    X = X or S.SELECT
    out = []
    b, b0 = e['90']['both'], z['90']['both']
    if b['stop_rate'] > b0['stop_rate'] + X['stop_tol'] + 1e-12:
        out.append(f"+-90 stops {b['stop_rate']:.3f} > step 0 {b0['stop_rate']:.3f} + {X['stop_tol']}")
    if (b['clearance_radius_p95_mm'] or 0) > (b0['clearance_radius_p95_mm'] or 0) + X['clearance_tol_mm']:
        out.append(f"clearance p95 {b['clearance_radius_p95_mm']:.0f} > step 0 {b0['clearance_radius_p95_mm']:.0f} + {X['clearance_tol_mm']}")
    for A in ('45', '15'):
        if e[A]['both']['success_rate'] < z[A]['both']['success_rate'] - X['reg_success_tol'] - 1e-12:
            out.append(f"{A} deg success {e[A]['both']['success_rate']:.3f} < step 0 {z[A]['both']['success_rate']:.3f} - {X['reg_success_tol']}")
        if e[A]['both']['stops'] > z[A]['both']['stops'] + X['reg_stop_tol']:
            out.append(f"{A} deg stops {e[A]['both']['stops']} > step 0 {z[A]['both']['stops']} + {X['reg_stop_tol']}")
    worse = min(e['90']['left']['success_rate'], e['90']['right']['success_rate'])
    if worse < b['success_rate'] - X['side_gap'] - 1e-12:
        out.append(f"worse direction {worse:.3f} < combined {b['success_rate']:.3f} - {X['side_gap']}")
    return out


def select(run, workers, over=None):
    TR.integrity()
    X = {**S.SELECT, **(over or {})}
    out_p = C.RESULTS / 'C91_selection.json'
    if out_p.exists():
        raise SystemExit(f'{out_p} exists')
    assert (run / 'DONE.json').exists(), f'{run} has no DONE.json'
    gates = [json.loads(l) for l in (run / 'gates.jsonl').read_text().splitlines()]
    g0 = next(g for g in gates if g['steps'] == 0)
    short = [g0] + sorted([g for g in gates if g['steps'] > 0], key=gate_rank)[:X['top_k']]
    res = []
    for g in short:
        npz = run / 'checkpoints' / f"{g['checkpoint']}.actor.npz"
        ev = TR.evaluate(str(npz), X['block'], X['offset'], X['n90'], X['nreg'], workers)
        ev.pop('rows')
        res.append({'checkpoint': g['checkpoint'], 'steps': g['steps'], 'gate_success_90': g['90']['both']['success_rate'], 'eval': ev})
        b = ev['90']['both']
        print(f"  {g['checkpoint']:12s} +-90 {b['success']}/{b['n']} (L {ev['90']['left']['success']} R {ev['90']['right']['success']}) stops {b['stops']} "
              f"45 {ev['45']['both']['success']}/{ev['45']['both']['n']} 15 {ev['15']['both']['success']}/{ev['15']['both']['n']}", flush=True)
    z = res[0]['eval']
    for r in res:
        r['ineligible_because'] = why_not(r['eval'], z, X)
    elig = [r for r in res if not r['ineligible_because']]
    tq = lambda r: r['eval']['90']['both']['time_to_qualified_s_median']
    best = sorted(elig, key=lambda r: (-r['eval']['90']['both']['success_rate'], r['eval']['90']['both']['stop_rate'],
                                       tq(r) if tq(r) == tq(r) and tq(r) is not None else 1e9, r['steps']))[0]
    b = best['eval']['90']['both']
    why = (f"{best['checkpoint']}: highest +-90 success among eligible shortlist checkpoints on fresh T91_SELECT pairs ({b['success']}/{b['n']}; "
           f"step 0 {z['90']['both']['success']}/{z['90']['both']['n']}), stops {b['stops']} (step 0 {z['90']['both']['stops']})")
    dst = getattr(C, 'EXP_CAND', C.EXP / 'candidates') / 'C91'
    if dst.exists():
        raise SystemExit(f'{dst} exists')
    dst.mkdir(parents=True)
    stem = run / 'checkpoints' / best['checkpoint']
    for ext in ('.zip', '.actor.npz', '.json'):
        shutil.copy2(str(stem) + ext, dst / (best['checkpoint'] + ext))
    rec = {'candidate': 'C91', 'checkpoint': best['checkpoint'], 'policy': best['checkpoint'] + '.actor.npz', 'controller': S.CONTROLLER,
           'reward': S.REWARD, 'trained': best['steps'] > 0, 'why': why,
           'sha256': {ext: C.sha(dst / (best['checkpoint'] + ext)) for ext in ('.zip', '.actor.npz')}}
    (dst / 'C91.json').write_text(json.dumps(rec, indent=1))
    out = {'rule': __doc__.split('SELECT (')[1].split('CONFIRM (')[0], 'settings': X, 'shortlist': res, 'chosen': best['checkpoint'],
           'chosen_is_step0': best['steps'] == 0, 'why': why}
    out_p.write_text(json.dumps(out, indent=1, default=float))
    print(f'C91 = {why}')
    return out


def mcnemar_one_sided(b, c):
    """b = pairs step0 fail / trained success, c = step0 success / trained fail; P(X >= b | n = b + c, p = 0.5)."""
    n = b + c
    if n == 0:
        return 1.0
    return float(sum(math.comb(n, k) for k in range(b, n + 1)) / 2 ** n)


def confirm(run, workers, over=None):
    TR.integrity()
    X = {**S.CONFIRM, **{k: v for k, v in (over or {}).items() if k != 'top_k'}}
    out_p = C.RESULTS / 'C91_confirmation.json'
    if out_p.exists():
        raise SystemExit(f'{out_p} exists')
    sel = json.loads((C.RESULTS / 'C91_selection.json').read_text())
    if sel['chosen_is_step0']:
        out = {'improvement_declared': False, 'reason': 'selection chose step 0 (no trained checkpoint was eligible and better); nothing to confirm'}
        out_p.write_text(json.dumps(out, indent=1))
        print(out['reason'])
        return out
    ck = run / 'checkpoints' / f"{sel['chosen']}.actor.npz"
    s0 = run / 'checkpoints' / 'c91_0k.actor.npz'
    e1 = TR.evaluate(str(ck), X['block'], X['offset'], X['n90'], X['nreg'], workers)
    e0 = TR.evaluate(str(s0), X['block'], X['offset'], X['n90'], X['nreg'], workers)
    key = lambda r: (r['cell'], r['seed'], r['angle_deg'])
    r0 = {key(r): r for r in e0.pop('rows')}
    r1 = {key(r): r for r in e1.pop('rows')}
    pairs = [(r0[k]['outcome'], r1[k]['outcome']) for k in r0 if k in r1 and abs(k[2]) == 90 and r0[k]['outcome'] != 'excluded']
    b = sum(a != 'success' and t == 'success' for a, t in pairs)
    c = sum(a == 'success' and t != 'success' for a, t in pairs)
    p = mcnemar_one_sided(b, c)
    B1, B0 = e1['90']['both'], e0['90']['both']
    checks = {'paired_gain_significant': p < X['alpha'] and b > c,
              'stops_noninferior': B1['stop_rate'] <= B0['stop_rate'] + X['stop_tol'] + 1e-12,
              'regression_45_15_ok': all(e1[A]['both']['success_rate'] >= e0[A]['both']['success_rate'] - X['reg_success_tol'] - 1e-12 for A in ('45', '15')),
              'both_directions_ok': all(e1['90'][d]['success_rate'] >= e0['90'][d]['success_rate'] - X['side_tol'] - 1e-12 for d in ('left', 'right'))}
    out = {'block': X['block'], 'checkpoint': sel['chosen'], 'step0': e0, 'trained': e1, 'paired_90': {'n': len(pairs), 'step0_fail_trained_success': b,
           'step0_success_trained_fail': c, 'mcnemar_one_sided_p': p}, 'checks': checks, 'improvement_declared': all(checks.values()),
           'rule': __doc__.split('CONFIRM (')[1].split('OUTPUT')[0]}
    out_p.write_text(json.dumps(out, indent=1, default=float))
    print(f"C91 confirmation: {sel['chosen']} +-90 {B1['success']}/{B1['n']} vs step 0 {B0['success']}/{B0['n']}; paired {b} gained / {c} lost, "
          f"p {p:.4f}; checks {checks}; IMPROVEMENT {'DECLARED' if out['improvement_declared'] else 'NOT declared'}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['select', 'confirm'])
    ap.add_argument('--run', required=True)
    ap.add_argument('--workers', type=int, default=7)
    ap.add_argument('--results', default=None)
    ap.add_argument('--cand-root', default=None)
    ap.add_argument('--n90', type=int, default=None)
    ap.add_argument('--nreg', type=int, default=None)
    ap.add_argument('--top-k', type=int, default=None)
    a = ap.parse_args()
    over = {k: v for k, v in (('n90', a.n90), ('nreg', a.nreg), ('top_k', a.top_k)) if v is not None}
    if a.results:
        C.RESULTS = Path(a.results)
    if a.cand_root:
        C.EXP_CAND = Path(a.cand_root)
    (select if a.mode == 'select' else confirm)(Path(a.run), a.workers, over)


if __name__ == '__main__':
    main()
