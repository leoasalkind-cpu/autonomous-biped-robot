#!/usr/bin/env python3
"""turn_90_v1 checkpoint selection (SIMULATION ONLY; T90_SELECT seeds; T90_FINAL is never read). Run by run_turn90.sh after training.

    PYTHONPATH=portable .venv/bin/python experiments/turn_90_v1/t90/select_t90.py --branch P90 --run experiments/turn_90_v1/runs/P90
RULE (fixed before training; t90_settings.SELECT):
  1 shortlist   from the training gates (T90_SELECT offset 0): the top_k checkpoints by combined +-90 success (ties: fewer protective
                stops, then the earlier checkpoint), plus step 0 (the parent policy with the new controller) always.
  2 re-evaluate the shortlist on FRESH T90_SELECT pairs (offset 100, disjoint from the gate pairs): +-90 (n90 seeds x 6 cells x left /
                right) and +-45 / +-15 (nreg seeds), the same success metric, stops, clearance.
  3 eligible    +-90 protective-stop rate <= step 0's + stop_tol; +-90 clearance-radius p95 <= step 0's + clearance_tol_mm; at 45 and 15
                deg success >= step 0's - reg_success_tol and stops <= step 0's + reg_stop_tol; the worse direction's +-90 success
                >= the combined rate - side_gap.
  4 choose      the eligible checkpoint with the highest combined +-90 success (ties: fewer +-90 stops, then shorter median time to the
                qualifying 5 s hold, then the earlier checkpoint). Step 0 is eligible by construction, so a choice always exists.
OUTPUT candidates/<branch>/<branch>.json (+ the checkpoint files, copied), results/<branch>_selection.json. Refuses an existing
candidate folder (nothing is overwritten).
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t90_common as C  # noqa: E402
import t90_settings as S  # noqa: E402
import t90_train as TR  # noqa: E402


def gate_rank(g):
    b = g['90']['both']
    return (-b['success_rate'], b['stop_rate'], g['steps'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--branch', required=True, choices=sorted(S.SETTINGS))
    ap.add_argument('--run', required=True)
    ap.add_argument('--cand-root', default=str(C.EXP / 'candidates'))
    ap.add_argument('--results', default=str(C.RESULTS))
    ap.add_argument('--n90', type=int, default=S.SELECT['n90'])
    ap.add_argument('--nreg', type=int, default=S.SELECT['nreg'])
    ap.add_argument('--top-k', type=int, default=S.SELECT['top_k'])
    ap.add_argument('--workers', type=int, default=7)
    a = ap.parse_args()
    TR.integrity()
    run = Path(a.run)
    dst = Path(a.cand_root) / a.branch
    if dst.exists():
        raise SystemExit(f'{dst} exists: the {a.branch} candidate is already registered')
    assert (run / 'DONE.json').exists(), f'{run} has no DONE.json (training did not finish)'
    B = TR.Branch(a.branch)
    gates = [json.loads(l) for l in (run / 'gates.jsonl').read_text().splitlines()]
    g0 = next(g for g in gates if g['steps'] == 0)
    learned = sorted([g for g in gates if g['steps'] > 0], key=gate_rank)[:a.top_k]
    short = [g0] + learned
    Sx = S.SELECT
    assert Sx['block'] == 'T90_SELECT' and Sx['offset'] >= S.GATE['offset'] + max(S.GATE['n90'], S.GATE['nreg'])
    res = []
    for g in short:
        npz = run / 'checkpoints' / f"{g['checkpoint']}.actor.npz"
        ev = B.gate(npz, a.n90, a.nreg, a.workers, offset=Sx['offset'], block=Sx['block'])
        res.append({'checkpoint': g['checkpoint'], 'steps': g['steps'], 'gate_success_90': g['90']['both']['success_rate'], 'eval': ev})
        b = ev['90']['both']
        print(f"  {g['checkpoint']:14s} +-90 success {b['success']}/{b['n']} (L {ev['90']['left']['success']}/{ev['90']['left']['n']}, "
              f"R {ev['90']['right']['success']}/{ev['90']['right']['n']}) stops {b['stops']}  45 {ev['45']['both']['success']}/{ev['45']['both']['n']} "
              f"15 {ev['15']['both']['success']}/{ev['15']['both']['n']}  clr p95 {b['clearance_radius_p95_mm']:.0f} mm  t->hold+5s "
              f"{b['time_to_qualified_s_median']:.1f} s", flush=True)
    z = res[0]['eval']

    def why_not(e):
        out = []
        b, b0 = e['90']['both'], z['90']['both']
        if b['stop_rate'] > b0['stop_rate'] + Sx['stop_tol'] + 1e-12:
            out.append(f"+-90 stops {b['stop_rate']:.3f} > step 0 {b0['stop_rate']:.3f} + {Sx['stop_tol']}")
        if b['clearance_radius_p95_mm'] > b0['clearance_radius_p95_mm'] + Sx['clearance_tol_mm']:
            out.append(f"clearance p95 {b['clearance_radius_p95_mm']:.0f} > step 0 {b0['clearance_radius_p95_mm']:.0f} + {Sx['clearance_tol_mm']}")
        for A in ('45', '15'):
            if e[A]['both']['success_rate'] < z[A]['both']['success_rate'] - Sx['reg_success_tol'] - 1e-12:
                out.append(f"{A} deg success {e[A]['both']['success_rate']:.3f} < step 0 {z[A]['both']['success_rate']:.3f} - {Sx['reg_success_tol']}")
            if e[A]['both']['stops'] > z[A]['both']['stops'] + Sx['reg_stop_tol']:
                out.append(f"{A} deg stops {e[A]['both']['stops']} > step 0 {z[A]['both']['stops']} + {Sx['reg_stop_tol']}")
        worse = min(e['90']['left']['success_rate'], e['90']['right']['success_rate'])
        if worse < b['success_rate'] - Sx['side_gap'] - 1e-12:
            out.append(f"worse direction {worse:.3f} < combined {b['success_rate']:.3f} - {Sx['side_gap']}")
        return out
    for r in res:
        r['ineligible_because'] = why_not(r['eval'])
    elig = [r for r in res if not r['ineligible_because']]
    tq = lambda r: r['eval']['90']['both']['time_to_qualified_s_median']
    best = sorted(elig, key=lambda r: (-r['eval']['90']['both']['success_rate'], r['eval']['90']['both']['stop_rate'],
                                       tq(r) if tq(r) == tq(r) else 1e9, r['steps']))[0]
    b = best['eval']['90']['both']
    why = (f"{best['checkpoint']}: highest combined +-90 success on fresh T90_SELECT pairs among eligible checkpoints ({b['success']}/{b['n']} = "
           f"{100 * b['success_rate']:.0f} %; step 0 {z['90']['both']['success']}/{z['90']['both']['n']}), +-90 stops {b['stops']} (step 0 "
           f"{z['90']['both']['stops']}), 45 deg {best['eval']['45']['both']['success']}/{best['eval']['45']['both']['n']}, 15 deg "
           f"{best['eval']['15']['both']['success']}/{best['eval']['15']['both']['n']}.")
    dst.mkdir(parents=True)
    stem = run / 'checkpoints' / best['checkpoint']
    for ext in ('.zip', '.actor.npz', '.json'):
        shutil.copy2(str(stem) + ext, dst / (best['checkpoint'] + ext))
    spec = S.SETTINGS[a.branch]
    rec = {'candidate': a.branch, 'kind': spec['kind'], 'checkpoint': best['checkpoint'], 'policy': best['checkpoint'] + '.actor.npz',
           'source_run': str(run), 't90': spec['controller'], 'controller': 'turn_90_v1', 'parent': spec['parent'],
           'parent_checkpoint': str(TR.Branch(a.branch).parent_zip.relative_to(C.EXP)), 'why': why,
           'label': f"{a.branch} {best['checkpoint']} ({'pivot in place' if spec['kind'] == 'pivot' else 'arc R 30 cm'})",
           'sha256': {ext: C.sha(dst / (best['checkpoint'] + ext)) for ext in ('.zip', '.actor.npz')}}
    if spec['kind'] == 'arc':
        rec['radius_m'] = spec['radius_m']
    (dst / f'{a.branch}.json').write_text(json.dumps(rec, indent=1))
    out = {'branch': a.branch, 'rule': __doc__, 'shortlist': res, 'chosen': best['checkpoint'], 'why': why, 'settings': S.SELECT,
           'n90': a.n90, 'nreg': a.nreg}
    Path(a.results).mkdir(parents=True, exist_ok=True)
    (Path(a.results) / f'{a.branch}_selection.json').write_text(json.dumps(out, indent=1, default=float))
    print(f'{a.branch} = {why}')


if __name__ == '__main__':
    main()
