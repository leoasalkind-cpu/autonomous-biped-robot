#!/usr/bin/env python3
"""V126 wrap-up (MAC ONLY, SIMULATION + EXPORT; nothing is sent to the Pi), 12-18.
After the orchestrator's stage 2 (results/stage2.done; evaluations at each checkpoint's TRAINED governor lead, eval_v125 --gov own):
  1. per friction arm: the best checkpoint at its own friction, by the stage-1 rule (score 0.6 x healthy full share + 0.4 x weak full
     share, among checkpoints whose median end speed (healthy) >= 0.40 m/s sim; reliability first), plus its final;
     the 4 finals and the parent at all 4 frictions -> results/stage2_selection.md + .json;
  2. exports (pi_v126/export_v126.py): the V125 pick, both V125 finals, every V126 final and every per-arm best;
  3. pi_v126/test_v126_vs_sim.py for each exported walker (parallel) -> results/parity_v126/<walker>.txt;
  4. pi_v126/build_package_v126.py (Desktop/BlueBot_V126_friction_20261218 unless V126_PKG_DIR is set).
    wrapup_v126.py [--select-only] [--no-package]"""
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = str(HERE.parent.parent / '.venv' / 'bin' / 'python')
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
FRIC = [('v126_fric1', 1.0), ('v126_fric1p5', 1.5), ('v126_fric2', 2.0), ('v126_fric2p5', 2.5)]
V_FLOOR = 0.40
E = HERE / 'results' / 'eval'
V125 = ['runs/v125_stable/checkpoints/v125_stable_34000k', 'runs/v125_stable/checkpoints/v125_stable_final_48752k',
        'runs/v125_run60/checkpoints/v125_run60_final_47723k']


def summ(tag):
    d = json.loads((E / f'{tag}.json').read_text())
    return {s['stem']: s for s in d['summary']}, d.get('gov', 'default (lead 0.06)')


def select():
    out, md = {}, ['# V126 stage 2: per-arm selection (each checkpoint at its own friction and its trained governor lead)', '',
                   f'Rule (as stage 1): score = 0.6 x healthy full share + 0.4 x weak full share, among checkpoints with median end speed '
                   f'(healthy) >= {V_FLOOR} m/s sim; reliability first.', '']
    for run, mu in FRIC:
        H, gh = summ(f'{run}_own_mu_n96')
        W, gw = summ(f'{run}_own_mu_weak_n48')
        rows = []
        for stem, h in H.items():
            w = W[stem]
            rows.append({'stem': stem, 'h': h['full'], 'hn': h['n'], 'w': w['full'], 'wn': w['n'], 'score': 0.6 * h['full_share'] + 0.4 * w['full_share'],
                         'v_end': h['v_end_med'], 'v_end_w': w['v_end_med'], 'first2s': h['falls_first_2s'], 'stops': h['stops'],
                         'drift': h['drift_med_cm_per_m'], 'lead': h.get('gov_lead')})
        ok = [r for r in rows if r['v_end'] == r['v_end'] and r['v_end'] >= V_FLOOR]
        best = max(ok, key=lambda r: r['score']) if ok else None
        fin = [r for r in rows if '_final_' in r['stem']]
        out[run] = {'mu': mu, 'best': best, 'final': fin[0] if fin else None, 'rows': rows, 'gov': [gh, gw]}
        md += [f'## {run} (mu {mu}; eval gov: {gh})', '', '| Checkpoint | Lead | Healthy | Weak | Score | Falls < 2 s | End speed (h / w) | Drift | Stops (healthy) |',
               '|---|---|---|---|---|---|---|---|---|']
        key = lambda r: (int(r['stem'].split('_')[-1][:-1]))   # noqa: E731
        for r in sorted(rows, key=key):
            tag = ' **best**' if best and r['stem'] == best['stem'] else ''
            md.append(f"| `{r['stem']}`{tag} | {r['lead']} | {r['h']}/{r['hn']} | {r['w']}/{r['wn']} | {r['score']:.3f} | {r['first2s']} | "
                      f"{r['v_end']:.3f} / {r['v_end_w']:.3f} | {r['drift']:.1f} cm/m | {r['stops']} |")
        md.append('')
    md += ['## Finals and parent at all four frictions (healthy, n 96)', '', '| Checkpoint | mu 1.0 | mu 1.5 | mu 2.0 | mu 2.5 |', '|---|---|---|---|---|']
    cross = {}
    for _, mu in FRIC:
        S, _ = summ(f'v126_finals_mu{mu}_n96')
        for stem, s in S.items():
            cross.setdefault(stem, {})[mu] = s
    for stem, d in cross.items():
        md.append(f'| `{stem}` | ' + ' | '.join(f"{d[mu]['full']}/96, {d[mu]['v_end_med']:.3f}" if mu in d else '-' for _, mu in FRIC) + ' |')
    md.append('')
    (HERE / 'results' / 'stage2_selection.md').write_text('\n'.join(md))
    (HERE / 'results' / 'stage2_selection.json').write_text(json.dumps({'arms': out, 'cross': cross}, indent=1, default=float))
    print('\n'.join(md))
    return out


def main():
    sel = select()
    if '--select-only' in sys.argv:
        return
    stems = list(V125)
    for run, _ in FRIC:
        for k in ('final', 'best'):
            r = sel[run][k]
            if r:
                s = f'runs/{run}/checkpoints/{r["stem"]}'
                if s not in stems:
                    stems.append(s)
    print('export:', stems, flush=True)
    subprocess.run([PY, 'pi_v126/export_v126.py', *stems], cwd=HERE, env=ENV, check=True)
    (HERE / 'results' / 'parity_v126').mkdir(parents=True, exist_ok=True)

    def parity(stem):
        w = Path(stem).name
        p = subprocess.run([PY, 'pi_v126/test_v126_vs_sim.py', w, '--seconds', '8'], cwd=HERE, env=ENV, capture_output=True, text=True)
        (HERE / 'results' / 'parity_v126' / f'{w}.txt').write_text(p.stdout + p.stderr)
        last = (p.stdout.strip().splitlines() or ['(no output)'])[-1]
        return w, p.returncode, last
    with ThreadPoolExecutor(5) as ex:
        res = list(ex.map(parity, stems))
    for w, rc, last in res:
        print(f'parity {w}: rc {rc} | {last}', flush=True)
    if any(rc for _, rc, _ in res):
        raise SystemExit('parity FAILED for at least one walker: no package built')
    if '--no-package' not in sys.argv:
        subprocess.run([PY, 'pi_v126/build_package_v126.py'], cwd=HERE, env=ENV, check=True)


if __name__ == '__main__':
    main()
