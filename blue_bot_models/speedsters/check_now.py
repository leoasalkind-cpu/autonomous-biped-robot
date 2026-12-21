#!/usr/bin/env python3
"""Quick review check between windows (SIMULATION ONLY): newest checkpoint of each lineage (or given stems) in the same Pi harness as the
windows, on spare seeds (80300000+ by default; never the window / final seeds). -> results/check_<tag>.json + a printed table.
    check_now.py --tag 1h [--n-rug 8 --n-par 4 --n-fric 4] [--workers 3] [--stem name=path ...] [--parent]"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--n-rug', type=int, default=8)
    ap.add_argument('--n-par', type=int, default=4)
    ap.add_argument('--n-fric', type=int, default=4)
    ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--seed', type=int, default=80300000)
    ap.add_argument('--stem', action='append', default=[])
    ap.add_argument('--parent', action='store_true')
    a = ap.parse_args()
    sys.argv = [sys.argv[0]]
    import orchestrate_speed as O
    models = {}
    for s in a.stem:
        k, v = s.split('=', 1)
        models[k] = v
    if not a.stem:
        for arm in ('v80', 'v100'):
            st = O.latest_ckpt(arm)
            if st:
                models[f'{arm.upper()} {Path(st).name}'] = st
    if a.parent:
        models[O.PARENT_NM] = str(O.V.START)
    sets = [('rug', 30.0, a.n_rug, 'nominal', None), ('parquet', 30.0, a.n_par, 'nominal', None), ('fric8', 30.0, a.n_fric, 'nominal', None)]
    res = O.evaluate(models, a.seed, sets, str(HERE / 'results' / f'check_{a.tag}.jsonl'), a.workers)
    out = {'at': time.strftime('%Y-%m-%d %H:%M:%S'), 'models': models, 'res': res}
    (HERE / 'results' / f'check_{a.tag}.json').write_text(json.dumps(out, indent=1, default=float))
    for nm, s in res.items():
        if not s:
            print(nm, 'no result')
            continue
        x = s['all']
        F = x['feet']
        print(f"{nm}: good {x['good']:.2f} falls {x['fall_share']:.2f} cm/s {x['speed_cm_s']:.2f} (rug {(s['by'].get('rug|30s') or {}).get('speed_cm_s', 0):.2f}) "
              f"pitch {x['p_mean']:.2f} sd {x['p_std']:.2f} between {x['p_between_sd']:.2f} in9-11 {x['p_in1']:.2f} min/max {x['p_min']:.1f}/{x['p_max']:.1f} "
              f"lift {F[0]['lift_mean']:.2f}/{F[1]['lift_mean']:.2f} apex {F[0]['apex_mean']:.2f}/{F[1]['apex_mean']:.2f} step {x['step_mm']:.1f} "
              f"flight {x['flight_share']:.3f} stops {x['stops']}", flush=True)


if __name__ == '__main__':
    main()
