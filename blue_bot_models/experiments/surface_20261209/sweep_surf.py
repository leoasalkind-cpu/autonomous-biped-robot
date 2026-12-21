#!/usr/bin/env python3
"""Parent sweep (v19_sess_w6000k, 1.839 kg, full V19 session per walk) over surf.SWEEP on DEV seeds 29100000.. (12 seeds x 2 placements),
then the training ranges by the rules below (fixed before the sweep ran). Writes results/sweep_rows.json, results/sweep_summary.json,
results/contact_inspection.json and results/surface_ranges.json. All values are ESTIMATES in simulator units (mu dimensionless; torsion m;
solref timeconst s; solimp width m; margin m).

Rules (success = 10 s walk with no stop and no stall):
  saturation  sliding friction alone "stops changing" the parent when slide_2.0 vs slide_1.6 differ by < 2/24 successes and < 5 % median
              distance -> recorded; pivot and pile conditions then define the harder ranges (not a higher mu)
  medium      the sliding-only condition with the highest mu whose success is >= 70 %, CAPPED at slide_1.2 (moderate grip); range parquet-top .. that mu
              (+ mild torsion 0.005-0.01 m at condim 4 in 30 % of medium episodes); if the parent already drops below 70 % at slide_0.8, mu 0.5-0.85
  high        the first condition (order: sliding beyond medium, pivot_*, mat_soft_a, mat_soft_b, mat_soft_c) with a REPEATABLE progress loss: success < 50 %
              or median distance < 60 % of parquet (fallback mat_soft_c); range = its mu +-0.15, condim 4, torsion 0.5x-1x of its value (at least
              0.01-0.03 m: the planted foot resists pivoting), softness from the default up to its value
  rug         rug_* conditions where the parent stalls (>= 25 %) or drags / catches its toes (>= 1 dragged step per walk); range = rug_soft .. the
              most severe of them (pile margin 0 .. its margin, softness, torsion); evaluation rug = rug_pile3 if it qualifies; none -> up to rug_pile6
  mixes       medium: 40 % parquet, 60 % medium.  high: 30 % parquet, 20 % medium, 50 % high.  rug: 30 % parquet, 15 % medium, 15 % high, 40 % rug.
  evaluation  parquet; medium = the medium top condition; high = the high condition; rug = rug_pile3 (or the first qualifying rug condition)."""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import surf as S  # noqa: E402

SEED0 = 29100000
N_SEEDS = 12
WORKERS = 9


def inspect_contacts():
    import evalc as E
    import mujoco
    env = E._env19()
    e, m = env.env, env.env.model
    out = {'opt': {'cone': int(m.opt.cone), 'impratio': float(m.opt.impratio), 'timestep_s': float(m.opt.timestep), 'noslip_iterations': int(m.opt.noslip_iterations)},
           'geoms': {}, 'surfaces_before': {'parquet_mu': [0.4, 0.5], 'mat_mu': [0.725, 1.2], 'training_mu': [0.5, 1.2]},
           'note': 'condim 3 = sliding friction only; torsional (m) and rolling coefficients are inactive at condim 3. Contact uses the larger coefficient of the pair.'}
    for g in S.geoms(e):
        n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g)
        out['geoms'][n] = {'condim': int(m.geom_condim[g]), 'friction (slide, torsion m, roll m)': m.geom_friction[g].tolist(),
                           'solref (timeconst s, damping ratio)': m.geom_solref[g].tolist(), 'solimp (dmin, dmax, width m, mid, power)': m.geom_solimp[g].tolist(),
                           'margin_m': float(m.geom_margin[g])}
    (S.RES / 'contact_inspection.json').write_text(json.dumps(out, indent=1) + '\n')


def summarize(rows):
    out = {}
    for sp in S.SWEEP:
        R = [r for r in rows if r['surface'] == sp['name']]
        walk_fail = [r for r in R if r['stop'] and r['stop_t'] <= 10.02]
        stalls = [r for r in R if r['stall']]
        succ = len(R) - len(walk_fail) - len(stalls)
        d = sorted(r['dist_m'] for r in R)
        sc = [sum(r['surf']['scuff_events'].values()) for r in R]
        out[sp['name']] = {'spec': sp, 'n': len(R), 'success': succ, 'falls': sum(1 for r in walk_fail if r['stop'] in ('fell', 'broke')),
                           'watchdog': sum(1 for r in walk_fail if r['stop'] not in ('fell', 'broke')), 'stalls': len(stalls),
                           'dist_med': d[len(d) // 2] if d else None, 'scuffs_per_walk': sum(sc) / max(len(sc), 1),
                           'early_stop_2s': sum(1 for r in walk_fail if r['stop_t'] <= 2.0)}
    return out


def choose(Sm):
    P = Sm['parquet']
    d0 = P['dist_med']
    n = P['n']
    notes = []
    sat = (abs(Sm['slide_2.0']['success'] - Sm['slide_1.6']['success']) < 2 and
           abs((Sm['slide_2.0']['dist_med'] or 0) - (Sm['slide_1.6']['dist_med'] or 0)) < 0.05 * d0)
    notes.append(f"sliding saturation (slide_1.6 vs slide_2.0): {'YES - pivot / pile define the harder ranges' if sat else 'no'}")
    slides = [k for k in ('slide_0.8', 'slide_1.2', 'slide_1.6', 'slide_2.0')]
    ok = [k for k in slides[:2] if Sm[k]['success'] >= 0.7 * n]                      # capped at slide_1.2 (moderate grip)
    med_top = ok[-1] if ok and ok[0] == 'slide_0.8' else None
    med_hi = Sm[med_top]['spec']['mu'][1] if med_top else 0.85
    notes.append(f"medium top: {med_top or 'none >= 70 % (fallback mu 0.85)'}")
    order = [k for k in slides if Sm[k]['spec']['mu'][0] > med_hi] + [k for k in Sm if k.startswith('pivot_')] + ['mat_soft_a', 'mat_soft_b', 'mat_soft_c']
    high = next((k for k in order if Sm[k]['success'] < 0.5 * n or (Sm[k]['dist_med'] or 0) < 0.6 * d0), None)
    if high is None:
        high = 'mat_soft_c'
        notes.append('no condition produced a repeatable progress loss; high = the softest mat, mat_soft_c')
    hs = Sm[high]['spec']
    t_hi = max(hs['torsion'], 0.03) if hs['condim'] == 4 else 0.03
    t_lo = max(0.5 * t_hi, 0.01)
    rugs = [k for k in Sm if k.startswith('rug_')]
    Q = [k for k in rugs if Sm[k]['stalls'] >= 0.25 * n or Sm[k]['scuffs_per_walk'] >= 1.0]       # parent stalls or drags / catches its toes
    if not Q:
        Q = ['rug_pile6']
        notes.append('no rug condition stalled the parent or caught its toes; rug range up to rug_pile6')
    rug_top = Q[-1]                                                                              # the most severe qualifying (sweep order)
    rug_eval = 'rug_pile3' if 'rug_pile3' in Q else Q[0]
    notes.append(f'rug conditions that stall the parent or catch its toes: {Q}')
    rs = Sm[rug_top]['spec']
    lo = lambda v, f=0.5: round(v * f, 4)  # noqa: E731
    R = {
        'medium': {'name': 'medium', 'mu': [0.5, round(med_hi, 3)], 'condim': 3, 'torsion': 0.005, 'solref_t': 0.02, 'solimp_w': 0.001, 'margin': 0.0},
        'medium_pivot': {'name': 'medium', 'mu': [0.5, round(med_hi, 3)], 'condim': 4, 'torsion': [0.005, 0.01], 'solref_t': 0.02, 'solimp_w': 0.001, 'margin': 0.0},
        'high': {'name': 'high', 'mu': [round(hs['mu'][0] - 0.15, 3), round(hs['mu'][1] + 0.15, 3)], 'condim': 4, 'torsion': [t_lo, t_hi],
                 'solref_t': [0.02, max(hs['solref_t'], 0.02)], 'solimp_w': [0.001, max(hs['solimp_w'], 0.001)], 'margin': 0.0},
        'rug': {'name': 'rug', 'mu': [1.5, max(rs['mu'][1], 1.65)], 'condim': 4, 'torsion': [0.02, max(rs['torsion'], 0.03)], 'solref_t': [0.03, max(rs['solref_t'], 0.05)],
                'solimp_w': [0.002, max(rs['solimp_w'], 0.004)], 'margin': [0.0, rs['margin']]},
        'parquet': {'name': 'parquet', 'mu': [0.4, 0.5], 'condim': 3, 'torsion': 0.005, 'solref_t': 0.02, 'solimp_w': 0.001, 'margin': 0.0},
    }
    mix = {'v19_grip_medium': [[0.40, R['parquet']], [0.42, R['medium']], [0.18, R['medium_pivot']]],
           'v19_grip_high': [[0.30, R['parquet']], [0.20, R['medium']], [0.50, R['high']]],
           'v19_grip_rug': [[0.30, R['parquet']], [0.15, R['medium']], [0.15, R['high']], [0.40, R['rug']]]}
    ev = {'parquet': S.PARQUET, 'medium': S.spec('medium', (round(med_hi - 0.1, 3), round(med_hi, 3))), 'high': dict(hs, name='high'),
          'rug': dict(Sm[rug_eval]['spec'], name='rug')}
    if ev['high']['condim'] == 3:                                          # the high evaluation includes pivot resistance
        ev['high'] = dict(ev['high'], condim=4, torsion=t_hi)
    return {'choice': {'medium_top': med_top, 'high_condition': high, 'rug_top': rug_top, 'rug_eval': rug_eval, 'sliding_saturation': sat}, 'notes': notes,
            'ranges': R, 'train_mix': mix, 'eval_surfaces': ev, 'units': 'mu dimensionless; torsion m; solref_t s; solimp_w m; margin m (pile height); ALL ESTIMATES'}


def main(report_only=False):
    import evalc as E
    S.RES.mkdir(exist_ok=True)
    inspect_contacts()
    tasks = [{'label': S.PARENT_LABEL, 'zip': str(S.PARENT) + '.zip', 'family': 'v19', 'seed': SEED0 + i, 'surface': sp['name'], 'placement': pl,
              'cond': 'nominal', 'set': 'SWEEP', 'mass': '1.839', 'surf': sp} for sp in S.SWEEP for pl in E.PLACEMENTS for i in range(N_SEEDS)]
    import multiprocessing as mp
    rows = []
    t0 = time.time()
    with mp.get_context('spawn').Pool(WORKERS, maxtasksperchild=40) as p:
        for i, r in enumerate(p.imap_unordered(S.run_surf, tasks, chunksize=1)):
            rows.append(r)
            if (i + 1) % 48 == 0:
                print(f'{time.strftime("%H:%M:%S")} sweep {i + 1}/{len(tasks)}', flush=True)
    (S.RES / 'sweep_rows.json').write_text(E.dumps(rows))
    Sm = summarize(rows)
    (S.RES / 'sweep_summary.json').write_text(json.dumps(Sm, indent=1, default=float) + '\n')
    ch = choose(Sm)
    ch['sweep_s'] = time.time() - t0
    (S.RES / 'surface_ranges.json').write_text(json.dumps(ch, indent=1, default=float) + '\n')
    for k, v in Sm.items():
        print(f"{k:18} success {v['success']}/{v['n']} stalls {v['stalls']} falls {v['falls']} watchdog {v['watchdog']} dist {v['dist_med']:.3f} scuffs/walk {v['scuffs_per_walk']:.2f}")
    print(json.dumps(ch['choice']), ch['notes'])


if __name__ == '__main__':
    main()
