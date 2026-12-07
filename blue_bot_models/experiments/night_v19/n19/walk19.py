#!/usr/bin/env python3
"""Night V19 WALKING lane (SIMULATION ONLY): V13 CL clearance checkpoint_3500k (Pi v13_cl_clr_3500k, sha256 c218db63c7f0...) -> +25 % mean ankle
lift PER FOOT, less diagonal drift, better forward / backward fall resistance, gait otherwise preserved.

Built on the V16 machinery (walk_v16/v16: V16Env = V14 balance + pitch kicks + the V16 mean-ankle-lift tracker; train16 = PPO hand-off, resumable
500k checkpoints, DEV monitor); V16 code is imported, never edited. Changes for this lane (patched here, nothing else):
  TARGET     per foot: 1.25 x that foot's own baseline mean ankle lift during swing (V16 definition, completed swings), measured first on matched
             parquet-like (low grip) and mat-like (normal grip) episodes at 0.025 m/s. Graded credit q = min(1, mean / H_foot) on completed swings
             only (lands ahead, accepts weight, continued walking: V16 'completed'); capped at the target; scraping while lifted is charged.
  STRAIGHT   the V13 straight terms (straight_b: w_lat 0.5 lateral displacement from the path, w_head 0.3 heading error, separately) added to
             the parent's clearance objective.
  KICKS      V14 pitch disturbances in BOTH directions (p_forward 0.5 instead of 0.7) at random times (= random step phases).
  SPEEDS     training commands 0.025 m/s (p 0.65, the presentation condition) and 0.05 m/s.
  (unchanged: balance terms with natural lean allowed, stance slip, keep-moving, short-episode / fall charges, 1.76 kg both covers, 50 Hz,
  servo / bus model, action limits, zero sim-only lift, every protective stop.)

    .venv/bin/python experiments/night_v19/n19/walk19.py baseline --workers 2
    .venv/bin/python experiments/night_v19/n19/walk19.py setup --run w19_20261206
    .venv/bin/python experiments/night_v19/n19/walk19.py train --run w19_20261206 --until 6000000 --n-envs 3
    .venv/bin/python experiments/night_v19/n19/walk19.py eval --zip <checkpoint.zip> --name <label> --block DEV|FINAL
"""
import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
PKG = EXP.parents[1]
V16DIR = PKG / 'experiments' / 'walk_v16' / 'v16'
for p in (str(V16DIR), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import numpy as np  # noqa: E402

import common16 as C16  # noqa: E402

RESULTS = EXP / 'results'
RUNS = EXP / 'runs'
V16RUN = PKG / 'experiments' / 'walk_v16' / 'runs' / 'v16_20261204'
PARENT_STEM = 'experiments/walk_v13/runs/v13_20261203/CL_clearance/checkpoints/checkpoint_3500k'
PARENT_SHA = 'c218db63c7f07fe94315362b876dc9f16997e0c9dfa05dfffe54affacbec2644'
STR_STEM = 'experiments/walk_v13/runs/v13_20261203/CL_straight/checkpoints/checkpoint_4000k'
LANE = 'C_L125'
SEEDS = {'BASE': 25150000, 'DEV': 25160000, 'FINAL': 25760000}
SPEEDS = (0.025, 0.05)
GRIPS = {'parquet': 'low', 'mat': 'normal'}
STRAIGHT = {'w_lat': 0.5, 'w_head': 0.3, 'xt_free_m': 0.003, 'head_free_deg': 1.5}


# ------------------------------------------------------------------ config / calibration
def base_cfg(parent_stem=PARENT_STEM, lane=LANE, feet=None, label='V13 CL clearance checkpoint_3500k'):
    c = copy.deepcopy(C16.load_config(V16RUN / 'config_used.json'))
    c['_doc_v19'] = 'Night V19 walking lane: V16 config with parent C = ' + label + ', per-foot target 1.25 x baseline, straight terms, kicks both ways.'
    c['parents']['C'] = {'parent_stem': parent_stem, 'zip_sha256': C16.sha(PKG / (parent_stem + '.zip')), 'label': label, 'short': 'V13 CLclr',
                         'objective': 'clearance', 'v14lane': 'B_clearance'}
    L = copy.deepcopy(c['lanes']['B_4cm'])
    L.update({'parent': 'C', 'parent_stem': parent_stem, 'zip_sha256': c['parents']['C']['zip_sha256'], 'label': f'{label} -> 1.25 x baseline ankle lift per foot',
              'parent_label': label})
    L.pop('conditional', None)
    if feet:
        L['target_m'] = float(np.mean(feet))
        c['lift']['target_feet'] = [float(feet[0]), float(feet[1])]
    c['lanes'][lane] = L
    c['order'] = [lane]
    c['push']['train']['p_forward'] = 0.5
    c['v19'] = {'straight_b': STRAIGHT, 'speeds': list(SPEEDS), 'p_primary': 0.65}
    return c


def patch():
    """per-foot targets, straight terms, two training speeds (applied in every process that builds a V16Env)."""
    import env_v16 as EV
    if getattr(EV, '_v19', False):
        return
    EV._v19 = True
    orig_res, orig_init = EV.V16Env._resolve, EV.V16Env.__init__

    def _resolve(self, rec, cont):
        tf = self.Lc.get('target_feet')
        if not tf:
            return orig_res(self, rec, cont)
        h0 = self.H16
        self.H16 = float(tf[rec['foot']])
        try:
            return orig_res(self, rec, cont)
        finally:
            self.H16 = h0

    def __init__(self, cfg_d, overrides=None):
        v19 = cfg_d['robust']['v10'].get('v19')
        if v19 and cfg_d['robust']['v10']['v16'].get('lane'):
            cfg_d['robust']['v10']['v11']['straight_b'].update(v19['straight_b'])
        orig_init(self, cfg_d, overrides)
        if v19 and self.lane16:
            self.set_speed_ladder([s for s in v19['speeds'] if abs(s - 0.025) > 1e-9], v19['p_primary'])
    EV.V16Env._resolve = _resolve
    EV.V16Env.__init__ = __init__
    orig_cfg = C16.cfg_d_for

    def cfg_d_for(cfg, who, cal, training=True, seconds=None, scorer_lane=None):
        d = orig_cfg(cfg, who, cal, training=training, seconds=seconds, scorer_lane=scorer_lane)
        if cfg.get('v19') and scorer_lane:
            d['robust']['v10']['v19'] = copy.deepcopy(cfg['v19'])
        return d
    C16.cfg_d_for = cfg_d_for


# ------------------------------------------------------------------ evaluation
def run(task):
    patch()
    import eval16 as E16
    env, cfg = E16._env(task['who'], task['cfg'], task['cal'])
    cls = type(env).set_cmd
    env.set_cmd = lambda v, _e=env: cls(_e, task['cmd'])
    try:
        row = E16.run(task)
    finally:
        del env.set_cmd
    tr = row.get('track') or []
    t_ramp = task['cmd'] / 0.01 + 1.0
    after = [p for p in tr if p[0] >= t_ramp]
    row['speed_after_ramp_mps'] = (after[-1][1] - after[0][1]) / max(after[-1][0] - after[0][0], 1e-9) if len(after) >= 2 else None
    row['lat_end_m'] = tr[-1][2] if tr else None
    row['lat_abs_max_m'] = max(abs(p[2]) for p in tr) if tr else None
    row['head_abs_mean_deg'] = float(np.mean([abs(p[3]) for p in tr])) if tr else None
    row['cmd'], row['surface'] = task['cmd'], task['surface']
    row.pop('pitch_trace', None)
    return row


def tasks(zips, block, n_seeds, cfg_path, cal_path, speeds=SPEEDS, pushes=None):
    T = []
    for name, z in zips.items():
        for surf, grip in GRIPS.items():
            for cmd in speeds:
                for i in range(n_seeds):
                    s = SEEDS[block] + i
                    for pl in ('v7_shell', 'v7_cad'):
                        for cn, spec in (pushes or {'none': None}).items():
                            T.append({'name': name, 'zip': z, 'who': 'C', 'target_m': None, 'placement': pl, 'seed': s, 'grip': grip, 'surface': surf,
                                      'mu': float(np.random.default_rng([s, 161, ('low', 'normal').index(grip)]).uniform(*{'low': (0.4, 0.5), 'normal': (0.725, 1.2)}[grip])),
                                      'push': spec, 'set': block, 'cond': cn, 'cfg': str(cfg_path), 'cal': str(cal_path), 'cmd': cmd})
    return T


def summarize(rows):
    out = {}
    keys = sorted({(r['name'], r['surface'], r['cmd'], r.get('cond', 'none')) for r in rows})
    for k in keys:
        R = [r for r in rows if (r['name'], r['surface'], r['cmd'], r.get('cond', 'none')) == k]
        comp = [r for r in R if not r.get('stopped')]
        f = lambda key: _mean([r.get(key) for r in R])   # noqa: E731
        out['|'.join(map(str, k))] = {
            'n': len(R), 'completed': len(comp), 'completed_ci': C16.C14.wilson(len(comp), len(R)),
            'falls_or_stops': {s: sum(1 for r in R if r.get('stop') == s) for s in sorted({r.get('stop') for r in R if r.get('stop')})},
            'travel_m': f('travel_m'), 'speed_after_ramp_mps': f('speed_after_ramp_mps'), 'lat_abs_max_m': f('lat_abs_max_m'), 'lat_end_m': f('lat_end_m'),
            'head_abs_mean_deg': f('head_abs_mean_deg'), 'lift_mean_L_m': f('lift_mean_L'), 'lift_mean_R_m': f('lift_mean_R'),
            'lift_peak_L_m': f('lift_peak_L'), 'lift_peak_R_m': f('lift_peak_R'), 'toe_clear_peak_L_m': f('toe_peak_L'), 'toe_clear_peak_R_m': f('toe_peak_R'),
            'completed_swing_share': f('completed_share'), 'scrape_swings': f('scrape_swings'), 'pitch_max_deg': f('pitch_max_deg'),
            'recovered': sum(int(r.get('recovered') or 0) for r in R), 'kicks': sum(int(r.get('kicks_fwd') or 0) for r in R)}
    return out


def _mean(a):
    a = [x for x in a if x is not None and isinstance(x, (int, float)) and math.isfinite(x)]
    return float(np.mean(a)) if a else None


def pool_map(T, workers):
    import multiprocessing as mp
    if workers <= 1:
        return [run(t) for t in T]
    with mp.get_context('spawn').Pool(workers, maxtasksperchild=30) as p:
        return p.map(run, T, chunksize=1)


# ------------------------------------------------------------------ commands
def cmd_baseline(a):
    RESULTS.mkdir(parents=True, exist_ok=True)
    cfg = base_cfg()
    cfgp = RESULTS / 'walk19_base_config.json'
    cfgp.write_text(json.dumps(cfg, indent=1))
    cal = json.loads((V16RUN / 'calibration.json').read_text())
    cal['parents']['C'] = copy.deepcopy(cal['parents']['B'])            # provisional (replaced from this measurement below)
    calp = RESULTS / 'walk19_base_calibration.json'
    calp.write_text(json.dumps(cal, indent=1))
    t0 = time.time()
    T = tasks({'parent_V13CLclr': PARENT_STEM_ABS()}, 'BASE', a.seeds, cfgp, calp)
    rows = pool_map(T, a.workers)
    S = summarize(rows)
    # per-foot baseline lift (completed swings, both surfaces, 0.025 m/s = the presentation condition) -> targets
    R = [r for r in rows if abs(r['cmd'] - 0.025) < 1e-9 and not r.get('stopped')]
    L = [r['sum_mean_L'] for r in R]
    nL = [r['n_done16_L'] for r in R]
    Rr = [r['sum_mean_R'] for r in R]
    nR = [r['n_done16_R'] for r in R]
    base = [sum(L) / max(sum(nL), 1), sum(Rr) / max(sum(nR), 1)]
    tgt = [1.25 * base[0], 1.25 * base[1]]
    pitch = [r.get('pitch_max_deg') for r in R if r.get('pitch_max_deg') is not None]
    v_ss = _mean([r['speed_after_ramp_mps'] for r in R])
    calC = copy.deepcopy(cal['parents']['B'])
    calC.update({'v_ss': v_ss, 'v_ss_0p025': v_ss, 'n': len(R), 'source': 'walk19 baseline (0.025 m/s, both surfaces, both placements)'})
    out = {'parent': PARENT_STEM + '.zip', 'parent_sha256': PARENT_SHA, 'baseline_lift_mean_m': {'L': base[0], 'R': base[1]},
           'target_m': {'L': tgt[0], 'R': tgt[1]}, 'rule': 'target = 1.25 x each foot\'s own baseline mean ankle lift (V16 definition, completed swings, 0.025 m/s, '
           'parquet-like + mat-like)', 'summary': S, 'calibration_C': calC, 'pitch_max_med_deg': float(np.median(pitch)) if pitch else None,
           'wall_s': round(time.time() - t0, 1), 'per_episode_wall_s': round((time.time() - t0) * a.workers / max(len(T), 1), 2),
           'note': 'toe_clear_peak = lowest foot-geometry point above the floor, peak per swing (a different quantity from the old toe-clearance figures)'}
    (RESULTS / 'walk19_baseline.json').write_text(json.dumps(out, indent=1, default=float))
    (RESULTS / 'walk19_baseline_rows.json').write_text(json.dumps(rows, default=float))
    print(json.dumps({k: out[k] for k in ('baseline_lift_mean_m', 'target_m', 'wall_s', 'per_episode_wall_s')}, indent=1))
    for k, v in S.items():
        print(k, {x: (round(y, 4) if isinstance(y, float) else y) for x, y in v.items() if x in ('n', 'completed', 'travel_m', 'speed_after_ramp_mps', 'lat_abs_max_m',
                                                                                                 'head_abs_mean_deg', 'lift_mean_L_m', 'lift_mean_R_m', 'toe_clear_peak_L_m', 'toe_clear_peak_R_m', 'falls_or_stops')})


def PARENT_STEM_ABS():
    return str(PKG / (PARENT_STEM + '.zip'))


def cmd_setup(a):
    B = json.loads((RESULTS / 'walk19_baseline.json').read_text())
    feet = [B['target_m']['L'], B['target_m']['R']]
    cfg = base_cfg(feet=feet)
    cfg['train']['n_envs'] = a.n_envs
    root = RUNS / a.run
    root.mkdir(parents=True, exist_ok=True)
    (root / 'config_used.json').write_text(json.dumps(cfg, indent=1))
    cal = json.loads((RESULTS / 'walk19_base_calibration.json').read_text())
    cal['parents']['C'] = B['calibration_C']
    (root / 'calibration.json').write_text(json.dumps(cal, indent=1))
    print(f'setup {root}: per-foot targets L {feet[0] * 1000:.1f} mm R {feet[1] * 1000:.1f} mm')


def cmd_train(a):
    patch()
    import train16 as T16
    T16.C16.RUNS = RUNS
    sys.argv = ['train16.py', '--run', a.run, '--name', LANE, '--until', str(a.until), '--n-envs', str(a.n_envs), '--workers', str(a.workers),
                '--monitor-seeds', str(a.monitor_seeds)]
    T16.main()


def cmd_eval(a):
    root = RUNS / a.run
    T = tasks({a.name: a.zip}, a.block, a.seeds, root / 'config_used.json', root / 'calibration.json')
    rows = pool_map(T, a.workers)
    S = summarize(rows)
    out = Path(a.out) if a.out else RESULTS / f'walk19_eval_{a.name}_{a.block}.json'
    out.write_text(json.dumps({'summary': S, 'zip': a.zip, 'block': a.block}, indent=1, default=float))
    (out.with_suffix('.rows.json')).write_text(json.dumps(rows, default=float))
    print(out)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    b = sp.add_parser('baseline')
    b.add_argument('--seeds', type=int, default=8)
    b.add_argument('--workers', type=int, default=2)
    s = sp.add_parser('setup')
    s.add_argument('--run', required=True)
    s.add_argument('--n-envs', type=int, default=3)
    t = sp.add_parser('train')
    t.add_argument('--run', required=True)
    t.add_argument('--until', type=int, required=True)
    t.add_argument('--n-envs', type=int, default=3)
    t.add_argument('--workers', type=int, default=1)
    t.add_argument('--monitor-seeds', type=int, default=4)
    e = sp.add_parser('eval')
    e.add_argument('--run', default='w19_20261206')
    e.add_argument('--zip', required=True)
    e.add_argument('--name', required=True)
    e.add_argument('--block', default='DEV')
    e.add_argument('--seeds', type=int, default=8)
    e.add_argument('--workers', type=int, default=2)
    e.add_argument('--out')
    a = ap.parse_args()
    {'baseline': cmd_baseline, 'setup': cmd_setup, 'train': cmd_train, 'eval': cmd_eval}[a.cmd](a)


if __name__ == '__main__':
    main()
