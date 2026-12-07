#!/usr/bin/env python3
"""Forward-pitch allowance study (EVALUATION ONLY, simulation). The deployed Pi limits and every V11 training / reference evaluation keep
the 15.0 deg total-tilt stop; nothing here changes them.

    .venv/bin/python experiments/walk_v11/v11/v11_lean.py --run <tag> --policies parent=<stem> C1=<stem> ... --out DIR [--seeds 20]

Each LEAN episode (seed x 2 mass placements x low / normal grips, 20 s Pi profile, paired across policies) runs ONCE with the env's
total-tilt stop removed (the gyro 3 rad/s and heading 20 deg stops, falls and 3 BW breaks stay). Every crossing of the reference limit
(total tilt > 15 deg, absolute, as the Pi measures it) is an EVENT, classified at that tick:
  SETTLING  forward-dominant tilt, the swing foot landed (alternating, load-bearing, ahead of its own hip and of the other foot) within
            settle_window_s, and the pitch rate is falling (mean of the last 2 ticks <= the 2 before, or <= 0)
  GROWING   anything else forward-dominant: 'toe catch' if a swing foot touched the floor after its peak within 0.1 s, else 'lunge'
  SIDEWAYS  roll-dominant tilt
then FOLLOWED for follow_s on the unstopped trajectory, separately for each forward-only allowance X (forward pitch-dominant tilt may
reach X; roll-dominant or backward tilt still stops at 15 deg):
  STEP  another alternating load-bearing touchdown ahead of the own hip, and total tilt back under 15 deg      (controlled recovery)
  FALL  the env's fall / break, total tilt > fall_deg, or centre-of-mass height < fall_height_frac x its start
  SIDE  roll-dominant tilt beyond 15 deg first                                                                 (sideways tip)
  STOP  the allowance X exceeded forward, backward tilt > 15, or the gyro / heading stop                       (emergency stop)
  NONE  none of these within follow_s
Also per policy and allowance: share of episodes that complete the 20 s walk, and travel. The reference outcome at 15 deg is a STOP at
every event by definition. Offline: this shows what happens after the cutoff in simulation only.
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common11 as C11  # noqa: E402
import v11_eval as VE  # noqa: E402

_E = {}


def _env(parent_stem, seconds, cfg_path):
    k = (parent_stem, seconds)
    if k not in _E:
        import torch as th
        th.set_num_threads(1)
        from env_v11 import V11Env
        cfg = C11.load_config(cfg_path)
        env = V11Env(C11.cfg_d_for(parent_stem, 'C1', cfg, clear_target=0.025, seconds=seconds))
        C11.push_state(env)
        _E[k] = env
    return _E[k]


def rollout(task):
    """one unstopped (tilt) episode -> per-tick attitude + touchdown / toe-contact context."""
    from stable_baselines3 import PPO
    env = _env(task['parent_stem'], task['seconds'], task['cfg_path'])
    _E.setdefault('pol', {})
    if task['zip'] not in _E['pol']:
        _E['pol'][task['zip']] = PPO.load(task['zip'], device='cpu')
    pol = _E['pol'][task['zip']]
    env.set_eval(task['placement'], C11.EVAL_KG, 'pi', task['mu'])
    e = env.env
    e.g['stop_tilt_deg'] = 90.0
    obs, _ = env.reset(seed=int(task['seed']))
    e.g['stop_tilt_deg'] = 90.0
    PU = task.get('push')
    if PU:
        rng = np.random.default_rng([int(task['seed']), 777, VE.GRIPS.index(task['grip']), [p for p, _ in C11.EVAL_PLACEMENTS].index(task['placement'])])
        pushed = bool(rng.uniform() < PU['share'])
        F, tp = float(rng.uniform(*PU['force_n'])), float(rng.uniform(*PU['t_s']))
    else:
        pushed, F, tp = False, 0.0, -1.0
    fl = float(env.r9.floor)                                   # sole level on the settled crouch
    z0 = float(e.data.subtree_com[1][2]) - fl                 # robot centre-of-mass height above the soles
    p0, r0 = env._m['p0'], env._m['r0']
    T = []
    toe_after = [None, None]
    while True:
        t = float(e.episode.t)
        e.data.xfrc_applied[1, :] = 0.0
        if pushed and tp <= t < tp + PU['dur_s'] - 1e-9:
            fx = np.array([env.r9.fwd[0], env.r9.fwd[1], 0.0])        # the walk's starting-line forward direction (world)
            e.data.xfrc_applied[1, :3] = F * fx / max(np.linalg.norm(fx), 1e-9)
        obs, _, term, trunc, info = env.step(pol.predict(obs[None], deterministic=True)[0][0])
        g = e.gravity_robot()
        pa, ra = math.degrees(math.atan2(g[0], -g[2])), math.degrees(math.atan2(-g[1], -g[2]))
        tilt = math.degrees(math.acos(float(np.clip(-g[2], -1, 1))))
        for f in (0, 1):
            w = env.r9.win[f]
            if w is not None and w.get('toe_after_peak_t') is not None:
                toe_after[f] = w['toe_after_peak_t']
        R = env.r9
        lt = [td for td in R.tds if td['alt'] and td.get('hip_rel', 0) > 0 and td.get('gap', 0) > 0]
        T.append({'t': float(e.episode.t), 'pitch': pa - p0, 'roll': ra - r0, 'pitch_abs': pa, 'roll_abs': ra, 'tilt': tilt, 'z_frac': (float(e.data.subtree_com[1][2]) - fl) / z0,
                  'last_fwd_td_t': lt[-1]['t_td'] if lt else -9.0, 'n_fwd_td': len(lt), 'toe_after_t': max([x for x in toe_after if x is not None], default=-9.0),
                  'walking': env._m.get('ret') is None})
        if term or trunc:
            break
    e.data.xfrc_applied[1, :] = 0.0
    v = info.get('v9', {})
    stop = v.get('stop') or ''
    return {k: task[k] for k in ('name', 'seed', 'placement', 'grip', 'mu')} | {'pushed': pushed, 'push_n': F, 'push_t': tp, 'ticks': T, 'env_stop': stop, 'env_stop_t': float(v.get('stop_t', float('nan'))) if v.get('stopped') else None,
                                                                               'travel_m': float(v.get('travel_m', 0.0))}


def analyse(ep, LS):
    T = ep['ticks']
    ref, fall_deg, fall_h, follow = LS['ref_deg'], LS['fall_deg'], LS['fall_height_frac'], LS['follow_s']
    dt = 0.02
    pr = [0.0] + [(T[i]['pitch'] - T[i - 1]['pitch']) / dt for i in range(1, len(T))]
    events, above = [], False
    for i, x in enumerate(T):
        if not x['walking']:
            break
        over = x['tilt'] > ref
        if over and not above:
            fwd_dom = abs(x['pitch_abs']) >= abs(x['roll_abs'])
            forward = fwd_dom and x['pitch_abs'] > 0
            now = float(np.mean(pr[max(0, i - 1):i + 1]))
            before = float(np.mean(pr[max(0, i - 3):max(1, i - 1)]))
            landed = x['t'] - x['last_fwd_td_t'] <= LS['settle_window_s'] + 1e-9
            falling = now <= before or now <= 0
            toe = x['t'] - x['toe_after_t'] <= 0.1 + 1e-9
            if not fwd_dom:
                cls, sub = 'SIDEWAYS', 'roll-dominant'
            elif not forward:
                cls, sub = 'BACKWARD', 'backward pitch'
            elif landed and falling:
                cls, sub = 'SETTLING', 'landed ahead, pitch rate falling'
            else:
                cls, sub = 'GROWING', 'toe catch' if toe else 'lunge'
            ev = {'t': x['t'], 'class': cls, 'sub': sub, 'pitch': x['pitch'], 'roll': x['roll'], 'tilt': x['tilt'], 'pitch_rate': now, 'pitch_rate_before': before,
                  'since_fwd_td_s': x['t'] - x['last_fwd_td_t'], 'outcome': {}}
            for X in LS['allow_deg']:
                ev['outcome'][X] = follow_up(T, i, X, ref, fall_deg, fall_h, follow, ep)
            events.append(ev)
        above = over
    eps = {}
    for X in [ref] + LS['allow_deg']:
        stop_t = None
        for i, x in enumerate(T):
            if not x['walking']:
                break
            if x['tilt'] > (X if (abs(x['pitch_abs']) >= abs(x['roll_abs']) and x['pitch_abs'] > 0) else ref):
                stop_t = x['t']
                break
        env_t = ep['env_stop_t']
        if env_t is not None and (stop_t is None or env_t < stop_t):
            stop_t = env_t
        eps[X] = {'completed': stop_t is None, 'stop_t': stop_t}
    return events, eps


def follow_up(T, i0, X, ref, fall_deg, fall_h, follow, ep):
    n0 = T[i0]['n_fwd_td']
    stepped = False
    for x in T[i0:]:
        if x['t'] - T[i0]['t'] > follow + 1e-9:
            break
        if x['tilt'] > fall_deg or x['z_frac'] < fall_h:
            return 'FALL'
        fwd_dom = abs(x['pitch_abs']) >= abs(x['roll_abs'])
        if x['tilt'] > ref and not fwd_dom:
            return 'SIDE'
        if (fwd_dom and x['pitch_abs'] > 0 and x['tilt'] > X) or (fwd_dom and x['pitch_abs'] <= 0 and x['tilt'] > ref):
            return 'STOP'
        if x['n_fwd_td'] > n0:
            stepped = True
        if stepped and x['tilt'] < ref:
            return 'STEP'
    last = T[-1]
    if ep['env_stop'] and last['t'] - T[i0]['t'] <= follow + 1e-9:
        return 'FALL' if ep['env_stop'] in ('fell', 'broke') else 'STOP'
    return 'NONE'


def study(policies, parent_stems, cfg, cfg_paths, out, seeds=None, workers=9, pool=None):
    LS = cfg['lean_study']
    sd = VE.seeds(cfg, 'LEAN', seeds or LS['seeds'])
    tasks = []
    for n, z in policies.items():
        for g in cfg['eval']['rank_grips']:
            for s in sd:
                for pl, _kg in C11.EVAL_PLACEMENTS:
                    tasks.append({'name': n, 'zip': z, 'parent_stem': str(parent_stems[n]), 'cfg_path': str(cfg_paths[n]), 'seconds': 20.0, 'placement': pl,
                                  'seed': s, 'grip': g, 'mu': VE.grip_mu(cfg, g, s), 'push': LS.get('push')})
    own = pool is None
    pool = pool or VE.pool(workers)
    eps = pool.map(rollout, tasks, chunksize=1)
    if own:
        pool.close()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows, summ = [], {}
    for ep in eps:
        evs, epo = analyse(ep, LS)
        ep['events'], ep['allow'] = evs, epo
        for ev in evs:
            rows.append({'policy': ep['name'], 'seed': ep['seed'], 'placement': ep['placement'], 'grip': ep['grip'], 'pushed': int(ep['pushed']),
                         'push_n': round(ep['push_n'], 2) if ep['pushed'] else '', 'push_t_s': round(ep['push_t'], 2) if ep['pushed'] else '', 't_s': round(ev['t'], 2), 'class': ev['class'],
                         'subtype': ev['sub'], 'pitch_deg': round(ev['pitch'], 2), 'roll_deg': round(ev['roll'], 2), 'tilt_deg': round(ev['tilt'], 2),
                         'pitch_rate_dps': round(ev['pitch_rate'], 1), 'pitch_rate_before_dps': round(ev['pitch_rate_before'], 1),
                         'since_fwd_touchdown_s': round(ev['since_fwd_td_s'], 2), **{f'outcome_{X:g}deg': ev['outcome'][X] for X in LS['allow_deg']}})
    for n, kind in [(n, k) for n in policies for k in ('natural', 'pushed')]:
        E = [ep for ep in eps if ep['name'] == n and ep['pushed'] == (kind == 'pushed')]
        evs = [ev for ep in E for ev in ep['events']]
        s = {'policy': n, 'episodes_kind': kind, 'episodes': len(E), 'episodes_with_event': sum(1 for ep in E if ep['events']), 'events': len(evs),
             'by_class': {c: sum(1 for ev in evs if ev['class'] == c) for c in ('SETTLING', 'GROWING', 'SIDEWAYS', 'BACKWARD')},
             'growing_subtypes': {k: sum(1 for ev in evs if ev['class'] == 'GROWING' and ev['sub'] == k) for k in ('toe catch', 'lunge')},
             'outcomes': {}, 'completed': {}}
        for X in LS['allow_deg']:
            s['outcomes'][f'{X:g}'] = {c: {o: sum(1 for ev in evs if ev['class'] == c and ev['outcome'][X] == o) for o in ('STEP', 'FALL', 'SIDE', 'STOP', 'NONE')}
                                       for c in ('SETTLING', 'GROWING', 'SIDEWAYS', 'BACKWARD')}
        for X in [LS['ref_deg']] + LS['allow_deg']:
            s['completed'][f'{X:g}'] = float(np.mean([ep['allow'][X]['completed'] for ep in E])) if E else float('nan')
        summ[f'{n} ({kind})'] = s
    if rows:
        with open(out / 'lean_events.csv', 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    res = {'rule': LS['_doc'], 'allow_deg': LS['allow_deg'], 'ref_deg': LS['ref_deg'], 'seeds': len(sd), 'summary': summ}
    (out / 'lean_summary.json').write_text(json.dumps(res, indent=1, default=float) + '\n')
    (out / 'lean_summary.md').write_text(report(res))
    return res


def report(res):
    L = ['# Forward-pitch allowance study (simulation only; the Pi and the reference evaluation keep 15.0 deg)', '', res['rule'], '',
         '| policy | episodes with a 15 deg crossing | events | settling | growing (toe catch / lunge) | sideways | completes 20 s at ' +
         ' / '.join(f"{x:g}" for x in [res['ref_deg']] + res['allow_deg']) + ' deg |', '|---|---|---|---|---|---|---|']
    for n, s in res['summary'].items():
        L.append(f"| {n} | {s['episodes_with_event']} / {s['episodes']} | {s['events']} | {s['by_class']['SETTLING']} | {s['by_class']['GROWING']} "
                 f"({s['growing_subtypes']['toe catch']} / {s['growing_subtypes']['lunge']}) | {s['by_class']['SIDEWAYS']} | "
                 + ' / '.join(f"{s['completed'][f'{x:g}']:.2f}" for x in [res['ref_deg']] + res['allow_deg']) + ' |')
    L += ['', 'Outcome after each event (STEP = another controlled forward step and tilt back under 15 deg; FALL; SIDE = sideways tip; STOP = emergency stop; NONE):', '',
          '| policy | allowance | settling: step / fall / side / stop / none | growing: step / fall / side / stop / none |', '|---|---|---|---|']
    for n, s in res['summary'].items():
        for X, o in s['outcomes'].items():
            f = lambda c: ' / '.join(str(o[c][k]) for k in ('STEP', 'FALL', 'SIDE', 'STOP', 'NONE'))  # noqa: E731
            L.append(f'| {n} | {X} deg | {f("SETTLING")} | {f("GROWING")} |')
    return '\n'.join(L) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--fixture', action='store_true')
    ap.add_argument('--policies', nargs='+', required=True, help='name=<checkpoint stem>')
    ap.add_argument('--out', required=True)
    ap.add_argument('--seeds', type=int)
    ap.add_argument('--workers', type=int, default=9)
    a = ap.parse_args()
    root = C11.run_root(a.run, fixture=a.fixture)
    cfg = C11.load_config(root / 'config_used.json')
    pst = C11.PKG / C11.load_parent(root)['stem']
    P = {p.split('=', 1)[0]: str(Path(p.split('=', 1)[1])) + '.zip' for p in a.policies}
    res = study(P, {n: pst for n in P}, cfg, {n: root / 'config_used.json' for n in P}, a.out, a.seeds, a.workers)
    print(report(res))


if __name__ == '__main__':
    main()
