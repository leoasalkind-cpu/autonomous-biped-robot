"""Goal SU evaluation: first-step stability + continued walking (SIMULATION ONLY). Used by the in-training guard
(callbacks_startup.py) and scripts/su_select.py.

Every policy - Goal V2 included - runs in GOAL V2'S OWN evaluation environment (gait_lab.make_env: Goal V2 config,
reference and hardware model; the startup terms do not exist there) on IDENTICAL cells and seeds, from the calibrated
crouch, with a 0.5 m goal (the goal controller ramps the command exactly as on the robot) and 16 s episodes.

Startup metrics (true state, first `window_s` = 2 s): roll max / RMS, roll-rate RMS, pitch change from the start
crouch (max), CoM lateral excursion (max) and lateral speed RMS, CoM forward travel at 2 s, alternating touchdowns,
first two touchdowns (landing ahead of the stance foot; 'stable' = within 0.2 s no |roll| > 3.5 deg, roll rate > 60 deg/s
or stance slip > 30 mm/s, foot loaded), stance slip, swing-foot lateral excursion, unsafe stop within 2 s.
Whole episode: unsafe stop / fall, 0.5 m reached, forward travel, alternating steps / s, clearance, slip per forward
metre, joint-limit violation ticks.

ELIGIBILITY (hard, per cell; Goal V2 is eligible by definition): complete finite episodes; no more joint-limit episodes
than Goal V2; unsafe <= Goal V2 + max(0.03, 2 SE); startup-unsafe <= Goal V2 + max(0.03, 2 SE); reached >= Goal V2 -
max(0.05, 2 SE); alternating steps / s, clearance, forward travel >= 0.9 x Goal V2 (clearance also >= 8 mm); slip per
forward <= Goal V2 + 0.05; startup alternating touchdowns >= 0.8 x Goal V2 and startup forward travel >= Goal V2 - 5 mm
(no 'stand still at the start').
SCORE (randomized cell) = sum_k w_k clip(gain_k / target_k, -2, 2), gain from per-seed PAIRED differences, standard
error by paired bootstrap. IMPROVEMENT = eligible + score - 2 SE > 0 + >= 2 meaningful gains (beyond the target and
2 SE) + no meaningful regression. Goal V2 has score 0 and wins unless a candidate is an IMPROVEMENT.
"""
import math

import numpy as np

from blue_bot_rl.v2 import gait_lab as G

WINDOW_S = 2.0
QUICK_CELLS = {'randomized': list(range(1130000, 1130008))}
FINAL_CELLS = {'nominal': list(range(1140000, 1140008)), 'randomized': list(range(1141000, 1141060)),
               'backfall': list(range(1142000, 1142012))}
# metric, better, (kind, meaningful target), weight
TARGETS = [('su_roll_rms_deg', 'lo', ('rel', 0.10), 1.0), ('su_roll_rate_rms_dps', 'lo', ('rel', 0.10), 0.8),
           ('su_lat_com_max_mm', 'lo', ('rel', 0.10), 1.0), ('su_lat_v_rms_mm_s', 'lo', ('rel', 0.10), 0.6),
           ('su_pitch_dev_max_deg', 'lo', ('abs', 0.5), 0.6), ('su_td_stable', 'hi', ('abs', 0.10), 1.0),
           ('su_td_ahead_mm', 'hi', ('abs', 3.0), 0.6), ('su_fwd_mm', 'hi', ('abs', 5.0), 0.6),
           ('su_slip_mm_s', 'lo', ('rel', 0.10), 0.4), ('su_swing_lat_max_mm', 'lo', ('rel', 0.10), 0.4)]
TD_RULE = dict(window_s=0.2, roll_deg=3.5, roll_rate_dps=60.0, slip_mm_s=30.0, load_bw=0.3)


def run_episode(task):
    """task: dict(tag, policy (dir | (zip, pkl)), case, seed, seconds, target)."""
    cfg_d = G.variant_config({})
    cfg_d['base']['episode_seconds'] = task.get('seconds', 16.0)
    env, obs = G.make_env(cfg_d, task['case'], 'goal', target=task.get('target', 0.5), seed=task['seed'])
    env._max_steps = int(task.get('seconds', 16.0) / env.dt)
    model, vn = G.load_policy(task['policy'], cfg_d)
    m, d, tr = env.model, env.data, env.tracker
    sole = [next(g for g in gs if 'sole' in m.geom(g).name) for gs in env.foot_geoms]
    rec = {'roll': [], 'rr': [], 'pitch': [], 'latc': [], 'latv': [], 'slip': [], 'swing_lat': 0.0}
    com0 = pitch0 = prev = None
    swing0 = [None, None]
    tds, watch, alt, unsafe2 = [], [], 0, 0.0
    h0 = env.yaw()
    fwd, lat = np.array([math.cos(h0), math.sin(h0)]), np.array([-math.sin(h0), math.cos(h0)])
    fwd2 = None
    while True:
        a = model.predict(vn.normalize_obs(obs[None]), deterministic=True)[0][0]
        obs, _, term, trunc, info = env.step(a)
        t = env.episode.t
        if t <= WINDOW_S + 1e-9:
            g, gy = env.gravity_robot(), env.gyro_robot()
            com = d.subtree_com[env.root].copy()
            roll, pitch = math.degrees(math.atan2(g[1], -g[2])), math.degrees(math.atan2(g[0], -g[2]))
            if com0 is None:
                com0, pitch0 = com.copy(), pitch
            rec['roll'].append(roll)
            rec['rr'].append(math.degrees(gy[0]))
            rec['pitch'].append(pitch - pitch0)
            rec['latc'].append(1000 * float((com - com0)[:2] @ lat))
            rec['latv'].append(0.0 if prev is None else 1000 * float((com - prev)[:2] @ lat) / env.dt)
            prev = com
            feet = np.array([d.geom_xpos[i][:2] for i in sole])
            loaded = tr.loads > tr.load
            slip = max([1000 * float(tr.slip_speed[i]) for i in (0, 1) if loaded[i]] or [0.0])
            rec['slip'].append(slip)
            for leg in (0, 1):
                if tr.loads[leg] < tr.unload:
                    swing0[leg] = float(feet[leg] @ lat) if swing0[leg] is None else swing0[leg]
                    rec['swing_lat'] = max(rec['swing_lat'], 1000 * abs(float(feet[leg] @ lat) - swing0[leg]))
                elif tr.loads[leg] > tr.load:
                    swing0[leg] = None
                if tr.new_step[leg] and tr.new_alt_step:
                    alt += 1
                    if len(tds) < 2:
                        tds.append(1000 * float((feet[leg] - feet[1 - leg]) @ fwd))
                        watch.append({'t0': t, 'leg': leg, 'ok': True, 'done': False})
            for w in watch:
                if w['done']:
                    continue
                if abs(roll) > TD_RULE['roll_deg'] or abs(math.degrees(gy[0])) > TD_RULE['roll_rate_dps'] or slip > TD_RULE['slip_mm_s']:
                    w['ok'] = False
                if t - w['t0'] >= TD_RULE['window_s']:
                    w['ok'] = w['ok'] and tr.loads[w['leg']] > TD_RULE['load_bw'] * env.weight
                    w['done'] = True
            if abs(t - WINDOW_S) < env.dt / 2 + 1e-9 or (fwd2 is None and t >= WINDOW_S):
                fwd2 = 1000 * float((com - com0)[:2] @ fwd)
        if term or trunc:
            mm = info['episode_metrics']
            secs = max(mm['seconds'], 1e-9)
            stop = next((k for k in ('tilt', 'gyro', 'heading') if mm.get(f'stop_{k}')), '')
            uns = float(bool(stop) or mm['fell'] > 0 or mm['broke'] > 0)
            if uns and secs <= WINDOW_S + 1e-6:
                unsafe2 = 1.0
            r = rec
            arr = lambda k: np.array(r[k] or [np.nan], float)
            rms = lambda k: float(np.sqrt(np.nanmean(arr(k) ** 2)))
            return {'tag': task.get('tag'), 'case': task['case'], 'seed': task['seed'], 'seconds': secs,
                    'unsafe': uns, 'stop': stop or ('fell' if mm['fell'] else 'broke' if mm['broke'] else ''),
                    'reached': mm['reached'], 'forward_m': mm['forward_disp_m'], 'alt_per_s': mm['alternating_steps'] / secs,
                    'clear_mm': mm['mean_step_clearance_mm'], 'lim_ticks': mm['lim_viol_ticks'],
                    'slip_per_forward': mm['stance_slip_m'] / max(abs(mm['forward_disp_m']), 1e-3),
                    'su_unsafe': unsafe2, 'su_roll_max_deg': float(np.nanmax(np.abs(arr('roll')))), 'su_roll_rms_deg': rms('roll'),
                    'su_roll_rate_rms_dps': rms('rr'), 'su_pitch_dev_max_deg': float(np.nanmax(np.abs(arr('pitch')))),
                    'su_lat_com_max_mm': float(np.nanmax(np.abs(arr('latc')))), 'su_lat_v_rms_mm_s': rms('latv'),
                    'su_fwd_mm': float(fwd2) if fwd2 is not None else float('nan'), 'su_alt_steps': float(alt),
                    'su_td_ahead_mm': float(np.mean(tds)) if tds else 0.0,
                    'su_td_stable': float(np.mean([w['ok'] and w['done'] for w in watch])) if watch else 0.0,
                    'su_slip_mm_s': float(np.nanmean(arr('slip'))), 'su_swing_lat_max_mm': float(r['swing_lat'])}


def evaluate(pool, policies, cells, seconds=16.0):
    tasks = [dict(tag=n, policy=p, case=c, seed=s, seconds=seconds) for n, p in policies.items() for c, ss in cells.items() for s in ss]
    rows = pool.map(run_episode, tasks, chunksize=1)
    out = {n: {c: [r for r in rows if r['tag'] == n and r['case'] == c] for c in cells} for n in policies}
    for n in out:
        for c in out[n]:
            out[n][c].sort(key=lambda r: r['seed'])
    return out


def mean_se(rows, k):
    x = np.array([r[k] for r in rows], float)
    x = x[np.isfinite(x)]
    if not len(x):
        return float('nan'), float('nan')
    return float(np.mean(x)), float(np.std(x, ddof=1) / math.sqrt(len(x))) if len(x) > 1 else float('nan')


def eligibility(cand, base):
    """cand / base: {cell: [rows]} on identical seeds -> (eligible, [failures])."""
    fail = []
    for c in base:
        rc, rb = cand.get(c, []), base[c]
        if len(rc) != len(rb) or any(not math.isfinite(r['seconds']) for r in rc):
            fail.append(f'{c}: incomplete episodes')
            continue
        M = {k: (mean_se(rc, k), mean_se(rb, k)) for k in rc[0] if isinstance(rc[0][k], float)}
        sed = lambda k: math.sqrt(sum(v ** 2 for v in (M[k][0][1], M[k][1][1]) if math.isfinite(v)))
        mc, mb = (lambda k: M[k][0][0]), (lambda k: M[k][1][0])
        if sum(r['lim_ticks'] > 0 for r in rc) > sum(r['lim_ticks'] > 0 for r in rb):
            fail.append(f'{c}: joint-limit episodes {sum(r["lim_ticks"] > 0 for r in rc)} > Goal V2 {sum(r["lim_ticks"] > 0 for r in rb)}')
        for k, nm in (('unsafe', 'unsafe stops'), ('su_unsafe', 'startup unsafe stops')):
            if mc(k) > mb(k) + max(0.03, 2 * sed(k)):
                fail.append(f'{c}: {nm} {mc(k):.2f} > Goal V2 {mb(k):.2f}')
        if mc('reached') < mb('reached') - max(0.05, 2 * sed('reached')):
            fail.append(f'{c}: 0.5 m success {mc("reached"):.2f} < Goal V2 {mb("reached"):.2f}')
        for k in ('alt_per_s', 'clear_mm', 'forward_m'):
            if mc(k) < 0.9 * mb(k):
                fail.append(f'{c}: {k} {mc(k):.3f} < 0.9 x Goal V2 {mb(k):.3f}')
        if mc('clear_mm') < 8.0:
            fail.append(f'{c}: clearance {mc("clear_mm"):.1f} mm < 8')
        if float(np.median([r['slip_per_forward'] for r in rc])) > float(np.median([r['slip_per_forward'] for r in rb])) + 0.05:
            fail.append(f'{c}: slip per forward metre worse than Goal V2 + 0.05')
        if mc('su_alt_steps') < 0.8 * mb('su_alt_steps'):
            fail.append(f'{c}: startup alternating touchdowns {mc("su_alt_steps"):.2f} < 0.8 x Goal V2 {mb("su_alt_steps"):.2f}')
        if mc('su_fwd_mm') < mb('su_fwd_mm') - 5.0:
            fail.append(f'{c}: startup forward travel {mc("su_fwd_mm"):.1f} mm < Goal V2 {mb("su_fwd_mm"):.1f} - 5')
    return not fail, fail


def score(cand, base, cell='randomized', n_boot=2000, seed=0):
    """Paired startup score vs Goal V2 -> dict(score, se, gains{metric: (gain, se, target, meaningful, regression)})."""
    rc, rb = cand[cell], base[cell]
    rng = np.random.default_rng(seed)
    n = len(rb)
    parts, gains = [], {}
    for k, better, (kind, tgt), w in TARGETS:
        xc, xb = np.array([r[k] for r in rc], float), np.array([r[k] for r in rb], float)
        ok = np.isfinite(xc) & np.isfinite(xb)
        diff = (xb - xc) if better == 'lo' else (xc - xb)          # + = better than Goal V2
        ref = max(abs(float(np.nanmean(xb[ok]))), 1e-6) if kind == 'rel' else 1.0
        g = np.where(ok, diff / ref, np.nan)                       # full length (paired by seed), NaN where undefined
        t = tgt
        parts.append((k, w, g, t))
        gv = g[np.isfinite(g)]
        gm = float(np.mean(gv)) if len(gv) else float('nan')
        gse = float(np.std(gv, ddof=1) / math.sqrt(len(gv))) if len(gv) > 1 else float('nan')
        gains[k] = {'gain': gm, 'se': gse, 'target': t, 'kind': kind,
                    'meaningful': bool(gm >= t and gm - 2 * gse > 0), 'regression': bool(gm <= -t and gm + 2 * gse < 0)}
    def tot(idx):
        acc = 0.0
        for _, w, g, t in parts:
            v = g[idx]
            v = v[np.isfinite(v)]
            if len(v):
                acc += w * float(np.clip(np.mean(v) / t, -2, 2))
        return acc
    s = tot(np.arange(n))
    boot = [tot(rng.integers(0, n, n)) for _ in range(n_boot)]
    return {'score': float(s), 'se': float(np.std(boot)), 'gains': gains}


def verdict(cand, base):
    ok, fail = eligibility(cand, base)
    sc = score(cand, base)
    nm = [k for k, g in sc['gains'].items() if g['meaningful']]
    reg = [k for k, g in sc['gains'].items() if g['regression']]
    imp = ok and sc['score'] - 2 * sc['se'] > 0 and len(nm) >= 2 and not reg
    return {'eligible': ok, 'failures': fail, **sc, 'meaningful': nm, 'regressions': reg, 'improvement': bool(imp)}


def summary(rows):
    keys = [k for k in rows[0] if isinstance(rows[0][k], float)]
    return {k: mean_se(rows, k)[0] for k in keys} | {'n': len(rows)}
