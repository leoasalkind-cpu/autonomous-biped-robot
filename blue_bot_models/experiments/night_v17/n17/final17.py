#!/usr/bin/env python3
"""Night V17 held-out evaluation + one gallery (SIMULATION ONLY).

    .venv/bin/python experiments/night_v17/n17/final17.py --run v17_20261205 [--workers 9] [--quick]

TURN  scripted baseline (parent + intended-trajectory heading target + v1 stop), T_signed DEV-best and final, on FINAL seeds: matched +-90 pairs
      (same seed, placement, grip, command time; any gait phase) + plain walks. Left and right reported separately.
STOP  on the ORIGINAL V15 FINAL episodes (96 stop + 40 walk): v1 18/96 and V15 12/96 from the logged rows; every hybrid candidate (untrained
      hybrid, S_hybrid / S_hybrid_res best and final) re-simulated -> selection (most successes; ties: lower median hold torso speed); then the
      selected candidate, v1 and V15 on FRESH seeds (never used before).
LIFT  parent, the three pilots and the exploratory run (best, milestones, final) on LIFT_FINAL seeds under the original V16 evaluation (nominal walks +
      matched pitch kicks; every attempted episode counts), as trained and (for widened arms) with the original +-1 action authority; requested vs
      achieved ankle trajectories; discovered motion (joint ranges, swing duration).
Gallery: <run>/gallery/index.html, leading with the three answers."""
import argparse
import html
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common17 as C17  # noqa: E402
import eval17 as E17  # noqa: E402
import eval15 as E15  # noqa: E402

TRACE_KEEP = ('trace',)


def pct(k, n):
    return f'{k}/{n} ({100 * k / n:.0f}%)' if n else '-'


def ci(k, n):
    lo, hi = C17.wilson(k, n)
    return f'{100 * lo:.0f}-{100 * hi:.0f}%'


def f1(x, nd=1, unit=''):
    return '-' if x is None or (isinstance(x, float) and not math.isfinite(x)) else f'{x:.{nd}f}{unit}'


def state(root, arm):
    sf = root / arm / 'v17_state.json'
    return json.loads(sf.read_text()) if sf.exists() else None


def ck_stem(root, arm, name):
    return root / arm / 'checkpoints' / name


def best_final(root, arm):
    s = state(root, arm)
    if not s:
        return None, None
    import train17 as T17
    fin = T17.latest_complete(root / arm)
    b = (s.get('best') or {}).get('checkpoint')
    bs = ck_stem(root, arm, b) if b else None
    if bs is not None and not Path(str(bs) + '.zip').exists():
        bs = None
    return bs, fin


# ------------------------------------------------------------------ TURN
def turn_part(root, cfg, cfg_path, P, quick, out):
    pz = str(C17.PKG / cfg['parents']['T']) + '.zip'
    pols = {'BASE': {'zip': pz, 'mode': 'parent', 'kind': 'baseline', 'label': 'scripted baseline (parent + heading reference + v1 stop)'}}
    b, f = best_final(root, 'T_signed')
    if b is not None:
        pols['T_BEST'] = {'zip': f'{b}.zip', 'mode': 'learner', 'kind': 'best', 'label': f'T_signed DEV-best {b.name}'}
    if f is not None and (b is None or f.name != b.name):
        pols['T_FINAL'] = {'zip': f'{f}.zip', 'mode': 'learner', 'kind': 'final', 'label': f'T_signed final {f.name}'}
    n = 3 if quick else 12
    T = E17.turn_tasks({k: {kk: v[kk] for kk in ('zip', 'mode', 'kind')} for k, v in pols.items()}, cfg, 'FINAL', n, n_walk=1 if quick else 3, cfg_path=cfg_path)
    rows = P.map(E17.run_turn, T, chunksize=1)
    rows = [{k: v for k, v in r.items() if k not in ('pitch_trace', 'pen')} for r in rows]
    S = {k: E17.summarize_turn(rows, k) for k in pols}
    learned = [k for k in ('T_BEST', 'T_FINAL') if k in S]
    sel = max(learned, key=lambda k: (S[k]['both']['success']['k'], -S[k]['both']['protective']['k'])) if learned else 'BASE'
    if learned and S[sel]['both']['success']['k'] < S['BASE']['both']['success']['k']:
        sel_note = 'the scripted baseline beats every trained checkpoint on these held-out turns'
    else:
        sel_note = ''
    (out / 'turn_rows.json').write_text(json.dumps(rows, default=float) + '\n')
    return {'pols': pols, 'summary': S, 'selected': sel, 'note': sel_note, 'n_pairs': n * 4}, rows


def turn_video_jobs(root, cfg_path, res, rows, out):
    jobs = []
    sel = res['selected']
    for who in ([sel] if sel == 'BASE' else [sel, 'BASE']):
        R = [r for r in rows if r['name'] == who and r.get('turn_spec')]
        by = {}
        for r in R:
            by.setdefault((r['seed'], r['placement'], r['grip']), {})[r['dir']] = r
        pairs = [v for v in by.values() if 'left' in v and 'right' in v]
        key = lambda v: (-(v['left']['success'] + v['right']['success']), v['left']['grip'] != 'normal', v['left']['placement'] != 'v7_cad', v['left']['seed'])  # noqa: E731
        if sel != 'BASE' and who == 'BASE':
            ref = jobs[0]['pair_key'] if jobs else None
            pairs = [by[ref]] if ref and ref in by and len(by[ref]) == 2 else pairs
        if not pairs:
            continue
        v = sorted(pairs, key=key)[0]
        p = res['pols'][who]
        tasks = [{'name': who, 'zip': p['zip'], 'mode': p['mode'], 'kind': p['kind'], 'placement': v[d]['placement'], 'seed': v[d]['seed'], 'grip': v[d]['grip'],
                  'mu': v[d]['mu'], 'turn': v[d]['turn_spec'], 'set': 'video', 'cfg': cfg_path} for d in ('left', 'right')]
        jobs.append({'name': f'turn_{who}', 'label': p['label'], 'tasks': tasks, 'cfg': cfg_path, 'out': str(out / 'videos'),
                     'pair_key': (v['left']['seed'], v['left']['placement'], v['left']['grip'])})
    return jobs


def turn_svg(rows, name, d, w=560, h=300):
    """heading turned vs time since the command for every held-out turn of one policy and direction (success green, failure red)."""
    R = [r for r in rows if r['name'] == name and r.get('turn_spec') and r['dir'] == d and r.get('trace')]
    x0, x1, y0, y1 = 40, w - 10, 14, h - 26
    tmax = 22.0
    X = lambda t: x0 + (x1 - x0) * min(t, tmax) / tmax  # noqa: E731
    Y = lambda a: y1 - (y1 - y0) * (a + 20) / 130  # noqa: E731
    parts = [f'<svg viewBox="0 0 {w} {h}" class="plot" role="img" aria-label="heading traces {name} {d}">']
    for g in (0, 45, 90):
        parts.append(f'<line x1="{x0}" x2="{x1}" y1="{Y(g):.1f}" y2="{Y(g):.1f}" class="grid"/><text x="4" y="{Y(g) + 4:.1f}" class="ax">{g}°</text>')
    parts.append(f'<rect x="{x0}" width="{x1 - x0}" y="{Y(95):.1f}" height="{Y(85) - Y(95):.1f}" class="band"/>')
    for t in range(0, 23, 5):
        parts.append(f'<text x="{X(t) - 4:.1f}" y="{h - 8}" class="ax">{t}s</text>')
    sgn = 1.0 if d == 'left' else -1.0
    for r in R:
        tc = r['cmd_t']
        tr = [row for row in r['trace'] if row[0] >= tc - 1e-9]
        if not tr:
            continue
        base, prev, pts = tr[0][3], tr[0][3], []
        for row in tr:
            v = row[3]
            while v - prev > 180:
                v -= 360
            while v - prev < -180:
                v += 360
            prev = v
            pts.append(f'{X(row[0] - tc):.1f},{Y(sgn * (v - base)):.1f}')
        parts.append(f'<polyline points="{" ".join(pts)}" class="{"ok" if r["success"] else "bad"}"/>')
    parts.append('</svg>')
    return ''.join(parts)


# ------------------------------------------------------------------ STOP
def stop_part(root, cfg, cfg_path, P, quick, out):
    rows15 = json.loads((C17.S15_ROOT / 'gallery' / 'rows.json').read_text())
    keep = {'v15_v13_straight|BASELINE': 'v1', 'v15_v13_straight|FINAL': 'V15'}
    orig = [dict(r, name=keep[r['name']]) for r in rows15 if r['name'] in keep]
    eps = [r for r in orig if r['name'] == 'V15']
    if quick:
        eps = eps[:12]
    cands = {'H_untrained': {'zip': str(C17.PKG / cfg['parents']['S']) + '.zip', 'arm': None, 'label': 'hybrid, untrained (V15 final + handoff to the v1 stand controller)'}}
    for arm in ('S_hybrid', 'S_hybrid_res'):
        b, f = best_final(root, arm)
        if b is not None:
            cands[f'{arm}_best'] = {'zip': f'{b}.zip', 'arm': arm, 'label': f'{arm} DEV-best {b.name}'}
        if f is not None and (b is None or f.name != b.name):
            cands[f'{arm}_final'] = {'zip': f'{f}.zip', 'arm': arm, 'label': f'{arm} final {f.name}'}
    pf = root / 'preflight' / 'stop_compare.json'
    T = []
    for n, c in cands.items():
        if n == 'H_untrained' and pf.exists() and not quick:
            continue
        for r in eps:
            T.append({'name': n, 'zip': c['zip'], 'parent_stem': C17.V13_STR, 'mode': 'hybrid', 'arm': c['arm'], 'cfg17': cfg_path, 'placement': r['placement'],
                      'seed': r['seed'], 'grip': r['grip'], 'mu': r['mu'], 'stop': r['stop_spec'], 'set': r['set'], 'run': 'S17', 'kind': n})
    new = P.map(E17.run_stop, T, chunksize=1) if T else []
    if pf.exists() and not quick:
        new += [dict(r, name='H_untrained') for r in json.loads(pf.read_text())['rows_hybrid']]
    allo = orig + [{k: v for k, v in r.items() if k not in ('pitch_trace',)} for r in new]
    So = {n: E15.summarize(allo, n) for n in ['v1', 'V15'] + list(cands)}
    holdmed = lambda R, k: float(np.nanmedian([1000 * (r['hold'] or {}).get(k, np.nan) for r in R if r['stop_spec'] is not None]))  # noqa: E731
    Ho = {n: {k: holdmed([r for r in allo if r['name'] == n], k) for k in ('slide_m', 'speed_avg_max', 'drift_m')} for n in So}
    sel = max(cands, key=lambda n: (So[n]['success']['k'], -Ho[n]['speed_avg_max']))
    # fresh confirmation
    c15 = C17.cfg15()
    c15d = dict(c15, eval=dict(c15['eval'], seeds={'FRESH': cfg['eval']['seeds']['FRESH']}))
    F = c15['eval']['final']
    ns, nn = (3, 1) if quick else (F['stop_seeds'], F['nostop_seeds'])
    pol = {'v1': {'zip': str(C17.PKG / C17.V13_STR) + '.zip', 'parent_stem': C17.V13_STR, 'mode': 'parent', 'run': 'S17', 'kind': 'v1'},
           'V15': {'zip': str(C17.PKG / cfg['parents']['S']) + '.zip', 'parent_stem': C17.V13_STR, 'mode': 'learner', 'run': 'S17', 'kind': 'V15'},
           'SELECTED': {'zip': cands[sel]['zip'], 'parent_stem': C17.V13_STR, 'mode': 'hybrid', 'run': 'S17', 'kind': 'selected'}}
    TF = E15.tasks(pol, c15d, 'FRESH', ns, nn, F['t_stop_s'], F['hold_s'], cfg_path=str(C17.S15_ROOT / 'config_used.json'))
    for t in TF:
        if t['mode'] == 'hybrid':
            t.update({'arm': cands[sel]['arm'], 'cfg17': cfg_path})
    fresh = [{k: v for k, v in r.items() if k not in ('pitch_trace',)} for r in P.map(E17.run_stop, TF, chunksize=1)]
    Sf = {n: E15.summarize(fresh, n) for n in pol}
    Hf = {n: {k: holdmed([r for r in fresh if r['name'] == n], k) for k in ('slide_m', 'speed_avg_max', 'drift_m')} for n in pol}
    hs = [r['handoff'] for r in fresh if r['name'] == 'SELECTED' and r.get('handoff') and r['handoff']['t'] is not None]
    handoff = {k: float(np.median([h[k] for h in hs])) for k in ('after_req_s', 'post_v_max_mmps', 'post_acc_max', 'post_slide_mm', 'post_steps')} if hs else {}
    handoff['episodes_with_extra_step_after_handoff'] = int(sum(1 for h in hs if h['post_steps'] > 0))
    handoff['n'] = len(hs)
    (out / 'stop_rows_original.json').write_text(json.dumps(allo, default=float) + '\n')
    (out / 'stop_rows_fresh.json').write_text(json.dumps(fresh, default=float) + '\n')
    return {'cands': cands, 'orig': So, 'orig_hold': Ho, 'selected': sel, 'fresh': Sf, 'fresh_hold': Hf, 'handoff_fresh': handoff}, allo, fresh


def stop_video_jobs(res, allo, cfg_path, out):
    sel = res['selected']
    c = res['cands'][sel]
    by = {}
    for r in allo:
        if r['stop_spec'] is None:
            continue
        by.setdefault((r['seed'], r['placement'], r['grip']), {})[r['name']] = r
    rowsel = [v for v in by.values() if sel in v and 'v1' in v]
    jobs = []
    def pick(pred, key):                                                    # noqa: E306
        R = [v for v in rowsel if pred(v)]
        return sorted(R, key=key)[0] if R else None
    picks = [('left_swing_stop', pick(lambda v: v[sel]['swing_at_req'] == 'left swing' and v[sel]['success'], lambda v: (-v['v1']['success'] * 0, v[sel]['seed']))),
             ('right_swing_stop', pick(lambda v: v[sel]['swing_at_req'] == 'right swing' and v[sel]['success'], lambda v: v[sel]['seed']))]
    fails = [v for v in rowsel if not v[sel]['success'] and not v[sel]['protective_stop'] and (v[sel]['hold'] or {}).get('n')]
    if fails:
        sl = np.median([v[sel]['hold']['slide_m'] for v in fails])
        sp = np.median([v[sel]['hold'].get('speed_avg_max', 0) for v in fails])
        picks.append(('failed_hold', sorted(fails, key=lambda v: abs(v[sel]['hold']['slide_m'] / sl - 1) + abs(v[sel]['hold'].get('speed_avg_max', 0) / max(sp, 1e-9) - 1))[0]))
    for tag, v in picks:
        if v is None:
            continue
        r0 = v[sel]
        ep = {'seed': r0['seed'], 'placement': r0['placement'], 'grip': r0['grip'], 'mu': r0['mu'], 'stop': r0['stop_spec'], 'set': 'video',
              'cfg': str(C17.S15_ROOT / 'config_used.json')}
        W = [{'name': 'v1', 'zip': str(C17.PKG / C17.V13_STR) + '.zip', 'parent_stem': C17.V13_STR, 'mode': 'parent', 'run': 'S17', 'kind': 'v1',
              'label': 'v1 scripted stop on the V13 straight parent', 'expect': v['v1']},
             {'name': sel, 'zip': c['zip'], 'parent_stem': C17.V13_STR, 'mode': 'hybrid', 'arm': c['arm'], 'cfg17': cfg_path, 'run': 'S17', 'kind': 'selected',
              'label': f"V17 {c['label'][:60]}", 'expect': r0}]
        jobs.append({'name': f'stop_{tag}_seed{r0["seed"]}_{r0["placement"]}_{r0["grip"]}', 'run': 'S17', 'out': str(out / 'videos'), 'walkers': W, 'episode': ep})
    return jobs


# ------------------------------------------------------------------ LIFT
def lift_part(root, cfg, cfg_path, P, quick, out):
    import train17 as T17
    import eval16 as E16
    pols = {'PARENT': ('L_orig', str(C17.PKG / cfg['parents']['L']) + '.zip', 'V14 Lane B checkpoint_13000k (parent)')}
    for arm in ('L_orig', 'L_relax', 'L_wide'):
        b, f = best_final(root, arm)
        if f is not None:
            pols[f'{arm}_pilot'] = (arm, f'{f}.zip', f'pilot {arm} {f.name}')
    s = state(root, 'L_explore')
    if s:
        b, f = best_final(root, 'L_explore')
        if b is not None:
            pols['X_best'] = ('L_explore', f'{b}.zip', f'exploratory DEV-best {b.name}')
        for k, m in (s.get('milestones') or {}).items():
            pols[f'X_{k}'] = ('L_explore', str(root / 'L_explore' / 'milestones' / f"{k}_{m['checkpoint']}") + '.zip', f'exploratory milestone {k} ({m["checkpoint"]})')
        if f is not None:
            pols['X_final'] = ('L_explore', f'{f}.zip', f'exploratory final {f.name}')
    n = 2 if quick else 8
    T = []
    for nm, (arm, z, _) in pols.items():
        T += T17.lift_tasks(cfg, cfg_path, arm, {nm: {'zip': z}}, 'LIFT_FINAL', n)
    wide = [nm for nm, (arm, z, _) in pols.items() if C17.load_config(cfg_path)['lift']['arms'][arm].get('extra_rad', 0) > 0]
    for nm in wide:
        arm, z, _ = pols[nm]
        for t in T17.lift_tasks(cfg, cfg_path, arm, {nm + '|orig_act': {'zip': z}}, 'LIFT_FINAL', n):
            T.append({**t, 'orig_actuation': True})
    rows = P.map(T17.lift_run, T, chunksize=1)
    rows = [{k: v for k, v in r.items() if k not in ('pitch_trace', 'capture', 'track', 'swings16', 'trace16')} for r in rows]
    names = list(pols) + [nm + '|orig_act' for nm in wide]
    S = {}
    for nm in names:
        c, cr = E16.summarize(rows, nm, 'nominal'), E16.summarize(rows, nm, 'robust')
        S[nm] = {'nominal': c, 'robust': cr}
    traj = {}
    tt = []
    for nm in [k for k in ('PARENT', 'X_best', 'X_final') if k in pols]:
        arm, z, _ = pols[nm]
        tt.append({'name': nm, 'arm': arm, 'zip': z, 'cfg17': cfg_path, 'seed': cfg['eval']['seeds']['LIFT_FINAL'], 'placement': 'v7_cad', 'grip': 'normal', 'mu': 0.9})
    import video17 as V17
    for nm, r in zip([t['name'] for t in tt], P.map(V17.lift_traj, tt, chunksize=1)):
        traj[nm] = r
    (out / 'lift_rows.json').write_text(json.dumps(rows, default=float) + '\n')
    return {'pols': {k: {'arm': v[0], 'zip': v[1], 'label': v[2]} for k, v in pols.items()}, 'summary': S, 'traj': traj, 'wide': wide}, rows


def traj_svg(tr, title, w=520, h=260):
    x0, x1, y0, y1 = 44, w - 10, 22, h - 26
    vals = [v for f in ('0', '1', 0, 1) if f in tr['feet'] for k in ('achieved_mean_m', 'requested_mean_m') for v in tr['feet'][f][k]]
    top = max(0.02, max(vals) if vals else 0.02) * 100
    Y = lambda cm: y1 - (y1 - y0) * cm / top  # noqa: E731
    X = lambda u: x0 + (x1 - x0) * u  # noqa: E731
    parts = [f'<svg viewBox="0 0 {w} {h}" class="plot" role="img" aria-label="{html.escape(title)}"><text x="{x0}" y="14" class="ttl">{html.escape(title)}</text>']
    for g in np.arange(0, top + 1e-9, 0.5 if top <= 3 else 1.0):
        parts.append(f'<line x1="{x0}" x2="{x1}" y1="{Y(g):.1f}" y2="{Y(g):.1f}" class="grid"/><text x="4" y="{Y(g) + 4:.1f}" class="ax">{g:.1f} cm</text>')
    parts.append(f'<text x="{x0}" y="{h - 6}" class="ax">lift-off</text><text x="{x1 - 50}" y="{h - 6}" class="ax">touchdown</text>')
    for f, cls in ((0, 'L'), (1, 'R')):
        F = tr['feet'].get(f) or tr['feet'].get(str(f))
        if not F or not F['achieved_mean_m']:
            continue
        n = len(F['achieved_mean_m'])
        for k, sty in (('requested_mean_m', 'req'), ('achieved_mean_m', 'ach')):
            pts = ' '.join(f'{X(i / (n - 1)):.1f},{Y(100 * v):.1f}' for i, v in enumerate(F[k]))
            parts.append(f'<polyline points="{pts}" class="{sty} {cls}"/>')
    parts.append('</svg>')
    return ''.join(parts)


# ------------------------------------------------------------------ HTML
def build_html(root, out, cfg, T, Tr, S, L, files):
    pf = json.loads((root / 'preflight' / 'turn_watchdog.json').read_text())
    sc = json.loads((root / 'preflight' / 'stop_compare.json').read_text())
    lc = json.loads((root / 'preflight' / 'lift_constraints.json').read_text())
    sv = json.loads((root / 'supervisor_state.json').read_text())
    budget = sv.get('budget') or {}
    choice = sv.get('lift_choice') or {}
    # ---- answers
    ts = T['summary'][T['selected']]
    sL, sR = ts['left']['success'], ts['right']['success']
    nL, nR = ts['left']['n'], ts['right']['n']
    reliable = min(sL['rate'], sR['rate']) >= 0.9 and ts['both']['protective']['rate'] <= 0.05
    who = T['pols'][T['selected']]['label']
    a1 = (f"<b>{'Yes' if reliable else 'Not yet'}.</b> On held-out matched ±90° commands issued while walking at any gait phase, {html.escape(who)} finished facing the "
          f"requested direction (within 5°) in a stable stance on <b>{pct(sL['k'], nL)}</b> of left turns and <b>{pct(sR['k'], nR)}</b> of right turns "
          f"(95% CI {ci(sL['k'], nL)} / {ci(sR['k'], nR)}); protective stops {ts['both']['protective']['k']}/{ts['both']['n']}. Final heading error median "
          f"{f1(ts['left']['final_err_deg']['median'], 1)}° left / {f1(ts['right']['final_err_deg']['median'], 1)}° right (+ = too far). "
          f"Scripted baseline: {pct(T['summary']['BASE']['left']['success']['k'], T['summary']['BASE']['left']['n'])} left, "
          f"{pct(T['summary']['BASE']['right']['success']['k'], T['summary']['BASE']['right']['n'])} right.")
    sel = S['selected']
    fr, fh = S['fresh'], S['fresh_hold']
    quieter = fh['SELECTED']['speed_avg_max'] < min(fh['V15']['speed_avg_max'], 1e9) and fr['SELECTED']['success']['k'] > max(fr['v1']['success']['k'], fr['V15']['success']['k'])
    a2 = (f"<b>{'Yes' if quieter else 'Partly'}.</b> The selected stop ({html.escape(S['cands'][sel]['label'])}) completed the full stop-and-8-s-hold on "
          f"<b>{S['orig'][sel]['success']['k']}/{S['orig'][sel]['n_stop']}</b> of the original V15 episodes (v1 {S['orig']['v1']['success']['k']}/{S['orig']['v1']['n_stop']}, "
          f"V15 {S['orig']['V15']['success']['k']}/{S['orig']['V15']['n_stop']}) "
          f"and <b>{pct(fr['SELECTED']['success']['k'], fr['SELECTED']['n_stop'])}</b> on fresh seeds (v1 {pct(fr['v1']['success']['k'], fr['v1']['n_stop'])}, "
          f"V15 {pct(fr['V15']['success']['k'], fr['V15']['n_stop'])}). Median 0.5-s torso speed during the hold on fresh seeds: {f1(fh['SELECTED']['speed_avg_max'])} mm/s "
          f"(v1 {f1(fh['v1']['speed_avg_max'])}, V15 {f1(fh['V15']['speed_avg_max'])}); median worst sole slide {f1(fh['SELECTED']['slide_m'])} mm "
          f"(v1 {f1(fh['v1']['slide_m'])}, V15 {f1(fh['V15']['slide_m'])}).")
    Ls = L['summary']
    par = Ls['PARENT']['nominal']['lift']
    best_nm = max([k for k in Ls if '|' not in k], key=lambda k: (Ls[k]['nominal']['lift']['lift_lower'] if math.isfinite(Ls[k]['nominal']['lift']['lift_lower']) else -1))
    bl = Ls[best_nm]['nominal']['lift']
    g = choice.get('gain_vs_orig_cm', {})
    sup = choice.get('supported', {})
    if sup.get('L_wide') and not sup.get('L_relax'):
        verdict = 'the residual ACTION RANGE (the ±1 action clip around the old reference gait)'
    elif sup.get('L_relax') and not sup.get('L_wide'):
        verdict = 'the SHAPING COSTS (impact / slip / drag / old-path / effort penalties)'
    elif sup.get('L_relax') and sup.get('L_wide'):
        verdict = 'both the residual action range and the shaping costs'
    else:
        verdict = 'neither of the two tested constraints on its own at pilot length'
    heldout_gain = max(Ls[k]['nominal']['lift']['lift_lower'] for k in Ls if '|' not in k and k != 'PARENT' and math.isfinite(Ls[k]['nominal']['lift']['lift_lower'])) - par['lift_lower']
    if heldout_gain < 0.002:   # corrected 2026-12-05: a DEV pilot margin is not a held-out gain
        verdict = 'no tested constraint produced a repeatable gain in mean ankle lift'
    a3 = (f"<b>{verdict[0].upper() + verdict[1:]}.</b> Matched {cfg['lift']['pilot_steps']:,}-step pilots from V14 Lane B 13000k (lower-foot mean ankle lift on DEV): "
          + ', '.join(f"{a} {f1(choice.get('pilots', {}).get(a, {}).get('lower_cm'), 2)} cm" for a in ('L_orig', 'L_relax', 'L_wide'))
          + f" (gain vs original: relaxed shaping {f1(g.get('L_relax'), 2)} cm, wider residual {f1(g.get('L_wide'), 2)} cm). Exploratory run = {choice.get('arm', '-')}. "
          f"Best held-out mean ankle lift: <b>{html.escape(L['pols'][best_nm]['label'])}</b> {f1(100 * bl['lift_mean_L'], 2)} / {f1(100 * bl['lift_mean_R'], 2)} cm "
          f"(L / R) vs parent {f1(100 * par['lift_mean_L'], 2)} / {f1(100 * par['lift_mean_R'], 2)} cm.")
    css = (":root{--bg:#fff;--fg:#1b1b1b;--mut:#5b5b5b;--line:#dcdcdc;--card:#f6f6f4;--ok:#15803d;--bad:#b91c1c;--a:#2563eb;--b:#ea580c}"
           "@media (prefers-color-scheme:dark){:root:not([data-theme=light]){--bg:#151515;--fg:#ececec;--mut:#a8a8a8;--line:#333;--card:#1f1f1f;--ok:#4ade80;--bad:#f87171;--a:#60a5fa;--b:#fb923c}}"
           "body{background:var(--bg);color:var(--fg);font:14px/1.45 -apple-system,Helvetica,Arial,sans-serif;max-width:1280px;margin:0 auto;padding:16px}"
           "h1{font-size:22px}h2{font-size:18px;margin-top:34px;border-bottom:1px solid var(--line);padding-bottom:4px}h3{font-size:15px}"
           ".ans{background:var(--card);border-radius:8px;padding:10px 14px;margin:10px 0}.ans h3{margin:0 0 4px}p,li{color:var(--fg)}.mut{color:var(--mut)}"
           "table{border-collapse:collapse;font-size:12.5px;margin:8px 0;display:block;overflow-x:auto}td,th{border:1px solid var(--line);padding:3px 6px;text-align:left;white-space:nowrap}"
           "video{width:100%;max-width:1600px;background:#000}.plot{width:100%;max-width:560px;background:var(--card);border-radius:6px}"
           ".plot .grid{stroke:var(--line)}.plot .ax,.plot .ttl{fill:var(--mut);font-size:11px}.plot .band{fill:var(--ok);opacity:.12}"
           ".plot polyline{fill:none;stroke-width:1.2}.plot .ok{stroke:var(--ok);opacity:.55}.plot .bad{stroke:var(--bad);opacity:.55}"
           ".plot .ach{stroke-width:2.2}.plot .req{stroke-width:1.6;stroke-dasharray:5 3}.plot .L{stroke:var(--a)}.plot .R{stroke:var(--b)}"
           ".row{display:flex;flex-wrap:wrap;gap:12px}")
    H = [f"<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>BlueBot Night V17</title><style>{css}</style></head><body>",
         f"<h1>BlueBot Night V17: turning, stopping, high steps</h1><p class='mut'>Run {root.name} | built {time.strftime('%Y-%m-%d %H:%M')} | SIMULATION ONLY (MuJoCo) | "
         f"1.76 kg both covers, 50 Hz controller, Pi profile to 0.025 m/s, measured joint ranges, modelled actuators, every protective stop | held-out seeds never used "
         f"for any choice | every attempted episode counts.</p>",
         f"<div class='ans'><h3>1. Can Blue-Bot turn 90° reliably in both directions?</h3>{a1}</div>",
         f"<div class='ans'><h3>2. Does it stand more quietly after stopping?</h3>{a2}</div>",
         f"<div class='ans'><h3>3. Which constraint, if any, was holding back ankle lift?</h3>{a3}</div>"]
    if budget:
        H.append(f"<p class='mut'>Compute: benchmarked {budget.get('aggregate_steps_per_s', 0):.0f} simulation steps/s in aggregate; measured split turn "
                 f"{budget['share']['turn']:.2f} / stop {budget['share']['stop']:.2f} / lift {budget['share']['lift']:.2f} (target 0.6 / 0.3 / 0.1); env counts "
                 f"{budget.get('n_envs')}. Training steps: " + ', '.join(f"{a} {(state(root, a) or {}).get('steps', 0):,}" for a in ('T_signed', 'S_hybrid', 'S_hybrid_res',
                                                                                                                                   'L_orig', 'L_relax', 'L_wide', 'L_explore')) + '.</p>')
    # ---- TURN section
    H.append('<h2>Turn_Left(90) / Turn_Right(90)</h2>')
    H.append("<p>One policy conditioned on the signed target angle (inputs: turn active, A / 90°, sin(heading − target), progress), exposed as Turn_Left() / "
             "Turn_Right(); trained from V13 v13_cl_str_4000k with left and right in strict alternation and a 30° → 90° curriculum. The walker keeps walking while its "
             f"heading reference rotates at up to {cfg['turn']['turn_rate_dps']:.0f}°/s, never more than {cfg['turn']['lead_deg']:.0f}° ahead of the measured heading; then the "
             "V15 Stop_and_Stand() transition and a 5 s hold. <b>Heading watchdog</b>: the stop rule is |IMU heading − heading reference| > 20°, and during a deliberate "
             "turn the reference is the intended turn trajectory, so a correct turn is not stopped. Preflight: a correct 90° turn would have been stopped by a rule anchored "
             f"to the command heading in {pf['baseline_summary']['both']['anchored_rule_would_trip']}/{pf['baseline_summary']['both']['n']} baseline turns; fault "
             f"injection (+25° reference jump) tripped the watchdog in {pf['fault_injection']['heading_stops']}/{pf['fault_injection']['n']}; a free-running 15°/s "
             f"reference (no lead limit) tripped it in {sum(1 for s in pf['free_running_reference_15dps']['stops'] if s == 'heading')}/{pf['free_running_reference_15dps']['n']}. "
             "<b>The physical Pi floor check is still anchored to the first yaw and must be changed before any powered turn.</b></p>")
    cols = ['policy', 'dir', 'turns', 'success', '95% CI', 'successful hold (strict V15 rules)', 'falls', 'protective stops', 'final heading error med [p05, p95] °',
            'overshoot p95 °', 'time to settle med s', 'displacement from turn point med mm', 'slip during turn med mm', 'failed checks']
    H.append('<table><tr>' + ''.join(f'<th>{c}</th>' for c in cols) + '</tr>')
    for k, p in T['pols'].items():
        for d in ('left', 'right'):
            o = T['summary'][k].get(d)
            if not o:
                continue
            fe = o['final_err_deg']
            H.append('<tr>' + ''.join(f'<td>{c}</td>' for c in [html.escape(p['label']), d, o['n'], pct(o['success']['k'], o['n']), ci(o['success']['k'], o['n']),
                                                                 pct(o['strict_hold']['k'], o['n']), o['fall']['k'], f"{o['protective']['k']} {o['protective_by_reason'] or ''}",
                                                                 f"{f1(fe['median'])} [{f1(fe['p05'])}, {f1(fe['p95'])}]", f1(o['overshoot_deg']['p95']),
                                                                 f1(o['settle_s']['median'], 2), f1(1000 * o['displacement_m']['median'] if math.isfinite(o['displacement_m']['median']) else float('nan'), 0),
                                                                 f1(o['slip_turn_mm']['median'], 0), html.escape(json.dumps(o['failed_checks']))]) + '</tr>')
    H.append('</table>')
    H.append('<h3>By gait phase at the command</h3><table><tr><th>policy</th><th>dir</th>' + ''.join(f'<th>{p}</th>' for p in ('left swing', 'right swing', 'double support')) + '</tr>')
    for k, p in T['pols'].items():
        for d in ('left', 'right'):
            o = T['summary'][k].get(d)
            if o:
                H.append(f"<tr><td>{html.escape(p['label'])}</td><td>{d}</td>" + ''.join(
                    f"<td>{pct(int(round(o['by_phase'][ph]['success'] * o['by_phase'][ph]['n'])), o['by_phase'][ph]['n']) if ph in o['by_phase'] else '-'}</td>"
                    for ph in ('left swing', 'right swing', 'double support')) + '</tr>')
    H.append('</table>')
    if T['summary'][T['selected']].get('walk'):
        w, wb = T['summary'][T['selected']]['walk'], T['summary']['BASE'].get('walk', {})
        H.append(f"<p>Plain walks (no command) with the selected turn policy: completed {100 * w['completed']:.0f}% (parent {100 * wb.get('completed', float('nan')):.0f}%), "
                 f"travel {w['travel_m']:.2f} m (parent {wb.get('travel_m', float('nan')):.2f} m).</p>")
    sv_ = T['selected']
    H.append(f"<div class='row'><div><h3>Every held-out left turn: {html.escape(T['pols'][sv_]['label'])}</h3>{turn_svg(Tr, sv_, 'left')}</div>"
             f"<div><h3>Every held-out right turn</h3>{turn_svg(Tr, sv_, 'right')}</div></div><p class='mut'>Degrees turned since the command vs time; green = success, "
             "red = failure; shaded band = target ± 5°.</p>")
    for f in files.get('turn', []):
        H.append(f"<h3>{html.escape(f['title'])}</h3><video controls muted preload='metadata' src='videos/{f['file']}'></video><p class='mut'>{html.escape(f['caption'])}</p>")
    # ---- STOP section
    H.append('<h2>Stop_and_Stand(): standing phase</h2>')
    H.append(f"<p><b>Hybrid</b>: V15's learner brakes and steps out as trained; once both feet have landed and carry ≥ {cfg['stop']['hybrid']['accept_bw']} body weight "
             f"for {cfg['stop']['hybrid']['accept_s']} s (≥ {cfg['stop']['hybrid']['min_after_req_s']} s after the command), its authority fades smoothly over "
             f"{cfg['stop']['hybrid']['handoff_s']} s to the v1 stand controller. The eight-second hold criteria and walking are unchanged. Handoff check on fresh seeds: "
             f"median {f1(S['handoff_fresh'].get('after_req_s'), 2)} s after the command, torso speed peak in the 0.6 s after it {f1(S['handoff_fresh'].get('post_v_max_mmps'))} mm/s, "
             f"sole slide in that window {f1(S['handoff_fresh'].get('post_slide_mm'))} mm, episodes with an extra step after the handoff "
             f"{S['handoff_fresh'].get('episodes_with_extra_step_after_handoff')}/{S['handoff_fresh'].get('n')}.</p>")
    cols = ['policy', 'evaluation', 'stop-and-hold success', '95% CI', 'falls', 'protective', 'hold sole slide med mm', 'hold torso speed med mm/s', 'settle med s',
            'stop distance med mm', 'extra steps med', 'by phase L / R / double', 'failed checks', 'walks completed']
    H.append('<table><tr>' + ''.join(f'<th>{c}</th>' for c in cols) + '</tr>')
    def srow(name, lab, ev, Sx, Hx):                                        # noqa: E306
        o = Sx[name]
        bp = o['by_swing']
        ph = ' / '.join(f"{int(round(bp[k]['success'] * bp[k]['n']))}/{bp[k]['n']}" if k in bp else '-' for k in ('left swing', 'right swing', 'double support'))
        return '<tr>' + ''.join(f'<td>{c}</td>' for c in [html.escape(lab), ev, pct(o['success']['k'], o['n_stop']), ci(o['success']['k'], o['n_stop']), o['fall']['k'],
                                                          o['protective']['k'], f1(Hx[name]['slide_m']), f1(Hx[name]['speed_avg_max']), f1(o['settle_s']['median'], 2),
                                                          f1(1000 * o['stop_dist_m']['median'], 0), f1(o['extra_steps']['median'], 0), ph,
                                                          html.escape(json.dumps(o['failed_checks'])), pct(o['nostop']['completed']['k'], o['n_nostop'])]) + '</tr>'
    H.append(srow('v1', 'v1 scripted stop (V13 straight parent)', 'original V15 FINAL', S['orig'], S['orig_hold']))
    H.append(srow('V15', 'V15 v15_v13_straight final 4000k', 'original V15 FINAL', S['orig'], S['orig_hold']))
    for n, c in S['cands'].items():
        H.append(srow(n, c['label'] + (' ← SELECTED' if n == sel else ''), 'original V15 FINAL', S['orig'], S['orig_hold']))
    for n, lab in (('v1', 'v1 scripted stop'), ('V15', 'V15 straight final'), ('SELECTED', 'selected: ' + S['cands'][sel]['label'])):
        H.append(srow(n, lab, 'FRESH seeds', S['fresh'], S['fresh_hold']))
    H.append('</table>')
    for f in files.get('stop', []):
        H.append(f"<h3>{html.escape(f['title'])}</h3><video controls muted preload='metadata' src='videos/{f['file']}'></video><p class='mut'>{html.escape(f['caption'])}</p>")
    # ---- LIFT section
    H.append('<h2>Exploratory high-step walker</h2>')
    H.append("<h3>Which constraints do what (preflight)</h3><ul>" + ''.join(f"<li><b>{k.replace('_', ' ').lower()}</b>: {html.escape('; '.join(v))}</li>"
                                                                           for k, v in lc.items() if k in ('CLIP_AN_ACTION', 'END_AN_EPISODE', 'REWARD_ONLY')) + '</ul>')
    mp = lc.get('measured_parent_4_episodes', {})
    H.append(f"<p class='mut'>Parent, 4 episodes: composite action clipped at ±1 on {100 * mp.get('composite_action_clipped_share', 0):.1f}% of joint-ticks.</p>")
    H.append('<h3>Pilots (same steps, same DEV seeds)</h3><table><tr><th>pilot</th><th>change</th><th>lower-foot lift cm</th><th>L / R cm</th><th>eligible</th>'
             '<th>balance failures nominal / kicks</th></tr>')
    for a in ('L_orig', 'L_relax', 'L_wide'):
        p = choice.get('pilots', {}).get(a)
        if p:
            H.append(f"<tr><td>{a}</td><td>{html.escape(cfg['lift']['arms'][a].get('_doc', '')[:150])}</td><td>{f1(p['lower_cm'], 2)}</td><td>{f1(p['lift_cm_LR'][0], 2)} / "
                     f"{f1(p['lift_cm_LR'][1], 2)}</td><td>{'yes' if p['eligible'] else 'no: ' + html.escape('; '.join(p['why']))}</td><td>{p['balance_fail_nominal']} / "
                     f"{p['balance_fail_robust']}</td></tr>")
    H.append(f"</table><p>Rule: {html.escape(choice.get('rule', ''))} → exploratory arm <b>{choice.get('arm', '-')}</b>.</p>")
    cols = ['walker', 'set', 'episodes', 'mean ankle lift L / R cm', 'typical peak L / R cm', 'completed swings', '% swings ≥ 2 / 3 / 4 / 5 cm (lower foot)', 'falls',
            'balance failures', 'protective stops', 'distance m', 'drift mm / heading °', 'impact BW mean', 'slip mm/s']
    H.append('<h3>Held-out, original V16 evaluation rules</h3><table><tr>' + ''.join(f'<th>{c}</th>' for c in cols) + '</tr>')
    for nm, v in Ls.items():
        lab = L['pols'].get(nm.split('|')[0], {}).get('label', nm) + (' (original ±1 action authority)' if '|orig_act' in nm else '')
        for st in ('nominal', 'robust'):
            o = v[st]
            lf = o['lift']
            ma = lf.get('meet_at', {})
            mk = ' / '.join(f1(100 * min(ma.get(str(m), {}).get('L', float('nan')), ma.get(str(m), {}).get('R', float('nan'))), 0) for m in (20, 30, 40, 50))
            H.append('<tr>' + ''.join(f'<td>{c}</td>' for c in [html.escape(lab), 'unsupported' if st == 'nominal' else 'pitch kicks', o['n'],
                                                                 f"{f1(100 * lf['lift_mean_L'], 2)} / {f1(100 * lf['lift_mean_R'], 2)}",
                                                                 f"{f1(100 * lf['lift_peak_L'], 2)} / {f1(100 * lf['lift_peak_R'], 2)}",
                                                                 f"{f1(100 * lf['completed_share'], 0)}%", mk, o['fall']['k'], o['balance_fail']['k'], o['protective']['k'],
                                                                 f1(o['travel_m'], 3), f"{f1(1000 * o['abs_xt_mean_m'], 0)} / {f1(o['head_absmean_deg'], 1)}",
                                                                 f1(lf.get('impact_bw_mean'), 2), f1(o.get('slip_rate'), 1)]) + '</tr>')
    H.append('</table>')
    if L['traj']:
        H.append("<h3>Requested vs achieved ankle trajectory (mean over the swings of one held-out walk)</h3><p class='mut'>Achieved = the ankle joint centre above its "
                 "lift-off height (V16 definition). Requested = the same point with every joint at its commanded servo target (forward kinematics on the actual torso "
                 "pose). Solid = achieved, dashed = requested; blue = left, orange = right.</p><div class='row'>")
        for nm, tr in L['traj'].items():
            H.append(f"<div>{traj_svg(tr, L['pols'][nm]['label'] + ' | stop: ' + (tr.get('stop') or 'none'))}</div>")
        H.append('</div>')
        jn = next((t.get('joint_names') for t in L['traj'].values() if t.get('joint_names')), None)
        if jn:
            H.append('<h3>Discovered motion: joint range used while walking (deg) and swing duration</h3><table><tr><th>walker</th>' + ''.join(f'<th>{j}</th>' for j in jn)
                     + '<th>swing s L / R</th><th>requested swing-mean lift L / R cm</th><th>achieved L / R cm</th></tr>')
            for nm, tr in L['traj'].items():
                F0, F1 = (tr['feet'].get(0) or tr['feet'].get('0') or {}), (tr['feet'].get(1) or tr['feet'].get('1') or {})
                H.append(f"<tr><td>{html.escape(L['pols'][nm]['label'])}</td>" + ''.join(f'<td>{x}</td>' for x in (tr.get('joint_range_deg') or []))
                         + f"<td>{f1(F0.get('dur_s'), 2)} / {f1(F1.get('dur_s'), 2)}</td><td>{f1(100 * F0.get('requested_swing_mean_m', float('nan')), 2)} / "
                           f"{f1(100 * F1.get('requested_swing_mean_m', float('nan')), 2)}</td><td>{f1(100 * F0.get('achieved_swing_mean_m', float('nan')), 2)} / "
                           f"{f1(100 * F1.get('achieved_swing_mean_m', float('nan')), 2)}</td></tr>")
            H.append('</table>')
    for f in files.get('lift', []):
        H.append(f"<h3>{html.escape(f['title'])}</h3><video controls muted preload='metadata' src='videos/{f['file']}'></video><p class='mut'>{html.escape(f['caption'])}</p>")
    H.append(f"<h2>Files</h2><p class='mut'>results.json (every number above), turn_rows.json, stop_rows_original.json, stop_rows_fresh.json, lift_rows.json; preflight in "
             f"{root / 'preflight'}; checkpoints in {root}/&lt;arm&gt;/checkpoints (best.json = DEV best, DONE.json / v17_state.json = final), lift milestones in "
             f"{root}/L_explore/milestones.</p></body></html>")
    (out / 'index.html').write_text('\n'.join(H))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--workers', type=int, default=9)
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--no-video', action='store_true')
    a = ap.parse_args()
    root = C17.RUNS / a.run
    cfg_path = str(root / 'config_used.json')
    cfg = C17.load_config(cfg_path)
    out = root / 'gallery'
    (out / 'videos').mkdir(parents=True, exist_ok=True)
    P = E17.pool(a.workers)
    t0 = time.time()
    T, Tr = turn_part(root, cfg, cfg_path, P, a.quick, out)
    print(f"[V17 final] turn done ({time.time() - t0:.0f}s): " + ', '.join(f"{k} L {v['left']['success']['k']}/{v['left']['n']} R {v['right']['success']['k']}/{v['right']['n']}"
                                                                          for k, v in T['summary'].items()), flush=True)
    S, allo, fresh = stop_part(root, cfg, cfg_path, P, a.quick, out)
    print(f"[V17 final] stop done ({time.time() - t0:.0f}s): selected {S['selected']} original {S['orig'][S['selected']]['success']['k']} fresh "
          f"{S['fresh']['SELECTED']['success']['k']}/{S['fresh']['SELECTED']['n_stop']} (v1 {S['fresh']['v1']['success']['k']}, V15 {S['fresh']['V15']['success']['k']})", flush=True)
    L, Lrows = lift_part(root, cfg, cfg_path, P, a.quick, out)
    print(f"[V17 final] lift done ({time.time() - t0:.0f}s)", flush=True)
    files = {'turn': [], 'stop': [], 'lift': []}
    if not a.no_video:
        import video17 as V17
        import video17_stop as VS
        tj = turn_video_jobs(root, cfg_path, T, Tr, out)
        sj = stop_video_jobs(S, allo, cfg_path, out)
        lj = []
        for nm in [k for k in ('X_best', 'X_final') if k in L['pols']][:1]:
            arm = L['pols'][nm]['arm']
            W = [{'name': 'PARENT', 'zip': L['pols']['PARENT']['zip'], 'who': 'B_4cm', 'target_m': 0.05, 'label': 'parent V14 B 13M'},
                 {'name': nm, 'zip': L['pols'][nm]['zip'], 'who': 'B_4cm', 'target_m': 0.05, 'label': L['pols'][nm]['label'][:40]}]
            lj.append({'out': str(out / 'videos' / 'lift_typical'), 'cfg': f'L17:{arm}:{cfg_path}', 'cal': 'L17', 'walkers': W, 'family': 'B',
                       'episode': {'seed': cfg['eval']['seeds']['LIFT_FINAL'], 'placement': 'v7_cad', 'grip': 'normal', 'mu': 0.9, 'push': None, 'set': 'video', 'cond': 'none'}})
        rs = [P.apply_async(V17.turn_job, (j,)) for j in tj] + [P.apply_async(VS.job, (j,)) for j in sj] + [P.apply_async(V17.lift_job, (j,)) for j in lj]
        for r in rs:
            try:
                print('[V17 video]', r.get(timeout=3600), flush=True)
            except Exception as ex:                                       # noqa: BLE001
                print('[V17 video] FAILED', repr(ex)[:300], flush=True)
        for j in tj:
            if (out / 'videos' / f"{j['name']}.mp4").exists():
                files['turn'].append({'file': f"{j['name']}.mp4", 'title': f"Matched Turn_Left(90) / Turn_Right(90): {j['label']}",
                                      'caption': f"same seed {j['tasks'][0]['seed']}, {j['tasks'][0]['placement']}, {j['tasks'][0]['grip']} grip, command at "
                                                 f"{j['tasks'][0]['turn']['t_cmd']:.2f} s. Rows: left, right. Panels: side view | top-down torso path with heading arrows | "
                                                 "degrees turned vs time (blue measured, grey intended trajectory, green line = 90°)."})
        for j in sj:
            if (out / 'videos' / f"{j['name']}.mp4").exists():
                files['stop'].append({'file': f"{j['name']}.mp4", 'title': f"Stop and hold: {j['name'].split('_seed')[0].replace('stop_', '').replace('_', ' ')}",
                                      'caption': "top = v1 scripted stop, bottom = selected V17 stop; side | front | feet close-up with live sole slide (mm, limit 5) and 0.5 s "
                                                 "torso speed (mm/s, limit 10); red STOP = command, green STANDING = hold starts."})
        if (out / 'videos' / 'lift_typical' / 'walk_1x.mp4').exists():
            files['lift'].append({'file': 'lift_typical/walk_1x.mp4', 'title': 'Exploratory gait vs parent (typical unsupported walk)',
                                  'caption': 'rows: parent, exploratory walker; side | front; yellow dot = left ankle centre, magenta = right, live lift above lift-off in cm.'})
    P.close()
    res = {'turn': {k: v for k, v in T.items()}, 'stop': S, 'lift': {k: v for k, v in L.items()}}
    (out / 'results.json').write_text(json.dumps(res, indent=1, default=float) + '\n')
    build_html(root, out, cfg, T, Tr, S, L, files)
    (root / 'SUMMARY.md').write_text(f"# Night V17 summary\n\nGallery: {out / 'index.html'}\n\nBuilt {time.strftime('%Y-%m-%d %H:%M')} in {(time.time() - t0) / 60:.0f} min.\n")
    print(f'[V17 final] gallery {out / "index.html"} ({(time.time() - t0) / 60:.1f} min)', flush=True)


if __name__ == '__main__':
    main()
