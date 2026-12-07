#!/usr/bin/env python3
"""turn_90_v3 final evaluation (SIMULATION ONLY; run by supervisor3 after training, or by hand):

    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python experiments/turn_models/turn_90_v3/t3/final3.py --run v3_20261205 [--seeds 16] [--workers 9]

1 HELD-OUT comparison on the FINAL block (24700000; never used for checkpoint selection): V17 original (100 % profile, K3 hybrid stop = Pi walker
  v17_turn_k3_2500k), the best frozen slower profile (DEV selection; Pi walker v17_turn_k3_2500k_p50 for 50 %), the trained child's best and final
  checkpoints (selected profile, one policy throughout with the 0.8 s handoff). Same episodes for every candidate: both directions, both grips,
  both placements, command at a random walking time (either foot's swing). Every attempt counted. Choice rule (fixed): the candidate with the
  higher weaker-direction strict success; the child replaces the frozen profile only if its weaker direction is better by a one-sided exact
  McNemar test on the paired episodes (p < 0.05); otherwise the simpler frozen profile is preferred.
2 RESTART test (block 24900000), one continuous simulation per attempt, no reset / re-homing / repositioning: walk -> turn 90 (while walking, as
  V17 was trained) -> brake -> stand -> hold 5 s -> WALK AGAIN for 6 s with the shared baseline walker (the deployed v13_cl_str_4000k pipeline,
  NumPy port, started exactly as the Pi starts a floor walk from the crouch, heading target = the commanded final heading, the straight-walk
  watchdog). Turn-and-hold success and restart success are reported separately; restart = no fall / protective stop in 6 s, advance >= 30 mm along
  the commanded new heading, heading within 20 deg of it.
3 CLIPS for each candidate: a typical success and a representative failure side by side (side view + commanded plan / steering target / measured
  heading), plus results/final_*.json, results/REPORT_V3.md and runs/<run>/gallery/index.html.
"""
import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common3 as C3  # noqa: E402
import eval3 as E  # noqa: E402

PI = C3.PKG / 'experiments' / 'walk_v13' / 'physical' / 'pi_controller_ism330'
RESTART_S = 6.0


def candidates(run):
    sel = json.loads((C3.RESULTS / 'frozen_dev_selection.json').read_text())
    sc = float(sel['scale'])
    C = {'V17_original_P100': {'zip': C3.T_ZIP, 'scale': 1.0, 'stop': 'hybrid'},
         f"V17_frozen_{sel['selected']}": {'zip': C3.T_ZIP, 'scale': sc, 'stop': 'hybrid'}}
    for tag in ('best', 'final'):
        z = sorted((run / tag).glob('*.zip')) if (run / tag).exists() else []
        if z:
            C[f'child_{tag}_{z[0].stem}'] = {'zip': str(z[0]), 'scale': sc, 'stop': 'turn_handoff'}
    return C, sel


def mcnemar_one_sided(b, c):
    """b = child success & frozen failure, c = the reverse; P(X >= b | n = b + c, p = 0.5)."""
    from math import comb
    n = b + c
    return sum(comb(n, k) for k in range(b, n + 1)) / 2 ** n if n else 1.0


# ------------------------------------------------------------------ restart (continuous episode)
def restart_run(task):
    import mujoco  # noqa: F401
    sys.path.insert(0, str(PI))
    from bluebot_deploy.composite import CompositeActor
    from bluebot_deploy.controller import WalkController
    env = E.env_for(task['scale'], task['stop'])
    c15 = C3.C17.cfg15()
    env.set_eval(task['placement'], c15['robot']['mass_kg'], 'pi', task['mu'], trace=False)
    env.set_cmd(0.025)
    env.set_push(None)
    env.set_turn(task['turn'])
    pt = E._pol(task['zip'])
    ps = E._pol(C3.S_ZIP) if task['stop'] == 'hybrid' else None
    obs, _ = env.reset(seed=int(task['seed']))
    e = env.env
    while True:
        if ps is not None and env.req_t is not None:
            a = ps.predict(np.delete(obs, E.TURN_FEATS)[None], deterministic=True)[0][0]
        else:
            a = pt.predict(obs[None], deterministic=True)[0][0]
        obs, _, term, trunc, info = env.step(a)
        if term or trunc:
            break
    row = E.row_from(env, info, task)
    row['restart'] = None
    if term or row['protective_stop'] or env.req_t is None:
        return row                                        # no standing robot to restart (counted as turn failure; restart not attempted)
    # ---- WALK AGAIN: the shared baseline walker (deployed v13_cl_str_4000k), started as the Pi starts a floor walk
    wdir = PI / 'artifacts' / 'walkers' / 'v13_cl_str_4000k'
    cfg = json.loads((wdir / 'deploy_config.json').read_text())
    actor = CompositeActor(wdir)
    ctl = WalkController(cfg, actor)
    h_new = float(env.turn['h_final'])
    xy0 = e.data.qpos[0:2].copy()
    fwd = np.array([math.cos(h_new), math.sin(h_new)])
    lat = np.array([-fwd[1], fwd[0]])
    env.fade = 0.0                                        # RefProxy: full reference amplitude again
    v = {'v': 0.0}

    class Ramp:                                           # the launcher's command ramp (command_accel_mps2) as the env's command source
        def __init__(self, inner):
            self.inner = inner

        def step(self, dt):
            v['v'] = min(0.025, v['v'] + float(cfg['command_accel_mps2']) * dt)
            return v['v']

        def __getattr__(self, k):                         # everything else (distance bookkeeping, ...) from the env's own controller
            return getattr(self.inner, k)
    e.ctrl = Ramp(e.ctrl)
    e.command.heading_target = h_new
    gf = e.episode.gyro_filtered
    a_lp = e.dt / (1.0 / (2 * np.pi * e.cfg.randomization.gyro_lowpass_hz) + e.dt)
    g_prev = np.array(gf, float) if gf is not None else np.zeros(3)

    def sens(gprev):
        f = np.asarray(e.episode.sensor_buf[-1], float)
        g_f = f[3:6]                                      # the env's filtered gyro; invert one low-pass step -> the raw sample
        g_raw = gprev + (g_f - gprev) / a_lp
        return f[0:3].copy(), g_raw, f[6:14] + e.home_joint, f[14:22] / 0.1, float(e.yaw()), g_f
    grav, graw, q, qd, yaw, gf_now = sens(g_prev)
    ctl.start(grav, graw, q, qd, yaw, command_mps=0.0)
    ctl.heading_target = h_new                            # walk along the commanded new heading
    stop, max_head, n = '', 0.0, int(round(RESTART_S / 0.02))
    path = []
    for k in range(n):
        target, info2 = ctl.act()
        a = np.asarray(info2['action'], float)            # the walker's composite action -> the env's own residual filter / reference / clip
        _, _, t2, tr2, inf2 = e.step(a)
        g_prev = gf_now
        grav, graw, q, qd, yaw, gf_now = sens(g_prev)
        head = abs(math.degrees((yaw - h_new + math.pi) % (2 * math.pi) - math.pi))
        max_head = max(max_head, head)
        d = e.data.qpos[0:2] - xy0
        if k % 5 == 0:
            path.append((round(k * 0.02, 2), round(float(d @ fwd), 4), round(float(d @ lat), 4), round(head, 1)))
        if t2:
            stop = (getattr(e, 'goal', {}) or {}).get('stop') or ('broke' if inf2.get('broke', 0) > 0 else 'fell')
            break
        if head > 20.0:
            stop = 'heading'
            break
        ctl.set_command(min(0.025, ctl.cmd + float(cfg['command_accel_mps2']) * ctl.dt))
        ctl.advance(grav, graw, q, qd, yaw)
    d = e.data.qpos[0:2] - xy0
    adv, side = float(d @ fwd), float(d @ lat)
    row['restart'] = {'stop': stop, 'advance_m': adv, 'lateral_m': side, 'max_heading_err_deg': max_head, 'seconds': (k + 1) * 0.02,
                      'success': float(not stop and adv >= 0.03 and max_head <= 20.0), 'path': path}
    return row


# ------------------------------------------------------------------ clips
def clip_run(task):
    """re-run one episode capturing qpos every tick (for the video)."""
    env = E.env_for(task['scale'], task['stop'])
    c15 = C3.C17.cfg15()
    env.set_eval(task['placement'], c15['robot']['mass_kg'], 'pi', task['mu'], trace=False)
    env.set_cmd(0.025)
    env.set_push(None)
    env.set_turn(task['turn'])
    pt = E._pol(task['zip'])
    ps = E._pol(C3.S_ZIP) if task['stop'] == 'hybrid' else None
    obs, _ = env.reset(seed=int(task['seed']))
    e = env.env
    cap = {'t': [], 'qpos': []}
    view0 = {'yaw': float(e.yaw()), 'xy': e.data.xpos[e.root][:2].tolist()}
    while True:
        if ps is not None and env.req_t is not None:
            a = ps.predict(np.delete(obs, E.TURN_FEATS)[None], deterministic=True)[0][0]
        else:
            a = pt.predict(obs[None], deterministic=True)[0][0]
        obs, _, term, trunc, info = env.step(a)
        cap['t'].append(float(e.episode.t))
        cap['qpos'].append(e.data.qpos.copy())
        if term or trunc:
            break
    row = E.row_from(env, info, {**task, 'trace': True})
    return row, cap, view0


def heading_panel(row, t, W=420, H=300):
    from PIL import Image, ImageDraw
    im = Image.new('RGB', (W, H), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    tr = row['trace'] or []
    if not tr:
        return np.asarray(im)
    h0 = tr[0][1]
    T = [x[0] for x in tr]
    t0, t1 = T[0], max(T[-1], 1.0)
    ys = [v - h0 for x in tr for v in (x[1], x[2], x[3])]
    lo, hi = min(ys + [-100]) - 5, max(ys + [100]) + 5
    X = lambda tt: 40 + (W - 50) * (tt - t0) / (t1 - t0)
    Y = lambda yy: H - 30 - (H - 50) * (yy - lo) / (hi - lo)
    dr.line([(40, Y(0)), (W - 10, Y(0))], fill=(220, 220, 220))
    for col, idx, lab in (((37, 99, 235), 2, 'commanded plan (watchdog)'), ((150, 150, 150), 3, 'steering target'), ((220, 38, 38), 1, 'measured IMU heading')):
        pts = [(X(x[0]), Y(x[idx] - h0)) for x in tr if x[0] <= t]
        if len(pts) > 1:
            dr.line(pts, fill=col, width=2)
    dr.text((44, 6), 'heading (deg, relative to start)', fill=(20, 20, 20))
    for i, (col, lab) in enumerate((((37, 99, 235), 'commanded plan (watchdog ref.)'), ((150, 150, 150), 'steering target'), ((220, 38, 38), 'measured IMU heading'))):
        dr.text((44, 20 + 12 * i), lab, fill=col)
    dr.line([(X(t), 30), (X(t), H - 30)], fill=(0, 0, 0))
    return np.asarray(im)


def make_clip(name, label, pair, out):
    import v9_video as V9V
    from PIL import Image
    V9V.VW, V9V.VH = 420, 300
    env = E.env_for(pair[0][0]['scale'], pair[0][0]['stop'])
    views = V9V.Views(env.env.model)
    fd = out / f'frames_{name}'
    fd.mkdir(parents=True, exist_ok=True)
    tmax = max(p[1][1]['t'][-1] for p in pair)
    for fi, t in enumerate(np.arange(0.0, tmax + 1e-9, 1 / 25.0)):
        cols = []
        for (task, (row, cap, v0), title) in pair:
            te = min(t, cap['t'][-1])
            k = int(np.clip(np.searchsorted(np.asarray(cap['t']), te, side='right') - 1, 0, len(cap['t']) - 1))
            side = views.render(np.asarray(cap['qpos'][k]), 'side', v0['yaw'], np.asarray(v0['xy']))
            lines = [(f"{label} | {title} | Turn_{'Left' if row['dir'] == 'left' else 'Right'}(90) | t {te:5.2f} s", (20, 20, 20))]
            if row.get('cmd_t') is not None and te >= row['cmd_t']:
                lines.append((f"command at {row['cmd_t']:.2f} s ({row.get('swing_at_cmd')})", (185, 28, 28)))
            if te >= cap['t'][-1] - 0.6:
                lines.append(('RESULT: ' + ('SUCCESS' if row['success'] else 'FAILED: ' + row['class']), (21, 128, 61) if row['success'] else (185, 28, 28)))
                if row.get('final_err_deg') is not None:
                    lines.append((f"final heading error {row['final_err_deg']:+.1f} deg", (20, 20, 20)))
            side = V9V.text(side, lines, size=11)
            cols.append(np.concatenate([np.asarray(side), heading_panel(row, te)], axis=0))
            cols.append(np.full((cols[-1].shape[0], 4, 3), 40, np.uint8))
        g = np.concatenate(cols[:-1], axis=1)
        g = g[:g.shape[0] - g.shape[0] % 2, :g.shape[1] - g.shape[1] % 2]
        Image.fromarray(g.astype(np.uint8)).save(fd / f'f{fi:05d}.png')
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', '25', '-i', str(fd / 'f%05d.png'), '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '23',
                    '-movflags', '+faststart', str(out / f'{name}.mp4')], check=True)
    shutil.rmtree(fd)
    return out / f'{name}.mp4'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--seeds', type=int, default=16)
    ap.add_argument('--restart-seeds', type=int, default=8)
    ap.add_argument('--workers', type=int, default=9)
    ap.add_argument('--skip-clips', action='store_true')
    a = ap.parse_args()
    run = C3.RUNS / a.run
    C3.verify_parents()
    C, sel = candidates(run)
    out = {'built': time.strftime('%Y-%m-%d %H:%M:%S'), 'run': a.run, 'candidates': C, 'block': 'FINAL', 'seeds': a.seeds}
    print(f'[final3] held-out comparison: {list(C)}', flush=True)
    T = E.tasks(C, 'FINAL', a.seeds)
    rows = E.pool_run(T, a.workers)
    S = E.summarize(rows)
    out['summary'] = S
    # per-swing / per-grip breakdown
    out['by_swing'] = {n: {sw: {'n': len(X := [r for r in rows if r['name'] == n and r['swing_at_cmd'] == sw]), 'success': int(sum(r['success'] for r in X))}
                           for sw in sorted(set(str(r['swing_at_cmd']) for r in rows))} for n in C}
    out['by_grip'] = {n: {g: {d: {'n': len(X := [r for r in rows if r['name'] == n and r['grip'] == g and r['dir'] == d]), 'success': int(sum(r['success'] for r in X))}
                              for d in ('left', 'right')} for g in sorted(set(r['grip'] for r in rows))} for n in C}
    # choice rule
    frozen = f"V17_frozen_{sel['selected']}"
    child = next((n for n in C if n.startswith('child_best')), None)
    choice = {'rule': 'weaker-direction strict success; child only if better on its weaker direction by one-sided exact McNemar p < 0.05, else frozen'}
    if child:
        weak = min(('left', 'right'), key=lambda d: S[child][d]['rate'])
        key = lambda n, r: (r['seed'], r['placement'], r['grip'], r['dir'])
        fz = {key(None, r): r['success'] for r in rows if r['name'] == frozen and r['dir'] == weak}
        ch = {key(None, r): r['success'] for r in rows if r['name'] == child and r['dir'] == weak}
        b = sum(1 for k in ch if ch[k] and not fz.get(k)); c = sum(1 for k in ch if fz.get(k) and not ch[k])
        p = mcnemar_one_sided(b, c)
        choice.update({'child_weaker_dir': weak, 'child_only': b, 'frozen_only': c, 'p_one_sided': p,
                       'chosen': child if (p < 0.05 and S[child]['weaker_rate'] > S[frozen]['weaker_rate']) else frozen})
    else:
        choice['chosen'] = max((frozen, 'V17_original_P100'), key=lambda n: S[n]['weaker_rate'])
    out['choice'] = choice
    (C3.RESULTS / 'final_heldout_rows.json').write_text(json.dumps(rows, default=float))
    print(f"[final3] choice: {json.dumps(choice)}", flush=True)
    # restart test
    TR = E.tasks(C, 'RESTART', a.restart_seeds)
    P = E.E17.pool(a.workers)
    try:
        rr = list(P.imap_unordered(restart_run, TR, chunksize=1))
    finally:
        P.close()
    RS = {}
    for n in C:
        for d in ('left', 'right'):
            X = [r for r in rr if r['name'] == n and r['dir'] == d]
            att = [r for r in X if r['restart'] is not None]
            ok = [r for r in att if r['restart']['success']]
            q = lambda key: [r['restart'][key] for r in att]
            RS.setdefault(n, {})[d] = {'n': len(X), 'turn_hold_success': int(sum(r['success'] for r in X)), 'restart_attempted': len(att),
                                       'restart_success': len(ok), 'restart_success_given_attempt': len(ok) / max(len(att), 1),
                                       'restart_success_all': len(ok) / max(len(X), 1), 'wilson95_all': C3.wilson(len(ok), len(X)),
                                       'advance_m_p50': float(np.median(q('advance_m'))) if att else None,
                                       'lateral_abs_m_p50': float(np.median(np.abs(q('lateral_m')))) if att else None,
                                       'lateral_abs_m_p95': float(np.percentile(np.abs(q('lateral_m')), 95)) if att else None,
                                       'restart_stops': {s: sum(1 for r in att if r['restart']['stop'] == s) for s in set(r['restart']['stop'] for r in att) if s}}
    out['restart'] = {'sequence': 'walk -> turn 90 while walking (V17) -> brake -> stand -> hold 5 s -> walk again 6 s (shared baseline walker v13_cl_str_4000k, '
                                  'heading target = commanded final heading) in ONE continuous simulation', 'block': 'RESTART', 'summary': RS}
    (C3.RESULTS / 'final_restart_rows.json').write_text(json.dumps(rr, default=float))
    (C3.RESULTS / 'final_v3.json').write_text(json.dumps(out, indent=1, default=float))
    # clips
    gal = run / 'gallery'
    gal.mkdir(parents=True, exist_ok=True)
    clips = {}
    if not a.skip_clips:
        for n, cand in C.items():
            X = [r for r in rows if r['name'] == n]
            succ = sorted([r for r in X if r['success']], key=lambda r: abs(r['final_err_deg'] or 0))
            fails = [r for r in X if not r['success']]
            pair = []
            if succ:
                pair.append(('typical success', succ[len(succ) // 2]))
            if fails:
                cls = max(set(r['class'] for r in fails), key=lambda c: sum(1 for r in fails if r['class'] == c))
                pair.append((f'representative failure ({cls})', next(r for r in fails if r['class'] == cls)))
            jobs = []
            for title, r in pair:
                tk = next(t for t in T if t['name'] == n and t['seed'] == r['seed'] and t['placement'] == r['placement'] and t['grip'] == r['grip']
                          and (t['turn']['angle_deg'] > 0) == (r['dir'] == 'left'))
                jobs.append((tk, clip_run(tk), title))
            if jobs:
                p = make_clip(n, n, jobs, gal)
                clips[n] = p.name
                print(f'[final3] clip {p}', flush=True)
    # report + gallery
    L = ['# turn_90_v3 held-out results', '', f"Built {out['built']}. FINAL block {C3.SEEDS['FINAL']} ({a.seeds} seeds x 2 grips x 2 placements x both directions per candidate); "
         'every attempt counted; success = heading within +-5 deg for the whole hold AND the strict quiet hold.', '',
         '| candidate | left | right | weaker (95% CI) | protective / falls | incomplete | heading miss | hold fail | settle p50 s | slide p95 mm |', '|---|---|---|---|---|---|---|---|---|---|']
    for n in C:
        s = S[n]
        cl = s['both']['classes']
        prot = sum(v for k, v in cl.items() if k.startswith('protective') or k == 'fall')
        wd = min(('left', 'right'), key=lambda d: s[d]['rate'])
        ci = s[wd]['wilson95']
        L.append(f"| {n} | {s['left']['success']}/{s['left']['n']} | {s['right']['success']}/{s['right']['n']} | {s['weaker_rate']:.2f} ({ci[0]:.2f}-{ci[1]:.2f}) | {prot} | "
                 f"{cl.get('incomplete', 0)} | {cl.get('heading_miss', 0)} | {cl.get('hold_fail', 0)} | {s['both']['settle_s_p50_p90'][0]} | {s['both']['hold_slide_mm_p50_p95'][1]} |")
    L += ['', f"Choice: **{choice['chosen']}** ({choice['rule']}; {json.dumps({k: v for k, v in choice.items() if k not in ('rule', 'chosen')})})", '',
          '## Restart (walk -> turn -> stand -> walk again, one continuous simulation)', '', '| candidate | dir | turn+hold success | restart attempted | restart success | advance p50 m | |lateral| p50 / p95 m |', '|---|---|---|---|---|---|---|']
    for n in C:
        for d in ('left', 'right'):
            x = RS[n][d]
            L.append(f"| {n} | {d} | {x['turn_hold_success']}/{x['n']} | {x['restart_attempted']} | {x['restart_success']} | {x['advance_m_p50']} | {x['lateral_abs_m_p50']} / {x['lateral_abs_m_p95']} |")
    L += ['', 'Clips: ' + ', '.join(f'`{v}`' for v in clips.values())]
    (C3.RESULTS / 'REPORT_V3.md').write_text('\n'.join(L) + '\n')
    html = ['<!doctype html><meta charset="utf-8"><title>turn_90_v3 gallery</title><body style="font-family:sans-serif;max-width:1400px;margin:auto;padding:16px">',
            '<h1>turn_90_v3: slower turns + trained child</h1>', '<pre>' + '\n'.join(L).replace('<', '&lt;') + '</pre>']
    for n, f in clips.items():
        html.append(f'<h2>{n}</h2><video src="{f}" controls style="max-width:100%"></video>')
    (gal / 'index.html').write_text('\n'.join(html) + '</body>\n')
    print('[final3] done', flush=True)


if __name__ == '__main__':
    main()
