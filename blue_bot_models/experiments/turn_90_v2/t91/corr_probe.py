#!/usr/bin/env python3
"""One corrective pivot after the arc stop (SIMULATION ONLY; evaluation only; nothing trains; T90_FINAL unread).

    PYTHONPATH=portable .venv/bin/python experiments/turn_90_v2/t91/corr_probe.py pivots     # step 1: smallest reliable pivot (offset 700)
    PYTHONPATH=portable .venv/bin/python experiments/turn_90_v2/t91/corr_probe.py compare    # steps 2-3: baseline / wait / wait + pivot (offset 800)
    PYTHONPATH=portable .venv/bin/python experiments/turn_90_v2/t91/corr_probe.py videos
CONTROLLER (Pi-portable composition of frozen parts; nothing retrained, every protective limit unchanged):
  1 the frozen c91_0k arc turn (c90_0k policy + the turn_90_v1 C90 controller: current braking, 1.0 s step in place, fade) runs until its
    own settle test passes (where the baseline would declare HOLD_HOME);
  2 WAIT wait_s = 1.0 s standing on the arc's stand controller, watching the Pi heading estimate (the BNO055 fused-heading model the arc
    already uses): error = sensed progress since the command - target, toward the commanded direction;
  3 TRIGGER (mode 'pivot'): at the end of the wait, if every 0.1 s average of the sensed error over the last trig_s = 0.5 s lies outside
    +-3 deg on the same side, issue ONE correction of -(mean sensed error over those 0.5 s), capped at 12 deg, to the frozen turn_90_v1
    P90 pivot controller (A1-derived p90_0k policy, P90 settings) started on the current pose; it pivots and settles by its own rules;
  4 HOLD_HOME is declared only after that (or right after the wait when not triggered); the scan / scored 5 s hold starts there; no
    further motion until a fresh command. A protective stop ends the episode.
  modes: 'baseline' (= c91_0k exactly), 'wait' (steps 1-2, then HOLD_HOME, never pivots), 'pivot' (1-4), 'force' (step 1 test: always pivot
  by force_deg toward (+) or against (-) the commanded direction).
OUTPUT results/corr_probe/: pivots.json (+ rows), compare.json (+ rows), REPORT.md, videos/
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t91_common as C  # noqa: E402

OUT = C.RESULTS / 'corr_probe'
ARC_NPZ = str(C.RUNS / 'C91' / 'checkpoints' / 'c91_0k.actor.npz')
PIV_NPZ = str(C.V1 / 'runs' / 'P90' / 'checkpoints' / 'p90_0k.actor.npz')
CORR = dict(wait_s=1.0, trig_s=0.5, avg_s=0.1, band_deg=3.0, cap_deg=12.0)
LAST = {}


class ArcPivotCorrect:
    HOLD_HOME = 'hold_home'

    def __init__(self, arc, mode, force_deg=None, p=None):
        self.arc, self.mode, self.force = arc, mode, force_deg
        self.p = {**CORR, **(p or {})}
        self.active, self.phase, self.piv = arc, 'arc', None
        self.info = {'mode': mode, 'triggered': False}
        self.extra_events = []
        self.t = 0.0
        self._yaw = None
        LAST['info'] = self.info

    # pass-throughs used by the runner / tracer
    @property
    def sas(self):
        return self.active.sas

    @property
    def turn(self):
        return getattr(self.active, 'turn', None)

    @property
    def walker(self):
        return self.arc.walker

    @property
    def events(self):
        piv = [{**e, 'kind': 'correction_' + str(e.get('kind'))} for e in (self.piv.events if self.piv else [])]
        return list(self.arc.events) + self.extra_events + piv

    def begin(self, obs, yaw):
        self._yaw = yaw
        return self.arc.begin(obs, yaw)

    def _cmd(self, deg, command_id, left):
        self.info.update(sign=1.0 if left else -1.0, A=abs(deg), yaw_cmd=self._yaw)
        return (self.arc.turn_left if left else self.arc.turn_right)(abs(deg), command_id=command_id)

    def turn_left(self, deg=15.0, command_id=None):
        return self._cmd(deg, command_id, True)

    def turn_right(self, deg=15.0, command_id=None):
        return self._cmd(deg, command_id, False)

    def stop_and_stand(self, command_id=None):
        return self.active.stop_and_stand(command_id=command_id)

    def emergency_stop(self, why='operator'):
        return self.active.emergency_stop(why)

    def status(self):
        if self.phase == 'arc':
            s = self.arc.status()
            return s if (s != self.HOLD_HOME or self.mode == 'baseline' or self.info.get('A') is None) else 'settling'
        if self.phase == 'done':
            return self.active.status()
        return 'settling' if self.phase == 'wait' else ('turning' if self.piv.status() != self.HOLD_HOME else 'settling')

    def pre_tick(self, dt):
        return self.active.pre_tick(dt)

    def err_sensed(self, yaw):
        return math.degrees(self.info['sign'] * (yaw - self.info['yaw_cmd'])) - self.info['A']

    def tick(self, obs, yaw, dt):
        self._yaw = yaw
        self.t += dt
        if self.phase == 'arc':
            out = self.arc.tick(obs, yaw, dt)
            if self.arc.status() == self.HOLD_HOME and self.info.get('A') is not None:
                if self.mode == 'baseline':
                    self.phase = 'done'
                else:
                    self.phase, self.tw, self.buf = 'wait', 0.0, []
                    self.info['t_arc_settled'] = self.t
            return out
        if self.phase == 'wait':
            out = self.arc.tick(obs, yaw, dt)
            self.buf.append(self.err_sensed(yaw))
            self.tw += dt
            if self.tw >= self.p['wait_s'] - 1e-9:
                n = max(1, int(round(self.p['trig_s'] / dt)))
                k = max(1, int(round(self.p['avg_s'] / dt)))
                last = np.array(self.buf[-n:])
                avgs = np.array([last[i:i + k].mean() for i in range(0, len(last) - k + 1, k)])
                e = float(last.mean())
                outside = bool(np.all(np.abs(avgs) > self.p['band_deg']) and (np.all(avgs > 0) or np.all(avgs < 0)))
                self.info.update(err_sensed_at_decision=e, outside_band=outside, t_decision=self.t)
                req = None
                if self.mode == 'force':
                    req = float(self.force)                                   # toward (+) / against (-) the commanded direction
                elif self.mode == 'pivot' and outside:
                    req = float(np.clip(-e, -self.p['cap_deg'], self.p['cap_deg']))
                if req is None or abs(req) < 0.5:
                    self.phase = 'done'
                else:
                    self._start_pivot(obs, yaw, req)
            return out
        out = self.active.tick(obs, yaw, dt)
        if self.phase == 'pivot' and self.piv.status() == self.HOLD_HOME and self.piv.turn is None and self.piv.events and \
                any(e.get('kind') == 'hold_home' for e in self.piv.events):
            self.phase = 'done'
            self.info['t_pivot_done'] = self.t
        return out

    def _start_pivot(self, obs, yaw, req):
        import t90_controllers as TC
        import t90_settings as S90
        import tip_policy as TP
        s = S90.SETTINGS['P90']['controller']
        self.piv = TC.make_pivot90(s['pivot'], s['sas'], s['t90'], turn_policy=TP.load_turn_policy(PIV_NPZ))
        self.piv.begin(obs, yaw)
        ccw = req * self.info['sign']                                       # + = counter-clockwise (turn_left)
        e = (self.piv.turn_left if ccw > 0 else self.piv.turn_right)(abs(req), command_id='CORR')
        self.info.update(triggered=True, request_deg=req, t_trigger=self.t, pivot_accepted=bool(e['accepted']),
                         yaw_at_trigger=yaw)
        self.extra_events.append({'t': round(self.t, 4), 'kind': 'correction_trigger', 'request_deg_toward_command': req, 'accepted': bool(e['accepted'])})
        self.active, self.phase = self.piv, 'pivot'
        if not e['accepted']:
            self.active, self.phase = self.arc, 'done'


def install():
    """t91_sim.build -> the composite when the spec carries 'corr' (worker-local patch)."""
    import t91_sim as M
    if getattr(M.build, '_corr', False):
        return
    orig = M.build

    def build(spec, walker=None, hook=None):
        c = orig({k: v for k, v in spec.items() if k != 'corr'}, walker, hook)
        if spec.get('corr') is None:
            return c
        return ArcPivotCorrect(c, spec['corr']['mode'], spec['corr'].get('force_deg'))
    build._corr = True
    M.build = build


def spec(mode, force_deg=None):
    import t91_sim as M
    s = M.spec_for('C90', {})
    s['policy'], s['name'] = ARC_NPZ, f'c91_0k+{mode}'
    s['corr'] = {'mode': mode, 'force_deg': force_deg}
    return s


def episode(mode, cell, seed, A, force_deg=None, keep=False):
    import stop_probe as SP
    import postmortem_c91 as PM
    install()
    LAST.clear()
    row, rows, plant = SP.trace(spec(mode, force_deg), cell, seed, A, keep_qpos=keep)
    info = dict(LAST.get('info', {}))
    out = {'mode': mode, 'force_deg': force_deg, 'cell': cell, 'seed': seed, 'angle_deg': A, 'direction': 'left' if A > 0 else 'right',
           'standable': row['standable'], 'outcome': row['outcome'], 'hold_failed': row['hold_failed'], 'unsafe_reason': row['unsafe_reason'] if row['unsafe'] else None}
    if not row['standable'] or not rows:
        return out, row, rows
    m = PM.marks(row, rows, A)
    o = PM.run_metrics(row, rows, m, abs(A))
    o.pop('feet_at_touchdown', None)
    out.update(o)
    tc = m['t_cmd']
    base_t = rows[0]['t'] - 0.02                      # controller clock (from its first tick) -> episode clock
    for k in ('t_arc_settled', 't_decision', 't_trigger', 't_pivot_done'):
        if info.get(k) is not None:
            out[k] = base_t + info[k] - tc
    out.update({k: info.get(k) for k in ('triggered', 'request_deg', 'err_sensed_at_decision', 'outside_band', 'pivot_accepted')})
    h = m['h']
    if info.get('t_trigger') is not None:
        it = int(np.searchsorted([r['t'] for r in rows], base_t + info['t_trigger']))
        out['heading_at_trigger_deg'] = float(h[min(it, len(h) - 1)])
        end = m['i_h'] if m['i_h'] is not None else len(rows) - 1
        out['pivot_achieved_true_deg'] = float(h[end] - h[min(it, len(h) - 1)])
        out['pivot_achieved_sensed_deg'] = float(m['hs'][end] - m['hs'][min(it, len(h) - 1)])
        out['pivot_torso_displacement_mm'] = 1000 * float(np.linalg.norm(rows[end]['xy'] - rows[min(it, len(h) - 1)]['xy']))
        out['pivot_stopped'] = bool(row['unsafe'])
        out['pivot_duration_s'] = (rows[end]['t'] - rows[min(it, len(h) - 1)]['t'])
    if m['i_h'] is not None:
        out['final_true_err_deg'] = float(h[m['i_h']] - abs(A))
        out['final_sensed_err_deg'] = float(m['hs'][m['i_h']] - abs(A))
    if abs(A) == 90:
        out['geometry'] = {k: v for k, v in SP.geometry(rows, m, A).items() if k != 'path_xy_mm_every_5'}
    out['time_to_still_hold_done_s'] = (o['turn_s'] + C.HOLD_S) if o.get('turn_s') == o.get('turn_s') and o.get('turn_s') is not None else None
    return out, row, rows


def _w_force(task):
    try:
        o, _, _ = episode('force', task['cell'], task['seed'], task['angle_deg'], task['force_deg'])
        return [o]
    except Exception as ex:
        import traceback
        return [{**task, 'error': repr(ex), 'tb': traceback.format_exc()}]


def _w_cmp(task):
    try:
        res = []
        for mode in ('baseline', 'wait', 'pivot'):
            o, _, _ = episode(mode, task['cell'], task['seed'], task['angle_deg'])
            res.append(o)
        return res
    except Exception as ex:
        import traceback
        return [{**task, 'error': repr(ex), 'tb': traceback.format_exc()}]


def pool(fn, tasks, workers, label):
    import multiprocessing as mp
    out, t0 = [], time.time()
    with mp.get_context('spawn').Pool(workers) as p:
        for i, r in enumerate(p.imap_unordered(fn, tasks, chunksize=1)):
            out += r
            if (i + 1) % max(1, len(tasks) // 10) == 0:
                print(f'  [{label}] {i + 1}/{len(tasks)}, {time.time() - t0:.0f} s', flush=True)
    return out, time.time() - t0


def q(v, p):
    return float(np.percentile(v, p)) if v else None


# ------------------------------------------------------------------------------------------------ step 1
REQ = (2.0, 4.0, 6.0, -2.0, -4.0, -6.0)
REPEATABLE = dict(sizes=(4.0, 6.0), p90_abs_residual_max_deg=2.0, wrong_way_max=0.05, stop_max=0.03)


def pivots(workers):
    C.assert_blocks()
    C.assert_baseline_hardware()
    C.book_dev('corrective pivot: requested vs achieved', 700, 10, ['force +-2/4/6'], [90])
    tasks = [dict(cell=cl, seed=s, angle_deg=sg * 90.0, force_deg=r) for cl in C.CS.CELL_NAMES for s in C.seed_list('T91_DEV', cl, 10, 700)
             for sg in (+1, -1) for r in REQ]
    rows, wall = pool(_w_force, tasks, workers, 'pivots')
    ok = [r for r in rows if 'error' not in r and r.get('standable') and r.get('triggered')]
    res = {'requests_deg_toward_command': REQ, 'dev_offset': 700, 'wall_s': wall, 'errors': sum('error' in r for r in rows),
           'attempted': len([r for r in rows if 'error' not in r and r.get('standable')]),
           'arc_stopped_before_pivot': sum(1 for r in rows if 'error' not in r and r.get('standable') and not r.get('triggered')),
           'criterion': REPEATABLE, 'by_request': {}, 'by_request_cell': {}}
    for r0 in REQ:
        for d in ('left', 'right', 'both'):
            rr = [r for r in ok if r['force_deg'] == r0 and (d == 'both' or r['direction'] == d)]
            ach = [r['pivot_achieved_true_deg'] for r in rr if r.get('pivot_achieved_true_deg') is not None and not r['pivot_stopped']]
            res['by_request'].setdefault(str(r0), {})[d] = {
                'n': len(rr), 'achieved_median': q(ach, 50), 'achieved_p10': q(ach, 10), 'achieved_p90': q(ach, 90),
                'abs_residual_p90': q([abs(a - r0) for a in ach], 90), 'abs_residual_median': q([abs(a - r0) for a in ach], 50),
                'wrong_way': sum(1 for a in ach if a * r0 < -0.5), 'wrong_way_rate': (sum(1 for a in ach if a * r0 < -0.5) / len(ach)) if ach else None,
                'stops': sum(r['pivot_stopped'] for r in rr), 'stop_rate': sum(r['pivot_stopped'] for r in rr) / max(len(rr), 1),
                'stop_reasons': {k: sum(r.get('unsafe_reason') == k for r in rr) for k in {r.get('unsafe_reason') for r in rr if r['pivot_stopped']}},
                'extra_displacement_mm_median': q([r['pivot_torso_displacement_mm'] for r in rr if not r['pivot_stopped']], 50),
                'extra_displacement_mm_p90': q([r['pivot_torso_displacement_mm'] for r in rr if not r['pivot_stopped']], 90),
                'slide_from_touchdown_mm_median': q([r['slide_from_touchdown_mm'] for r in rr if r.get('slide_from_touchdown_mm') is not None], 50),
                'slide_from_touchdown_mm_p90': q([r['slide_from_touchdown_mm'] for r in rr if r.get('slide_from_touchdown_mm') is not None], 90),
                'duration_s_median': q([r['pivot_duration_s'] for r in rr if not r['pivot_stopped']], 50)}
        for cl in C.CS.CELL_NAMES:
            rr = [r for r in ok if r['force_deg'] == r0 and r['cell'] == cl and not r['pivot_stopped']]
            ach = [r['pivot_achieved_true_deg'] for r in rr]
            res['by_request_cell'].setdefault(str(r0), {})[cl] = {'n': len(rr), 'achieved_median': q(ach, 50), 'p10': q(ach, 10), 'p90': q(ach, 90)}
    crit = REPEATABLE
    chk = {}
    for r0 in crit['sizes']:
        for sgn in (+1, -1):
            b = res['by_request'][str(sgn * r0)]['both']
            chk[str(sgn * r0)] = {'abs_residual_p90_ok': b['abs_residual_p90'] is not None and b['abs_residual_p90'] <= crit['p90_abs_residual_max_deg'],
                                  'wrong_way_ok': (b['wrong_way_rate'] or 0) <= crit['wrong_way_max'], 'stops_ok': b['stop_rate'] <= crit['stop_max']}
    res['repeatability_checks'] = chk
    res['repeatable'] = all(all(v.values()) for v in chk.values())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'pivots_rows.json').write_text(json.dumps(rows, default=float))
    (OUT / 'pivots.json').write_text(json.dumps(res, indent=1, default=float))
    plot_pivots(ok)
    return res


def plot_pivots(ok):
    from PIL import Image, ImageDraw, ImageFont
    try:
        F = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', 14)
        FB = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Bold.ttf', 16)
    except OSError:
        F = FB = ImageFont.load_default()
    cells = C.CS.CELL_NAMES
    W, H = 1800, 980
    img = Image.new('RGB', (W, H), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.text((16, 10), 'Corrective pivot from post-arc stopping poses: requested vs achieved TRUE rotation (deg, + = toward the commanded direction). '
           'Dashed = perfect; dots = episodes (blue: turn_left episodes, orange: turn_right); x = protective stop', fill=(0, 0, 0), font=FB)
    pw, ph = (W - 40) // 3, (H - 80) // 2
    col = {'left': (37, 110, 214), 'right': (232, 104, 30)}
    for j, cl in enumerate(cells):
        x0, y0 = 20 + (j % 3) * pw, 50 + (j // 3) * ph
        x1, y1 = x0 + pw - 20, y0 + ph - 30
        X = lambda v: x0 + 40 + (x1 - x0 - 50) * (v + 9) / 18
        Y = lambda v: y1 - 20 - (y1 - y0 - 50) * (v + 12) / 24
        d.rectangle([x0, y0, x1, y1], outline=(200, 200, 200))
        d.text((x0 + 8, y0 + 4), cl, fill=(0, 0, 0), font=FB)
        for v in (-12, -6, -3, 0, 3, 6, 12):
            d.line([(X(-9), Y(v)), (X(9), Y(v))], fill=(236, 236, 236))
            d.text((x0 + 4, Y(v) - 8), f'{v}', fill=(110, 110, 110), font=F)
        for v in (-6, -4, -2, 0, 2, 4, 6):
            d.text((X(v) - 6, y1 - 16), f'{v}', fill=(110, 110, 110), font=F)
        for k in range(36):
            a, b = -9 + k * 0.5, -9 + k * 0.5 + 0.25
            d.line([(X(a), Y(a)), (X(b), Y(b))], fill=(120, 120, 120))
        rng = np.random.default_rng(1)
        for r in ok:
            if r['cell'] != cl:
                continue
            xr = r['force_deg'] + (0.35 if r['direction'] == 'right' else -0.35) + rng.uniform(-0.15, 0.15)
            if r['pivot_stopped']:
                yy = Y(0)
                d.line([(X(xr) - 4, yy - 4), (X(xr) + 4, yy + 4)], fill=(220, 40, 40), width=2)
                d.line([(X(xr) - 4, yy + 4), (X(xr) + 4, yy - 4)], fill=(220, 40, 40), width=2)
            elif r.get('pivot_achieved_true_deg') is not None:
                a = max(-12, min(12, r['pivot_achieved_true_deg']))
                d.ellipse([X(xr) - 3, Y(a) - 3, X(xr) + 3, Y(a) + 3], fill=col[r['direction']])
        d.text((x0 + pw // 2 - 60, y1 + 4), 'requested (deg)', fill=(80, 80, 80), font=F)
    img.save(OUT / 'pivot_requested_vs_achieved.png')


# ------------------------------------------------------------------------------------------------ steps 2-3
def summ(rows):
    out = {}
    for d in ('left', 'right', 'both'):
        rr = [r for r in rows if 'error' not in r and r.get('standable') and (d == 'both' or r['direction'] == d)]
        o = lambda k: sum(r['outcome'] == k for r in rr)
        fe = [r['final_true_err_deg'] for r in rr if r.get('final_true_err_deg') is not None]
        miss = [r for r in rr if r['outcome'] == 'heading_miss']
        out[d] = {'scored': len(rr), 'success': o('success'), 'stops': o('stop'), 'heading_miss': len(miss),
                  'undershoot': sum((r.get('heading_err_deg') or 0) < 0 for r in miss), 'overshoot': sum((r.get('heading_err_deg') or 0) > 0 for r in miss),
                  'hold_fail': o('hold_fail'), 'hold_fail_limits': {k: sum(k in r['hold_failed'] for r in rr if r['outcome'] == 'hold_fail') for k in ('slide', 'drift', 'yaw', 'tilt', 'loaded', 'stayed', 'liftoff')},
                  'stop_reasons': {k: sum(r.get('unsafe_reason') == k for r in rr) for k in sorted({r.get('unsafe_reason') for r in rr if r['outcome'] == 'stop'})},
                  'triggered': sum(bool(r.get('triggered')) for r in rr),
                  'final_abs_err_median': q([abs(x) for x in fe], 50), 'final_abs_err_p95': q([abs(x) for x in fe], 95),
                  'final_err_p05': q(fe, 5), 'final_err_p95': q(fe, 95), 'within_3deg': sum(abs(x) <= 3 for x in fe),
                  'slide_from_touchdown_median': q([r['slide_from_touchdown_mm'] for r in rr if r.get('slide_from_touchdown_mm') is not None], 50),
                  'slide_from_touchdown_p90': q([r['slide_from_touchdown_mm'] for r in rr if r.get('slide_from_touchdown_mm') is not None], 90),
                  'endpoint_err_mm_median': q([r['geometry']['endpoint_err_mm'] for r in rr if r.get('geometry')], 50),
                  'displacement_mm_median': q([r['geometry']['displacement_mm'] for r in rr if r.get('geometry')], 50),
                  'time_to_still_hold_done_median_s': q([r['time_to_still_hold_done_s'] for r in rr if r.get('time_to_still_hold_done_s') is not None], 50),
                  'time_to_still_hold_done_p95_s': q([r['time_to_still_hold_done_s'] for r in rr if r.get('time_to_still_hold_done_s') is not None], 95)}
    return out


def paired(rows, a, b, A):
    key = lambda r: (r['cell'], r['seed'], r['angle_deg'])
    ra = {key(r): r for r in rows if r.get('mode') == a and abs(r['angle_deg']) == A and r.get('standable')}
    tr = {}
    for r in rows:
        if r.get('mode') != b or abs(r['angle_deg']) != A or key(r) not in ra:
            continue
        k = f"{ra[key(r)]['outcome']}->{r['outcome']}"
        tr[k] = tr.get(k, 0) + 1
    g = sum(v for k, v in tr.items() if not k.startswith('success') and k.endswith('->success'))
    l = sum(v for k, v in tr.items() if k.startswith('success->') and not k.endswith('success'))
    n = g + l
    p = 1.0 if n == 0 else float(sum(math.comb(n, k) for k in range(g, n + 1)) / 2 ** n)
    return {'gained': g, 'lost': l, 'misses_to_success': tr.get('heading_miss->success', 0), 'mcnemar_one_sided_p': p,
            'transitions': dict(sorted(tr.items(), key=lambda kv: -kv[1]))}


def compare(workers):
    C.assert_blocks()
    C.assert_baseline_hardware()
    C.book_dev('corrective pivot: baseline / wait / wait + pivot', 800, 20, ['baseline', 'wait', 'pivot'], [90, 45, 15])
    tasks = [dict(cell=cl, seed=s, angle_deg=sg * A) for A, n in ((90.0, 20), (45.0, 10), (15.0, 10)) for cl in C.CS.CELL_NAMES
             for s in C.seed_list('T91_DEV', cl, n, 800) for sg in (+1, -1)]
    rows, wall = pool(_w_cmp, tasks, workers, 'compare')
    res = {'corr': CORR, 'dev_offset': 800, 'wall_s': wall, 'errors': sum('error' in r for r in rows),
           'by_mode': {m: {str(A): summ([r for r in rows if r.get('mode') == m and abs(r['angle_deg']) == A]) for A in (90, 45, 15)} for m in ('baseline', 'wait', 'pivot')},
           'paired': {f'{a}->{b}': {str(A): paired(rows, a, b, A) for A in (90, 45, 15)} for a, b in (('baseline', 'wait'), ('baseline', 'pivot'), ('wait', 'pivot'))}}
    trig = [r for r in rows if r.get('mode') == 'pivot' and r.get('triggered')]
    res['triggered_pivots'] = {'n': len(trig), 'stopped': sum(r['outcome'] == 'stop' for r in trig),
                               'request_abs_median': q([abs(r['request_deg']) for r in trig], 50),
                               'residual_true_err_after_median': q([abs(r['final_true_err_deg']) for r in trig if r.get('final_true_err_deg') is not None], 50),
                               'outcomes': {k: sum(r['outcome'] == k for r in trig) for k in ('success', 'heading_miss', 'hold_fail', 'stop', 'no_hold')}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'compare_rows.json').write_text(json.dumps(rows, default=float))
    (OUT / 'compare.json').write_text(json.dumps(res, indent=1, default=float))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['pivots', 'compare', 'videos'])
    ap.add_argument('--workers', type=int, default=7)
    a = ap.parse_args()
    if a.mode == 'pivots':
        r = pivots(a.workers)
        for k, v in r['by_request'].items():
            b = v['both']
            print(f"req {k:>5}: n {b['n']} achieved med {b['achieved_median']} p10/p90 {b['achieved_p10']}/{b['achieved_p90']} |res| p90 {b['abs_residual_p90']} "
                  f"wrong-way {b['wrong_way']} stops {b['stops']} {b['stop_reasons']} disp med {b['extra_displacement_mm_median']} slide med {b['slide_from_touchdown_mm_median']} "
                  f"dur {b['duration_s_median']} | L med {v['left']['achieved_median']} R med {v['right']['achieved_median']}")
        print('checks', r['repeatability_checks'], 'REPEATABLE' if r['repeatable'] else 'NOT repeatable', 'arc stopped before pivot', r['arc_stopped_before_pivot'])
    elif a.mode == 'compare':
        r = compare(a.workers)
        for m, x in r['by_mode'].items():
            for A in ('90', '45', '15'):
                b = x[A]
                print(m, A, {d: (b[d]['success'], b[d]['scored'], b[d]['stops']) for d in ('left', 'right')}, 'miss', b['both']['heading_miss'], 'hf', b['both']['hold_fail'],
                      'trig', b['both']['triggered'], '|err| med/p95', b['both']['final_abs_err_median'], b['both']['final_abs_err_p95'], 'slide', b['both']['slide_from_touchdown_median'],
                      't', b['both']['time_to_still_hold_done_median_s'])
        print(json.dumps(r['paired'], indent=0)[:2500])
        print(r['triggered_pivots'])
    else:
        import corr_videos
        corr_videos.main()


if __name__ == '__main__':
    main()
