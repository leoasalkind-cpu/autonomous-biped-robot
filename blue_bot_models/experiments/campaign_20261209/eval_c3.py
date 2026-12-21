#!/usr/bin/env python3
"""2026-12-09 campaign evaluation + report (SIMULATION ONLY, Mac). Harness = the overnight evalc.py (Pi tilt rule every tick, every Pi
protection, 1.839 kg with the converter at its ESTIMATED position, both surfaces, both cover placements, 10 s at 0.025 m/s; V19 = walk 10 s ->
Stop_and_Stand -> hold 3 s -> Walk_Forward 5 s from standing -> Stop_and_Stand -> hold 2 s).

  DEV3  (seeds 28100000..): checkpoint selection only. Per model 40 nominal + 40 stress walks (5 conditions x 2 seeds x 2 surfaces x 2 placements).
  HELD3 (seeds 28500000.., never used before): the comparison. Reference parent, branch parent and the selected child on identical starts:
        160 nominal + 200 stress (5 conditions x 10 seeds x 4).
Selection key (reliability first): DEV failures (nominal + stress), falls, then V13 time > 13 deg estimated / V19 braking + restart failures,
then |sideways offset| median, then -distance.
A/B rule (fixed before the results): a child earns a physical A/B test only if, on HELD3 at 1.839 kg,
  falls <= reference; nominal failures <= reference; stress failures <= reference + 2; distance median >= 0.95 x reference;
  V13: time > 13 deg estimated <= 0.6 x reference (keeps the V13.2 pitch gain);
  V19: full-session successes (walk + brake hold + restart walk + hold) >= reference - 2 and |sideways| median <= reference.
    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python experiments/campaign_20261209/eval_c3.py [--report-only]
"""
import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = HERE.parents[1]
sys.path.insert(0, str(HERE))
import c3  # noqa: E402,F401  (paths)
import evalc as E  # noqa: E402

RES = HERE / 'results'
STATUS = RES / 'eval_status.json'
E.SEEDS.update({'DEV3': 28100000, 'HELD3': 28500000})
STRESS = [c for c in E.STRESS if c != 'nominal']
REF = {'v13': ('v13_cl_str_4000k', PKG / 'experiments/walk_v13_2/parent/checkpoint_4000k.zip'),
       'v19': ('v19_sess_w6000k', PKG / 'experiments/night_v19/runs/w19_20261206/C_L125/checkpoints/checkpoint_6000k.zip')}
BRANCH = {'v13': 'v13_3_robust', 'v19': 'v19_4_startup'}
WORKERS = 9
MAX_CANDS = 8


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def st_load():
    return json.loads(STATUS.read_text()) if STATUS.exists() else {'log': []}


def st_save(s):
    STATUS.write_text(json.dumps(s, indent=1, default=str))


def say(s, m):
    line = f"{time.strftime('%H:%M:%S')} {m}"
    print(line, flush=True)
    s['log'].append(line)
    st_save(s)


def candidates(fam):
    b = BRANCH[fam]
    run = HERE / 'runs' / b
    ck = sorted((run / 'checkpoints').glob('c3_*k.zip'), key=lambda p: int(p.stem.split('_')[1][:-1]))
    ck = [p for p in ck if int(p.stem.split('_')[1][:-1]) >= 800]
    if len(ck) > MAX_CANDS - 1:                                   # evenly spaced, always keeping the newest
        idx = sorted({round(i * (len(ck) - 1) / (MAX_CANDS - 2)) for i in range(MAX_CANDS - 1)})
        ck = [ck[i] for i in idx]
    fin = sorted((run / 'final').glob('c3_final_*k.zip'))
    return [(f'{b}@{p.stem}', p) for p in ck + fin[-1:]]


def models_base(fam):
    B = c3.BRANCHES[BRANCH[fam]]
    return [REF[fam], (B['parent_label'], Path(str(B['parent']) + '.zip'))]


def failed_walk(r):
    return bool(r['stop']) and (r['family'] == 'v13' or r['stop_t'] <= E.WALK_S + 0.02 + 1e-9)


def is_fall(cls):
    return bool(cls) and cls.startswith('sim fall')


def agg(rows):
    """per-model aggregate from evalc rows (any condition mix)."""
    n = len(rows)
    walk_fail = [r for r in rows if failed_walk(r)]
    a = {'n': n, 'completed': n - len(walk_fail), 'falls': sum(1 for r in walk_fail if is_fall(r['stop_class'])),
         'watchdog': dict(Counter(r['stop'] for r in walk_fail if not is_fall(r['stop_class']))), 'failures': len(walk_fail)}
    a['fail_ci'] = E.wilson(a['failures'], n)
    a['fall_ci'] = E.wilson(a['falls'], n)
    med = lambda v: float(sorted(v)[len(v) // 2]) if v else None  # noqa: E731
    mean = lambda v: float(sum(v) / len(v)) if v else None  # noqa: E731
    a['dist_med'] = med([r['dist_m'] for r in rows])
    C = [r for r in rows if not failed_walk(r)]
    a['lat_signed_mean_cm'] = mean([100 * r['lat_end_m'] for r in C])
    a['lat_abs_med_cm'] = med([abs(100 * r['lat_end_m']) for r in C])
    a['head_abs_med_deg'] = med([abs(r['head_end_deg']) for r in C if r['head_end_deg'] is not None])
    a['above_adj'] = {k: mean([r['above_s'][f'adj_{k}'] for r in rows]) for k in (13, 14, 15)}
    a['foot'] = {side: {k: med([r['foot'][side][k] for r in C if r['foot'][side].get(k) is not None]) for k in ('stance_share', 'step_mm', 'lift_mm', 'slip_mmps')}
                 for side in ('phys_left', 'phys_right')}
    if rows and rows[0]['family'] == 'v19':
        walked = [r for r in rows if not failed_walk(r)]
        hold = [r for r in walked if (r.get('brake') or {}).get('hold_ok')]
        rr = [r for r in rows if r.get('restart_reached')]
        rw = [r for r in rr if r['restart'].get('walk_completed')]
        rwf = [r for r in rr if not r['restart'].get('walk_completed')]
        rh = [r for r in rr if r['restart'].get('hold_ok')]
        a['phases'] = {'walk': [len(walked), n], 'brake_hold': [len(hold), len(walked)], 'restart_reached': [len(rr), n],
                       'restart_walk': [len(rw), len(rr)],
                       'restart_fail_reasons': dict(Counter(f"{r['restart'].get('stop')}{' (first 1 s)' if (r['restart'].get('stop_t_rel') or 9) < 1 else ''}"
                                                            for r in rwf)),
                       'restart_falls': sum(1 for r in rwf if is_fall(r['restart'].get('stop_class'))),
                       'restart_hold': [len(rh), len(rr)], 'session_ok': [len(rh), n],
                       'restart_first1s_peak_roll_med': med([r['restart'].get('first_1s_peak_roll_abs_deg') for r in rr if r['restart'].get('first_1s_peak_roll_abs_deg') is not None]),
                       'restart_first1s_peak_pitch_med': med([r['restart'].get('first_1s_peak_pitch_deg') for r in rr if r['restart'].get('first_1s_peak_pitch_deg') is not None])}
        a['brake_fail'] = len(walked) - len(hold)
        a['restart_fail'] = len(rr) - len(rh)
    return a


def sel_key(a, fam):
    third = a['above_adj'][13] if fam == 'v13' else a.get('brake_fail', 0) + a.get('restart_fail', 0)
    return (a['failures'], a['falls'], round(third, 4), a['lat_abs_med_cm'] if a['lat_abs_med_cm'] is not None else 99, -(a['dist_med'] or 0))


def dev(fam, s):
    models = models_base(fam) + candidates(fam)
    T = E.tasks(models, fam, 'DEV3', 10, ('nominal',)) + E.tasks(models, fam, 'DEV3', 2, tuple(STRESS), offset=1000)
    say(s, f'DEV {fam}: {len(models)} models, {len(T)} walks')
    rows = E.pool(T, WORKERS, lambda i, n: say(s, f'DEV {fam} {i}/{n}') if i % 240 == 0 or i == n else None)
    (RES / f'dev_{fam}_rows.json').write_text(E.dumps(rows))
    A = {lbl: agg([r for r in rows if r['label'] == lbl]) for lbl, _ in models}
    kids = [lbl for lbl, _ in models[2:]]
    ranked = sorted(kids, key=lambda l: sel_key(A[l], fam))
    best = ranked[0]
    zp = dict(models)[best]
    s.setdefault('dev', {})[fam] = {'ranking': [(l, sel_key(A[l], fam)) for l in ranked], 'best': best, 'best_zip': str(zp),
                                    'best_sha256': sha(zp), 'best_vecnormalize_sha256': sha(str(zp)[:-4] + '_vecnormalize.pkl'), 'agg': A}
    say(s, f'DEV {fam}: best {best} key {sel_key(A[best], fam)}')


def held(fam, s):
    d = s['dev'][fam]
    models = models_base(fam) + [(d['best'], Path(d['best_zip']))]
    T = E.tasks(models, fam, 'HELD3', 40, ('nominal',)) + E.tasks(models, fam, 'HELD3', 10, tuple(STRESS), offset=1000)
    say(s, f'HELD {fam}: {len(T)} walks')
    rows = E.pool(T, WORKERS, lambda i, n: say(s, f'HELD {fam} {i}/{n}') if i % 240 == 0 or i == n else None)
    (RES / f'held_{fam}_rows.json').write_text(E.dumps(rows))
    out = {}
    for lbl, _ in models:
        R = [r for r in rows if r['label'] == lbl]
        out[lbl] = {'nominal': agg([r for r in R if r['cond'] == 'nominal']), 'stress': agg([r for r in R if r['cond'] != 'nominal']),
                    'stress_by_cond': {c: agg([r for r in R if r['cond'] == c]) for c in STRESS},
                    'nominal_by_surface': {sf: agg([r for r in R if r['cond'] == 'nominal' and r['surface'] == sf]) for sf in E.SURF}}
    s.setdefault('held', {})[fam] = {'models': [(l, str(z)) for l, z in models], 'agg': out}
    st_save(s)


def earned(fam, ref, kid):
    rn, kn, rs, ks = ref['nominal'], kid['nominal'], ref['stress'], kid['stress']
    why = []
    if kn['falls'] + ks['falls'] > rn['falls'] + rs['falls']:
        why.append(f"more falls ({kn['falls'] + ks['falls']} vs {rn['falls'] + rs['falls']})")
    if kn['failures'] > rn['failures']:
        why.append(f"more nominal failures ({kn['failures']} vs {rn['failures']})")
    if ks['failures'] > rs['failures'] + 2:
        why.append(f"more stress failures ({ks['failures']} vs {rs['failures']}, tolerance +2)")
    if (kn['dist_med'] or 0) < 0.95 * (rn['dist_med'] or 0):
        why.append(f"distance below 95 % of the reference ({kn['dist_med']:.3f} vs {rn['dist_med']:.3f} m)")
    if fam == 'v13' and kn['above_adj'][13] > 0.6 * rn['above_adj'][13]:
        why.append(f"pitch gain not kept (time > 13 deg est. {kn['above_adj'][13]:.2f} vs reference {rn['above_adj'][13]:.2f} s)")
    if fam == 'v19':
        if kn['phases']['session_ok'][0] < rn['phases']['session_ok'][0] - 2:
            why.append(f"fewer full sessions ({kn['phases']['session_ok'][0]} vs {rn['phases']['session_ok'][0]})")
        if (kn['lat_abs_med_cm'] or 99) > (rn['lat_abs_med_cm'] or 0):
            why.append(f"sideways offset not reduced ({kn['lat_abs_med_cm']:.1f} vs {rn['lat_abs_med_cm']:.1f} cm)")
    return (not why), why


# ------------------------------------------------------------------ report
def f(x, d=1):
    return '-' if x is None else f'{x:.{d}f}'


def wd(w):
    return ', '.join(f'{k} {v}' for k, v in sorted(w.items(), key=lambda kv: -kv[1])) or 'none'


def pct(ci):
    return f'{100 * ci[0]:.1f}-{100 * ci[1]:.1f} %'


def report(s):
    L = []
    camp = json.loads((HERE / 'campaign.json').read_text())
    done_fams = [fam for fam in ('v13', 'v19') if fam in s.get('held', {})]
    L.append('# Blue-Bot three-hour campaign, 2026-12-09 (SIMULATION ONLY, Mac)\n')
    L.append(f"Generated {time.strftime('%Y-%m-%d %H:%M')}. Campaign start {camp['campaign_start']}, training until {camp['train_end']}, report deadline {camp['hard_deadline']}. "
             f"Code: `experiments/campaign_20261209/` (c3.py, env_c3.py, train_c3.py, supervise_c3.py, eval_c3.py, diag_c3.py).\n")
    if len(done_fams) < 2:
        L.append(f"**STATUS: INCOMPLETE** - held-out evaluation finished for: {', '.join(done_fams) or 'none'}. Remaining: "
                 f"{', '.join(x for x in ('v13', 'v19') if x not in done_fams)}. Log: `experiments/campaign_20261209/eval.log`.\n")
    L.append('## Physics and protections\n')
    L.append('- **Training and evaluation mass 1.839 kg** (measured). Simulator: V7 placement at 1.76 kg + the 79 g converter merged into the torso. '
             '**The converter position is ESTIMATED** (CAD torso CoM, (11.7, -0.1, 359.2) mm forward/left/up; the CAD has no shelf). Training jittered it per episode '
             '(±15 mm forward, ±10 mm lateral, ±40 mm vertical) so no policy depends on the estimate; evaluation uses the estimate itself.')
    L.append('- Pi protections: evaluation applies the Pi tilt rule (15.0° + 0.5°·forward share, cap 15.5°) every tick plus rotation 3 rad/s, heading 20°, joint lag, '
             'target step; training kept the env stops (15° total tilt, which is never looser than the Pi rule) and the same rotation / heading stops.')
    L.append('- Seeds: DEV3 (28100000..) for diagnosis-free selection; **HELD3 (28500000..), never used before**, for the comparison. The overnight FINAL seeds informed the diagnosis only.\n')
    L.append('## Diagnosis (overnight rows at 1.839 kg; `results/diag_c3.json`)\n')
    L.append('- **V13.2 7000k**: its 14/200 stress failures vs the parent\'s 4/200 are mostly **heading watchdog stops during steady walking (3-10 s)** under delay +20 ms (3), grip ×0.8 (2), IMU roll ±2 (3) '
             'and IMU pitch (1); seed 27501003 alone accounts for 4. The parent\'s stress stops were early gyro stops (< 1 s). The pitch gain held on both surfaces.')
    L.append('- **V19.2 children**: the extra tilt stops are **combined roll ≈ 11° + forward pitch ≈ 11-12° in the first second of the initial walk** (straiter: 10 of 13 tilt stops < 1 s; '
             'sym: 6 < 1 s, 2 at 1-3 s, 5 steady). Braking was not the problem (holds 143/144 and 144/144 of walks that reached braking), and restart-from-standing failures were rare '
             '(3-4 per 144, none in the first second). **Next branch: v19.2_straiter_sym 3000k** - best braking and restart record (144/144 holds, 141/144 restarts) with the children\'s distance '
             'and fewer heading stops than the parent; the branch targets its first-second tilt margin.')
    L.append('- **Foot symmetry** (completed walks, all four models): step length L-R correlates with final heading (r = -0.66 to -0.76), swing lift L-R with signed sideways offset '
             '(r = +0.25 to +0.52); stance-time share (the overnight sym target) is weak and inconsistent (r = -0.07 to +0.36). No asymmetry measure was larger in walks that later failed, '
             'so symmetry is a straightness lever, not a reliability one. Applied: mild, absolute-value step-length and lift symmetry costs at touchdowns (no fixed steering).')
    L.append('- **Drift direction**: in simulation the average is leftward (+2.7 to +3.7 cm); IMU roll -2° pushes the parent further left (+5.7 cm), roll +2° to ~0. The physical robot drifted right. '
             'Training randomizes IMU roll of both signs (and converter lateral position), and the report shows both roll stresses separately.\n')
    L.append('## Branches trained\n')
    for b, B in c3.BRANCHES.items():
        stf = HERE / 'runs' / b / 'train_state.json'
        ts = json.loads(stf.read_text()) if stf.exists() else {}
        h = (ts.get('history') or [{}])[-1]
        L.append(f"- **{b}** (family {B['family']}): parent `{Path(str(B['parent'])).relative_to(PKG)}` (sha256 `{ts.get('parent_sha256', '?')}`), shaping {B['shape']}, stress p {c3.STRESS_P}; "
                 f"trained {ts.get('started', '?')} -> {ts.get('updated', '?')}, {(ts.get('final') or {}).get('steps', h.get('steps'))} steps, {len(ts.get('checkpoints') or [])} checkpoints, "
                 f"recoveries: {len(ts.get('resumes') or [])} resume(s). Last training window: completion {f(h.get('completed'), 2)} (nominal {f(h.get('completed_nominal'), 2)}, stress {f(h.get('completed_stress'), 2)}).")
    ev = (HERE / 'events.log').read_text().splitlines() if (HERE / 'events.log').exists() else []
    L.append('- Supervisor events: ' + '; '.join(x[11:] for x in ev if 'exited' in x or 'STALL' in x or 'NOT' in x) if any('exited' in x or 'STALL' in x for x in ev) else '- Supervisor events: no trainer failures.')
    L.append('')
    for fam in ('v13', 'v19'):
        if fam not in s.get('dev', {}):
            continue
        d = s['dev'][fam]
        L.append(f"### DEV3 selection, {fam}\n")
        L.append('| model | DEV failures (nominal+stress) / walks | falls | ' + ('time > 13° est. (s)' if fam == 'v13' else 'brake + restart failures') + ' | abs sideways median (cm) | distance (m) |')
        L.append('|---|---|---|---|---|---|')
        for lbl, a in d['agg'].items():
            third = f(a['above_adj'][13], 2) if fam == 'v13' else str(a.get('brake_fail', 0) + a.get('restart_fail', 0))
            L.append(f"| {lbl}{' **(selected)**' if lbl == d['best'] else ''} | {a['failures']}/{a['n']} | {a['falls']} | {third} | {f(a['lat_abs_med_cm'])} | {f(a['dist_med'], 3)} |")
        L.append('')
    verdicts = {}
    for fam in done_fams:
        H = s['held'][fam]
        A = H['agg']
        lbls = [l for l, _ in H['models']]
        ref, par, kid = lbls
        L.append(f"## {fam.upper()} - held-out comparison (HELD3, 1.839 kg, Pi protections)\n")
        L.append('Counts are per walk; nominal = 160 walks (40 seeds × 2 surfaces × 2 placements), stress = 200 (grip ×0.8, +20 ms delay, IMU roll +2°, IMU roll -2°, IMU pitch +2°; 40 each).\n')
        hdr = ('| model | role | training mass | completions | falls (95 % CI) | watchdog stops by cause | all failures (95 % CI) | stress failures / 200 (falls) | distance median (m) | '
               'sideways at 10 s signed mean / abs median (cm) | abs heading median (deg) |' + (' time > 13 / 14 / 15° est. (s per walk) |' if fam == 'v13' else ''))
        L.append(hdr)
        L.append('|' + '---|' * (hdr.count('|') - 1))
        roles = {ref: ('reference parent (frozen, on the Pi)', '1.755-1.855' if fam == 'v13' else '1.71-1.81'),
                 par: ('branch parent (overnight child)', '1.755-1.855' if fam == 'v13' else '1.71-1.81'), kid: ('**new child**', '1.839 (converter jittered)')}
        for l in lbls:
            n, st_ = A[l]['nominal'], A[l]['stress']
            row = (f"| {l} | {roles[l][0]} | {roles[l][1]} kg | {n['completed']}/{n['n']} | {n['falls']}/{n['n']} ({pct(n['fall_ci'])}) | {wd(n['watchdog'])} | "
                   f"{n['failures']}/{n['n']} ({pct(n['fail_ci'])}) | {st_['failures']} ({st_['falls']}) | {f(n['dist_med'], 3)} | {f(n['lat_signed_mean_cm'], 1)} / {f(n['lat_abs_med_cm'], 1)} | "
                   f"{f(n['head_abs_med_deg'], 1)} |")
            if fam == 'v13':
                row += f" {f(n['above_adj'][13], 2)} / {f(n['above_adj'][14], 2)} / {f(n['above_adj'][15], 2)} |"
            L.append(row)
        L.append('')
        if fam == 'v19':
            L.append('V19 session phases (nominal). Each phase has its own denominator: a model gets no credit for a restart it never reached.\n')
            L.append('| model | 1 walk 10 s completed | 2 brake -> standing hold ok / walks completed | 3 restart reached / sessions | 4 restart walk 5 s completed / restarts reached | restart failures by cause | '
                     '5 hold after second brake / restarts reached | full session ok / 160 | restart first-1 s peak roll / pitch, median (deg) |')
            L.append('|---|---|---|---|---|---|---|---|---|')
            for l in lbls:
                p = A[l]['nominal']['phases']
                L.append(f"| {l} | {p['walk'][0]}/{p['walk'][1]} | {p['brake_hold'][0]}/{p['brake_hold'][1]} | {p['restart_reached'][0]}/{p['restart_reached'][1]} | "
                         f"{p['restart_walk'][0]}/{p['restart_walk'][1]} | {wd(p['restart_fail_reasons'])} | {p['restart_hold'][0]}/{p['restart_hold'][1]} | "
                         f"{p['session_ok'][0]}/{p['session_ok'][1]} | {f(p['restart_first1s_peak_roll_med'])} / {f(p['restart_first1s_peak_pitch_med'])} |")
            L.append('')
        L.append('Left / right foot (nominal, completed walks, medians; physical sides):\n')
        L.append('| model | stance share L / R | step length L / R (mm) | swing lift L / R (mm) | stance slip L / R (mm/s) |')
        L.append('|---|---|---|---|---|')
        for l in lbls:
            ft = A[l]['nominal']['foot']
            g = lambda k, d=1: f"{f(ft['phys_left'][k], d)} / {f(ft['phys_right'][k], d)}"  # noqa: E731
            L.append(f"| {l} | {g('stance_share', 3)} | {g('step_mm')} | {g('lift_mm')} | {g('slip_mmps')} |")
        L.append('')
        L.append('Stress by condition (failures / 40, falls in brackets; sideways signed mean, + = left):\n')
        L.append('| model | ' + ' | '.join(STRESS) + ' |')
        L.append('|---|' + '---|' * len(STRESS))
        for l in lbls:
            sc = A[l]['stress_by_cond']
            L.append(f"| {l} | " + ' | '.join(f"{sc[c]['failures']} ({sc[c]['falls']}); {f(sc[c]['lat_signed_mean_cm'], 1)} cm; {wd(sc[c]['watchdog'])}" for c in STRESS) + ' |')
        L.append('')
        rn = A[ref]['nominal']
        fall_ref = rn['falls'] + A[ref]['stress']['falls']
        fall_kid = A[kid]['nominal']['falls'] + A[kid]['stress']['falls']
        L.append(f"**Tenfold fall target**: reference falls {fall_ref}/360, child {fall_kid}/360 (nominal + stress). " +
                 ('A tenfold reduction cannot be established: the reference has fewer than 10 falls on these seeds, so only the observed counts are reported.'
                  if fall_ref < 10 else ('Met.' if fall_kid * 10 <= fall_ref else 'Not met.')))
        ok, why = earned(fam, A[ref], A[kid])
        verdicts[fam] = (kid, ok, why)
        L.append(f"\n**A/B rule ({kid} vs {ref})**: {'EARNED a physical A/B test' if ok else 'NOT earned: ' + '; '.join(why)}.\n")
        okp, whyp = earned(fam, A[par], A[kid])
        L.append(f"vs its branch parent {par}: {'passes the same rule' if okp else 'does not pass the same rule: ' + '; '.join(whyp)}.\n")
    L.append('## What improved, what regressed\n')
    for fam in done_fams:
        A = s['held'][fam]['agg']
        ref, par, kid = [l for l, _ in s['held'][fam]['models']]
        k, r, p = A[kid]['nominal'], A[ref]['nominal'], A[par]['nominal']
        ks, rs, ps = A[kid]['stress'], A[ref]['stress'], A[par]['stress']
        items = [f"nominal failures {k['failures']} (ref {r['failures']}, branch parent {p['failures']})", f"stress failures {ks['failures']} (ref {rs['failures']}, parent {ps['failures']})",
                 f"falls {k['falls'] + ks['falls']} (ref {r['falls'] + rs['falls']}, parent {p['falls'] + ps['falls']})",
                 f"distance {f(k['dist_med'], 3)} m (ref {f(r['dist_med'], 3)}, parent {f(p['dist_med'], 3)})",
                 f"abs sideways {f(k['lat_abs_med_cm'])} cm (ref {f(r['lat_abs_med_cm'])}, parent {f(p['lat_abs_med_cm'])})"]
        if fam == 'v13':
            items.append(f"time > 13° est. {f(k['above_adj'][13], 2)} s (ref {f(r['above_adj'][13], 2)}, parent {f(p['above_adj'][13], 2)})")
        else:
            items.append(f"full sessions {k['phases']['session_ok'][0]}/160 (ref {r['phases']['session_ok'][0]}, parent {p['phases']['session_ok'][0]})")
        L.append(f"- **{kid}**: " + '; '.join(items) + '.')
    L.append('\n## Recommendation\n')
    winners = [v for v in verdicts.values() if v[1]]
    if winners:
        for kid, _, _ in winners:
            L.append(f'- **{kid} earned a physical A/B test** against its reference parent (alternate A/B trials, same floor, same Pi limits). It needs a Pi export first (Mac exporter, as for the Columbia presets).')
    if not winners or len(winners) < len(done_fams):
        L.append('- ' + ('No child earned a physical A/B test: **keep the existing references** (v13_cl_str_4000k; v19_sess_w6000k / Gemini default) and the Columbia presets as they are.'
                         if not winners else 'For the other family keep the existing reference.'))
    L.append('- v19.3_str_faster stays reserved for the dedicated speed campaign.\n')
    L.append('## Checkpoints and hashes\n')
    for fam in ('v13', 'v19'):
        if fam in s.get('dev', {}):
            d = s['dev'][fam]
            L.append(f"- {fam} selected child **{d['best']}**: `{Path(d['best_zip']).relative_to(PKG)}` sha256 `{d['best_sha256']}`; normaliser `{Path(d['best_zip'][:-4] + '_vecnormalize.pkl').name}` sha256 `{d['best_vecnormalize_sha256']}`")
        for lbl, z in models_base(fam):
            L.append(f"- {fam} {lbl}: `{Path(z).relative_to(PKG)}` sha256 `{sha(z)}`")
        b = BRANCH[fam]
        L.append(f"- {fam} all checkpoints: `experiments/campaign_20261209/runs/{b}/checkpoints/` (+ `final/`), each with its `_vecnormalize.pkl`; resumable.")
    L.append('\nNothing in this campaign touched the Pi, the Columbia presets or archive, the parents, or Gemini\'s default. Raw rows: `experiments/campaign_20261209/results/`.')
    (HERE / 'REPORT_C3.md').write_text('\n'.join(L) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--report-only', action='store_true')
    a = ap.parse_args()
    s = st_load()
    if not a.report_only:
        for fam in ('v13', 'v19'):
            try:
                if fam not in s.get('dev', {}):
                    dev(fam, s)
                if fam not in s.get('held', {}):
                    held(fam, s)
            except Exception as ex:                                     # noqa: BLE001
                import traceback
                s.setdefault('errors', {})[fam] = traceback.format_exc()[-3000:]
                say(s, f'{fam}: FAILED {ex!r}; continuing')
            report(s)
    report(s)
    say(s, 'report written: REPORT_C3.md')


if __name__ == '__main__':
    main()
