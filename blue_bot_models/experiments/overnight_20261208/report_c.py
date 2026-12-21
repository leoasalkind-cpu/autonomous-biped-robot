"""Overnight campaign report -> experiments/overnight_20261208/REPORT_OVERNIGHT.md (SIMULATION ONLY).

2026-12-09 version: primary evaluation = the measured 1.839 kg walking configuration (simulator 1.760 kg + 79 g converter block, position
estimated); 1.760 kg kept as a paired comparison on identical seeds. Works on partial results (a missing family / phase is reported as such)."""
import json
import math
import time
from pathlib import Path

import evalc as E

HERE = Path(__file__).resolve().parent
PKG = HERE.parents[1]
RES = HERE / 'results'
PAR = {'v13': 'v13_cl_str_4000k', 'v19': 'v19_sess_w6000k'}
TRAIN_MASS = {'v13': '1.755-1.855 kg', 'v19': '1.71-1.81 kg'}         # uniform per episode, v7 placements, extra mass in the torso core
NK = E.ckey('nominal', E.PRIMARY)
NK0 = E.ckey('nominal', '1.760')


def f(x, d=1):
    return '-' if x is None or (isinstance(x, float) and not math.isfinite(x)) else f'{x:.{d}f}'


def pct(lo_hi):
    return '-' if not lo_hi else f'{100 * lo_hi[0]:.1f}-{100 * lo_hi[1]:.1f} %'


def reasons(w):
    return ', '.join(f'{k} {v}' for k, v in sorted(w.items(), key=lambda kv: -kv[1])) or 'none'


def watchdog_only(s):
    return {k: v for k, v in s['watchdog'].items() if E._classify(k) != 'sim fall / broken'}


def g(S, lbl, key, sf='all'):
    return S.get(f'{lbl}|{key}|{sf}')


def ps(S, lbl, key, field):
    a, b = g(S, lbl, key, 'parquet'), g(S, lbl, key, 'mat')
    return f"{a[field] if a else '-'} / {b[field] if b else '-'}"


def verdict(kp, n_p, kc, n_c, what):
    rp = kp / n_p if n_p else 0.0
    ci_c, ci_p = E.wilson(kc, n_c), E.wilson(kp, n_p)
    if kp < 10:
        v = (f'INSUFFICIENT EVIDENCE for a tenfold claim (parent has only {kp} {what} in {n_p}; a tenfold reduction cannot be resolved on '
             f'these seeds)')
    elif ci_c[1] <= rp / 10:
        v = 'tenfold reduction SUPPORTED (child upper 95 % bound <= parent rate / 10)'
    elif kc < kp:
        v = 'fewer than the parent, but tenfold NOT shown'
    else:
        v = 'no reduction'
    return f'parent {kp}/{n_p} ({pct(ci_p)}) vs child {kc}/{n_c} ({pct(ci_c)}): {v}'


def earned(S, kid, par, fam):
    pa, ki = g(S, par, NK), g(S, kid, NK)
    why = []
    if (ki['dist_m_med_all'] or 0) < 0.9 * (pa['dist_m_med_all'] or 0):
        why.append(f"forward distance {f(ki['dist_m_med_all'], 3)} m < 90 % of the parent's {f(pa['dist_m_med_all'], 3)} m")
    if ki['failures'] > pa['failures']:
        why.append(f"more failures than the parent ({ki['failures']} vs {pa['failures']})")
    if fam == 'v13':
        a13, p13 = ki['above_s_mean']['adj_13'] or 0.0, pa['above_s_mean']['adj_13'] or 0.0
        if not (ki['failures'] < pa['failures'] or a13 < 0.9 * p13):
            why.append(f'no gain over the parent: failures {ki["failures"]} vs {pa["failures"]}, time > 13° {a13:.2f} vs {p13:.2f} s')
    if fam == 'v19':
        xs = {sf: (g(S, kid, NK, sf)['cycle_lat_abs_mean'], g(S, par, NK, sf)['cycle_lat_abs_mean']) for sf in ('parquet', 'mat')}
        if not all(c is not None and p is not None and c < p for c, p in xs.values()):
            why.append('sideways drift (cross-track at gait-cycle ends) not reduced on both surfaces')
        b, pb = ki['brake'], pa['brake']
        if b['hold_ok'] < pb['hold_ok'] - max(2, int(0.02 * pb['n_walks_completed'])):
            why.append(f"braking / standing hold worse ({b['hold_ok']} vs {pb['hold_ok']})")
        r, pr = ki.get('restart') or {}, pa.get('restart') or {}
        if r.get('failures', 0) > pr.get('failures', 0) + 1:
            why.append(f"more failures after the restart from standing ({r.get('failures')} vs {pr.get('failures')})")
    return not why, why


def load(fam):
    p = RES / f'final_{fam}_summary.json'
    q = RES / f'final_{fam}_paired_mass.json'
    return (json.loads(p.read_text()) if p.exists() else None), (json.loads(q.read_text()) if q.exists() else None)


def build(st):
    P = st.get('phases', {})
    tr = (P.get('P2_train') or {}).get('out') or {}
    sel = (P.get('P3_select') or {}).get('out') or {}
    hw = json.loads((RES / 'hardware_model_1839.json').read_text()) if (RES / 'hardware_model_1839.json').exists() else None
    parents = json.loads((HERE / 'parents.json').read_text())
    L = ['# Overnight walking campaign 2026-12-08 -> 09 (SIMULATION ONLY)', '',
         f'Generated {time.strftime("%Y-%m-%d %H:%M")}. Code: `evalc.py` (evaluation), `campaign.py` (phases), `supervise.py` (overnight supervisor), '
         '`report_c.py` (this report). Parent records: `parents.json`. Raw rows and summaries: `results/`.', '']
    done = {k: bool((P.get(k) or {}).get('done')) for k in ('P2_train', 'P3_select', 'P4_final')}
    if not all(done.values()):
        L += [f"**STATUS: INCOMPLETE** - phases done: {', '.join(k for k, v in done.items() if v) or 'none'}; remaining: "
              f"{', '.join(k for k, v in done.items() if not v)}. The supervisor keeps running them; rerun `report_c.py` (or wait for it) for the full report.", '']
    # ---------------------------------------------------------------- hardware
    L += ['## Robot mass used in this report', '',
          '- **Measured walking configuration: 1.839 kg** (your measurement, 2026-12-09). This is the **primary** evaluation condition for every parent and child below.',
          '- The simulator was **checked before changing it**: the assembled robot was 1.760 kg in both evaluation harnesses and both cover placements.',
          '  The difference (79 g) is modelled as the converter: a single 79 g block merged into the torso (mass, inertia and centre of mass updated).',
          f"- Converter placement: torso-frame (forward, left, up) = {tuple(round(1000 * x, 1) for x in E.CONV['pos_robot_m'])} mm, block "
          f"{tuple(round(1000 * x) for x in E.CONV['size_m'])} mm. **All three coordinates are ESTIMATED**: the CAD model has no controller-shelf geometry,",
          '  so the block sits at the CAD torso centre of mass, where the electronics have always been lumped. A ±50 mm error in the shelf height moves the whole-robot CoM by about ±2 mm.']
    if hw:
        a = hw['families']['v13']['v7_shell@1.760']
        b = hw['families']['v13']['v7_shell@1.839']
        L += [f"- Verified (`results/hardware_model_1839.json`, `{'PASS' if hw['verified'] else 'FAIL'}`): placed total {a['placed_total_kg']} -> "
              f"{b['placed_total_kg']} kg in both harnesses and both placements; whole-robot CoM {a['whole_com_robot_mm']} -> {b['whole_com_robot_mm']} mm "
              '(forward, left, up). Each seed then applies the same physics randomization as before (per body x0.95-1.05, total and torso ±2 %), identical at both masses.']
    L += ['- 1.760 kg is kept as a **paired comparison** (identical seeds, surfaces, placements and friction draws).',
          f"- Training masses (unchanged; the runs active tonight kept their physics): V13 lineage {TRAIN_MASS['v13']} (1.839 kg is inside); "
          f"V19 lineage {TRAIN_MASS['v19']} (**1.839 kg is 29 g above its training range**).",
          '- Future training jobs should use the 1.839 kg model (`evalc.MASSES` / `install_converter`). No new training job was queued tonight.', '']
    # ---------------------------------------------------------------- main table
    fams = {}
    for fam in ('v13', 'v19'):
        S, Pm = load(fam)
        if S:
            fams[fam] = (S, Pm, [k for k, v in sel.items() if v['family'] == fam])
    L += ['## Parent vs child (FINAL held-out seeds, never used for selection; nominal; Pi protections; 10 s walk at 0.025 m/s)', '',
          'Evaluation mass **1.839 kg** unless stated. Counts are "all (parquet / mat)". Falls = simulated falls or broken hardware; watchdog stops = '
          'Pi protective stops (tilt rule 15.0-15.5°, rotation, heading, joint lag, target step) listed by reason; completions = unassisted 10 s walks with no stop.', '',
          '| model | role | training mass | eval mass | walks | completions | falls (95 % CI) | watchdog stops by reason | all failures (95 % CI) | '
          'forward distance at 10 s, median (m) | sideways drift at 10 s: signed mean / abs median (cm, + = left) | V13: pitch raw median / peak (deg); '
          'time > 13° estimated physical (s) | V19 session: braking -> standing hold ok | V19: standing hold -> Walk_Forward 5 s -> braking: walks completed / falls / hold ok |',
          '|' + '---|' * 14]
    for fam, (S, Pm, kids) in fams.items():
        for lbl in [PAR[fam]] + kids:
            s = g(S, lbl, NK)
            if not s:
                continue
            role = 'parent (frozen)' if lbl == PAR[fam] else f'child of {PAR[fam]}'
            fl = s['sim_falls']
            fl_ci = pct(E.wilson(fl, s['n']))
            wd = watchdog_only(s)
            v13 = (f"{f(s['pitch_raw_median'])} / {f(s['pitch_raw_max_med'])}; {f(s['above_s_mean']['adj_13'], 2)} (raw {f(s['above_s_mean']['raw_13'], 2)})"
                   if fam == 'v13' else '-')
            if fam == 'v19':
                b = s['brake']
                br = f"{b['hold_ok']}/{b['n_walks_completed']}"
                r = s.get('restart') or {}
                rs = f"{r.get('walk_completed', '-')}/{r.get('n_reached', '-')} / {r.get('sim_falls', '-')} / {r.get('hold_ok', '-')}"
            else:
                br, rs = '-', '-'
            L.append(f"| {lbl} | {role} | {TRAIN_MASS[fam]} | 1.839 kg | {s['n']} | {s['completed']} ({ps(S, lbl, NK, 'completed')}) | "
                     f"{fl} ({ps(S, lbl, NK, 'sim_falls')}) ({fl_ci}) | {reasons(wd)} | {s['failures']} ({pct(s['failure_ci95'])}) | {f(s['dist_m_med_all'], 3)} | "
                     f"{f(100 * s['lat_end_m_signed_mean'] if s['lat_end_m_signed_mean'] is not None else None)} / "
                     f"{f(100 * s['lat_end_abs_med'] if s['lat_end_abs_med'] is not None else None)} | {v13} | {br} | {rs} |")
    if not fams:
        L.append('| (FINAL evaluation not finished yet) |' + ' |' * 13)
    L.append('')
    # ---------------------------------------------------------------- tenfold + floor test
    rec = {}
    if fams:
        L += ['## Fall-rate target (one tenth of the parent) - 1.839 kg, FINAL nominal, both surfaces', '']
    for fam, (S, Pm, kids) in fams.items():
        pa = g(S, PAR[fam], NK)
        for k in kids:
            ki = g(S, k, NK)
            if not (pa and ki):
                continue
            L.append(f'- **{k}**')
            L.append(f"  - falls: {verdict(pa['sim_falls'], pa['n'], ki['sim_falls'], ki['n'], 'falls')}")
            L.append(f"  - all failures (falls + watchdog stops): {verdict(pa['failures'], pa['n'], ki['failures'], ki['n'], 'failures')}")
            ok, why = earned(S, k, PAR[fam], fam)
            rec[k] = {'family': fam, 'earned': ok, 'why_not': why, 'failures': ki['failures'], 'n': ki['n'], 'parent_failures': pa['failures']}
            L.append(f"  - earned a floor test on the 1.839 kg robot: **{'YES' if ok else 'NO'}**" + (f" ({'; '.join(why)})" if why else ''))
    if fams:
        L.append('')
    # ---------------------------------------------------------------- ranking
    if fams:
        L += ['## Hardware candidates ranked by reliability on the current robot (1.839 kg)', '',
              'Order: nominal failures, then falls, then failures under stress (grip ×0.8, +20 ms delay, IMU roll ±2°, IMU pitch +2°), all at 1.839 kg.', '',
              '| rank | model | family | nominal failures / walks | falls | stress failures / walks | distance median (m) |', '|---|---|---|---|---|---|---|']
        R = []
        for fam, (S, Pm, kids) in fams.items():
            for lbl in [PAR[fam]] + kids:
                s = g(S, lbl, NK)
                if not s:
                    continue
                stf = sum(g(S, lbl, E.ckey(c, E.PRIMARY))['failures'] for c in E.STRESS if c != 'nominal' and g(S, lbl, E.ckey(c, E.PRIMARY)))
                stn = sum(g(S, lbl, E.ckey(c, E.PRIMARY))['n'] for c in E.STRESS if c != 'nominal' and g(S, lbl, E.ckey(c, E.PRIMARY)))
                R.append((s['failure_rate'], s['sim_falls'] / s['n'], stf / max(stn, 1), lbl, fam, s, stf, stn))
        for i, (_, _, _, lbl, fam, s, stf, stn) in enumerate(sorted(R)):
            L.append(f"| {i + 1} | {lbl} | {fam} | {s['failures']}/{s['n']} | {s['sim_falls']} | {stf}/{stn} | {f(s['dist_m_med_all'], 3)} |")
        L.append('')
    # ---------------------------------------------------------------- mass comparison
    if fams:
        L += ['## 1.839 kg vs the original 1.760 kg (paired: same model, seed, surface, placement, friction)', '',
              'Differences are 1.839 minus 1.760, mean (95 % CI). "Failures only at" counts seeds that fail at one mass and not the other.', '',
              '| model | eval mass | failures @1.839 / @1.760 | falls @1.839 / @1.760 | failures only at 1.839 / only at 1.760 | Δ peak roll (deg) | Δ peak forward pitch (deg) | '
              'Δ abs sideways drift at 10 s (cm) | Δ distance (m) |', '|---|---|---|---|---|---|---|---|---|']
        for fam, (S, Pm, kids) in fams.items():
            for lbl in [PAR[fam]] + kids:
                p = (Pm or {}).get(f'{lbl}|nominal')
                a, b = g(S, lbl, NK), g(S, lbl, NK0)
                if not (p and a and b):
                    continue
                dd = lambda x, d=2: '-' if not x else f"{x['mean']:+.{d}f} ({x['ci95'][0]:+.{d}f} to {x['ci95'][1]:+.{d}f})"  # noqa: E731
                L.append(f"| {lbl} | 1.839 vs 1.760 | {a['failures']} / {b['failures']} | {a['sim_falls']} / {b['sim_falls']} | {p['fail_only@1.839']} / {p['fail_only@1.760']} | "
                         f"{dd(p['d_roll_abs_max_deg'])} | {dd(p['d_pitch_raw_max_deg'])} | {dd(p['d_lat_abs_end_cm'])} | {dd(p['d_dist_m'], 3)} |")
        if 'v19' in fams:
            S, Pm, kids = fams['v19']
            L += ['', '### V19: restart from the standing hold (after walk 10 s -> brake -> hold 3 s: Walk_Forward 5 s from standing -> brake -> hold 2 s)', '',
                  '| model | eval mass | restarts reached | restart walks completed | falls | watchdog stops by reason | hold ok after | peak roll, median / max (deg) | '
                  'peak forward pitch, median / max (deg) | first 1 s peak roll / pitch, median (deg) | sideways drift at 5 s: signed mean / abs median (cm) |',
                  '|' + '---|' * 11]
            for lbl in [PAR['v19']] + kids:
                for key, mlab in ((NK, '1.839 kg'), (NK0, '1.760 kg')):
                    s = g(S, lbl, key)
                    r = (s or {}).get('restart')
                    if not r:
                        continue
                    L.append(f"| {lbl} | {mlab} | {r['n_reached']} | {r['walk_completed']} | {r['sim_falls']} | "
                             f"{reasons({k: v for k, v in r['watchdog'].items() if E._classify(k) != 'sim fall / broken'})} | {r['hold_ok']} | "
                             f"{f(r['peak_roll_abs_med'])} / {f(r['peak_roll_abs_max'])} | {f(r['peak_pitch_med'])} / {f(r['peak_pitch_max'])} | "
                             f"{f(r['first_1s_peak_roll_med'])} / {f(r['first_1s_peak_pitch_med'])} | "
                             f"{f(100 * r['lat_end_m_signed_mean'] if r['lat_end_m_signed_mean'] is not None else None)} / "
                             f"{f(100 * r['lat_end_abs_med'] if r['lat_end_abs_med'] is not None else None)} |")
            L.append('')
            L.append('Paired restart differences (1.839 - 1.760):')
            for lbl in [PAR['v19']] + kids:
                p = ((Pm or {}).get(f'{lbl}|nominal') or {}).get('restart')
                if p:
                    bits = [f"restart failures {p['restart_failures@1.839']} vs {p['restart_failures@1.760']}"]
                    for nm, lab in (('d_peak_roll_deg', 'Δ peak roll'), ('d_peak_pitch_deg', 'Δ peak pitch'), ('d_lat_abs_end_cm', 'Δ abs drift cm')):
                        x = p.get(nm)
                        if x:
                            bits.append(f"{lab} {x['mean']:+.2f} ({x['ci95'][0]:+.2f} to {x['ci95'][1]:+.2f}, n {x['n']})")
                    L.append(f'- {lbl}: ' + '; '.join(bits))
        L.append('')
    # ---------------------------------------------------------------- stress
    if fams:
        L += ['## Stress at 1.839 kg (FINAL seeds, both surfaces; reported separately from nominal)', '',
              '| model | condition | completions | falls | watchdog stops by reason | failures (95 % CI) | distance median (m) | abs drift median (cm) |', '|---|---|---|---|---|---|---|---|']
        for fam, (S, Pm, kids) in fams.items():
            for lbl in [PAR[fam]] + kids:
                for c in E.STRESS:
                    s = g(S, lbl, E.ckey(c, E.PRIMARY)) if c != 'nominal' else None
                    if s:
                        L.append(f"| {lbl} | {c} | {s['completed']}/{s['n']} | {s['sim_falls']} | {reasons(watchdog_only(s))} | {s['failures']} ({pct(s['failure_ci95'])}) | "
                                 f"{f(s['dist_m_med_all'], 3)} | {f(100 * s['lat_end_abs_med'] if s['lat_end_abs_med'] is not None else None)} |")
        L.append('')
    # ---------------------------------------------------------------- recommendation
    L += ['## Recommendation: first physical A/B test', '']
    yes = [k for k, v in rec.items() if v['earned']]
    if yes:
        best = sorted(yes, key=lambda k: (rec[k]['failures'] / rec[k]['n'], -(rec[k]['parent_failures'] - rec[k]['failures'])))[0]
        fam = rec[best]['family']
        L += [f"**A/B: {PAR[fam]} (A, the frozen parent) vs {best} (B, `{sel[best]['best_path']}`)** on the 1.839 kg robot, same floor, alternating A/B trials, "
              f"same Pi limits. In simulation at 1.839 kg the child had {rec[best]['failures']}/{rec[best]['n']} failures vs the parent's "
              f"{rec[best]['parent_failures']}/{rec[best]['n']} and passed every keep-parent check.", '']
    elif rec:
        L += ['**No child earned a floor test at 1.839 kg.** Keep the parents. Spending floor time on tonight\'s children is not supported by the simulation; reasons per child are listed above.', '']
    else:
        L += ['Not available yet: the FINAL comparison has not finished (see STATUS).', '']
    L += ['What to measure on the floor: completions, falls and watchdog stops by reason per trial (with the trial count); forward distance at 10 s; '
          'sideways offset at 10 s from the start line (tape); for V19 sessions also standing hold -> Walk_Forward restart: the first second\'s roll and '
          'pitch peaks from the Pi log, and whether the braking reaches a still stand. Also record the robot\'s standing pitch, to check the +3.2° '
          'sim-to-robot lean offset at the new mass.', '']
    # ---------------------------------------------------------------- checkpoints
    L += ['## Selected checkpoints (DEV seeds at 1.839 kg; FINAL seeds never used for selection)', '']
    for k, v in sel.items():
        L.append(f"- **{k}** (training mass {TRAIN_MASS[v['family']]}; selected and evaluated at 1.839 kg, paired at 1.760 kg): best `{v['best_path']}` (copied from `{v['from']}`)")
        for n, h in v['best_sha256'].items():
            L.append(f'  - `{n}` sha256 `{h}`')
        L.append(f"  - latest resumable checkpoint: `{v['latest_resumable']}` (+ `_vecnormalize.pkl`); final `{(v.get('final') or {}).get('stem')}`")
    if not sel:
        L.append('- (checkpoint selection not finished yet)')
    L += ['', 'Parents (frozen, unchanged; read-only copies in `parents/`):']
    for nm, p in parents.items():
        if isinstance(p, dict) and 'checkpoint_sha256' in p:
            L.append(f"- **{nm}** (training mass {TRAIN_MASS['v13' if nm.startswith('v13') else 'v19']}): `{p.get('training_checkpoint')}` sha256 `{p['checkpoint_sha256']}`; "
                     f"normalizer sha256 `{p.get('normalizer_sha256')}`; Pi walking policy npz sha256 `{p.get('walking_policy_npz_sha256')}`")
    L.append('')
    # ---------------------------------------------------------------- training, failures, recoveries
    L += ['## Training runs, failures and recoveries', '']
    for k, v in tr.items():
        L.append(f"- {k}: run `{v['run']}`, {'finished' if v.get('done') else 'stopped'} at {v.get('steps')} steps, {len(v.get('checkpoints') or [])} checkpoints, "
                 f"training mass {TRAIN_MASS[v['family']]} (physics unchanged during the run)" + (f", w_sym {v['w_sym']}" if v.get('w_sym') is not None else ''))
    for r in st.get('recoveries', []):
        L.append(f"- RECOVERY {r['at']}: {r['arm']} exited (rc {r['rc']}; `{r['error'][:160]}`); evidence `{r['evidence']}`; resumed from `{r['latest_ckpt']}`")
    for k, v in (st.get('errors') or {}).items():
        L.append(f"- ERROR in {k}: `{v.strip().splitlines()[-1][:200] if v.strip() else v}` (full traceback in status.json)")
    sup = HERE / 'supervisor_events.log'
    if sup.exists():
        ev = [x for x in sup.read_text().splitlines() if x.strip()]
        L += ['- Supervisor events (`supervisor_events.log`):'] + [f'  - {x}' for x in ev[-25:]]
    L.append('- 2026-12-09 01:39: the orchestrator was stopped (PID 77687, verified) and relaunched to switch P3-P5 to the 1.839 kg model; the two V19.2 trainers were not touched and were re-attached.')
    L += ['', '## Notes carried forward', '',
          '- The V19 parent did not reproduce the physical rightward drift in simulation (+3.0 cm left over 40 DEV walks, CI -0.2 to +6.2); an IMU roll mounting error is a plausible cause '
          '(roll -2° gave +5.9 cm). Both V19.2 variants were trained (A: straightness only, B: + mild stance symmetry cost, w_sym 0.05).',
          '- V13 policies are evaluated with `C13.push_state` (the saved state they trained under).',
          '- v19.3_str_faster stays reserved until a V19.2 child is validated on the floor. V23 is finished and not part of this comparison.', '']
    (HERE / 'REPORT_OVERNIGHT.md').write_text('\n'.join(L) + '\n')
    (RES / 'recommendation_inputs.json').write_text(E.dumps(rec))
    return {'report': str(HERE / 'REPORT_OVERNIGHT.md'), 'earned': rec}


if __name__ == '__main__':
    st = json.loads((HERE / 'status.json').read_text())
    print(build(st))
