#!/usr/bin/env python3
"""Night V19 morning report + gallery (SIMULATION ONLY): results/REPORT_V19.md and runs/n19_20261206/gallery/index.html from the final_*.json files,
the training curves (supervisor status, walk monitor), the pilots (results/pilots.json) and the clips. Missing pieces are reported as missing."""
import csv
import html
import json
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
PKG = EXP.parents[1]
RES = EXP / 'results'
RUN = EXP / 'runs' / 'n19_20261206'
GAL = RUN / 'gallery'
T4 = PKG / 'experiments' / 'turn_models' / 'turn_90_v4'


def rd(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception:                                          # noqa: BLE001
        return None


def ci(c):
    return f'{100 * c[0]:.0f}–{100 * c[1]:.0f} %' if c and c[0] == c[0] else '–'


def pct(k, n):
    return f'{k}/{n} ({100 * k / n:.0f} %)' if n else '–'


def main():
    L = []
    A = L.append
    camp = rd(RUN / 'campaign.json') or {}
    st = rd(RUN / 'status.json') or {}
    A('# Night V19: presentation commands (simulation only)\n')
    A(f"Campaign started {camp.get('started')}, training cutoff {st.get('cutoff_signalled') or camp.get('cutoff')}, report built {time.strftime('%Y-%m-%d %H:%M')} "
      f"(deadline {camp.get('deadline')}). Everything below is local MuJoCo simulation: 1.76 kg with both covers, 50 Hz controller, the robust servo / bus "
      'model, existing action limits, zero simulation-only lift, every protective stop; the clock-anchored turn watchdog only during intentional turns. '
      'Development seeds chose every setting and checkpoint; the FINAL seed blocks below were used once, after selection.\n')
    # ---------------- recommendations
    ft, fw, fp, fs = rd(RES / 'final_turn.json'), rd(RES / 'final_walk.json'), rd(RES / 'final_pres.json'), rd(RES / 'stop19_FINAL.json')
    A('## Recommendations\n')
    if fp:
        top = fp['ranking'][0]
        A(f"- **Combination:** `{top}` — {fp['candidates'][top].get('doc', '')}")
    if ft:
        A(f"- **Turn_Left(90) / Turn_Right(90):** `{ft['choice']}` ({ft['candidates'][ft['choice']]['kind']}); rule: weaker-direction strict success, a trained "
          f"child must beat the simpler frozen profile by a one-sided exact McNemar test (p < 0.05). Test: {ft.get('mcnemar') or 'not needed'}")
    if fw:
        A(f"- **Walk_Forward(speed):** `{fw['choice']}` (a child must keep completion, travel and straightness on both surfaces and raise each foot's lift by >= 10 %).")
    if fs:
        A('- **Stop_and_Stand():** see the stop table; the V17 hybrid stop logic around the clearance gait (A) unless B is clearly better.')
    A('')
    # ---------------- presentation sequences
    if fp:
        A('## Full presentation sequence (FINAL seeds; every attempted sequence counted)\n')
        A('walk -> STOP mid-stride -> hold -> turn from rest -> hold -> walk on the new heading -> STOP -> hold -> opposite turn -> hold; both orders, '
          'both surfaces, both cover placements.\n')
        A('| rank | candidate | completed (all) | parquet-like | mat-like | worse surface 95 % CI | turn L (of planned) | turn R (of planned) | restarts after a hold | most common first failure |')
        A('|---|---|---|---|---|---|---|---|---|---|')
        for i, n in enumerate(fp['ranking']):
            d = fp['summary'][n]
            worse = min(('parquet', 'mat'), key=lambda s: d[s]['rate'])
            ff = next(iter(d['first_fail'].items()), ('–', 0))
            A(f"| {i + 1} | `{n}` | {pct(d['completed'], d['n'])} | {pct(d['parquet']['completed'], d['parquet']['n'])} | {pct(d['mat']['completed'], d['mat']['n'])} | "
              f"{ci(d[worse]['ci95'])} | {d['turn_L']['strict']}/{d['turn_L']['planned']} | {d['turn_R']['strict']}/{d['turn_R']['planned']} | "
              f"{d['restart_after_hold']['ok']}/{d['restart_after_hold']['attempted']} | {ff[0]} ({ff[1]}) |")
        A('')
        for n in fp['ranking']:
            A(f"- `{n}`: {fp['candidates'][n].get('doc', '')}; first failures {fp['summary'][n]['first_fail']}")
        A('')
    # ---------------- turn
    if ft:
        A('## Turn from rest after a real stop (FINAL seeds, 64 per direction)\n')
        A('| candidate | left strict | right strict | weaker 95 % CI | protective | turn time p50 (s) | displacement p50 (m) | overshoot p50 (deg) | hold failures | walk-away OK | first failures |')
        A('|---|---|---|---|---|---|---|---|---|---|---|')
        for n, d in ft['summary'].items():
            wd = 'left' if d['left']['rate'] <= d['right']['rate'] else 'right'
            fails = {**{f'L {k}': v for k, v in d['left']['fails'].items()}, **{f'R {k}': v for k, v in d['right']['fails'].items()}}
            f = lambda x: '–' if x is None else f'{x:.2f}'   # noqa: E731
            A(f"| `{n}` | {pct(d['left']['strict'], d['left']['n'])} | {pct(d['right']['strict'], d['right']['n'])} | {ci(d[wd]['ci95'])} | {d['protective']} | "
              f"{f(d['left']['turn_s_med'])} / {f(d['right']['turn_s_med'])} | {f(d['left']['displacement_m_med'])} / {f(d['right']['displacement_m_med'])} | "
              f"{f(d['left']['overshoot_med'])} / {f(d['right']['overshoot_med'])} | {d['left']['hold_fail'] + d['right']['hold_fail']} | "
              f"{d['left']['walkaway_ok'] + d['right']['walkaway_ok']}/{d['left']['n'] + d['right']['n']} | {fails} |")
        A('')
    fz = rd(T4 / 'results' / 'frozen_dev_summary.json')
    if fz:
        A('### Before training: frozen-weight comparison from rest (DEV, 32 per direction, preliminary)\n')
        A('| variant | left | right | protective | first failures |')
        A('|---|---|---|---|---|')
        for n, d in fz['frozen_rest_dev'].items():
            A(f"| {n} | {d['left']['strict']}/{d['left']['n']} | {d['right']['strict']}/{d['right']['n']} | {d['protective']} | L {d['left']['fails']} R {d['right']['fails']} |")
        A(f"\nSelection: {fz['selection']}. V3 held-out turns while walking, first failure: {fz['v3_heldout_first_failure_while_walking']}\n")
    ev = (st.get('turn') or {}).get('evaluated') or {}
    if ev:
        A('### Turn training curve (DEV transition test, 32 per direction, preliminary)\n')
        A('| checkpoint | steps | active min | left | right | weaker | protective | walk-away OK | completed |')
        A('|---|---|---|---|---|---|---|---|---|')
        for s, v in sorted(ev.items(), key=lambda x: x[1].get('steps', 0)):
            if not v.get('pending'):
                A(f"| {s} | {v['steps']:,} | {v['active_min']} | {v['left']}/{v['n_dir']} | {v['right']}/{v['n_dir']} | {v['weaker']:.3f} | {v['protective']} | {v['walkaway']} | {v['completed']} |")
        A(f"\nBest (DEV): {(st.get('turn') or {}).get('best')}; blocks: {[(b['budget_h_key'], b['decision']['why']) for b in (st.get('turn') or {}).get('blocks', [])]}\n")
    # ---------------- walk
    if fw:
        A('## Walking (FINAL seeds, 32 episodes per cell, 15 s Pi profile)\n')
        A('| model | surface | command | completed | travel (m) | speed after ramp (m/s) | lateral at end (m) | |heading err| mean (deg) | ankle lift L / R (mm) | lowest-foot clearance peak L / R (mm) | falls / stops |')
        A('|---|---|---|---|---|---|---|---|---|---|---|')
        for k, d in fw['summary'].items():
            n, surf, cmd, _ = k.split('|')
            f = lambda x, m=1.0, p=3: '–' if x is None else f'{m * x:.{p}f}'   # noqa: E731
            A(f"| `{n}` | {surf} | {cmd} | {pct(d['completed'], d['n'])} | {f(d['travel_m'])} | {f(d['speed_after_ramp_mps'])} | {f(d['lat_end_m'])} | {f(d['head_abs_mean_deg'], 1, 1)} | "
              f"{f(d['lift_mean_L_m'], 1000, 1)} / {f(d['lift_mean_R_m'], 1000, 1)} | {f(d['toe_clear_peak_L_m'], 1000, 1)} / {f(d['toe_clear_peak_R_m'], 1000, 1)} | {d['falls_or_stops']} |")
        A(f"\nQualification: {fw['qualification']}\n")
    wb = rd(RES / 'walk19_baseline.json')
    if wb:
        A(f"Parent baseline (BASE seeds, 0.025 m/s, both surfaces): mean ankle lift L {1000 * wb['baseline_lift_mean_m']['L']:.1f} mm, R {1000 * wb['baseline_lift_mean_m']['R']:.1f} mm "
          f"-> targets {1000 * wb['target_m']['L']:.1f} / {1000 * wb['target_m']['R']:.1f} mm (x 1.25). {wb['note']}\n")
    mon = EXP / 'runs' / 'w19_20261206' / 'C_L125' / 'monitor.csv'
    if mon.exists():
        A('### Walking training curve (DEV monitor: 4 seeds nominal + forward kicks, preliminary)\n')
        A('| checkpoint | verdict | score | lift L / R (cm) | travel (m) | mean |cross-track| (mm) | robust balance fails |')
        A('|---|---|---|---|---|---|---|')
        for r in csv.DictReader(open(mon)):
            A(f"| {r['checkpoint']} | {r['verdict']} | {r['score']} | {r['lift_mean_L_cm']} / {r['lift_mean_R_cm']} | {r['nom_travel_m']} | {r['abs_xt_mm']} | {r['rob_balance_fail']}/{r['rob_n']} |")
        A('')
    # ---------------- stop
    for tag, f in (('FINAL', fs), ('DEV', rd(RES / 'stop19_DEV.json'))):
        if not f:
            continue
        A(f'## Stop_and_Stand() on the clearance gait ({tag} seeds)\n')
        A('| candidate | surface | v (m/s) | n | protective | stands + holds | strict hold (95 % CI) | latency to first brake tick p50 (s) | request -> standing p50 / p90 (s) | stopping distance p50 (m) | extra steps p50 | restart OK |')
        A('|---|---|---|---|---|---|---|---|---|---|---|---|')
        for k, d in f['summary'].items():
            n, surf, v = k.split('|')
            g = lambda x: '–' if x is None else f'{x:.2f}'   # noqa: E731
            A(f"| `{n}` | {surf} | {v} | {d['n']} | {d['protective']} | {d['stand_hold_ok']} | {d['strict_hold']} ({ci(d['strict_ci'])}) | {g(d['brake_latency_s_med'])} | "
              f"{g(d['settle_s_med'])} / {g(d['settle_s_p90'])} | {g(d['stop_dist_m_med'])} | {g(d['extra_steps_med'])} | {d['restart_ok']}/{d['restart_attempted']} |")
        A('\nBy gait phase at the request (stands + holds / n):')
        for k, d in f['summary'].items():
            A(f"- `{k}`: " + ', '.join(f"{c} {v['stand_hold_ok']}/{v['n']} (strict {v['strict']})" for c, v in d['by_phase'].items()))
        A('')
    # ---------------- pilots
    P = rd(RES / 'pilots.json') or []
    A('## Follow-up pilots\n')
    if not P:
        A('None launched.\n')
    for p in P:
        A(f"### {p['name']} ({p['family']}) — preliminary\n")
        for k in ('parent', 'observed_failure', 'change', 'success_criterion', 'run', 'training', 'result', 'verdict'):
            if p.get(k) is not None:
                A(f"- **{k.replace('_', ' ')}:** {p[k]}")
        A('')
    # ---------------- jobs / errors
    bad = {n: s for n, s in (st.get('jobs') or {}).items() if s.get('state') in ('FAILED', 'SKIPPED')}
    A('## Jobs that failed or were skipped\n')
    A('\n'.join(f"- {n}: {s.get('state')} {s.get('why', '')} {('error tail: ' + s.get('error_tail', '')[-400:]) if s.get('error_tail') else ''}" for n, s in bad.items()) or 'None.')
    A('')
    A('## Still to be tested on hardware\n')
    A('- Everything here is simulation. On the robot (Pi powered by you, two-Enter workflow, existing protections):')
    A('  1. Live STOP (`--live-stop`, the `s` key or `python3 bluebot_command.py Stop_and_Stand`): code + Mac tests only (tests/test_live_stop.py 18/18); deploy and rehearse when the Pi is back.')
    A('  2. The clearance walker with the hybrid stop logic (stop candidate A) as one bundle: needs an exporter run + parity + rehearsal (only S_hybrid_res alone and V15 clearance stops were physically tested).')
    A('  3. Turn from rest after a stop: the launcher currently starts turns only while walking (`--turn-at`); a turn-from-stance mode (soft restart, plan anchored at the restart) and the LATE profile / tighter-arc command need launcher + watchdog support, then parity and rehearsal.')
    A('  4. Walk-away after a turn and the full sequence in one run: needs the multi-command controller (not on the Pi yet).')
    A('  5. Any walking child: export, parity, rehearsal, floor walks on parquet and on the mat (the simulated floor is rigid; mat compliance / catching is not modelled).')
    A('  6. Sole slide, torso drift and foot lift-off during holds need the side video / tape; the Pi measures tilt and rotation only.')
    (RES / 'REPORT_V19.md').write_text('\n'.join(L) + '\n')
    # ---------------- gallery
    GAL.mkdir(parents=True, exist_ok=True)
    clips = rd(RES / 'final_clips.json') or []
    body = ''.join(f"<h3>{html.escape(c['tag'].replace('_', ' '))}</h3><p>episode {html.escape(str(c['episode']))}; {html.escape(str(c['results']))}</p>"
                   f"<video controls preload='metadata' src='{html.escape(c['file'])}'></video>" for c in clips)
    rep = html.escape((RES / 'REPORT_V19.md').read_text())
    (GAL / 'index.html').write_text(
        "<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>Night V19 gallery</title>"
        "<style>:root{--bg:#fff;--fg:#111}@media (prefers-color-scheme:dark){:root{--bg:#111;--fg:#eee}}body{background:var(--bg);color:var(--fg);font:14px system-ui;margin:16px;max-width:1200px}"
        "video{width:100%;max-width:900px}pre{white-space:pre-wrap;font-size:12px}</style></head><body>"
        f"<h1>Night V19 presentation commands (simulation)</h1><p>Synchronized clips: recommended combination vs baseline on the same episode; side view, top view, "
        f"heading (measured vs watchdog reference) with phase band. 2x real time.</p>{body}<h2>Report</h2><pre>{rep}</pre></body></html>")
    print(RES / 'REPORT_V19.md', GAL / 'index.html')


if __name__ == '__main__':
    main()
