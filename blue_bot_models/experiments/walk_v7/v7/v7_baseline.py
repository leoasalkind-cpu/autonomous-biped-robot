#!/usr/bin/env python3
"""V7 baseline (EVALUATION ONLY, simulation): the frozen V06-B3-A parent on the assembled-robot simulation before any V7 training.

    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python experiments/walk_v7/v7/v7_baseline.py [--n 48]

Seed block V7_BASE (48 seeds x 2 placements per mass; the same seeds will be used for the post-training V06 / V7 comparison).
  native profile (0 -> 0.070 m/s at 0.014 m/s^2, 10 s): V06 at 1.806 kg (v7_shell, v7_cad) and at its training centre 1.711 kg
                 (cover_shell, cad_scaled) on the same seeds -> what the extra 95 g does to the parent
  Pi profile     (0 -> 0.025 m/s at 0.010 m/s^2, 5 s): the same, plus Goal V2 at 1.806 kg (the walker that walked on the real floor)
  V7 before training = V06 exactly (preflight check 5: bit-identical episodes), so V06's row IS V7's starting point.
Physical anchor: the Goal V2 floor log of 2026-11-27 17:57:45 (0.025 m/s, 5 s; the side video Robot_first_walk.MOV spans it), IMU pitch
and commanded-minus-read-back joint angles, against simulated Goal V2 on the Pi profile with the same signals (IMU pitch, delayed feedback).
-> results/baseline/{baseline.json, baseline.md, episodes_<profile>.csv, physical_vs_sim.json}
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as CM  # noqa: E402
import v7_eval as VE  # noqa: E402

OUT = CM.RESULTS / 'baseline'
PHYS = Path.home() / 'Desktop' / 'ppo_floor_20261127_175745.json'
PAIR = {'v7_shell': 'cover_shell', 'v7_cad': 'cad_scaled'}
SHOW = ['walk_ok', 'walk_score', 'stopped', 'pi_trip', 'pitch_fwd_2s', 'pitch_back_2s', 'pitch_fwd_3s', 'pitch_back_3s', 'pitch_rate_peak_2s',
        't_first_lift', 'clear_2s_mm', 'clear_mm', 'shuffle_frac', 'drag_2s_s', 'drag_share', 'track_rms_2s', 'track_rms', 'travel_m', 'travel_ratio',
        'cruise_mps']


def mass_pairs(rows, profile, key):
    """V06 @1.806 minus V06 @1.711, paired by seed and placement family (v7_shell <-> cover_shell, v7_cad <-> cad_scaled)."""
    A = {(r['placement'], r['seed']): r for r in rows if r['policy'] == 'V06' and r['profile'] == profile and r['kg'] > 1.8}
    Bm = {(r['placement'], r['seed']): r for r in rows if r['policy'] == 'V06' and r['profile'] == profile and r['kg'] < 1.8}
    d = [A[k][key] - Bm[(PAIR[k[0]], k[1])][key] for k in A if (PAIR[k[0]], k[1]) in Bm
         and all(v is not None and np.isfinite(v) for v in (A[k][key], Bm[(PAIR[k[0]], k[1])][key]))]
    d = np.array(d, float)
    if len(d) < 2:
        return {'n': len(d), 'mean': float('nan'), 'ci': [float('nan')] * 2}
    se = d.std(ddof=1) / math.sqrt(len(d))
    return {'n': int(len(d)), 'mean': float(d.mean()), 'ci': [float(d.mean() - 1.96 * se), float(d.mean() + 1.96 * se)]}


def physical_goal_v2():
    if not PHYS.exists():
        return None
    d = json.loads(PHYS.read_text())
    tk = d['ppo']['ticks'] if isinstance(d['ppo'].get('ticks'), list) else d['ticks']
    t = np.array([x['t'] for x in tk])
    g = np.array([x['grav'] for x in tk])
    pitch = np.degrees(np.arctan2(g[:, 0], -g[:, 2]))
    pitch = pitch - pitch[0]
    qc, qm = np.degrees(np.array([x['q_cmd'] for x in tk])), np.degrees(np.array([x['q_meas'] for x in tk]))
    cmd = np.array([x['cmd_mps'] for x in tk])
    k3 = t <= 3.0 + 1e-9
    err = (qc - qm)[:, VE.SAG]
    return {'file': PHYS.name, 'walker': 'Goal V2 (policy model_sha256 f8218cc5..., from the log)', 'speed': float(cmd.max()), 'ticks': len(t),
            'pitch_fwd_3s': float(pitch[k3].max()), 't_pitch_fwd_3s': float(t[k3][np.argmax(pitch[k3])]),
            'pitch_back_3s': float(pitch[k3].min()), 't_pitch_back_3s': float(t[k3][np.argmin(pitch[k3])]),
            'pitch_fwd_all': float(pitch.max()), 'pitch_back_all': float(pitch.min()), 'pitch_end': float(pitch[-1]),
            'track_cmd_minus_readback_rms_deg': float(np.sqrt(np.mean(err ** 2))), 'mass': 'not recorded in the log',
            'trace': {'t': t.tolist(), 'pitch_imu_rel_deg': pitch.tolist(), 'cmd_mps': cmd.tolist(), 'q_cmd_deg': qc.tolist(), 'q_meas_deg': qm.tolist()}}


def sim_goal_v2_like_phys(rows):
    """simulated Goal V2, Pi profile, 1.806 kg: the same signals as the robot logs (IMU pitch relative to t0, command - delayed feedback)."""
    out = []
    for r in rows:
        if r['policy'] != 'GoalV2' or r['profile'] != 'pi':
            continue
        T = r['trace']
        t = np.array(T['t'])
        p = np.array(T['pitch_imu_deg'])
        p = p - p[0]
        k3 = t <= 3.0 + 1e-9
        err = (np.array(T['q_cmd']) - np.array(T['q_fb']))[:, VE.SAG]
        out.append({'pitch_fwd_3s': float(p[k3].max()), 't_pitch_fwd_3s': float(t[k3][np.argmax(p[k3])]), 'pitch_back_3s': float(p[k3].min()),
                    't_pitch_back_3s': float(t[k3][np.argmin(p[k3])]), 'track_cmd_minus_feedback_rms_deg': float(np.sqrt(np.mean(err ** 2))),
                    'stopped': r['stopped']})
    if not out:
        return None
    return {k: {'mean': float(np.mean([o[k] for o in out])), 'p10': float(np.percentile([o[k] for o in out], 10)),
                'p90': float(np.percentile([o[k] for o in out], 90))} for k in out[0]} | {'n': len(out)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=48)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    s = VE.seeds('V7_BASE', a.n)
    res, allrows = {}, {}
    with VE.pool() as P:
        for prof in VE.PROFILES:
            pols = ['V06'] + (['GoalV2'] if prof == 'pi' else [])
            r18, bad18 = VE.evaluate(pols, prof, VE.MASS_1806, s, P, trace=(prof == 'pi'))
            r17, bad17 = VE.evaluate(['V06'], prof, VE.MASS_V06, s, P)
            rows = r18 + r17
            allrows[prof] = rows
            res[prof] = {
                'unstandable_dropped': {'1.806': bad18, '1.711': bad17},
                'V06_1806': VE.summarize(rows, 'V06', prof, ['v7_shell', 'v7_cad']),
                'V06_1806_by_placement': {pl: VE.summarize(rows, 'V06', prof, [pl]) for pl in ('v7_shell', 'v7_cad')},
                'V06_1711': VE.summarize(rows, 'V06', prof, ['cover_shell', 'cad_scaled']),
                'mass_effect_1806_minus_1711': {k: mass_pairs(rows, prof, k) for k in SHOW if k != 'cruise_mps' or prof == 'native'},
            }
            if prof == 'pi':
                res[prof]['GoalV2_1806'] = VE.summarize(rows, 'GoalV2', prof, ['v7_shell', 'v7_cad'])
                res[prof]['GoalV2_minus_V06_1806'] = {k: VE.paired(rows, 'GoalV2', 'V06', prof, k, ['v7_shell', 'v7_cad']) for k in SHOW if k != 'cruise_mps'}
            with open(OUT / f'episodes_{prof}.csv', 'w', newline='') as f:
                cols = ['policy', 'profile', 'placement', 'kg', 'seed', 'mass_kg', 'stop', 'stop_t', 'pi_trip_t'] + [k for k in VE.KEYS] + ['t_2steps', 't_pitch_fwd_2s', 't_pitch_back_2s']
                w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
                w.writeheader()
                for r in rows:
                    w.writerow(r)
    phys = physical_goal_v2()
    simg = sim_goal_v2_like_phys(allrows['pi'])
    pv = {'physical': {k: v for k, v in (phys or {}).items() if k != 'trace'}, 'sim_goal_v2_pi_1806': simg,
          'note': 'physical pitch = IMU gravity pitch relative to the first walking tick; sim uses the simulated IMU (incl. bias) the same way. '
                  'Tracking: physical q_cmd - read-back (70-90 ms old); sim q_cmd - simulated delayed feedback.'}
    (OUT / 'physical_vs_sim.json').write_text(json.dumps(pv, indent=1, default=float) + '\n')
    if phys:
        (OUT / 'physical_goal_v2_trace.json').write_text(json.dumps(phys['trace']) + '\n')
    res['meta'] = {'seeds': f"V7_BASE {s[0]}..{s[-1]} ({a.n}) x 2 placements per mass", 'profiles': VE.PROFILES,
                   'v7_before_training': 'identical to V06 (preflight check 5)'}
    (OUT / 'baseline.json').write_text(json.dumps(res, indent=1, default=float) + '\n')
    write_md(res, pv)
    print((OUT / 'baseline.md').read_text())


def fmt(x, k):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return '-'
    if k in ('walk_ok', 'stopped', 'pi_trip', 'shuffle_frac', 'drag_share'):
        return f'{100 * x:.0f} %'
    if k in ('travel_m',):
        return f'{1000 * x:.0f} mm'
    if k == 'cruise_mps':
        return f'{x:.4f}'
    return f'{x:.2f}'


LABEL = {'walk_ok': 'good forward walking', 'walk_score': 'walk score', 'stopped': 'sim stops (falls)', 'pi_trip': 'Pi floor-limit trips',
         'pitch_fwd_2s': 'fwd pitch, first 2 steps [deg]', 'pitch_back_2s': 'back pitch, first 2 steps [deg]', 'pitch_fwd_3s': 'fwd pitch 0-3 s [deg]',
         'pitch_back_3s': 'back pitch 0-3 s [deg]', 'pitch_rate_peak_2s': 'peak pitch rate, 2 steps [deg/s]', 't_first_lift': 'first lift [s]',
         'clear_2s_mm': 'swing clearance, 2 steps [mm]', 'clear_mm': 'swing clearance, all [mm]', 'shuffle_frac': 'shuffled swings (< 3 mm)',
         'drag_2s_s': 'toe drag, 2 steps [s]', 'drag_share': 'toe drag share of time', 'track_rms_2s': 'cmd - measured RMS, 2 steps [deg]',
         'track_rms': 'cmd - measured RMS [deg]', 'travel_m': 'forward travel', 'travel_ratio': 'travel / commanded (whole profile)',
         'cruise_mps': 'cruise speed 6-10 s [m/s]'}


def write_md(res, pv):
    L = ['# V7 baseline: frozen V06-B3-A on the 1.806 kg simulation (before training; V7 = V06 here)', '']
    for prof, title in (('native', 'Native V06 ramp: 0 -> 0.070 m/s at 0.014 m/s^2, 10 s'), ('pi', 'Pi trial replay: 0 -> 0.025 m/s at 0.010 m/s^2, 5 s')):
        R = res[prof]
        cols = [('V06 @ 1.806 kg', R['V06_1806']), ('V06 @ 1.711 kg', R['V06_1711'])] + ([('Goal V2 @ 1.806 kg', R['GoalV2_1806'])] if prof == 'pi' else [])
        L += [f'## {title}', '', '| metric | ' + ' | '.join(c[0] for c in cols) + ' | 1.806 - 1.711 (95 % CI) |' + (' Goal V2 - V06 (95 % CI) |' if prof == 'pi' else ''),
              '|---' * (len(cols) + 2 + (prof == 'pi')) + '|']
        for k in SHOW:
            if k == 'cruise_mps' and prof != 'native':
                continue
            me = R['mass_effect_1806_minus_1711'].get(k, {})
            line = f"| {LABEL[k]} | " + ' | '.join(fmt(c[1][k], k) for c in cols) + f" | {me.get('mean', float('nan')):+.3f} [{me.get('ci', [np.nan] * 2)[0]:+.3f}, {me.get('ci', [np.nan] * 2)[1]:+.3f}] |"
            if prof == 'pi':
                g = R['GoalV2_minus_V06_1806'][k]
                line += f" {g['mean']:+.3f} [{g['ci'][0]:+.3f}, {g['ci'][1]:+.3f}] |"
            L.append(line)
        L += ['', f"Episodes: {R['V06_1806']['n']} at 1.806 kg, {R['V06_1711']['n']} at 1.711 kg (unstandable starts dropped: "
              f"{len(R['unstandable_dropped']['1.806'])} / {len(R['unstandable_dropped']['1.711'])}). Stop reasons at 1.806 kg: {R['V06_1806']['stop_reasons']}.", '']
    P, S_ = pv['physical'], pv['sim_goal_v2_pi_1806']
    if P and S_:
        L += ['## Physical anchor: Goal V2 on the floor vs simulated Goal V2 (Pi profile, 1.806 kg)', '',
              '| | forward pitch peak 0-3 s | at | backward pitch peak 0-3 s | at | cmd - read-back RMS |', '|---|---|---|---|---|---|',
              f"| robot, {P['file']} (Goal V2, 0.025 m/s) | +{P['pitch_fwd_3s']:.1f} deg | {P['t_pitch_fwd_3s']:.2f} s | {P['pitch_back_3s']:.1f} deg | {P['t_pitch_back_3s']:.2f} s | {P['track_cmd_minus_readback_rms_deg']:.2f} deg |",
              f"| simulation, mean (p10..p90) of {S_['n']} | +{S_['pitch_fwd_3s']['mean']:.1f} ({S_['pitch_fwd_3s']['p10']:.1f}..{S_['pitch_fwd_3s']['p90']:.1f}) | "
              f"{S_['t_pitch_fwd_3s']['mean']:.2f} s | {S_['pitch_back_3s']['mean']:.1f} ({S_['pitch_back_3s']['p10']:.1f}..{S_['pitch_back_3s']['p90']:.1f}) | "
              f"{S_['t_pitch_back_3s']['mean']:.2f} s | {S_['track_cmd_minus_feedback_rms_deg']['mean']:.2f} deg |", '']
    (OUT / 'baseline.md').write_text('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
