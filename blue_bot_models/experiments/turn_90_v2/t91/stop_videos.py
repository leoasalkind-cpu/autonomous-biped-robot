"""Stop-probe videos: baseline (current stop sequence) vs the strongest variant on matched confirmation episodes (SIMULATION ONLY).
Cases (from the baseline's +-90 confirmation turns, each the turn closest to its group's median):
  rotate_back   rotation from braking to HOLD_HOME <= -2 deg (rotated back against the commanded direction)
  carry_past    rotation from braking to HOLD_HOME >= +2 deg (carried on in the commanded direction)
  slide_fail    a foot-slide hold failure (scored-hold slide > 3 mm)
Renderer: postmortem_video.render_case (two synchronized MP4s per case + CSVs), with role s0 = baseline and c91 = the variant.
Watch time: rotate_back / carry_past = the first moment after the baseline's braking start when its heading has moved 1 deg from its
value at braking; slide_fail = the first moment after the baseline's final touchdown when a planted foot has slid 1 mm.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stop_probe as S  # noqa: E402
import postmortem_c91 as PM  # noqa: E402
import postmortem_video as V  # noqa: E402


def setup(var):
    roles = {'s0': S.VARIANTS[S.REF], 'c91': S.VARIANTS[var]}
    V.PM.trace = lambda role, cell, seed, A, keep_qpos=True, post_hold_s=S.C.HOLD_S: S.trace(S.spec_for(roles[role]), cell, seed, A, post_hold_s, keep_qpos)
    V.LAB.update({'s0': f'baseline ({S.REF}: in-place 1.0 s + fade)', 'c91': f'variant ({var})'})
    V.SHORT.update({'s0': 'base', 'c91': 'var'})
    return roles


def pick(var):
    rows = json.loads((S.OUT / 'confirm_rows.json').read_text())
    base = [r for r in rows if r.get('variant') == S.REF and abs(r['angle_deg']) == 90 and r.get('standable')]
    other = {(r['cell'], r['seed'], r['angle_deg']): r for r in rows if r.get('variant') == var}
    groups = {'rotate_back': [r for r in base if r.get('turned_brake_to_hold_deg') is not None and r['turned_brake_to_hold_deg'] <= -2.0],
              'carry_past': [r for r in base if r.get('turned_brake_to_hold_deg') is not None and r['turned_brake_to_hold_deg'] >= 2.0],
              'slide_fail': [r for r in base if r['outcome'] == 'hold_fail' and 'slide' in r['hold_failed']]}
    keyf = {'rotate_back': 'turned_brake_to_hold_deg', 'carry_past': 'turned_brake_to_hold_deg', 'slide_fail': 'hold_foot_slide_mm'}
    cases = []
    roles = setup(var)
    for name, g in groups.items():
        if not g:
            continue
        med = float(np.median([r[keyf[name]] for r in g]))
        r = min(g, key=lambda r: (abs(r[keyf[name]] - med), r['seed']))
        o = other[(r['cell'], r['seed'], r['angle_deg'])]
        ra_row, ra, _ = S.trace(S.spec_for(roles['s0']), r['cell'], r['seed'], r['angle_deg'])
        rb_row, rb, _ = S.trace(S.spec_for(roles['c91']), r['cell'], r['seed'], r['angle_deg'])
        ma, mb = PM.marks(ra_row, ra, r['angle_deg']), PM.marks(rb_row, rb, r['angle_deg'])
        cmpx = PM.compare(ra, rb, ma, mb, abs(r['angle_deg']))
        if name == 'slide_fail':
            it = ma['i_td']
            k = next((i for i in range(it, len(ra)) if 1000 * np.linalg.norm(ra[i]['feet'] - ra[it]['feet'], axis=1).max() > 1.0), it)
        else:
            ib = ma['i_b']
            k = next((i for i in range(ib, len(ra)) if abs(ma['h'][i] - ma['h'][ib]) > 1.0), ib)
        tw = ra[k]['t'] - ma['t_cmd']
        cases.append({'name': name, 'group_size': len(g), 'group_median': med, 'cell': r['cell'], 'seed': r['seed'], 'angle_deg': r['angle_deg'],
                      'outcome_s0': r['outcome'], 'outcome_c91': o['outcome'], 'watch_t': tw, 'first_joint': cmpx['first_joint'],
                      'baseline': {k2: r.get(k2) for k2 in ('heading_at_brake_deg', 'heading_at_touchdown_deg', 'heading_at_hold_deg', 'turned_brake_to_hold_deg',
                                                            'slide_from_touchdown_mm', 'hold_foot_slide_mm', 't_brake', 't_touchdown', 't_hold')},
                      'variant': {k2: o.get(k2) for k2 in ('heading_at_brake_deg', 'heading_at_touchdown_deg', 'heading_at_hold_deg', 'turned_brake_to_hold_deg',
                                                           'slide_from_touchdown_mm', 'hold_foot_slide_mm', 't_brake', 't_touchdown', 't_hold')},
                      'roles': {'s0 (blue)': S.REF, 'c91 (orange)': var}})
    (S.OUT / 'video_cases.json').write_text(json.dumps(cases, indent=1, default=float))
    return cases


def main():
    scr = json.loads((S.OUT / 'screen.json').read_text())
    var = scr['chosen_for_confirmation'] or S.strongest(scr)
    cases = pick(var)
    for c in cases:
        out = S.OUT / 'videos' / c['name']
        if out.exists() and any(out.glob('*.mp4')):
            print('exists, skipped', out)
            continue
        V.render_case(c, out)
        print('rendered', out, c['watch_t'], flush=True)


if __name__ == '__main__':
    main()
