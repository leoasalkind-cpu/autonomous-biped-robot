"""startup_v20 report: REPORT_V20.md (+ comparison table) from results/ and the run's status.json. SIMULATION ONLY."""
import json
import math
from pathlib import Path

import common20 as C20

KIND_ORDER = ['initial', 'restart', 'walk_after_turn', 'turn_L', 'turn_R', 'turn_L_after_turn', 'turn_R_after_turn']
KIND_NAME = {'initial': 'initial walk (homing crouch)', 'restart': 'w after STOP', 'walk_after_turn': 'w after a turn', 'turn_L': 'l from standing',
             'turn_R': 'r from standing', 'turn_L_after_turn': 'l right after an r hold', 'turn_R_after_turn': 'r right after an l hold'}


def f(x, nd=1):
    return '-' if x is None else (f'{x:.{nd}f}' if isinstance(x, float) else str(x))


def ci(k, n):
    lo, hi = C20.wilson(k, n)
    return f'{k}/{n} ({100 * k / max(n, 1):.0f}%, 95% CI {100 * lo:.0f}-{100 * hi:.0f}%)'


def diff_ci(k1, n1, k2, n2):
    """Newcombe hybrid score interval for p1 - p2 (Wilson-based)."""
    l1, u1 = C20.wilson(k1, n1)
    l2, u2 = C20.wilson(k2, n2)
    p1, p2 = k1 / max(n1, 1), k2 / max(n2, 1)
    d = p1 - p2
    lo = d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    hi = d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return d, lo, hi


def table(S, names):
    L = ['| candidate | full sequences completed | sequences with an early balance failure | early balance failures (all starts) | turns strict | '
         'walk advance med (m) | stop+hold ok |', '|---|---|---|---|---|---|---|']
    for n in names:
        d = S[n]
        L.append(f"| {n} | {ci(d['completed'], d['n_sequences'])} | {ci(d['seq_with_early_balance_fail'], d['n_sequences'])} | {d['early_balance_fail']} | "
                 f"{d['turn_strict'][0]}/{d['turn_strict'][1]} | {f(d['walk_adv_med_m'], 3)} | {d['stop_hold_ok'][0]}/{d['stop_hold_ok'][1]} |")
    return L


def start_table(S, names):
    L = ['| start | candidate | n | balance failures | protective stops by reason | peak pitch med / p95 (deg, + nose down) | min pitch p05 | '
         'peak pitch rate med / p95 (deg/s, + nose down) | time to useful motion med (s) | no useful motion | first step med (s) | progress 3 s med | '
         'progress 6 s med (or at STOP) |', '|' + '---|' * 13]
    for k in KIND_ORDER:
        for n in names:
            b = S[n]['by_start'].get(k)
            if not b:
                continue
            unit = 'deg' if k.startswith('turn') else 'mm'
            L.append(f"| {KIND_NAME[k]} | {n} | {b['n']} | {b['balance_fail']} | {b['stops'] or '-'} | {f(b['pitch_max_med'])} / {f(b['pitch_max_p95'])} | "
                     f"{f(b['pitch_min_p05'])} | {f(b['rate_max_med'], 0)} / {f(b['rate_max_p95'], 0)} | {f(b['useful_t_med'], 2)} | {b['no_useful']} | "
                     f"{f(b['first_step_t_med'], 2)} | {f(b['prog3_med'])} {unit} | {f(b['prog6_med'])} {unit} |")
    return L


def stress_table(S, names):
    L = ['| condition | ' + ' | '.join(names) + ' |', '|---|' + '---|' * len(names)]
    for st in C20.STRESS:
        cells = []
        for n in names:
            x = S[n].get(f'stress_{st}')
            cells.append(f"{x['completed']}/{x['n']} done, {x['early_balance_fail']} early bal. fails" if x else '-')
        L.append(f'| {st} {C20.STRESS[st]} | ' + ' | '.join(cells) + ' |')
    return L


def build(run):
    run = Path(run)
    st = json.loads((run / 'status.json').read_text())
    R = C20.RESULTS
    P = st['phases']
    L = ['# Startup balance V20 (SIMULATION ONLY)', '',
         f"Built {__import__('time').strftime('%Y-%m-%d %H:%M')} from `{run}`. Budget 3 h from 18:16:33 (one budget incl. preflight and evaluation).", '']
    p0 = P.get('P0_preflight', {}).get('out') or {}
    L += ['## Parents and hashes', '',
          '- Primary parent = the floor-tested `v19_sess_t17p50`: V13 CL clearance 3500k walk, V17 S_hybrid_res 3500k stop (0.8 s handoff), frozen V17 '
          'T_signed 2500k turn, P50 12 s profile, K3 finish, turn speed 0.025 m/s. Secondary: `v19_sess_v3late` (V3 ckpt_15418k, LATE 14 s, 0.015 m/s).']
    for k, v in (p0.get('training_components_sha256') or {}).items():
        L.append(f'- {k}: `{v}`')
    for b, v in (p0.get('pi_bundles') or {}).items():
        L.append(f"- Pi bundle `{b}`: bundle sha256 `{v['bundle_sha256']}`")
    L += ['', '## Floor evidence used and its limits', '',
          '- The detailed Pi floor logs (180120, 180203, 180317, 173727) are NOT on the Mac and the Pi was left alone during testing, so signed '
          'pitch / roll / rates of the floor runs could not be read. Used: the operator console summary (15.6 deg tilt stop ~1.1 s into the initial '
          'walk; 15.1 deg during a right-turn attempt; a right turn held within 2.2 deg, then 15.2 deg during the left-turn attempt; keyboard STOP '
          'standing in ~1.7 s twice; fingertip pushes backward on starts = ASSISTED) and, for 173727, only its stop text (15.4 deg total tilt, full '
          'sequence 120 s run, launched 17:36:09, stopped 17:37:27): the movement phase and the pitch-vs-roll split of 173727 are UNKNOWN, so it '
          'is not counted as a forward startup tip. Direction of the torso motion on the floor is the operator observation (forward), not a log '
          'measurement. Motion-disabled rehearsal timing is not a gait outcome and is not used.', '']
    fr = C20.load_json(R / 'dev_frozen_summary.json')
    sel1 = C20.load_json(R / 'dev_frozen_selection.json')
    if fr:
        S = fr['summary']
        names = list(S)
        L += ['## 1. Frozen-weight replay and startup blends (DEV seeds)', '',
              f"{fr['n_tasks']} sequences in total = {len(names)} candidates x {fr['n_tasks'] // max(len(names), 1)} each: seeds {fr['seeds']} per surface x 2 placements x 4 start conditions x 2 families (PRES, TT) x 2 orders, "
              'one continuous state each (pose, targets, observation history, servo lag carried across commands).', '']
        L += table(S, names) + [''] + stress_table(S, names) + [''] + start_table(S, names) + ['']
        if sel1:
            L += [f"Selection (fixed rule): **{sel1['selected_name']}** (blend {sel1['selected_blend']}).", '']
    ck = C20.load_json(R / 'dev_ckpts_summary.json')
    sel3 = C20.load_json(R / 'dev_ckpt_selection.json')
    p2 = (P.get('P2_train') or {}).get('out') or {}
    if p2:
        prog = p2.get('progress') or []
        L += ['## 2. Learned startup correction', '',
              f"Correction: {C20.CORR['n_act']} outputs (both hip-pitch, both knees, both ankles, left/right symmetric), +-{C20.CORR['k_rad']} rad, full to "
              f"{C20.CORR['full_s']} s after each start command, cosine fade to 0 at {C20.CORR['end_s']} s, low-pass {C20.CORR['filter']}. Inputs: Pi-available "
              'only (newest sensor frame: gravity direction, low-pass gyro, joint angles, joint speeds; time since the command; window; gait phase; '
              'command; turn sign). Walk / stop / turn policies frozen.',
              f"Training: blend {p2.get('blend')}, {prog[-1]['timesteps'] if prog else 0} learner steps in {prog[-1]['elapsed_min'] if prog else 0} min; "
              f"last 200 episodes: reward {f(prog[-1]['ep_reward_mean_last200'], 2) if prog else '-'}, useful-motion rate "
              f"{f(prog[-1]['useful_rate_last200'], 2) if prog else '-'}; env totals {prog[-1]['env_totals'] if prog else '-'}.", '']
    if ck:
        S = ck['summary']
        L += ['Checkpoint selection on DEV seeds (REF = the selected blend without correction):', ''] + table(S, list(S)) + ['']
        if sel3:
            L += [f"Best: `{sel3.get('best')}` -> `{sel3.get('best_ckpt')}` (sha256 `{sel3.get('best_sha256')}`); final -> `{sel3.get('final_ckpt')}`. "
                  + (sel3.get('rule', {}).get('note') or ''), '']
    fn = C20.load_json(R / 'final_summary.json')
    sel4 = C20.load_json(R / 'final_selection.json')
    if fn:
        S = fn['summary']
        names = list(S)
        L += ['## 3. FINAL comparison (held-out seeds, never used for any choice)', '',
              f"{fn['n_tasks']} sequences in total = {len(names)} candidates x {fn['n_tasks'] // max(len(names), 1)} each ({fn['seeds']} seeds per surface x 2 placements x 4 conditions x 2 families x 2 orders per candidate); same "
              'seeds, surfaces, placements and start conditions for every candidate; every attempt counted.', ''] + table(S, names) + [''] + stress_table(S, names) + [''] + start_table(S, names) + ['']
        par = S.get('P0_t17p50')
        if par:
            L += ['Change in sequences with an early balance failure vs the parent (difference, 95% Newcombe interval):', '']
            for n in names:
                if n == 'P0_t17p50' or not n.endswith('t17p50'):
                    continue
                d, lo, hi = diff_ci(S[n]['seq_with_early_balance_fail'], S[n]['n_sequences'], par['seq_with_early_balance_fail'], par['n_sequences'])
                half = S[n]['seq_with_early_balance_fail'] <= 0.5 * par['seq_with_early_balance_fail']
                L.append(f"- {n}: {100 * d:+.0f} points ({100 * lo:+.0f} to {100 * hi:+.0f}); halved: {'yes' if half else 'no'}; "
                         f"{'interval excludes 0' if hi < 0 else 'interval includes 0: the evidence is too limited to establish a reduction'}")
            pv = S.get('P0_v3late')
            if pv:
                L += ['', 'Transfer to v3late:']
                for n in names:
                    if n.endswith('v3late') and n != 'P0_v3late':
                        d, lo, hi = diff_ci(S[n]['seq_with_early_balance_fail'], S[n]['n_sequences'], pv['seq_with_early_balance_fail'], pv['n_sequences'])
                        L.append(f"- {n} vs P0_v3late: {100 * d:+.0f} points ({100 * lo:+.0f} to {100 * hi:+.0f})")
            L.append('')
        if sel4:
            L += [f"Recommended by the fixed rule: **{sel4['recommended']}**.", '']
    p5 = (P.get('P5_clips') or {}).get('out') or {}
    if p5.get('clips'):
        L += ['## Clips (first 3 s after each start, parent | candidate, same attempt, real time)', '']
        for c in p5['clips']:
            L.append(f"- `{c['clip']}`: attempt {c['attempt']}; starts {c['labels']}")
        L.append('')
    (R / 'REPORT_V20.md').write_text('\n'.join(L) + '\n')
    return {'report': str(R / 'REPORT_V20.md')}
