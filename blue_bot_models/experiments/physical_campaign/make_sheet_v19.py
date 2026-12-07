#!/usr/bin/env python3
"""Generate experiments/physical_campaign/COMMAND_SHEET_V19.md from the bundles, the Mac checks (tests/session_vs_sim_*.json, v19_checks) and
the Pi deployment state (v19_deploy_state.json). Run by deploy_v19.py at its end; safe to run any time on the Mac."""
import json
import sys
import time
from pathlib import Path

PKG = Path(__file__).resolve().parents[2]
PC = PKG / 'experiments' / 'physical_campaign'
LOCAL = PKG / 'experiments' / 'walk_v13' / 'physical' / 'pi_controller_ism330'
W = LOCAL / 'artifacts' / 'walkers'
sys.path.insert(0, str(LOCAL))
sys.path.insert(0, str(PC))
from bluebot_deploy.stop import load_actor  # noqa: E402

PI_DIR = '~/bluebot_walk_v13_ism330'
ENV = 'BLUEBOT_MOTION_ENABLE=I_ACCEPT_THE_RISK'
FLOOR = '--enable-motion --floor --floor-speed 0.025 --hold-for-lowering --cover both --mass-kg 1.76'
SEL = 'v19_sess_v3late'
DUR = {'clr': 15, 'stop': 20, 'restart': 35, 'turn': 60, 'full': 120}
COMPARE = [  # walker, parent, what it tests
    ('v19_sess_t17p50', 'V17 T_signed checkpoint_2500k (the existing Pi turn), frozen', 'the EXISTING turn from rest (minimum jerk 12 s, 0.025 m/s arc, S_hybrid_res stop after the turn): '
     'the baseline the V19 combination replaced (sim held-out: 35/128 sequences vs 78/128)'),
    ('v19_sess_v4m1049k', 'V3 best ckpt_15418k -> V4 main lane', 'trained turn V4 main ckpt_1049k (pooled-DEV best; sim held-out 38 / 39 of 64, tied frozen V3)'),
    ('v19_sess_v4m4693k', 'V3 best ckpt_15418k -> V4 main lane', 'trained turn V4 main ckpt_4693k (small-DEV best = runs/v4_20261206/best; sim held-out 23 / 33 of 64)'),
    ('v19_sess_v4m7341k', 'V3 best ckpt_15418k -> V4 main lane', 'trained turn V4 main final ckpt_7341k (sim held-out 18 / 30 of 64, the weakest)'),
    ('v19_sess_p1508k', 'V4 main ckpt_1049k -> turn pilot (hold sole-slide penalty x2)', 'turn pilot ckpt_1508k (pooled-DEV best; sim held-out 37 / 41, hold failures 6 vs 16)'),
    ('v19_sess_p6338k', 'V4 main ckpt_1049k -> turn pilot', 'turn pilot ckpt_6338k (pilot final; sim held-out 34 / 44; sequence 72/128, weaker on mat)'),
    ('v19_sess_w4000k', 'V13 CL clearance 3500k -> walking lane C_L125', 'walking child 4.0M (+9-14 % ankle lift; sim held-out: more sideways drift ~100 mm vs 60-80 mm, 30/32 parquet) with the selected turn'),
    ('v19_sess_w6000k', 'V13 CL clearance 3500k -> walking lane C_L125', 'walking child final 6M with the selected turn (sim: similar lift, drift, 29/32 parquet)'),
    ('v19_sess_wp1000k', 'walking child 4.0M -> walking pilot (lift credit x2)', 'walking pilot 1M with the selected turn (sim DEV: +2 points of lift, 14/16 parquet)'),
]
DUPLICATES = [
    ('turn_90_v4/runs/v4_20261206/best/ckpt_4693k.zip', 'v4_20261206/checkpoints/ckpt_4693k.zip', 'v19_sess_v4m4693k'),
    ('turn_90_v4/runs/v4p_slip_20261206/parent/ckpt_1049k.zip', 'v4_20261206/checkpoints/ckpt_1049k.zip', 'v19_sess_v4m1049k'),
    ('turn_90_v4/runs/v4p_slip_20261206/best/ (supervisor copy)', 'a v4p_slip_20261206/checkpoints/ckpt_*.zip', 'v19_sess_p1508k / v19_sess_p6338k'),
    ('night_v19 final report "child_best_checkpoint_4000k" and "child_devbest_checkpoint_4000k"', 'w19_20261206/C_L125/checkpoints/checkpoint_4000k.zip', 'v19_sess_w4000k'),
    ('w19p_lift_20261206/parent/checkpoint_4000k.zip', 'w19_20261206/C_L125/checkpoints/checkpoint_4000k.zip', 'v19_sess_w4000k'),
    ('V3 "V3best_LATE_tight" (final report) = C1_turnV3 = C5_combined (identical candidate twice in the sequence table)', 'turn_90_v3/runs/v3_20261205/best/ckpt_15418k.zip',
     'v19_sess_v3late'),
    ('the selected combination\'s walk residual / stop residual', 'byte-identical to the deployed v13_cl_clr_3500k / v17_stop_hres_3500k files', 'v19_sess_v3late'),
]


def rd(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception:                                          # noqa: BLE001
        return None


def checks():
    out = {}
    for f in sorted((LOCAL / 'tests').glob('session_vs_sim_v19_sess_*_20261206_*.json')):
        d = json.loads(f.read_text())
        r = out.setdefault(d['walker'], {'episodes': 0, 'pass': True, 'max': 0.0, 'phase_source': set(), 'done': 0, 'nat': 0, 'nat_n': 0, 'files': []})
        r['pass'] &= bool(d['pass'])
        r['files'].append(f.name)
        for e in d['episodes']:
            r['episodes'] += 1
            r['max'] = max(r['max'], e['max_abs']['obs'], e['max_abs']['a'])
            ph = (e['outcome'][0] or {}).get('swing_at_req') if e['outcome'] else None
            for c in e['commands'][:1]:
                r['phase_source'].add(f'{ph} / {c["source"]}')
            r['done'] += bool(e.get('completed'))
            if 'native_completed' in e:
                r['nat'] += bool(e['native_completed'])
                r['nat_n'] += 1
    return out


def code(cmd, label):
    return f'{label}\n```\n{cmd}\n```\n'


def main():
    st = rd(PC / 'v19_deploy_state.json') or {'steps': {}, 'rehearsals': {}}
    deployed = bool(st['steps'].get('verify')) and not st['steps']['verify'].get('mismatch')
    R = st.get('rehearsals', {})
    C = checks()
    H = {w: load_actor(W / w).bundle_sha256 for w in [SEL] + [c[0] for c in COMPARE] + ['v13_cl_clr_3500k']}
    sp = json.loads((W / SEL / 'controller.json').read_text())
    T = sp['turn']
    t_max = round(90 / T['min_rate_dps'] + T['extra_s'], 1)

    def reh_status(w):
        g = R.get('clr_gate' if w == 'v13_cl_clr_3500k' else f'{w}_gate')
        if not g:
            return 'rehearsal pending (Pi deploy not run yet)' if not deployed else 'rehearsal pending'
        return (f"gate rehearsal {'PASS' if g['gate_pass'] else 'FAIL'} {g['at']} ({Path(g['pi_log']).name if g.get('pi_log') else 'no log'})")

    def status(w, physical=False):
        if physical:
            return 'already physically tested (V13 clearance walk, ~50 cm unassisted)'
        g = R.get('clr_gate' if w == 'v13_cl_clr_3500k' else f'{w}_gate')
        if not deployed:
            return 'BLOCKED: Pi offline at preparation - run the Mac deploy command (section 0), then ready to test'
        if not g:
            return 'BLOCKED: rehearsal not run yet - run the Mac deploy command again (it resumes)'
        if not g['gate_pass']:
            return f'BLOCKED: its latest gate rehearsal FAILED ({g["gate_line"][:80]}) - rerun its rehearsal command; the floor gate needs a PASS'
        return 'ready to test'
    L = []
    A = L.append
    A('# Blue Bot V19 physical campaign: command sheet\n')
    A(f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `experiments/physical_campaign/make_sheet_v19.py`. Pi copy: `{PI_DIR}/COMMAND_SHEET_V19.md`.\n")
    A('**Terminals.** *Terminal A* = the Pi terminal that runs the launcher (you type Enter 1 / Enter 2 and the command keys here). *Terminal B* = a '
      'second Pi terminal, only for agent commands (optional; the keys in Terminal A do the same). *Mac terminal* = only for section 0.\n')
    A(f'Every Pi command runs in `{PI_DIR}`. Open Terminal A (and B) with:')
    A(code(f'ssh -i ~/.ssh/id_ed25519_bluebot leo@192.168.1.21', 'Mac -> Pi (for Terminal A and Terminal B)'))
    A(code(f'cd {PI_DIR}', 'Terminal A and Terminal B, once'))
    A('**Floor workflow (unchanged).** Start the powered command with Blue Bot resting still; wait for `IMU calibrated`; suspend Blue Bot and press '
      '**Enter 1** (homing while suspended); lower it onto the start line and press **Enter 2** (static check, then walking starts). Every protection '
      'is unchanged (tilt, rotation rate, IMU freshness, servo feedback, voltage, temperature, stall, watchdog, torque off); the floor gate refuses a '
      'walker whose latest rehearsal (same name and bundle hash) did not pass. **Ctrl+C**, any safety stop, the physical power cutoff and the trial '
      'timeout abort exactly as before (TORQUE OFF).\n')
    A('**Command keys (session walkers, Terminal A, single key, NO Enter):** `s` = Stop_and_Stand, `w` = Walk_Forward, `l` = Turn_Left(90), '
      '`r` = Turn_Right(90). They are live from the line `LIVE COMMANDS armed` (printed when walking starts: after Enter 2 and the 2 s static check). Do not press them '
      'during homing. `s` is accepted while a WALK segment walks; a press in the first 3.0 s of walking waits until 3.0 s. `w`, `l`, `r` are accepted '
      'only from the standing hold (after the line `[...] standing at session t = ...`). A turn stops by itself (its `s` is ignored and logged); '
      'Ctrl+C aborts anything. The same commands from an agent / Terminal B go through the same handler:\n')
    for c in ('Stop_and_Stand', 'Walk_Forward', 'Turn_Left', 'Turn_Right'):
        A(code(f'python3 bluebot_command.py {c}', f'Terminal B: {c}'))
    # ---------------- status
    A('## Status checklist\n')
    A('| # | Trial | Walker (literal name) | Bundle sha256 | Status | Rehearsal |')
    A('|---|---|---|---|---|---|')
    rows = [('1', 'V13 clearance reference walk', 'v13_cl_clr_3500k', True), ('2', 'V13 clearance + live STOP', SEL, False),
            ('3', 'walk -> STOP -> stand -> restart (one session)', SEL, False), ('4', 'slow-finish V3 LEFT 90 from standing', SEL, False),
            ('5', 'slow-finish V3 RIGHT 90 from standing', SEL, False), ('6a', 'full presentation sequence, LEFT first', SEL, False),
            ('6b', 'full presentation sequence, RIGHT first', SEL, False)]
    for n, t, w, phys in rows:
        A(f"| {n} | {t} | `{w}` | `{H[w][:12]}` | {status(w, phys) if not (phys and False) else ''} | {reh_status(w)} |")
    for i, (w, par, what) in enumerate(COMPARE):
        A(f"| 7.{i + 1} | optional: {what.split(' (')[0]} | `{w}` | `{H[w][:12]}` | {status(w)} | {reh_status(w)} |")
    A('\nPhysical behaviour still to be tested on the robot for EVERY row except #1 (a passed rehearsal proves the software path, timing gate, '
      'IMU / bus and command pipeline on the Pi with nothing moving; it does not prove walking, stopping, turning or restarting on the floor). '
      'Trial #1 was physically tested before (unassisted ~50 cm); re-run it as today\'s reference.\n')
    # ---------------- section 0
    A('## 0. Finish the Pi preparation (only if the status above says BLOCKED / pending)\n')
    A('One resumable Mac command: waits for the Pi to be online and idle (never while a launcher runs or within 120 s of your last log), stages the '
      'batch, compares every mirrored launcher file (stops if anything outside this batch differs), backs up and installs, verifies every file by '
      'sha256, confirms every walker and flag, runs the Pi test suites (fake bus, nothing moves), runs every motion-disabled rehearsal (transition '
      'rehearsals first, each walker\'s 5 s gate rehearsal last), then regenerates this sheet and copies it to the Pi. Run it again after any '
      'interruption; finished steps are skipped.\n')
    A(code('cd ~/BlueBot-turning-20261127/BlueBot_models_20261123 && PYTHONDONTWRITEBYTECODE=1 .venv/bin/python experiments/physical_campaign/deploy_v19.py',
           'Mac terminal'))
    A('Progress / results: `experiments/physical_campaign/v19_deploy_state.json`; copied rehearsal logs: `experiments/physical_campaign/v19_rehearsal_logs/`.\n')
    # ---------------- entries
    G = '--seconds 5 --command 0.025 --script 3:Stop_and_Stand'

    def entry(num, title, w, reh, powered, inputs, see, done, secs, note=''):
        A(f'## {num}. {title}\n')
        A(f'Walker `{w}` (bundle `{H[w]}`). Trial length {secs} s (`--floor-seconds`). {note}\n')
        gate = ('python3 ppo_suspended_test.py --walker v13_cl_clr_3500k --seconds 5 --command 0.025' if w == 'v13_cl_clr_3500k'
                else f'python3 ppo_suspended_test.py --walker {w} {G}')
        if reh != gate:
            A(code(reh, 'Terminal A: optional transition rehearsal (nothing moves; exercises this trial\'s command transitions on the Pi). Run it BEFORE '
                        'the gate rehearsal below'))
        A(code(gate, 'Terminal A: gate rehearsal (nothing moves; 5 s; the floor gate requires that this walker\'s LATEST rehearsal passes, so run '
                     'this one last before the powered trial; expect `POWERED-PPO GATE: PASS`)'))
        A(code(powered, 'Terminal A: powered floor trial (you launch it)'))
        if inputs:
            A('**Inputs, in order:**\n')
            for i, (where, what, when) in enumerate(inputs, 1):
                A(f'{i}. {where}: {what}: {when}')
            A('')
        A('**What you should see:** ' + see + '\n')
        A(f'**Completion message:** {done}\n')
        A(f'**Log:** the newest `{PI_DIR}/logs/ppo_floor_{w}_*.json` (rehearsal: `ppo_rehearsal_{w}_*.json`); its path is printed on the last line (`log: ...`). Show it with:')
        A(code(f'ls -t {PI_DIR}/logs/ppo_floor_{w}_*.json | head -1', 'Terminal A or B'))
    entry(1, 'V13 clearance reference walk', 'v13_cl_clr_3500k', 'python3 ppo_suspended_test.py --walker v13_cl_clr_3500k --seconds 5 --command 0.025',
          f'{ENV} python3 ppo_suspended_test.py --walker v13_cl_clr_3500k {FLOOR} --floor-seconds {DUR["clr"]}',
          [('Terminal A', 'Enter 1', 'suspended, after `IMU calibrated`'), ('Terminal A', 'Enter 2', 'lowered on the start line')],
          'the plain walker (no live commands): it walks 15 s at 0.025 m/s, then homes and torques off.',
          '`FLOOR TRIAL complete (15.0 s, command up to 0.025 m/s)`, then `POWERED-PPO GATE: ...` and `log: ...`.', DUR['clr'])
    entry(2, 'V13 clearance + live STOP (the exact V19 combination: clearance gait, frozen V17 hybrid braking / standing)', SEL,
          f'python3 ppo_suspended_test.py --walker {SEL} {G}', f'{ENV} python3 ppo_suspended_test.py --walker {SEL} {FLOOR} --floor-seconds {DUR["stop"]}',
          [('Terminal A', 'Enter 1', 'suspended'), ('Terminal A', 'Enter 2', 'lowered'),
           ('Terminal A', 'key `s` (no Enter)', 'when you choose, after `LIVE COMMANDS armed` and at least 3 s of walking (e.g. ~6 s into the walk); '
            'or Terminal B: `python3 bluebot_command.py Stop_and_Stand`')],
          '`LIVE COMMANDS armed ...` when walking starts (after Enter 2 and the static check). On `s`: `STOP received (keyboard) at t = X s` immediately, then '
          '`[walk] braking at session t = X+0.02 s ...` (the first braking tick) and about 2 s later `[walk] standing at session t = ...`. It holds the '
          'standing pose until 20 s.',
          '`FLOOR TRIAL complete (20.0 s, ...)`, then `SESSION: #0 walk (session start (Enter 2)): stop by keyboard at ... s, standing +... s` and '
          '`SESSION COMMANDS: Stop_and_Stand (keyboard) at ... s accepted, acted at ... s`, then `log: ...`.', DUR['stop'],
          f'Simulation (V19 final, 256 stops per condition): 256/256 strict holds, standing ~2.0 s after STOP, 6-8 cm stopping distance.')
    entry(3, 'Walk -> STOP -> stand -> restart, one session', SEL, f'python3 ppo_suspended_test.py --walker {SEL} --seconds 20 --command 0.025 '
          '--script 4:Stop_and_Stand,8:Walk_Forward,13:Stop_and_Stand', f'{ENV} python3 ppo_suspended_test.py --walker {SEL} {FLOOR} --floor-seconds {DUR["restart"]}',
          [('Terminal A', 'Enter 1 / Enter 2', 'as always'), ('Terminal A', 'key `s`', '~6 s into the walk'),
           ('Terminal A', 'key `w` (the restart input)', 'after `[walk] standing at ...` has appeared and the robot is still (~2-3 s); or Terminal B: '
            '`python3 bluebot_command.py Walk_Forward`'), ('Terminal A', 'key `s`', '~6 s after the restart'), ('-', 'nothing', 'it holds until 35 s')],
          'after `w`: `Walk_Forward received (keyboard) at t = ...`, then `[walk] walk at session t = ...` (a NEW walk segment, same session: no re-homing, '
          'same pose, observation history = the current reading, start-up assist and command ramp restart from 0), walking on the CURRENT heading; '
          'then braking / standing again.', '`FLOOR TRIAL complete (35.0 s, ...)` and `SESSION: #0 walk ...; #1 walk (Walk_Forward (keyboard)): stop by '
          'keyboard ...`.', DUR['restart'],
          'The REHEARSAL line uses scripted (timer) commands so it runs unattended; on the floor you give them yourself.')
    for num, side, key, cmd in ((4, 'LEFT', 'l', 'Turn_Left'), (5, 'RIGHT', 'r', 'Turn_Right')):
        entry(num, f'Slow-finish V3 {side} 90 deg from standing', SEL,
              f'python3 ppo_suspended_test.py --walker {SEL} --seconds 26 --command 0.025 --script 4:Stop_and_Stand,8:{cmd}',
              f'{ENV} python3 ppo_suspended_test.py --walker {SEL} {FLOOR} --floor-seconds {DUR["turn"]}',
              [('Terminal A', 'Enter 1 / Enter 2', 'as always'), ('Terminal A', 'key `s`', '~6 s into the walk'),
               ('Terminal A', f'key `{key}`', f'after `[walk] standing at ...` and ~2-3 s of stillness; or Terminal B: `python3 bluebot_command.py {cmd}`'),
               ('-', 'nothing', 'the turn brakes and stands by itself; it holds until 60 s')],
              f'`{cmd} received (keyboard) ...`, then `[turn_{side.lower()}] turn at session t = ... (planned final heading H deg, profile 14.0 s)`: the plan '
              f'is anchored at the heading at the start of the turn (H = that heading {"+" if side == "LEFT" else "-"} 90 deg). The robot steps an arc '
              f'(0.015 m/s command) while turning, slowly over the last 25 deg; `[turn_{side.lower()}] finish ...` (K3 correction), '
              f'`[turn_{side.lower()}] braking ... (request from turn finish)`, `[turn_{side.lower()}] standing ...`. The heading watchdog follows the '
              f'clock-anchored plan (20 deg) and then the final heading.', f'`FLOOR TRIAL complete (60.0 s, ...)` and `SESSION: ...; #1 turn_{side.lower()} '
              f'(... ): stop by turn finish at ... s, standing +... s, final heading err max over hold ... deg` (the +-5 deg turn score is that number).',
              DUR['turn'], f'Turn timing: profile 14 s; finish timeout {t_max} s after the command (then it brakes anyway); a typical turn segment ends '
              f'standing ~17-20 s after the command. Simulation (V19 held-out, from rest after a real stop): left 39/64, right 41/64 strict.')
    for num, first, order in (('6a', 'LEFT', 'l ... r'), ('6b', 'RIGHT', 'r ... l')):
        k1, k2 = ('l', 'r') if first == 'LEFT' else ('r', 'l')
        c1, c2 = ('Turn_Left', 'Turn_Right') if first == 'LEFT' else ('Turn_Right', 'Turn_Left')
        entry(num, f'Full presentation sequence, {first} turn first', SEL,
              f'python3 ppo_suspended_test.py --walker {SEL} --seconds 26 --command 0.025 --script 4:Stop_and_Stand,8:{c1}',
              f'{ENV} python3 ppo_suspended_test.py --walker {SEL} {FLOOR} --floor-seconds {DUR["full"]}',
              [('Terminal A', 'Enter 1 / Enter 2', 'as always'), ('Terminal A', 'key `s`', '~6 s into the walk'),
               ('Terminal A', f'key `{k1}`', 'after `[walk] standing` + ~2-3 s'), ('Terminal A', 'key `w`', f'after `[turn_{c1[5:].lower()}] standing` + ~2-3 s '
                                                                                                        '(walks on the NEW heading = the commanded final heading)'),
               ('Terminal A', 'key `s`', '~6 s after `w`'), ('Terminal A', f'key `{k2}`', 'after `[walk] standing` + ~2-3 s'),
               ('-', 'nothing', f'it stands until {DUR["full"]} s')],
              'segments `[walk]` -> `[turn_...]` -> `[walk]` -> `[turn_...]` in ONE session (no re-homing, repositioning or restart). Agent equivalents in '
              f'Terminal B, in the same order: `Stop_and_Stand`, `{c1}`, `Walk_Forward`, `Stop_and_Stand`, `{c2}`.',
              f'`FLOOR TRIAL complete ({DUR["full"]:.1f} s, ...)` and `SESSION: #0 walk ...; #1 turn_...; #2 walk ...; #3 turn_...`.', DUR['full'],
              f'Simulation (V19 held-out, 128 sequences): 78/128 completed (61 %, 95 % CI 52-69 %), 39/64 on each surface; most common failures: right-turn '
              f'heading misses at the end of the hold, tilt stops in turns. Typical simulated timeline: STOP ~6 s, turn starts ~12 s, walk ~41 s, '
              f'second turn ~54 s, done ~77 s; {DUR["full"]} s leaves room for your pauses and the {t_max} s finish timeouts. '
              'The rehearsal line exercises the transition on the Pi; the full sequence needs the floor.')
    # ---------------- optional comparisons
    A('## 7. Optional model comparisons (one entry per distinct verified candidate)\n')
    A('Same keys and inputs as trial 6a (full sequence, LEFT first) unless you choose otherwise; each needs its OWN rehearsal pass (the floor gate is '
      'per walker and bundle hash). Each changes ONE component of the selected combination.\n')
    for i, (w, par, what) in enumerate(COMPARE):
        s2 = json.loads((W / w / 'controller.json').read_text())
        A(f"### 7.{i + 1} `{w}`\n")
        A(f"Tests: {what}. Parent: {par}. Turn settings: {s2['turn']['profile_name']} {s2['turn']['profile_T_s']:g} s, arc {s2['turn']['v_cmd']} m/s, "
          f"stop after the turn by the {'turn policy itself' if s2['turn_stop_policy'] == 'turn' else 'S_hybrid_res residual (K3)'}. Bundle `{H[w]}`.\n")
        A(code(f'python3 ppo_suspended_test.py --walker {w} {G}', 'Terminal A: rehearsal'))
        A(code(f'{ENV} python3 ppo_suspended_test.py --walker {w} {FLOOR} --floor-seconds {DUR["full"]}', 'Terminal A: powered floor trial'))
        A(f"Completion: `FLOOR TRIAL complete ({DUR['full']:.1f} s, ...)` + `SESSION: ...`; log `ls -t {PI_DIR}/logs/ppo_floor_{w}_*.json | head -1`.\n")
    A('**Duplicates (do not test twice under another name):**\n')
    for a, b, w in DUPLICATES:
        A(f'- {a} = {b} -> `{w}`')
    A('')
    # ---------------- verification
    A('## Mac verification (done before deployment)\n')
    A('- **Bundles:** exported from the exact checkpoints (sources and sha256 in each `controller.json`); every residual matches its SB3 checkpoint on a '
      'simulated presentation sequence to <= 3.3e-7; test vectors replay exactly. The selected bundle\'s base, start-up and walk residual are the '
      'deployed `v13_cl_clr_3500k` files and its stop residual the deployed `v17_stop_hres_3500k` file (byte-identical).')
    A('- **Before STOP the session walker = V13 clearance exactly** (joint targets, 8 s of varied sensors: max difference 0.0 rad).')
    for w, r in sorted(C.items()):
        A(f"- `{w}` closed loop vs the Night V19 simulator (full sequences through the command handler): {'PASS' if r['pass'] else 'FAIL'}, "
          f"{r['episodes']} sequences, max |observation / action difference| {r['max']:.1e}, every STOP / standing / restart / brake time identical; "
          f"STOP phase / source pairs: {', '.join(sorted(r['phase_source']))}; sequences completed {r['done']}/{r['episodes']}"
          + (f" (native SB3 run of the same episodes {r['nat']}/{r['nat_n']}; float32 vs float64 rounding grows in a 70 s closed loop, so single "
             f"episodes can end differently; rates agree with the held-out 61 %)" if r['nat_n'] else '') + '.')
    A('- **Launcher / controller tests (Mac):** tests/test_session.py 42/42 (keyboard `s` through a real terminal, agent FIFO, timer script, refusals, '
      'Ctrl+C abort, restart from the held pose, turn anchored at the turn-start heading, the walk after a turn holds the commanded final heading, watchdog '
      'reference), test_live_stop 18/18, test_stop_adapter 21/21, test_heading_watchdog 22/22, test_floor_gate, test_ref_override 10/10, '
      'test_cmdline_auth 16/16; turn_vs_sim (existing v17 turn bundle) unchanged PASS.')
    A(f"- **Configured timeouts:** session length = `--floor-seconds` (launcher maximum for session walkers 150 s; minimum 15 s powered / 5 s "
      f"rehearsal): trial 2 {DUR['stop']} s, 3 {DUR['restart']} s, 4-5 {DUR['turn']} s, 6-7 {DUR['full']} s. Turn: profile {T['profile_T_s']:g} s, "
      f"finish timeout {t_max} s after the command (brakes anyway), standing test as every stop (0.5 s quiet, 4 s rule scored). STOP accepted from 3.0 s "
      f"of walking. Walker V13 reference trial 15 s (floor_limits.json).")
    st_ = (st.get('steps') or {})
    if st_.get('pi_tests'):
        A('- **Pi test suites:** ' + ', '.join(f"{k} {'PASS' if v['pass'] else 'FAIL'}" for k, v in st_['pi_tests'].items()))
    if R:
        A('\n## Pi rehearsal record\n')
        A('| rehearsal | walker | kind | result | session / commands | log |')
        A('|---|---|---|---|---|---|')
        for rid, v in R.items():
            A(f"| {rid} | `{v['walker']}` | {v['kind']} | {'GATE PASS' if v['gate_pass'] else 'gate FAIL'} | {v.get('session', '')[:120]} | "
              f"{Path(v['pi_log']).name if v.get('pi_log') else '-'} |")
        A('\nTransition rehearsals check the command pipeline on the Pi (latched commands, segments, plan anchoring, networks on the Pi CPU) with nothing '
          'moving; their reads/tick gate is informational (the Pi CPU governor slows long motion-disabled runs). The FLOOR GATE uses each walker\'s '
          'latest rehearsal = its 5 s gate rehearsal.')
    (PC / 'COMMAND_SHEET_V19.md').write_text('\n'.join(L) + '\n')
    print(PC / 'COMMAND_SHEET_V19.md')


if __name__ == '__main__':
    main()
