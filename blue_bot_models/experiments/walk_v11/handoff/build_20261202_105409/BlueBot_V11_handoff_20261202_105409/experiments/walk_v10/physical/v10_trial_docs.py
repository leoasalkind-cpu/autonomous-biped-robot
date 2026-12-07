"""TRIAL_PLAN.md + console summary for the V10 physical screen (written by v10_collect.py)."""
from pathlib import Path

PKG = Path(__file__).resolve().parents[3]
ORDER = (('A', 'parquet'), ('A', 'regular_mat'), ('B', 'parquet'), ('B', 'regular_mat'))


def _f(x, k=1, mm=False):
    try:
        return f'{(1000 * x if mm else x):.{k}f}'
    except (TypeError, ValueError):
        return 'n/a'


def screen_table(rep):
    S = rep['screen']
    names = list(S)
    rows = [('Walking stops (share)', 'stopped', 2, False), ('Travel along start line, mm', 'travel_m', 0, True), ('Peak cross-track, mm', 'xt_peak_m', 0, True),
            ('Final cross-track, mm', 'xt_final_abs_m', 0, True), ('Max heading error, deg', 'head_max_deg', 1, False),
            ('Loaded-foot slip, mm/s', 'slip_rate', 1, False), ('Swing-toe drag share', 'drag_share', 3, False),
            ('Swing clearance L / R median, mm', ('clear_med_mm_L', 'clear_med_mm_R'), 1, False),
            ('Touchdown width L / R median, mm', ('width_med_mm_L', 'width_med_mm_R'), 0, False),
            ('Landing ahead of own hip L / R, mm', ('hip_med_mm_L', 'hip_med_mm_R'), 0, False),
            ('Weaker-foot step-through', 'bilateral', 2, False), ('Max forward / backward pitch, deg', ('pitch_max_fwd_deg', 'pitch_max_back_deg'), 1, False),
            ('Return to crouch success', 'ret_success', 2, False)]
    L = ['| Simulation, 20 s, low + normal grip | ' + ' | '.join(f'`{n}`' for n in names) + ' |', '|---|' + '---|' * len(names)]
    for lab, k, d, mm in rows:
        cells = []
        for n in names:
            s = S[n]['both']
            cells.append(' / '.join(_f(s[x], d, mm) for x in k) if isinstance(k, tuple) else _f(s[k], d, mm))
        L.append(f'| {lab} | ' + ' | '.join(cells) + ' |')
    L.append('| Stop reasons | ' + ' | '.join(', '.join(f'{k}: {v}' for k, v in S[n]['both']['stops'].items()) or 'none' for n in names) + ' |')
    return L


def write_plan(out, tgz, rep):
    col, ver = rep['collect'], rep['verify']
    A, B = col['A'], col['B']
    stamp = rep['built']
    arc = tgz.name
    rel = tgz.relative_to(PKG)
    L = [f"# V10 physical screen: {A['label']} vs {B['label']}", '',
         'Prepared on the Mac. **You install the package and operate the robot; nothing here was run on the Pi.**', '']
    if B['state'] == 'PARTIAL':
        L += [f"> **V10-B is PARTIAL.** It has {B['trained_steps_saved'] / 1e6:.1f}M saved steps of its 7.5M budget, and its chosen checkpoint is "
              f"{B['steps'] / 1e6:.1f}M. V10-A completed 7.5M, and its chosen checkpoint is {A['steps'] / 1e6:.1f}M. An A-vs-partial-B trial can "
              'identify a useful V11 parent. It cannot show which V10 recipe (original vs expanded friction) is better at equal training time.', '']
    L += ['## 1. Checkpoints (V10 existing rule: ELIGIBLE with the highest mean dev-seed score10)', '',
          '| | Walker name | Checkpoint | Steps | Training budget | Evaluation | dev score10 (V9-D same episodes) |', '|---|---|---|---|---|---|---|']
    for c in (A, B):
        L.append(f"| {c['label']} | `{c['walker']}` | `{c['stem']}` | {c['steps']:,} | {c['trained_steps_saved'] / 1e6:.1f}M of 7.5M ({c['state']}) | "
                 f"{c['evaluation']}; {c['verdict']}; {sum(c['dev_episodes'].values())} episodes | {c['dev_score10']:.3f} ({c['dev_score10_v9d']:.3f}) |")
    L += ['', 'The Pi launcher logs the zip sha256 as `policy.model_sha256`:', '']
    for c in (A, B):
        L.append(f"- `{c['walker']}`: `{c['zip_sha256']}`")
    L += ['', '## 2. Offline verification (Mac, simulation)', '']
    for n, v in ver.items():
        r = v['replay']
        L.append(f"- **`{n}`**:")
        L.append(f"  - **Stack:** identical to V9-D's outside the reward (differing config keys: {v['config_same_as_v9d_outside_reward'] or 'none'}); "
                 f"K8 {v['stack']['k8']}, K_s {v['stack']['k_startup']}.")
        L.append(f"  - **NumPy port, open loop:** max action diff {r['open_loop_max_action_diff']:.1e}.")
        L.append(f"  - **NumPy port, closed loop (20 s, 1,000 ticks per episode):** joint targets stay identical to 1e-4 rad for "
                 f"{r['closed_loop_ticks_identical_to_1e-4_rad']} ticks. SB3 against itself with 1e-7 action noise stays identical for "
                 f"{r['control_sb3_vs_sb3_plus_1e-7_noise_ticks_identical']} ticks, so a later separation is contact chaos, not a port error.")
        L.append(f"  - **Tracking:** max |target − measured| {max(v['tracking_deg']['max_abs']):.1f}°.")
        L.append(f"  - **Injected stops:** {'; '.join(f'{k} → {s['stop']} at {s['stop_t_s']} s' for k, s in v['stops'].items())}.")
    L += ['', '## 3. Held-out simulation screen (new seeds; 20 s Pi profile; both mass placements; low + normal grip)', ''] + screen_table(rep)
    L += ['', 'These are simulation grips; the real parquet and mat friction have not been measured.', '',
          '## 4. Install (once)', '',
          '**Mac** (copy the archive to the Pi):', '```bash', 'cd ~/BlueBot-turning-20261127/BlueBot_models_20261123',
          f'scp {rel} leo@leos-pi.local:~/', '```',
          '**Pi** (extract into a new folder; check identity and replay; nothing moves):', '```bash',
          'mkdir -p ~/bluebot_v10_inputs', f'tar xzf ~/{arc} -C ~/bluebot_v10_inputs',
          'python3 ~/bluebot_v10_inputs/pi_check/verify_on_pi.py', '```',
          '**Pi** (the step I could not verify from the Mac): register the two walkers with the floor launcher the same way the V9 walkers were installed from '
          '`BlueBot_V9_Pi_inputs_20261201_122703.tar.gz`. The archive mirrors that layout: `v10/`, `runs/config_used.json`, `runs/v10_X/checkpoints/…`.', '',
          f"  - Walker names: `{A['walker']}` → `experiments/walk_v10/runs/v10_A/checkpoints/{A['checkpoint']}.zip`, and `{B['walker']}` → "
          f"`experiments/walk_v10/runs/v10_B/checkpoints/{B['checkpoint']}.zip`.",
          '  - **Blocker:** the launcher (`walk_from_home.py`), its walker registry and `robot_joint_reset` exist only on the Pi. If the launcher cannot resolve '
          'these names with its pose, IMU, servo, bus-timing, watchdog and floor checks intact, stop there and send me the launcher source. Do not substitute another walker.', '',
          '**Pi** (identity check, only if the launcher\'s `--fake` option uses its simulated bus, as its recorded arguments `fake`, `fake_limp`, `fake_blocked` and `fake_txn_ms` '
          'suggest; I could not read its code). Run it from the folder you used for the V9 floor trials. The printed `policy.model_sha256` must match the expected value '
          'for each walker. If `--fake` would touch the servos, skip this step and check the sha256 in the first real trial\'s log instead.', '```bash']
    for c in (A, B):
        L.append(f"python3 walk_from_home.py --walker {c['walker']} --fake --floor-speed 0.025 --floor-seconds 20 --cover both --mass-kg 1.806 --surface fake_check")
    L += ['```', '', '## 5. Floor trials (in this order; run `walk_from_home.py` from the same folder as the V9 floor trials)', '',
          'Each trial: a separate `robot_joint_reset`, then the floor trial from the verified current crouch. The floor command has one "press Enter to start walking" '
          'prompt and the existing automatic pose, IMU, servo, bus-timing, watchdog and floor checks. Up to 20 s of walking at 0.025 m/s with the 0.010 m/s² ramp, '
          'both covers, 1.806 kg, then the return to crouch and the existing supervised hold. There is no extra suspended rehearsal. Film each trial in slow motion.', '']
    for i, (arm, surf) in enumerate(ORDER, 1):
        c = col[arm]
        L += [f"### Trial {i}: {c['label']} on {surf.replace('_', ' ')}", '', '**Pi:**', '```bash', './run robot_joint_reset',
              f"python3 walk_from_home.py --walker {c['walker']} --enable-motion --floor-speed 0.025 --floor-seconds 20 --cover both --mass-kg 1.806 --surface {surf}",
              '```', f"Record in `trial_log.csv`, row {i}: the video file name, trial ID, walking ticks, duration and stop reason the launcher prints, and the logged `model_sha256` "
              f"(expected `{c['zip_sha256'][:12]}…`). A blocked start with zero walking ticks is a **blocked attempt**; log it and run the reset again before retrying.", '']
    L += ['## 6. After the trials', '',
          '**Mac:** copy the Pi `trial_records/` and `logs/` the same way as the V8/V9 bus archives, then record every V10 attempt automatically '
          '(walker, logged sha256 vs expected, surface, trial ID, walking ticks, duration, stop reason, blocked flag):', '```bash',
          'cd ~/BlueBot-turning-20261127/BlueBot_models_20261123',
          f'.venv/bin/python experiments/walk_v10/physical/v10_trial_record.py --export {out.relative_to(PKG)} --records ~/Desktop/<the copied archive or folder>',
          '```',
          f"Fill in `insights_{A['walker']}.txt` and `insights_{B['walker']}.txt` (one per checkpoint). Pair each trial folder with its slow-motion video, and write `unknown` "
          'for anything the log or video cannot measure. Then send them with the trial records; you choose the V11 parent.', '']
    (out / 'TRIAL_PLAN.md').write_text('\n'.join(L) + '\n')


def print_summary(rep):
    col = rep['collect']
    for c in col.values():
        print(f"  {c['label']}: {c['walker']} = {c['stem']} | {c['evaluation']} {c['verdict']} dev score10 {c['dev_score10']:.3f} (V9-D {c['dev_score10_v9d']:.3f}) | "
              f"sha256 {c['zip_sha256'][:16]} | budget {c['trained_steps_saved'] / 1e6:.1f}M / 7.5M {c['state']}")
    for n, v in rep['verify'].items():
        r = v['replay']
        print(f"  verify {n}: open-loop action diff {r['open_loop_max_action_diff']:.1e} | closed-loop target diff {r['closed_loop_max_joint_target_diff_rad']:.1e} rad | "
              f"stops {[s['stop'] for s in v['stops'].values()]} | config diffs {v['config_same_as_v9d_outside_reward']}")
    for line in screen_table(rep):
        print('  ' + line)
    print(f"  archive {rep['archive']} sha256 {rep['archive_sha256'][:16]}")
